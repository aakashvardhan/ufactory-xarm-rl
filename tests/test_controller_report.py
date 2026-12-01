import numpy as np
import pytest

from tests_support_report import JOINTS, TCP, packet
from xarm_twin.controller_report import (
    PACKET_BYTES, SAMPLE_DISCONTINUITY_MS, load_recording, parse_packet, sample_times, split_stream,
)

PERIOD_S = 0.010058  # the controller period measured at the bench on 2026-12-01
LATENCY_S = 0.0008


def burst_arrivals(n, period=PERIOD_S, burst=0.047, start=100.0):
    """Sample times at `period`; each packet arrives at the next `burst` tick after sample + latency."""
    sample = start + np.arange(n) * period
    arrival = start + np.ceil((sample + LATENCY_S - start) / burst) * burst
    return sample, arrival


def test_sample_times_undo_burst_delivery():
    sample, arrival = burst_arrivals(6000)
    t, info = sample_times(arrival)
    assert np.max(np.abs(t - (sample + LATENCY_S))) < 0.001
    assert info["period_s"] == pytest.approx(PERIOD_S, abs=1e-7)
    assert info["arrival_latency_max_ms"] > 40  # the bursts stay visible in the report
    assert info["max_step_ms"] < 1.0


@pytest.mark.parametrize("at", [700, 3000, 5100])
def test_sample_times_expose_skipped_controller_samples(at):
    _, arrival = burst_arrivals(6000)
    keep = np.r_[0:at, at + 5:6000]  # the controller skipped 5 samples (50 ms)
    _, info = sample_times(arrival[keep])
    assert info["max_step_ms"] > SAMPLE_DISCONTINUITY_MS


def test_packet_fields_follow_the_sdk_layout():
    sample = parse_packet(packet(state=1, mode=2, count=513))
    assert (sample.state, sample.mode, sample.command_count) == (1, 2, 513)
    np.testing.assert_allclose(sample.joints_rad, JOINTS, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sample.tcp, TCP, rtol=1e-6)
    assert len(packet()) == PACKET_BYTES


def test_stream_is_split_on_the_length_field_regardless_of_read_boundaries():
    stream = packet(count=1) + packet(count=2) + packet(count=3)[:40]
    packets, tail = split_stream(stream)
    assert [offset for offset, _ in packets] == [0, PACKET_BYTES]
    assert [parse_packet(p).command_count for _, p in packets] == [1, 2]
    assert tail == packet(count=3)[:40]
    with pytest.raises(ValueError, match="length"):
        split_stream(packet(length=83) + packet())


def test_load_recording_stamps_each_packet_with_the_read_that_delivered_its_last_byte(tmp_path):
    stream = packet(count=1) + packet(count=2) + packet(count=3) + packet(count=4)[:10]
    # Read boundaries: packet 1 ends inside read B, packet 2 ends exactly at the end of read C,
    # packet 3 ends inside read D, and the final 10 bytes (a partial packet, no row of its own is stamped) arrive in read E.
    cuts = [0, 50, 100, 174, 265, len(stream)]
    rows = ["byte_offset,nbytes,host_mono_ns,host_unix_ns"]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        rows.append(f"{a},{b - a},{1_000_000_000 * (i + 1)},{1_700_000_000_000_000_000 + 10_000_000 * i}")
    (tmp_path / "report.bin").write_bytes(stream)
    (tmp_path / "report-recv.csv").write_text("\n".join(rows) + "\n")

    rec = load_recording(tmp_path)

    assert rec["command_count"].tolist() == [1, 2, 3]
    assert rec["tail_bytes"] == 10
    np.testing.assert_allclose(rec["t_host_mono_s"], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(rec["t_host_unix_s"], [1.7e9 + 0.01, 1.7e9 + 0.02, 1.7e9 + 0.03], rtol=0, atol=1e-6)
    assert rec["joints_rad"].shape == (3, 7) and rec["tcp"].shape == (3, 6) and rec["torques"].shape == (3, 7)
    assert rec["state"].tolist() == [2, 2, 2] and rec["mode"].tolist() == [2, 2, 2]
    np.testing.assert_allclose(rec["joints_rad"][0], JOINTS, atol=1e-6)
    # Sample times sit on one line under the arrivals; the unix ones keep the mono ones' spacing.
    assert np.all(rec["t_sample_mono_s"] <= rec["t_host_mono_s"] + 1e-9)
    np.testing.assert_allclose(np.diff(rec["t_sample_unix_s"]), np.diff(rec["t_sample_mono_s"]), atol=1e-6)
    assert rec["sample_timing"]["period_s"] > 0


def padded(length, **fields):
    """A packet whose length field is `length`: the documented 87-byte layout, then zero padding."""
    return packet(length=length, **fields) + bytes(length - PACKET_BYTES)


def write_single_read_log(directory, stream):
    (directory / "report.bin").write_bytes(stream)
    (directory / "report-recv.csv").write_text(
        f"byte_offset,nbytes,host_mono_ns,host_unix_ns\n0,{len(stream)},1000000000,1700000000000000000\n")


def test_longer_packets_parse_by_the_documented_layout_and_step_by_their_length(tmp_path):
    stream = padded(120, count=1) + padded(120, count=2) + padded(120, count=3)[:50]
    packets, tail = split_stream(stream)
    assert [offset for offset, _ in packets] == [0, 120] and len(tail) == 50
    sample = parse_packet(packets[1][1])
    assert sample.command_count == 2
    np.testing.assert_allclose(sample.joints_rad, JOINTS, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sample.tcp, TCP, rtol=1e-6)
    write_single_read_log(tmp_path, stream)
    rec = load_recording(tmp_path)
    assert rec["packet_length"] == 120 and rec["command_count"].tolist() == [1, 2] and rec["tail_bytes"] == 50


def test_a_length_that_changes_mid_stream_or_is_below_87_raises():
    with pytest.raises(ValueError, match="length"):
        split_stream(padded(120) + packet())
    with pytest.raises(ValueError, match="length"):
        split_stream(packet() + padded(120))
    with pytest.raises(ValueError, match="length"):
        split_stream(packet(length=86) + packet())
    with pytest.raises(ValueError, match="length"):
        parse_packet(packet(length=86))


def test_load_recording_reports_the_documented_packet_length(tmp_path):
    write_single_read_log(tmp_path, packet(count=1) + packet(count=2))
    assert load_recording(tmp_path)["packet_length"] == PACKET_BYTES


def test_load_recording_rejects_a_receive_log_that_does_not_cover_the_bin(tmp_path):
    stream = packet(count=1) + packet(count=2)
    (tmp_path / "report.bin").write_bytes(stream)
    (tmp_path / "report-recv.csv").write_text(
        "byte_offset,nbytes,host_mono_ns,host_unix_ns" + chr(10) + "0,100,1000000000,1700000000000000000" + chr(10)
    )
    with pytest.raises(ValueError, match="receive log"):
        load_recording(tmp_path)
