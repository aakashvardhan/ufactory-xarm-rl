"""End-to-end sign of the timing analysis on a synthetic take whose camera sees each tap a known time late."""
import csv
import json

import numpy as np
import pytest

from tests_support_report import packet
from scripts.diagnostics.analyze_timing_take import analyze, main, report_speed
from xarm_twin.controller_report import load_recording

T0_UNIX_S = 1_780_000_000.0
TAPS_S = (3.0, 9.0)
DELAY_S = 0.060  # the camera's image of each tap is stamped this much later than the report's packets
CAMERA_PERIOD_S = 1 / 30


def joint1(t):
    """Two smooth ~0.02 rad tap-and-stop steps, one per tap."""
    return sum(0.01 * (1 + np.tanh((np.asarray(t) - tap) / 0.024)) for tap in TAPS_S)  # logistic, no overflow


def write_report(directory, seconds=12.0, burst_s=None):
    """report.bin + report-recv.csv stamped like the recorder does.

    Without `burst_s`, one 100 Hz packet per read. With it, the packets sampled before each `burst_s` tick are
    delivered together in one read at that tick (what the controller did at the bench on 2026-12-01: ~5 per 47 ms).
    """
    directory.mkdir()
    t = np.arange(0, seconds, 0.010)
    stream = b"".join(packet(count=i % 65536, joints=(float(joint1(ti)),) + (0.0,) * 6) for i, ti in enumerate(t))
    (directory / "report.bin").write_bytes(stream)
    if burst_s is None:
        reads = [(i, i + 1, ti) for i, ti in enumerate(t)]
    else:
        tick = np.ceil((t + 1e-9) / burst_s) * burst_s
        starts = np.flatnonzero(np.r_[True, np.diff(tick) > 0])
        ends = np.r_[starts[1:], len(t)]
        reads = [(a, b, tick[a]) for a, b in zip(starts, ends)]
    with open(directory / "report-recv.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["byte_offset", "nbytes", "host_mono_ns", "host_unix_ns"])
        for a, b, at in reads:
            writer.writerow([87 * a, 87 * (b - a), int(round((100 + at) * 1e9)), int(round((T0_UNIX_S + at) * 1e9))])
    return directory


def write_cameras(take, delay_s=DELAY_S, domain="timestamp_domain.system_time"):
    """cameras/capture.json + per-camera .npy frames at 30 Hz of a texture that shifts with the delayed joint."""
    cameras = take / "cameras"
    x = np.arange(64)
    frames = {}
    for camera in ("top_cam", "gripper_cam"):
        (cameras / camera).mkdir(parents=True)
        rows = []
        for k, t in enumerate(np.arange(0.5, 11.5, CAMERA_PERIOD_S)):
            shift = float(joint1(t - delay_s)) * 500  # pixels
            line = 127 + 60 * np.sin((x - shift) / 3.1) + 40 * np.sin((x - shift) / 1.7)
            image = np.clip(np.tile(line[None, :, None], (48, 1, 3)), 0, 255).astype(np.uint8)
            np.save(cameras / camera / f"{k:06d}.npy", image, allow_pickle=False)
            rows.append([k, (T0_UNIX_S + t) * 1000, domain, 50 + t])
        frames[camera] = rows
    (cameras / "capture.json").write_text(json.dumps({"schema": 1, "report": {}, "frames": frames}))
    return take


def test_a_camera_that_sees_the_taps_60_ms_late_gives_a_positive_delay(tmp_path):
    report = write_report(tmp_path / "report")
    take = write_cameras(tmp_path / "take")
    result = analyze(report, take, [[2.5, 3.6], [8.5, 9.6]])
    assert result["camera_minus_report_s"] == pytest.approx(DELAY_S, abs=0.005), result["taps"]
    assert result["passed"] is True, result["flags"]


def test_camera_clock_stamps_mapped_to_the_host_clock_give_the_same_delay(tmp_path):
    """global_time: the camera's own capture clock mapped onto host unix time, once Windows UVC metadata is on."""
    report = write_report(tmp_path / "report")
    take = write_cameras(tmp_path / "take", domain="timestamp_domain.global_time")
    result = analyze(report, take, [[2.5, 3.6], [8.5, 9.6]])
    assert result["camera_minus_report_s"] == pytest.approx(DELAY_S, abs=0.005), result["taps"]
    assert result["passed"] is True, result["flags"]


def test_wrist_stamps_on_the_cameras_own_clock_are_refused(tmp_path):
    report = write_report(tmp_path / "report")
    take = write_cameras(tmp_path / "take", domain="timestamp_domain.hardware_clock")
    with pytest.raises(ValueError, match="host-clock"):
        analyze(report, take, [[2.5, 3.6], [8.5, 9.6]])


def test_burst_delivered_report_uses_every_packet_at_its_sample_time(tmp_path):
    report = write_report(tmp_path / "report", burst_s=0.047)
    t_speed, _, _ = report_speed(load_recording(report))
    assert np.median(np.diff(t_speed)) == pytest.approx(0.010, abs=1e-4)  # not one speed sample per 47 ms burst
    take = write_cameras(tmp_path / "take")
    result = analyze(report, take, [[2.5, 3.6], [8.5, 9.6]])
    assert result["camera_minus_report_s"] == pytest.approx(DELAY_S, abs=0.005), result["taps"]
    assert result["flags"]["report_sample_times_ok"] is True
    assert result["passed"] is True, result["flags"]


def test_camera_drift_is_informational_only(tmp_path):
    report = write_report(tmp_path / "report")
    take = write_cameras(tmp_path / "take")
    manifest_path = take / "cameras" / "capture.json"
    manifest = json.loads(manifest_path.read_text())
    for rows in manifest["frames"].values():  # host arrival clock running 1000 ppm fast against the device stamps
        for row in rows:
            row[3] = 50 + (row[1] / 1000 - T0_UNIX_S) * 1.001
    manifest_path.write_text(json.dumps(manifest))
    result = analyze(report, take, [[2.5, 3.6], [8.5, 9.6]])
    assert result["flags"]["camera_drift_ok"] is False
    assert result["passed"] is True
    assert "camera_drift_ok" not in result["pass_rule"]


def test_list_speed_peaks_prints_the_taps(tmp_path, capsys):
    report = write_report(tmp_path / "report")
    assert main([str(report), "--list-speed-peaks", "2"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("#")]
    times = sorted(float(line.split()[1]) for line in lines)
    assert len(times) == 2
    np.testing.assert_allclose(times, TAPS_S, atol=0.02)


def test_list_speed_peaks_defaults_to_six_peaks_half_a_second_apart(tmp_path, capsys):
    report = write_report(tmp_path / "report")
    assert main([str(report), "--list-speed-peaks"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("#")]
    times = np.array([float(line.split()[1]) for line in lines])
    assert len(times) == 6
    np.testing.assert_allclose(sorted(times[:2]), TAPS_S, atol=0.02)  # the two largest come first
    assert np.min(np.abs(np.subtract.outer(times, times))[~np.eye(6, dtype=bool)]) >= 0.5
