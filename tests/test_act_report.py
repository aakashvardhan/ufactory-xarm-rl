import csv
import json

import numpy as np
import pytest

from tests_support_report import packet
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, RawEpisode, image_path
from xarm_twin.act_report import ingest

LAG = -0.031  # camera minus report, as pooled over bench session 01
REPORT_START = 100.0
UNIX_MINUS_MONO = 1000.0


def ramp(t):
    return 0.1 + (np.asarray(t) - REPORT_START)  # joint1, rad, 1 rad/s


def write_report(root, samples, arrivals=None):
    """A recorder directory with one socket read per packet. Packet k holds the joints at `samples[k]` and
    arrives at `arrivals[k]` (default: when it was sampled)."""
    arrivals = samples if arrivals is None else arrivals
    root.mkdir(parents=True)
    data, rows, offset = b"", [], 0
    for sampled, t in zip(samples, arrivals):
        p = packet(joints=(float(ramp(sampled)), 0.0, -3.2, 0.0, 0.0, 0.0, 0.0))
        rows.append([offset, len(p), round((t - UNIX_MINUS_MONO) * 1e9), round(t * 1e9)])
        data += p
        offset += len(p)
    (root / "report.bin").write_bytes(data)
    with (root / "report-recv.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["byte_offset", "nbytes", "host_mono_ns", "host_unix_ns"])
        writer.writerows(rows)
    return root


def write_cameras(root, times, *, drop_at=None):
    """global_time stamps: gripper_cam at `times`, top_cam 4 ms later. Frame i is filled with value i.

    `drop_at`: the wrist camera loses one frame before its row `drop_at` (counter and stamp skip one tick)."""
    metadata = {"schema": 1, "frames": {}}
    for camera, shift, first in (("gripper_cam", 0.0, 500), ("top_cam", 0.004, 700)):
        (root / camera).mkdir(parents=True)
        skip = [int(camera == "gripper_cam" and drop_at is not None and i >= drop_at) for i in range(len(times))]
        counters = [first + i + s for i, s in enumerate(skip)]
        stamps = [t + shift + s / FPS for t, s in zip(times, skip)]
        metadata["frames"][camera] = [[c, s * 1000, "timestamp_domain.global_time", s - UNIX_MINUS_MONO]
                                      for c, s in zip(counters, stamps)]
        for i in range(len(times)):
            frame = np.full(IMAGE_SHAPE, i, dtype=np.uint8)
            frame[-1, 0] = [91, 123, 202]
            np.save(image_path(root, camera, i), frame)
    (root / "capture.json").write_text(json.dumps(metadata), encoding="utf-8")
    return root


def write_jaw(path, rows, phase=True):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_unix_s", "gripper_position", *(["phase"] if phase else [])])
        for row in rows:
            writer.writerow(row if phase else row[:2])
    return path


FRAME_TIMES = [100.2 + i / FPS for i in range(10)]
JAW_ROWS = [(100.0, 750, "hover"), (100.31, 450, "grasp"), (102.0, 450, "grasp")]


def make_take(root, *, samples=None, arrivals=None, frame_times=FRAME_TIMES, jaw_rows=JAW_ROWS, phase=True,
              drop_at=None):
    samples = REPORT_START + 0.01 * np.arange(600) if samples is None else samples
    report = write_report(root / "report", samples, arrivals)
    cameras = write_cameras(root / "cameras", frame_times, drop_at=drop_at)
    jaw = write_jaw(root / "jaw.csv", jaw_rows, phase=phase)
    return report, cameras, jaw


def run(report, cameras, jaw, output):
    return ingest(report, cameras, jaw, output, camera_minus_report_s=LAG, open_position=750,
                  closed_position=450, jaw_source="test fixture", success=True)


def test_joints_are_read_where_the_camera_shows_the_arm(tmp_path):
    report, cameras, jaw = make_take(tmp_path)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    shown = np.asarray(FRAME_TIMES) - LAG  # an image stamped t shows the arm the report sampled at t - lag
    np.testing.assert_allclose(episode.samples["state"][:, 0], ramp(shown), atol=1e-5)
    np.testing.assert_allclose(episode.samples["state"][:, 2], -3.2, atol=1e-6)
    np.testing.assert_allclose(episode.samples["time"], np.arange(10) / FPS)
    np.testing.assert_allclose(episode.samples["frame_time_unix_s"], FRAME_TIMES)


def test_both_cameras_are_paired_frame_by_frame_and_oriented_once(tmp_path):
    report, cameras, jaw = make_take(tmp_path)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    order = list(CAMERAS)
    np.testing.assert_array_equal(episode.samples["camera_rows"], [[i] * len(order) for i in range(10)])
    raw_wrist = np.load(image_path(cameras, "gripper_cam", 3), allow_pickle=False)
    np.testing.assert_array_equal(episode.images(3)["gripper_cam"], raw_wrist[::-1, ::-1])
    np.testing.assert_array_equal(episode.images(3)["top_cam"], np.load(image_path(cameras, "top_cam", 3)))


def test_jaw_and_phase_hold_their_last_reading(tmp_path):
    report, cameras, jaw = make_take(tmp_path)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    closed = np.asarray(FRAME_TIMES) >= 100.31
    np.testing.assert_allclose(episode.samples["state"][:, 7], closed.astype(float))
    np.testing.assert_array_equal(episode.samples["phase"], np.where(closed, "grasp", "hover"))
    details = episode.manifest["details"]
    assert details["jaw_source"] == "test fixture"
    assert details["gripper_endpoints"] == [750, 450]
    assert details["camera_minus_report_s"] == LAG


def test_a_jaw_track_without_phases_leaves_rows_unlabeled(tmp_path):
    report, cameras, jaw = make_take(tmp_path, phase=False)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    assert set(episode.samples["phase"]) == {"unlabeled"}


def test_frames_outside_the_jaw_track_are_trimmed_and_recorded(tmp_path):
    rows = [(100.25, 750, "hover"), (100.40, 750, "hover")]
    report, cameras, jaw = make_take(tmp_path, jaw_rows=rows)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    kept = [i for i, t in enumerate(FRAME_TIMES) if 100.25 <= t <= 100.40]
    np.testing.assert_array_equal(episode.samples["camera_rows"][:, 0], kept)
    assert episode.manifest["details"]["camera_rows_used"]["gripper_cam"] == [kept[0], kept[-1]]


def test_raw_inputs_are_kept_byte_for_byte(tmp_path):
    report, cameras, jaw = make_take(tmp_path)
    output = run(report, cameras, jaw, tmp_path / "episode")
    for name in ("report.bin", "report-recv.csv"):
        assert (output / name).read_bytes() == (report / name).read_bytes()
    assert (output / "jaw.csv").read_bytes() == jaw.read_bytes()
    assert (output / "camera-capture.json").read_bytes() == (cameras / "capture.json").read_bytes()


def test_a_delivery_stall_keeps_each_packet_at_its_sample_time(tmp_path):
    samples = REPORT_START + 0.01 * np.arange(600)
    arrivals = samples.copy()
    arrivals[20:35] = arrivals[35]  # Wi-Fi held 150 ms of packets (under frames 0-3) and delivered them at once
    report, cameras, jaw = make_take(tmp_path, samples=samples, arrivals=arrivals)
    episode = RawEpisode(run(report, cameras, jaw, tmp_path / "episode"))
    np.testing.assert_allclose(episode.samples["state"][:, 0], ramp(np.asarray(FRAME_TIMES) - LAG), atol=1e-5)


def test_skipped_report_samples_are_refused_without_creating_an_episode(tmp_path):
    samples = REPORT_START + 0.01 * np.arange(600)
    samples[300:] += 0.02  # two samples missing from the controller's fixed 10 ms period
    report, cameras, jaw = make_take(tmp_path, samples=samples)
    output = tmp_path / "episode"
    with pytest.raises(ValueError, match="skipped"):
        run(report, cameras, jaw, output)
    assert not output.exists() and not list(tmp_path.glob(".episode-*"))


def test_a_report_too_short_to_check_for_skipped_samples_is_refused(tmp_path):
    report, cameras, jaw = make_take(tmp_path, samples=REPORT_START + 0.01 * np.arange(399))
    with pytest.raises(ValueError, match="too short"):
        run(report, cameras, jaw, tmp_path / "episode")


def test_a_dropped_camera_frame_is_refused(tmp_path):
    report, cameras, jaw = make_take(tmp_path, drop_at=5)
    with pytest.raises(ValueError, match="dropped"):
        run(report, cameras, jaw, tmp_path / "episode")


def test_jaw_readings_outside_the_calibrated_travel_are_refused(tmp_path):
    rows = [(100.0, 750, "hover"), (100.31, 300, "grasp"), (102.0, 300, "grasp")]
    report, cameras, jaw = make_take(tmp_path, jaw_rows=rows)
    with pytest.raises(ValueError, match="travel"):
        run(report, cameras, jaw, tmp_path / "episode")
