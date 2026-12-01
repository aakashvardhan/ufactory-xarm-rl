import csv
import json

import numpy as np
import pytest

from xarm_twin.act_cameras import frame_metrics
from xarm_twin.act_data import (
    CAMERAS, FPS, IMAGE_SHAPE, JOINTS, LAB_PROFILES, EpisodeWriter, RawEpisode, act_camera_intrinsics,
    continuous_radians, image_path, settled_prefix_stop,
)
from xarm_twin.act_studio import ingest


def test_next_state_never_uses_another_episode(tmp_path):
    destination = tmp_path / "trial"
    writer = EpisodeWriter(destination, "sim")
    rgb = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    for index, phase in enumerate(("hover", "grasp", "release", "retreat")):
        rgb[..., 0] = index
        writer.add({"time": index / FPS, "state": [index / 3] * 8, "phase": phase},
                   {camera: rgb for camera in CAMERAS})
    writer.finish(True)
    episode = RawEpisode(destination)
    observed, target = episode.aligned(2)
    np.testing.assert_array_equal(observed, episode.samples["state"][:2])
    np.testing.assert_array_equal(target, episode.samples["state"][2:])
    assert episode.images(3)["top_cam"][0, 0, 0] == 3
    assert episode.audit(2)["exportable_frames"] == 2
    observed, target = episode.aligned(2, stop=3)
    np.testing.assert_array_equal(observed, episode.samples["state"][:1])
    np.testing.assert_array_equal(target, episode.samples["state"][2:3])
    assert episode.audit(2, stop=3)["trimmed_raw_frames"] == 1


def test_settled_prefix_uses_final_uninterrupted_release_and_keeps_both_endpoints():
    released = np.zeros(100, dtype=bool)
    released[5:40] = True  # A prior release that later failed.
    released[50:] = True
    lifted = np.zeros_like(released)
    lifted[2:5] = True
    assert settled_prefix_stop(released, lifted) == 81
    with pytest.raises(ValueError, match="final one-second release"):
        settled_prefix_stop(released[:80], lifted[:80])
    with pytest.raises(ValueError, match="must show a lift"):
        settled_prefix_stop(released, np.zeros_like(lifted))


def test_controller_angles_keep_the_initial_branch():
    measured = [[181.0, -194.0], [-178.0, 167.0]]
    np.testing.assert_allclose(np.rad2deg(continuous_radians(measured)), [[181.0, -194.0], [182.0, -193.0]])


def test_usb_probe_flags_a_missing_frame():
    rows = [[index, index * 1000 / FPS, "timestamp_domain.system_time", index / FPS] for index in range(FPS)]
    assert frame_metrics(rows, 1)["frames"] == FPS
    with pytest.raises(ValueError, match="Missing, duplicate or unordered"):
        frame_metrics(rows[:10] + rows[11:], 1)


def test_wrist_intrinsics_follow_the_rotated_pixel_coordinates():
    height, width, _ = IMAGE_SHAPE
    fx, fy, cx, cy = LAB_PROFILES["gripper_cam"]
    assert act_camera_intrinsics("gripper_cam") == (fx, fy, width - 1 - cx, height - 1 - cy)
    assert act_camera_intrinsics("top_cam") == LAB_PROFILES["top_cam"]


def make_studio_fixture(root, gap=False, domains=None):
    """`domains` maps a camera to its timestamp domain; system_time by default."""
    phases = ("hover", "grasp", "release", "retreat")
    raw_path = root / "studio.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_unix_s", "gripper_position", "phase", *(f"{joint}_deg" for joint in JOINTS)])
        for index, phase in enumerate(phases):
            step = 5 if gap and index == 3 else index
            writer.writerow([100 + step / FPS, 750 - index * 100, phase, 181 + index, 0, -194, 0, 0, 0, 0])
    captures = root / "cameras"
    metadata = {"schema": 1, "frames": {}}
    for camera in CAMERAS:
        (captures / camera).mkdir(parents=True)
        times = [100 + index / FPS for index in range(len(phases))]
        domain = (domains or {}).get(camera, "timestamp_domain.system_time")
        metadata["frames"][camera] = [[1000 + i, t * 1000, domain, t] for i, t in enumerate(times)]
        for i in range(len(phases)):
            frame = np.full(IMAGE_SHAPE, i, dtype=np.uint8)
            frame[-1, 0] = [91, 123, 202]
            np.save(image_path(captures, camera, i), frame)
    (captures / "capture.json").write_text(json.dumps(metadata), encoding="utf-8")
    return raw_path, captures


def test_studio_alignment_preserves_raw_sample_ids_and_measured_state(tmp_path):
    source, capture = make_studio_fixture(tmp_path)
    output = tmp_path / "episode"
    ingest(source, capture, output, open_position=750, closed_position=450, clock_offset_s=0, success=True)
    episode = RawEpisode(output)
    np.testing.assert_allclose(episode.samples["state"][:, 0], np.deg2rad([181, 182, 183, 184]), atol=1e-6)
    np.testing.assert_allclose(episode.samples["state"][:, 7], [0, 1/3, 2/3, 1])
    np.testing.assert_array_equal(episode.samples["camera_rows"], [[0, 0], [1, 1], [2, 2], [3, 3]])
    raw_wrist = np.load(image_path(capture, "gripper_cam", 1), allow_pickle=False)
    np.testing.assert_array_equal(raw_wrist[-1, 0], [91, 123, 202])
    np.testing.assert_array_equal(episode.images(1)["gripper_cam"], raw_wrist[::-1, ::-1])
    np.testing.assert_array_equal(episode.images(1)["top_cam"], raw_wrist)
    assert episode.manifest["details"]["usb_to_act_rotation_deg"] == {"top_cam": 0, "gripper_cam": 180}
    assert (output / "studio-measured.csv").read_bytes() == source.read_bytes()


def test_studio_alignment_accepts_camera_clock_stamps_mapped_to_the_host_clock(tmp_path):
    source, capture = make_studio_fixture(tmp_path, domains=dict.fromkeys(CAMERAS, "timestamp_domain.global_time"))
    output = tmp_path / "episode"
    ingest(source, capture, output, open_position=750, closed_position=450, clock_offset_s=0, success=True)
    np.testing.assert_array_equal(RawEpisode(output).samples["camera_rows"], [[0, 0], [1, 1], [2, 2], [3, 3]])


def test_studio_rejects_cameras_stamped_in_different_domains(tmp_path):
    source, capture = make_studio_fixture(tmp_path, domains={"gripper_cam": "timestamp_domain.global_time"})
    output = tmp_path / "episode"
    with pytest.raises(ValueError, match="host-clock"):
        ingest(source, capture, output, open_position=750, closed_position=450, clock_offset_s=0, success=True)
    assert not output.exists()


def test_studio_rejects_a_missing_interval_without_creating_an_episode(tmp_path):
    source, capture = make_studio_fixture(tmp_path, gap=True)
    output = tmp_path / "episode"
    with pytest.raises(ValueError, match="two-tick gap"):
        ingest(source, capture, output, open_position=750, closed_position=450, clock_offset_s=0, success=True)
    assert not output.exists()
