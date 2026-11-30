import json

import numpy as np
import pytest

from scripts.diagnostics.wrist_plane_capture import load_rgbd_pose, table_plane_observation
from xarm_twin.act_data import CAMERAS

DEPTH = {"fx": 420.0, "fy": 420.0, "ppx": 424.0, "ppy": 240.0}


def lens(width, values):
    return {"width": width, "height": 480, "fps": 30, "intrinsics": {**values, "coeffs": [0.0] * 5}}


def write_plane_probe(root, normal, offset, frames=4):
    """Native D435i frames of the plane normal·p + offset = 0, with the normal toward the camera."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    rows, cols = np.indices((480, 848))
    rays = np.stack(((cols - DEPTH["ppx"]) / DEPTH["fx"], (rows - DEPTH["ppy"]) / DEPTH["fy"], np.ones(cols.shape)), -1)
    z16 = np.rint(-offset / (rays @ normal) * 1000).astype(np.uint16)
    np.savez(root / "plane_rgbd.npz", rgb=np.zeros((frames, 480, 640, 3), np.uint8),
             depth_z16=np.repeat(z16[None], frames, 0), aligned_depth_z16=np.zeros((frames, 480, 640), np.uint16))
    return {"active_profiles": {"stream.color": lens(640, {"fx": 600.0, "fy": 600.0, "ppx": 320.0, "ppy": 240.0}),
                                "stream.depth": lens(848, DEPTH)},
            "depth_to_color_extrinsics": {"rotation_column_major": [1, 0, 0, 0, 1, 0, 0, 0, 1], "translation_m": [0, 0, 0]},
            "depth_scale_m": 0.001, "raw_rgbd_samples": "plane_rgbd.npz",
            "frames": [{"host_unix_ns": (1000 + i) * 10**6} for i in range(frames)]}


def test_wrist_plane_is_reported_in_the_rotated_act_camera_frame(tmp_path):
    plane = table_plane_observation(tmp_path, write_plane_probe(tmp_path, (0.2, 0.1, -1.0), 0.30))
    # The wrist image is rotated 180 degrees, so x and y of the native normal flip exactly once.
    np.testing.assert_allclose(plane.normal, np.array([-0.2, -0.1, -1.0]) / np.linalg.norm([0.2, 0.1, -1.0]), atol=2e-3)
    assert plane.distance_m == pytest.approx(0.30, abs=5e-4)
    assert plane.check_rms_mm < 1.0


def test_too_close_table_is_refused(tmp_path):
    with pytest.raises(ValueError, match="tabletop plane"):
        table_plane_observation(tmp_path, write_plane_probe(tmp_path, (0.0, 0.0, -1.0), 0.15))


def write_capture(root, moving=False):
    capture = root / "pose"
    (capture / "rgbd").mkdir(parents=True)
    probe = {"frames": [{"host_unix_ns": (5000 + i) * 10**6} for i in range(4)]}
    inventory = {"started_at_utc": "2026-12-01T00:00:00+00:00",
                 "cameras": [{"info": {"serial_number": serial}, "frame_probe": probe} for serial in CAMERAS.values()]}
    (capture / "rgbd" / "cameras.json").write_text(json.dumps(inventory), encoding="utf-8")
    rows = []
    for index, stamp in enumerate((4500, 5002, 5600)):
        joints = [10.0] * 7
        if moving and index == 1:
            joints[3] = 10.4
        rows.append({"host_unix_ms": stamp, "state": "Normal", "joints_deg": joints,
                     "tcp_mm_deg": [500, 0, 300, 180, 0, 0]})
    (capture / "studio-pose.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    controller = root / "controller.json"
    controller.write_text(json.dumps({"status": {"xarm_tcp_offset": [0, 0, 172, 0, 0, 0],
                                                 "xarm_world_offset": [0] * 6}}), encoding="utf-8")
    return capture, controller


def test_rgbd_pose_requires_a_stationary_bracketing_studio_reading(tmp_path):
    pose = load_rgbd_pose(*write_capture(tmp_path))
    assert pose.studio["tcp_mm_deg"] == [500, 0, 300, 180, 0, 0]
    assert set(pose.probes) == set(CAMERAS.values()) and pose.started_at_utc == "2026-12-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="not stationary"):
        load_rgbd_pose(*write_capture(tmp_path / "moving", moving=True))
