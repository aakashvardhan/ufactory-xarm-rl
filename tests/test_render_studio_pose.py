"""select_stationary_pose: which camera clocks a stationary Studio capture may be paired on."""
import json

import numpy as np
import pytest

from scripts.diagnostics.render_studio_pose import select_stationary_pose
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, image_path

SYSTEM, GLOBAL = "timestamp_domain.system_time", "timestamp_domain.global_time"
JOINTS_DEG = [10.0, -20.0, 30.0, 40.0, -50.0, 60.0, -70.0]


def make_capture(root, domains):
    """Ten frames per camera from t = 100 s, bracketed by six steady Normal Studio readings 0.1 s apart."""
    cameras = root / "cameras"
    frames = {}
    for camera in CAMERAS:
        (cameras / camera).mkdir(parents=True)
        frames[camera] = [[i, (100 + i / FPS) * 1000, domains[camera], 100 + i / FPS] for i in range(10)]
        for i in range(10):
            np.save(image_path(cameras, camera, i), np.zeros(IMAGE_SHAPE, dtype=np.uint8), allow_pickle=False)
    report = {camera: {"clock_domains": [domains[camera]]} for camera in CAMERAS}
    (cameras / "capture.json").write_text(json.dumps({"schema": 1, "report": report, "frames": frames}))
    readings = [{"host_unix_ms": (99.9 + 0.1 * k) * 1000, "state": "Normal", "joints_deg": JOINTS_DEG,
                 "end_effector": "Gripper", "gripper_position_ui": 850} for k in range(6)]
    (root / "studio-pose.jsonl").write_text("\n".join(json.dumps(row) for row in readings))
    return root


def test_a_capture_on_the_mapped_camera_clock_gives_the_studio_pose(tmp_path):
    capture = make_capture(tmp_path, dict.fromkeys(CAMERAS, GLOBAL))
    state, images, report = select_stationary_pose(capture)
    np.testing.assert_allclose(np.rad2deg(state[:7]), JOINTS_DEG, atol=1e-9)
    assert report["camera_timestamp_skew_ms"] < 1000 / FPS


def test_a_capture_with_cameras_in_different_domains_is_refused(tmp_path):
    capture = make_capture(tmp_path, {"top_cam": SYSTEM, "gripper_cam": GLOBAL})
    with pytest.raises(ValueError, match="host-clock"):
        select_stationary_pose(capture)
