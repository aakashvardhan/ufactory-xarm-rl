import numpy as np
import pytest

from scripts.diagnostics.mvp_replay import match_pose


def test_match_pose_keeps_controller_and_camera_row_provenance():
    stamps = np.array([1.00, 1.02, 1.04, 1.06, 1.08, 1.10])
    camera_times = {"top_cam": np.array([1.03, 1.063]), "gripper_cam": np.array([1.028, 1.061])}
    matched = match_pose(1.058, stamps, np.zeros((6, 7)), camera_times)
    assert matched["controller_row"] == 3
    assert matched["camera_rows"] == {"top_cam": 1, "gripper_cam": 1}
    assert matched["camera_to_controller_ms"]["top_cam"] == pytest.approx(3)


def test_match_pose_rejects_motion_at_a_comparison_endpoint():
    stamps = np.array([1.00, 1.02, 1.04, 1.06, 1.08, 1.10])
    joints = np.zeros((6, 7))
    joints[2, 0] = 0.1
    with pytest.raises(ValueError, match="stationary"):
        match_pose(1.06, stamps, joints, {"top_cam": stamps, "gripper_cam": stamps})


def test_match_pose_pairs_both_views_to_the_same_exposure_interval():
    stamps = np.arange(0.90, 1.12, 0.01)
    camera_times = {"top_cam": np.array([0.986, 1.019]), "gripper_cam": np.array([0.983, 1.016])}
    matched = match_pose(1.0, stamps, np.zeros((len(stamps), 7)), camera_times)
    assert matched["camera_rows"] == {"top_cam": 1, "gripper_cam": 1}
