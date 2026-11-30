import numpy as np
import pytest

from calibration_fixtures import CONTROLLER, EXISTING, K, look_at, rotation, transform
from xarm_twin.act_data import ACT_CAMERA_OPTICS
from xarm_twin.wrist_calibration import bench_from_gripper, levenberg_marquardt, pose_delta, project, score_pixels


def test_flange_transform_reproduces_the_stored_wrist_pose():
    predicted = bench_from_gripper(ACT_CAMERA_OPTICS["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ EXISTING
    np.testing.assert_allclose(predicted, ACT_CAMERA_OPTICS["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)


def test_flange_transform_rejects_rotated_tcp_offsets():
    with pytest.raises(ValueError, match="translation-only"):
        bench_from_gripper([0] * 6, {"xarm_tcp_offset": [0, 0, 172, 0, 0, 10], "xarm_world_offset": [0] * 6})


def test_projection_hits_the_principal_point_and_refuses_points_behind():
    camera = look_at((0.4, 0.1, 0.3), (0.4, 0.1, 0.0))
    np.testing.assert_allclose(project(K, camera, [[0.4, 0.1, 0.0]]), [[K[0, 2], K[1, 2]]], atol=1e-9)
    with pytest.raises(ValueError, match="behind the camera"):
        project(K, camera, [[0.4, 0.1, 0.5]])


def test_pose_delta_reports_translation_and_rotation():
    moved = transform(rotation((0, 0, 1), 2.0), (0.003, 0.004, 0.0))
    assert pose_delta(np.eye(4), moved) == pytest.approx((5.0, 2.0))


def test_score_reports_signed_shift():
    predicted = np.array([[10.0, 10.0], [100.0, 50.0], [300.0, 200.0]])
    result = score_pixels(predicted, predicted + [2.0, -3.0])
    assert result["points"] == 3 and result["median_px"] == pytest.approx(np.sqrt(13))
    assert (result["median_dx_px"], result["median_dy_px"]) == pytest.approx((2.0, -3.0))
    assert result["span_xy_px"] == pytest.approx([290.0, 190.0])


def test_levenberg_marquardt_solves_a_nonlinear_fit():
    t = np.linspace(0, 1, 20)
    x, cost = levenberg_marquardt(lambda p: p[0] * np.exp(p[1] * t) - 2.0 * np.exp(-1.5 * t), np.array([1.0, 0.0]))
    np.testing.assert_allclose(x, [2.0, -1.5], atol=1e-6)
    assert cost < 1e-12
