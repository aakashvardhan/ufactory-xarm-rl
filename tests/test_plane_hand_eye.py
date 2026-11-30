import numpy as np
import pytest

from calibration_fixtures import EXISTING, perturb, rotation, synthetic_plane_views
from xarm_twin.plane_hand_eye import solve_plane_hand_eye, table_plane_lab
from xarm_twin.wrist_calibration import pose_delta


def test_lab_table_plane_sits_one_plate_below_the_base():
    normal, offset = table_plane_lab()
    np.testing.assert_allclose(normal, [0, 0, 1], atol=1e-12)
    assert offset == pytest.approx(0.010)


def test_plane_solve_recovers_mount_and_table_from_tilted_views():
    truth = perturb(EXISTING, mm=8, deg=3)
    plane = (rotation((1, 0, 0), 0.4) @ np.array([0.0, 0.0, 1.0]), 0.012)
    # Noise-free: the solver must land on the truth.
    exact = solve_plane_hand_eye(synthetic_plane_views(truth, plane))
    millimetres, degrees = pose_delta(exact.gripper_from_camera, truth)
    assert millimetres < 1e-6 and degrees < 1e-6 and exact.plane[1] == pytest.approx(0.012, abs=1e-9)
    # With D435i-like noise: about 3x the 1-sigma error of this geometry (1.26 mm, 0.075 deg, 0.076 deg, 1.03 mm).
    views = synthetic_plane_views(truth, plane, normal_noise_deg=0.05, distance_noise_mm=0.5)
    fit = solve_plane_hand_eye(views)
    millimetres, degrees = pose_delta(fit.gripper_from_camera, truth)
    assert millimetres < 4.0 and degrees < 0.25
    assert np.degrees(np.arccos(np.clip(fit.plane[0] @ plane[0], -1, 1))) < 0.25
    assert fit.plane[1] == pytest.approx(0.012, abs=3.5e-3)
    assert fit.tilt_spread_deg > 8.0 and set(fit.residuals) == {view.name for view in views}


def test_plane_solve_refuses_views_without_tilt_diversity():
    with pytest.raises(ValueError, match="tilt diversity"):
        solve_plane_hand_eye(synthetic_plane_views(EXISTING, tilt=False))


def test_plane_solve_needs_at_least_six_views():
    with pytest.raises(ValueError, match="at least 6"):
        solve_plane_hand_eye(synthetic_plane_views(EXISTING)[:5])
