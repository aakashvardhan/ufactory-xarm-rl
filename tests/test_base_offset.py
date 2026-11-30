import pytest

from calibration_fixtures import EXISTING, K, synthetic_landmarks, synthetic_plane_views
from xarm_twin.base_offset import fit_base_offset, offset_base
from xarm_twin.wrist_calibration import bench_from_base_lab


def test_base_offset_recovers_a_shifted_and_rotated_base():
    true_base = offset_base(10.0, -4.0, 0.5)
    views = synthetic_plane_views(EXISTING, bench_from_base=true_base)[:4]
    marks = synthetic_landmarks(views, EXISTING, true_base)
    result = fit_base_offset([(v.base_from_gripper, marks[v.name]) for v in views], EXISTING, K)
    assert abs(result.dx_mm - 10.0) < 0.5 and abs(result.dy_mm + 4.0) < 0.5 and abs(result.dyaw_deg - 0.5) < 0.05
    assert result.rms_px < 1e-3 and result.points == 40


def test_base_offset_needs_enough_landmarks():
    views = synthetic_plane_views(EXISTING)[:2]
    marks = synthetic_landmarks(views, EXISTING, bench_from_base_lab(), count=5)
    with pytest.raises(ValueError, match="landmarks"):
        fit_base_offset([(v.base_from_gripper, marks[v.name]) for v in views], EXISTING, K)
