import numpy as np
import pytest

from calibration_fixtures import EXISTING, perturb, synthetic_plane_views
from xarm_twin.calibration_checks import bootstrap_mount, cube_top, depth_scale_fit, leave_one_out


def test_leave_one_out_predicts_each_left_out_plane():
    views = synthetic_plane_views(perturb(EXISTING, 8, 3), normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    result = leave_one_out(views)
    assert set(result) == {v.name for v in views}
    assert max(abs(r["distance_mm"]) for r in result.values()) < 3.0
    assert max(r["angle_deg"] for r in result.values()) < 0.3


def test_bootstrap_reports_the_spread_of_the_mount():
    views = synthetic_plane_views(perturb(EXISTING, 8, 3), normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    result = bootstrap_mount(views, draws=50, seed=1)
    assert 0 < result["translation_p95_mm"] < 5.0 and 0 < result["rotation_p95_deg"] < 0.5


def test_depth_scale_fit_recovers_slope_and_ignores_the_lens_offset():
    tape = np.array([0.18, 0.25, 0.32, 0.40])
    fit = depth_scale_fit(list(zip(1.012 * tape - 0.004, tape)))
    assert fit["slope"] == pytest.approx(1.012, abs=1e-6) and fit["offset_mm"] == pytest.approx(-4.0, abs=1e-3)
    with pytest.raises(ValueError, match="pairs"):
        depth_scale_fit([(0.18, 0.18), (0.20, 0.20), (0.21, 0.21)])


def cube_cloud(center_xy, edge=0.052, step=0.002):
    g = np.arange(-edge / 2, edge / 2, step)
    x, y = np.meshgrid(g, g)
    top = np.column_stack((x.ravel() + center_xy[0], y.ravel() + center_xy[1], np.full(x.size, edge)))
    table = np.column_stack((np.random.default_rng(0).uniform(-0.2, 0.2, (4000, 2)) + center_xy, np.zeros(4000)))
    return np.vstack((top, table))


def test_cube_top_finds_the_face_centre():
    centre = cube_top(cube_cloud((0.40, 0.10)), (0.40, 0.10))
    np.testing.assert_allclose(centre, [0.40, 0.10, 0.052], atol=0.002)


def test_cube_top_returns_none_when_the_cube_is_not_there():
    assert cube_top(cube_cloud((0.40, 0.10)), (0.60, 0.30)) is None
