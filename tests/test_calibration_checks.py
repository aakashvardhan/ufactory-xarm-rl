import numpy as np
import pytest

from calibration_fixtures import EXISTING, perturb, synthetic_plane_views
from xarm_twin.calibration_checks import (
    bootstrap_mount,
    cube_top,
    depth_check,
    depth_scale_fit,
    judge_bootstrap,
    judge_cube,
    judge_depth_scale,
    judge_leave_one_out,
    leave_one_out,
    not_run,
    overall_pass,
    self_consistent,
    verdict,
)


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


def test_depth_scale_needs_three_distinct_tape_heights():
    with pytest.raises(ValueError, match="pairs"):
        depth_scale_fit([(0.22, 0.22), (0.22, 0.22), (0.35, 0.35)])
    with pytest.raises(ValueError, match="pairs"):  # 4 pairs and a 0.13 m span, but only two heights 2 cm apart
        depth_scale_fit([(0.22, 0.22), (0.23, 0.23), (0.35, 0.35), (0.35, 0.35)])
    assert depth_scale_fit([(0.22, 0.22), (0.24, 0.24), (0.35, 0.35)])["pairs"] == 3


LOO_OK = {"v1": {"angle_deg": 0.1, "distance_mm": 0.5}, "v2": {"angle_deg": 0.2, "distance_mm": -1.0}}
BOOT_OK = {"draws": 10, "accepted": 10, "refused": 0, "translation_p95_mm": 1.0, "rotation_p95_deg": 0.1}
DEPTH_OK = {"slope": 1.004, "offset_mm": -3.0, "max_residual_mm": 0.4, "pairs": 4, "tape_span_m": 0.2}
CUBE_OK = {"held-parked": {"xy_mm": 1.0, "dz_mm": -1.5}}


@pytest.mark.parametrize("name, check, passed", [
    ("loo passes", judge_leave_one_out(LOO_OK), True),
    ("a refused loo refit fails", judge_leave_one_out({**LOO_OK, "v3": {"refused": "degenerate"}}), False),
    ("a nan loo residual fails", judge_leave_one_out({**LOO_OK, "v3": {"angle_deg": np.nan, "distance_mm": 0.1}}),
     False),
    ("an inf loo distance fails", judge_leave_one_out({**LOO_OK, "v3": {"angle_deg": 0.1, "distance_mm": np.inf}}),
     False),
    ("bootstrap passes", judge_bootstrap(BOOT_OK), True),
    ("more than half the draws refused fails", judge_bootstrap({**BOOT_OK, "accepted": 4, "refused": 6}), False),
    ("a nan bootstrap percentile fails", judge_bootstrap({**BOOT_OK, "rotation_p95_deg": np.nan}), False),
    ("depth passes", judge_depth_scale(DEPTH_OK), True),
    ("a nan depth slope fails", judge_depth_scale({**DEPTH_OK, "slope": np.nan}), False),
    ("cube passes", judge_cube(CUBE_OK), True),
    ("cube xy 3.5 mm fails", judge_cube({"held-parked": {"xy_mm": 3.5, "dz_mm": 0.0}}), False),
    ("a nan cube distance fails", judge_cube({**CUBE_OK, "held-pregrasp": {"xy_mm": np.nan, "dz_mm": 0.0}}), False),
])
def test_each_check_judges_its_value(name, check, passed):
    assert check["pass"] is passed, (name, check)


def test_a_skipped_capture_alongside_a_compared_one_judges_only_the_compared_one():
    check = judge_cube({**CUBE_OK, "held-pregrasp": {"reason": "no cube top"}})
    assert check["pass"] is True
    assert check["value"]["compared"] == ["held-parked"] and check["value"]["skipped"] == {"held-pregrasp": "no cube top"}


def test_requested_depth_pairs_that_cannot_be_fitted_fail_instead_of_not_running():
    fit, check = depth_check([(0.22, 0.22), (0.35, 0.35)], requested=4, failures={"depth-03": "unreadable"})
    assert fit is None and check["pass"] is False and check.get("status") != "not run"
    assert "pairs" in check["reason"] and "depth-03" in check["reason"]
    fit, check = depth_check([], requested=0)
    assert fit is None and check["status"] == "not run"
    tape = np.array([0.22, 0.28, 0.35, 0.42])
    fit, check = depth_check(list(zip(tape, tape)), requested=4)
    assert check["pass"] is True and fit["slope"] == pytest.approx(1.0)


PASSING = {"leave_one_out": judge_leave_one_out(LOO_OK), "bootstrap": judge_bootstrap(BOOT_OK),
           "depth_scale": judge_depth_scale(DEPTH_OK), "cube_agreement": judge_cube(CUBE_OK)}


@pytest.mark.parametrize("name, checks, selected, expected", [
    ("all four pass, fitted selected", PASSING, "fitted",
     {"pass": True, "self_consistent": True, "promote": True}),
    ("all four pass, existing selected", PASSING, "existing",
     {"pass": True, "self_consistent": True, "promote": False}),
    ("all not run", {key: not_run("no data") for key in PASSING}, "fitted",
     {"pass": False, "self_consistent": False, "promote": False}),
    ("only loo and bootstrap pass", {**PASSING, "depth_scale": not_run("no pairs"),
                                     "cube_agreement": not_run("no cube")}, "fitted",
     {"pass": False, "self_consistent": True, "promote": False}),
    ("a missing check", {key: PASSING[key] for key in ("leave_one_out", "bootstrap", "depth_scale")}, "fitted",
     {"pass": False, "self_consistent": True, "promote": False}),
    ("loo fails", {**PASSING, "leave_one_out": judge_leave_one_out({"v1": {"refused": "x"}})}, "fitted",
     {"pass": False, "self_consistent": False, "promote": False}),
    ("cube fails", {**PASSING, "cube_agreement": judge_cube({"h": {"xy_mm": 3.5, "dz_mm": 0}})}, "fitted",
     {"pass": False, "self_consistent": True, "promote": False}),
])
def test_overall_pass_needs_every_independent_reference(name, checks, selected, expected):
    result = verdict(checks, selected)
    assert {key: result[key] for key in expected} == expected, name
    assert overall_pass(checks) is expected["pass"] and self_consistent(checks) is expected["self_consistent"]
