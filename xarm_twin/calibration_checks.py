"""Checks of the plane-fitted wrist mount against references the fit did not use.

Thresholds are fixed here, before any data. The overall ``pass`` needs all four checks (leave-one-out, bootstrap,
depth scale, cube agreement) to have run and passed: leave-one-out and bootstrap only show that the training views
agree with each other (``self_consistent``), while depth scale and cube agreement test the mount against references
the fit never saw. A check that has no data is "not run" and the overall ``pass`` is then false. Any non-finite value
in a judged quantity fails its check. Transforms are 4x4 ``<to>_from_<from>`` in metres; points are (N, 3) metres.
"""

import numpy as np

from xarm_twin.plane_hand_eye import plane_residual, solve_plane_hand_eye
from xarm_twin.wrist_calibration import pose_delta

LOO_MAX_ANGLE_DEG = 0.3
LOO_MAX_DISTANCE_MM = 2.0
BOOT_MAX_TRANSLATION_MM = 3.0
BOOT_MAX_ROTATION_DEG = 0.3
DEPTH_SCALE_TOLERANCE = 0.01
CUBE_AGREEMENT_MM = 3.0

MIN_DEPTH_PAIRS = 3
MIN_TAPE_SPAN_M = 0.10
MIN_TAPE_SEPARATION_M = 0.02  # at least MIN_DEPTH_PAIRS tape heights must differ pairwise by this much
TOP_FACE_BAND_M = 0.004
CUBE_Z_RANGE_M = (0.02, 0.12)


def _with_plane(views):
    return [view for view in views if view.normal_camera is not None and view.distance_m is not None]


def leave_one_out(views):
    """Refit without each view; score the left-out view against the refit and the refit mount against the full fit.

    A refit the solver refuses is recorded as ``{"refused": message}``. The full fit itself must succeed.
    """
    used = _with_plane(views)
    full = solve_plane_hand_eye(used).gripper_from_camera
    result = {}
    for index, view in enumerate(used):
        try:
            refit = solve_plane_hand_eye(used[:index] + used[index + 1:])
        except ValueError as error:
            result[view.name] = {"refused": str(error)}
            continue
        delta_mm, delta_deg = pose_delta(full, refit.gripper_from_camera)
        result[view.name] = {**plane_residual(view, refit.gripper_from_camera, refit.plane),
                             "mount_delta_mm": delta_mm, "mount_delta_deg": delta_deg}
    return result


def bootstrap_mount(views, draws=200, seed=0):
    """Refit on views resampled with replacement; 95th percentile of the mount's ``pose_delta`` from the full fit."""
    used = _with_plane(views)
    full = solve_plane_hand_eye(used).gripper_from_camera
    rng = np.random.default_rng(seed)
    deltas, refused = [], 0
    for _ in range(draws):
        sample = [used[i] for i in rng.integers(0, len(used), len(used))]
        try:
            refit = solve_plane_hand_eye(sample)
        except ValueError:
            refused += 1
            continue
        deltas.append(pose_delta(full, refit.gripper_from_camera))
    deltas = np.asarray(deltas, dtype=float).reshape(-1, 2)
    p95 = np.percentile(deltas, 95, axis=0) if len(deltas) else (None, None)
    return {"draws": draws, "accepted": len(deltas), "refused": refused,
            "translation_p95_mm": None if p95[0] is None else float(p95[0]),
            "rotation_p95_deg": None if p95[1] is None else float(p95[1])}


def distinct_heights(tape_m):
    """Size of the largest subset of tape heights that differ pairwise by at least ``MIN_TAPE_SEPARATION_M``."""
    count, last = 0, None
    for height in np.sort(np.asarray(tape_m, dtype=float)):
        if last is None or height - last >= MIN_TAPE_SEPARATION_M - 1e-9:  # tolerance for mm -> m rounding
            count, last = count + 1, height
    return count


def depth_scale_fit(pairs):
    """Fit ``plane = slope * tape + offset`` over ``(plane_distance_m, tape_m)`` pairs; only the slope is judged.

    Needs at least ``MIN_DEPTH_PAIRS`` tape heights that differ pairwise by ``MIN_TAPE_SEPARATION_M`` and a tape
    span of ``MIN_TAPE_SPAN_M``; otherwise ValueError.
    """
    pairs = np.asarray(pairs, dtype=float).reshape(-1, 2)
    plane, tape = pairs[:, 0], pairs[:, 1]
    span = float(np.ptp(tape)) if len(tape) else 0.0
    distinct = distinct_heights(tape)
    if len(pairs) < MIN_DEPTH_PAIRS or span < MIN_TAPE_SPAN_M or distinct < MIN_DEPTH_PAIRS:
        raise ValueError(f"Depth scale needs at least {MIN_DEPTH_PAIRS} pairs whose tape heights differ pairwise by "
                         f"{MIN_TAPE_SEPARATION_M * 1000:.0f} mm, spanning {MIN_TAPE_SPAN_M:.2f} m of tape; got "
                         f"{len(pairs)} pairs with {distinct} distinct heights spanning {span:.3f} m.")
    slope, offset = np.linalg.lstsq(np.column_stack((tape, np.ones(len(tape)))), plane, rcond=None)[0]
    residual = plane - (slope * tape + offset)
    return {"slope": float(slope), "offset_mm": float(offset * 1000),
            "max_residual_mm": float(np.abs(residual).max() * 1000), "pairs": len(pairs), "tape_span_m": span}


def cube_top(points_bench, cube_xy, radius_m=0.06, min_points=200):
    """Centroid of the cube's top face near ``cube_xy`` in a bench-frame cloud, or ``None`` with too few points.

    Candidates lie within ``radius_m`` of ``cube_xy`` horizontally with z inside ``CUBE_Z_RANGE_M``; the face is the
    candidates within 4 mm of their 95th-percentile height. Both sets must hold ``min_points``.
    """
    points = np.asarray(points_bench, dtype=float).reshape(-1, 3)
    near = np.linalg.norm(points[:, :2] - np.asarray(cube_xy, dtype=float)[:2], axis=1) <= radius_m
    band = (points[:, 2] > CUBE_Z_RANGE_M[0]) & (points[:, 2] < CUBE_Z_RANGE_M[1])
    candidates = points[near & band]
    if len(candidates) < min_points:
        return None
    face = candidates[np.abs(candidates[:, 2] - np.percentile(candidates[:, 2], 95)) <= TOP_FACE_BAND_M]
    if len(face) < min_points:
        return None
    return face.mean(axis=0)


REQUIRED_CHECKS = ("leave_one_out", "bootstrap", "depth_scale", "cube_agreement")
SELF_CONSISTENCY_CHECKS = ("leave_one_out", "bootstrap")


def not_run(reason):
    return {"status": "not run", "reason": reason}


def failed(reason):
    """A check that was asked for but could not produce a judged value: a FAIL, not "not run"."""
    return {"value": None, "pass": False, "reason": reason}


def _finite(*values):
    """True when every value is a finite number (None, NaN and inf are not)."""
    return all(value is not None and np.isfinite(value) for value in values)


def _max(values):
    return max(values, default=None)


def judge_leave_one_out(result):
    """Pass when no refit was refused and every left-out view has finite residuals within both thresholds."""
    if not result:
        return not_run("no training views")
    refused = sorted(name for name, row in result.items() if "refused" in row)
    scored = {name: row for name, row in result.items() if "refused" not in row}
    non_finite = sorted(name for name, row in scored.items() if not _finite(row["angle_deg"], row["distance_mm"]))
    finite = [row for name, row in scored.items() if name not in non_finite]
    value = {"max_angle_deg": _max(row["angle_deg"] for row in finite),
             "max_abs_distance_mm": _max(abs(row["distance_mm"]) for row in finite),
             "refused": refused, "non_finite": non_finite}
    passed = (not refused and not non_finite and bool(finite) and value["max_angle_deg"] <= LOO_MAX_ANGLE_DEG
              and value["max_abs_distance_mm"] <= LOO_MAX_DISTANCE_MM)
    out = {"value": value, "threshold": {"angle_deg": LOO_MAX_ANGLE_DEG, "distance_mm": LOO_MAX_DISTANCE_MM},
           "pass": bool(passed)}
    reasons = []
    if refused:
        reasons.append(f"the solver refused the refit without {', '.join(refused)}")
    if non_finite:
        reasons.append(f"non-finite residual for {', '.join(non_finite)}")
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out


def judge_bootstrap(result):
    """Pass when at most half the draws were refused and both 95th percentiles are finite and within thresholds."""
    value = {key: result[key] for key in ("translation_p95_mm", "rotation_p95_deg", "refused", "draws")}
    out = {"value": value, "threshold": {"translation_p95_mm": BOOT_MAX_TRANSLATION_MM,
                                         "rotation_p95_deg": BOOT_MAX_ROTATION_DEG, "max_refused": result["draws"] / 2},
           "pass": False}
    if result["refused"] > result["draws"] / 2 or result["translation_p95_mm"] is None:
        out["reason"] = f"the solver refused {result['refused']} of {result['draws']} draws (more than half, or all)"
        return out
    if not _finite(result["translation_p95_mm"], result["rotation_p95_deg"]):
        out["reason"] = "a 95th percentile is not finite"
        return out
    out["pass"] = bool(result["translation_p95_mm"] <= BOOT_MAX_TRANSLATION_MM
                       and result["rotation_p95_deg"] <= BOOT_MAX_ROTATION_DEG)
    return out


def judge_depth_scale(fit):
    """Pass when the slope is finite and ``|slope - 1| <= DEPTH_SCALE_TOLERANCE``."""
    error = abs(fit["slope"] - 1)
    out = {"value": {"slope": fit["slope"], "abs_slope_minus_1": error, "offset_mm": fit["offset_mm"],
                     "max_residual_mm": fit["max_residual_mm"]},
           "threshold": {"abs_slope_minus_1": DEPTH_SCALE_TOLERANCE},
           "pass": bool(_finite(error) and error <= DEPTH_SCALE_TOLERANCE)}
    if not _finite(error):
        out["reason"] = "the fitted slope is not finite"
    return out


def depth_check(pairs, requested, failures=None):
    """``(fit, check)`` for the depth scale over the usable ``(plane_distance_m, tape_m)`` pairs.

    Not run only when no pair was requested (``requested == 0``). Requested pairs that give no fit (captures that
    failed, too few pairs, too few distinct heights) are a FAIL with the reason. ``failures`` maps a capture name
    to why it gave no pair.
    """
    if not requested:
        return None, not_run("no --depth-pair captures given")
    try:
        fit = depth_scale_fit(pairs)
    except ValueError as error:
        return None, failed(f"{error}" + (f" Failed captures: {failures}" if failures else ""))
    return fit, judge_depth_scale(fit)


def cube_agreement(wrist, overhead):
    """Horizontal distance and signed wrist - overhead height (mm) of two cube-top centroids."""
    wrist, overhead = np.asarray(wrist, dtype=float), np.asarray(overhead, dtype=float)
    return {"xy_mm": float(np.linalg.norm(wrist[:2] - overhead[:2]) * 1000),
            "dz_mm": float((wrist[2] - overhead[2]) * 1000)}


def judge_cube(records):
    """Pass when every capture where both sensors found the cube top agrees within ``CUBE_AGREEMENT_MM``.

    ``records`` maps a capture to ``cube_agreement`` output, or to ``{"reason": ...}`` when a sensor found no top;
    those are listed and do not count. Without any capture that has both, the check is not run. A compared capture
    with a non-finite distance fails the check.
    """
    compared = {name: row for name, row in records.items() if "xy_mm" in row}
    skipped = {name: row["reason"] for name, row in records.items() if "xy_mm" not in row}
    if not compared:
        return not_run("no held-out capture had a cube top from both sensors"
                       + (f": {skipped}" if skipped else ""))
    non_finite = sorted(name for name, row in compared.items() if not _finite(row["xy_mm"], row["dz_mm"]))
    finite = [row for name, row in compared.items() if name not in non_finite]
    value = {"max_xy_mm": _max(row["xy_mm"] for row in finite),
             "max_abs_dz_mm": _max(abs(row["dz_mm"]) for row in finite),
             "compared": sorted(compared), "skipped": skipped, "non_finite": non_finite}
    out = {"value": value, "threshold": {"xy_mm": CUBE_AGREEMENT_MM, "abs_dz_mm": CUBE_AGREEMENT_MM},
           "pass": bool(not non_finite and value["max_xy_mm"] <= CUBE_AGREEMENT_MM
                        and value["max_abs_dz_mm"] <= CUBE_AGREEMENT_MM)}
    if non_finite:
        out["reason"] = f"non-finite cube distance for {', '.join(non_finite)}"
    return out


def _all_passed(checks, names):
    return all(name in checks and checks[name].get("status") != "not run" and checks[name].get("pass") is True
               for name in names)


def overall_pass(checks):
    """True only when all four checks (``REQUIRED_CHECKS``) ran and passed; any "not run" or missing check fails."""
    return _all_passed(checks, REQUIRED_CHECKS)


def self_consistent(checks):
    """True when leave-one-out and bootstrap both ran and passed: the training views agree with each other."""
    return _all_passed(checks, SELF_CONSISTENCY_CHECKS)


def verdict(checks, selected):
    """Overall ``pass``, ``self_consistent`` and ``promote`` (= pass and fit.json selected the fitted mount)."""
    passed = overall_pass(checks)
    return {"pass": passed, "self_consistent": self_consistent(checks),
            "promote": bool(passed and selected == "fitted")}
