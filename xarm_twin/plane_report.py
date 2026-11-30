"""Held-out scoring of the wrist mount fitted from the table plane, the selection rule and the candidate optics."""

import copy
import csv
from dataclasses import asdict

import numpy as np

from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, validate_optics
from xarm_twin.base_offset import MIN_LANDMARKS, LandmarkSet, fit_base_offset, offset_base, project_landmarks
from xarm_twin.plane_hand_eye import predict_plane, solve_plane_hand_eye, table_plane_lab
from xarm_twin.wrist_calibration import (
    act_matrix, bench_from_base_lab, bench_from_gripper, pose_delta, project, score_pixels,
)

TARGET_MEDIAN_PX = 5.0
INTRINSICS_TOLERANCE_PX = 1e-3


def load_landmarks(csv_path):
    """Verified (``inlier``) tabletop landmarks written by ``check_wrist_tabletop.py``."""
    with open(csv_path, newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["inlier"] == "True"]
    bench_xy = np.array([[float(row["bench_x_m"]), float(row["bench_y_m"])] for row in rows]).reshape(-1, 2)
    px = np.array([[float(row["observed_x_px"]), float(row["observed_y_px"])] for row in rows]).reshape(-1, 2)
    return LandmarkSet(bench_xy, px)


def check_render(pose_audit, studio_sample):
    """Refuse an Isaac render made with other optics, or at another capture's pose."""
    current = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    rendered = pose_audit.get("color_to_gripper_opencv")
    if pose_audit.get("act_camera_calibration") != ACT_CAMERA_CALIBRATION or rendered is None:
        raise ValueError("The pose audit was rendered with other camera optics; rerender it.")
    rendered = np.asarray(rendered, dtype=float)
    if rendered.shape != current.shape or not np.allclose(rendered, current, rtol=0, atol=1e-9):
        raise ValueError("The pose audit used another wrist mount; rerender it.")
    try:
        intrinsics = np.asarray(pose_audit["simulated_cameras"]["gripper_cam"]["intrinsics_px"], dtype=float)
    except KeyError as error:
        raise ValueError("The pose audit has no simulated wrist intrinsics; rerender it.") from error
    if intrinsics.shape != (3, 3) or np.abs(intrinsics - act_matrix("gripper_cam")).max() > INTRINSICS_TOLERANCE_PX:
        raise ValueError("The simulated wrist intrinsics differ from the ACT optics; rerender it.")
    if pose_audit.get("studio_sample") != studio_sample:
        raise ValueError("The pose audit belongs to a different capture than the held-out pose.")


def heldout_predictions(base_from_gripper, marks, existing, fitted, base_pose=None, isaac_pose=None):
    """Predicted wrist pixels of ``marks`` for each calibration; keys are the ``heldout_px`` score names."""
    matrix = act_matrix("gripper_cam")
    predictions = {
        "existing": project_landmarks(bench_from_base_lab(), base_from_gripper, existing, matrix, marks.bench_xy),
        "fitted_lab_base": project_landmarks(bench_from_base_lab(), base_from_gripper, fitted, matrix, marks.bench_xy),
    }
    if base_pose is not None:
        predictions["fitted_measured_base"] = project_landmarks(base_pose, base_from_gripper, fitted, matrix,
                                                                marks.bench_xy)
    if isaac_pose is not None:
        points = np.column_stack((marks.bench_xy, np.zeros(len(marks.bench_xy))))
        predictions["isaac_existing"] = project(matrix, isaac_pose, points)
        predictions["isaac_fitted"] = project(matrix, isaac_pose @ np.linalg.inv(existing) @ fitted, points)
    return predictions


def _plane_error(view, mount, plane):
    normal, distance = predict_plane(view.base_from_gripper, mount, plane)
    measured = np.asarray(view.normal_camera, dtype=float)
    measured = measured / np.linalg.norm(measured)
    return {"angle_deg": float(np.degrees(np.arccos(np.clip(normal @ measured, -1, 1)))),
            "distance_mm": float((distance - view.distance_m) * 1000)}


def _has_plane(view):
    return view.normal_camera is not None and view.distance_m is not None


def _has_landmarks(marks):
    return marks is not None and len(marks.bench_xy) > 0


def evaluate_plane_fit(train, heldout, existing, optics, controller, captured_at_utc, landmarks=None, isaac=None):
    """Fit on ``train``, score on ``heldout`` and return ``(report, candidate optics or None)``."""
    landmarks = landmarks or {}
    isaac = isaac or {}
    fit = solve_plane_hand_eye(train)
    mount = fit.gripper_from_camera
    lab_plane = table_plane_lab()

    plane_scores, rows = {}, {"existing": [], "fitted": []}
    for view in heldout:
        if not _has_plane(view):
            plane_scores[view.name] = {"status": "unavailable"}
            continue
        plane_scores[view.name] = {"existing": _plane_error(view, existing, lab_plane),
                                   "fitted": _plane_error(view, mount, fit.plane)}
        for key in rows:
            rows[key].append(plane_scores[view.name][key])
    if not rows["existing"]:
        raise ValueError("No held-out view has a table plane to score.")
    plane_pooled = {key: {"median_angle_deg": float(np.median([row["angle_deg"] for row in scores])),
                          "median_abs_distance_mm": float(np.median([abs(row["distance_mm"]) for row in scores]))}
                    for key, scores in rows.items()}

    train_marks = [(view.base_from_gripper, landmarks[view.name]) for view in train
                   if _has_landmarks(landmarks.get(view.name))]
    if sum(len(marks.bench_xy) for _, marks in train_marks) >= MIN_LANDMARKS:
        base = fit_base_offset(train_marks, mount, act_matrix("gripper_cam"))
        base_report, base_pose = asdict(base), offset_base(base.dx_mm, base.dy_mm, base.dyaw_deg)
    else:
        base_report, base_pose = {"status": "insufficient landmarks"}, None

    px_scores, pairs = {}, {}
    for view in heldout:
        marks = landmarks.get(view.name)
        if not _has_landmarks(marks):
            continue
        predictions = heldout_predictions(view.base_from_gripper, marks, existing, mount, base_pose,
                                          isaac.get(view.name))
        px_scores[view.name] = {key: score_pixels(predicted, marks.px) for key, predicted in predictions.items()}
        for key, predicted in predictions.items():
            pairs.setdefault(key, []).append((predicted, marks.px))
    px_pooled = {key: score_pixels(np.vstack([p for p, _ in group]), np.vstack([o for _, o in group]))
                 for key, group in pairs.items()}

    fitted_wins = (plane_pooled["fitted"]["median_angle_deg"] < plane_pooled["existing"]["median_angle_deg"]
                   and plane_pooled["fitted"]["median_abs_distance_mm"]
                   < plane_pooled["existing"]["median_abs_distance_mm"])
    if px_pooled:
        fitted_wins = fitted_wins and px_pooled["fitted_lab_base"]["median_px"] <= px_pooled["existing"]["median_px"]
    meets_target = None
    if px_pooled:
        chosen = "fitted_lab_base" if fitted_wins else "existing"
        meets_target = bool(px_pooled[chosen]["median_px"] <= TARGET_MEDIAN_PX)

    lab_normal, lab_offset = lab_plane
    normal, offset = fit.plane
    delta_mm, delta_deg = pose_delta(existing, mount)
    report = {
        "plane_fit": {
            "color_to_gripper_opencv": mount.tolist(),
            "table_plane_base": {"normal": np.asarray(normal).tolist(), "offset_m": float(offset)},
            "table_tilt_deg": float(np.degrees(np.arccos(np.clip(np.asarray(normal) @ lab_normal, -1, 1)))),
            "table_offset_minus_lab_mm": float((offset - lab_offset) * 1000),
            "tilt_spread_deg": fit.tilt_spread_deg,
            "train_residuals": fit.residuals,
            "delta_from_existing": {"mm": delta_mm, "deg": delta_deg},
        },
        "heldout_plane": plane_scores, "heldout_plane_pooled": plane_pooled,
        "base_in_plane": base_report, "heldout_px": px_scores, "heldout_px_pooled": px_pooled,
        "selected": "fitted" if fitted_wins else "existing", "meets_5px_target": meets_target,
    }
    if not fitted_wins:
        return report, None

    candidate = copy.deepcopy(optics)
    wrist = candidate["gripper_cam"]
    wrist["previous"] = {"captured_at_utc": optics["captured_at_utc"],
                         "color_to_gripper_opencv": copy.deepcopy(optics["gripper_cam"]["color_to_gripper_opencv"])}
    candidate["captured_at_utc"] = captured_at_utc
    wrist["color_to_gripper_opencv"] = mount.tolist()
    wrist["color_to_bench_opencv"] = (bench_from_gripper(optics["studio_pose"]["tcp_mm_deg"], controller)
                                      @ mount).tolist()
    wrist["fit"] = {"method": "wrist-depth table plane", "views": len(fit.residuals),
                    "heldout": len(rows["fitted"]), "tilt_spread_deg": fit.tilt_spread_deg,
                    "heldout_plane_pooled": plane_pooled}
    validate_optics(candidate)
    return report, candidate
