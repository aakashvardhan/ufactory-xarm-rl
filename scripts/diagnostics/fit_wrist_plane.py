"""Fit the wrist camera mount from the table plane seen by wrist depth and score it on held-out poses.

Read-only: it never commands an arm, never writes inside a capture directory and never edits
``assets/calibration/act_camera_optics.json``. Derived inputs are found beside each capture ``C``:
``C-tabletop/calibrated_overhead_rgbd-landmarks.csv`` and ``C-render/pose-audit.json``.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.render_studio_pose import select_stationary_pose
from scripts.diagnostics.wrist_plane_capture import load_rgbd_pose, table_plane_observation
from xarm_twin.act_data import ACT_CAMERA_OPTICS, CAMERAS, OPTICS_PATH
from xarm_twin.base_offset import offset_base
from xarm_twin.plane_hand_eye import PlaneView
from xarm_twin.plane_report import check_render, evaluate_plane_fit, heldout_predictions, load_landmarks
from xarm_twin.wrist_calibration import base_from_gripper

DEFAULT_CONTROLLER = ROOT / "assets/calibration/hardware/20261113T223406Z/controller.json"
LANDMARKS = "calibrated_overhead_rgbd-landmarks.csv"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashed(paths):
    return {str(path): sha256(path) for path in paths if Path(path).is_file()}


def load_view(capture, controller_path, status, heldout):
    """One capture as a ``PlaneView`` plus its record for ``fit.json``; ``None`` when a training plane fails."""
    pose = load_rgbd_pose(capture, controller_path)
    pose_matrix = base_from_gripper(pose.studio["tcp_mm_deg"], status)
    record = {"capture": str(capture), "started_at_utc": pose.started_at_utc, "studio": pose.studio,
              "base_from_gripper": pose_matrix.tolist(),
              "files": hashed([capture / "studio-pose.jsonl", capture / "rgbd" / "cameras.json"])}
    try:
        plane = table_plane_observation(pose.rgbd_root, pose.probes[CAMERAS["gripper_cam"]])
    except ValueError as error:
        record["failure"] = str(error)
        if not heldout:
            return None, record, pose
        return PlaneView(capture.name, pose_matrix, None, None, pose.studio), record, pose
    record["plane"] = {"normal": plane.normal.tolist(), "distance_m": plane.distance_m,
                       "check_rms_mm": plane.check_rms_mm, "samples": plane.samples}
    return PlaneView(capture.name, pose_matrix, plane.normal, plane.distance_m, pose.studio), record, pose


def write_residuals(path, view, marks, existing, report, isaac):
    base = report["base_in_plane"]
    base_pose = offset_base(base["dx_mm"], base["dy_mm"], base["dyaw_deg"]) if "dx_mm" in base else None
    fitted = np.asarray(report["plane_fit"]["color_to_gripper_opencv"])
    predictions = heldout_predictions(view.base_from_gripper, marks, existing, fitted, base_pose, isaac)
    header = ["bench_x_m", "bench_y_m", "observed_x_px", "observed_y_px"]
    columns = [marks.bench_xy[:, 0], marks.bench_xy[:, 1], marks.px[:, 0], marks.px[:, 1]]
    for key, predicted in predictions.items():
        header += [f"{key}_x_px", f"{key}_y_px", f"{key}_error_px"]
        columns += [predicted[:, 0], predicted[:, 1], np.linalg.norm(marks.px - predicted, axis=1)]
    with path.open("w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(header)
        rows.writerows(zip(*columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="Stationary RGB-D capture directories.")
    parser.add_argument("--heldout", type=Path, nargs="+", required=True, help="One or two held-out captures.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for fit.json and the candidate.")
    parser.add_argument("--controller", type=Path, default=DEFAULT_CONTROLLER)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new output directory.")

    status = json.loads(args.controller.read_text(encoding="utf-8"))["status"]
    existing = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
    train, held, poses, failures, landmarks, isaac = [], [], {}, {}, {}, {}
    started = []
    for heldout, captures in ((False, args.train), (True, args.heldout)):
        for capture in captures:
            view, record, pose = load_view(capture, args.controller, status, heldout)
            poses[capture.name] = record
            if "failure" in record:
                failures[capture.name] = record["failure"]
            if not heldout:
                started.append(pose.started_at_utc)
            if view is None:
                continue
            (held if heldout else train).append(view)
            tabletop = capture.parent / f"{capture.name}-tabletop" / LANDMARKS
            if tabletop.is_file():
                landmarks[view.name] = load_landmarks(tabletop)
                record["files"].update(hashed([tabletop]))
            audit_path = capture.parent / f"{capture.name}-render" / "pose-audit.json"
            if heldout and audit_path.is_file():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                check_render(audit, select_stationary_pose(capture)[2]["studio_sample"])
                isaac[view.name] = np.asarray(audit["simulated_cameras"]["gripper_cam"]["color_to_bench_opencv"])
                record["files"].update(hashed([audit_path]))

    stamp = max(started)
    result = {"inputs": {"train": [str(p) for p in args.train], "heldout": [str(p) for p in args.heldout],
                         "controller": {"path": str(args.controller), "sha256": sha256(args.controller)},
                         "optics": {"path": str(OPTICS_PATH), "sha256": sha256(OPTICS_PATH)},
                         "captured_at_utc": stamp},
              "poses": poses, "failures": failures}
    try:
        report, candidate = evaluate_plane_fit(train, held, existing, ACT_CAMERA_OPTICS, status, stamp,
                                               landmarks=landmarks, isaac=isaac)
    except ValueError as error:
        result["error"] = str(error)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "fit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(f"Fit failed: {error} (details in {args.output / 'fit.json'})")

    args.output.mkdir(parents=True, exist_ok=False)
    for view in held:
        if view.name in landmarks:
            write_residuals(args.output / f"{view.name}-landmark-residuals.csv", view, landmarks[view.name],
                            existing, report, isaac.get(view.name))
    result["report"] = report
    if candidate is not None:
        (args.output / "candidate-act_camera_optics.json").write_text(
            json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
        result["candidate"] = "candidate-act_camera_optics.json"
    (args.output / "fit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"selected: {report['selected']}  meets 5 px target: {report['meets_5px_target']}")
    print("held-out plane (pooled):", json.dumps(report["heldout_plane_pooled"]))
    pooled = {key: round(score["median_px"], 2) for key, score in report["heldout_px_pooled"].items()}
    print("held-out median px (pooled):", json.dumps(pooled))
    print("base in plane:", json.dumps(report["base_in_plane"]))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
