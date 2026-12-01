"""Check a plane-fitted wrist mount against references the fit did not use, and write ``checks.json``.

Read-only: it never commands an arm and never writes inside a capture or fit directory. Checks, with thresholds
fixed in ``xarm_twin/calibration_checks.py`` before any data:

- leave-one-out: refit without each training view and predict its table plane;
- bootstrap: refit on resampled training views; 95th percentile of the mount's change;
- depth scale: wrist plane distance against tape-measured heights (``--depth-pair CAPTURE=TAPE_MM``);
- cube agreement: the cube's top face seen by the overhead camera and by the calibrated wrist camera, per held-out
  capture, with the wrist under the lab base (judged) and under the measured base offset (reported) when
  ``fit.json`` has one.

``checks.json`` lists each check as ``{"value", "threshold", "pass"}`` or ``{"status": "not run", "reason"}``.
Depth-pair captures that were given but yield no depth-scale fit are a FAIL with the reason, not "not run"; a
non-finite judged value fails its check. Top-level verdicts:

- ``pass``: all four checks ran and passed (any "not run" makes it false);
- ``self_consistent``: leave-one-out and bootstrap ran and passed (the training views agree with each other; this
  alone does not test the mount against an independent reference);
- ``selected`` and ``meets_5px_target``: copied from ``fit.json``'s report;
- ``promote``: ``pass`` and ``selected == "fitted"``. Promote the mount only when this is true.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.fit_camera_mounts import Capture
from scripts.diagnostics.fit_wrist_plane import DEFAULT_CONTROLLER, duplicate_capture_names, load_capture, sha256
from scripts.diagnostics.wrist_plane_capture import load_rgbd_pose, table_plane_observation
from xarm_twin import calibration_checks as checks
from xarm_twin import lab
from xarm_twin.act_data import ACT_CAMERA_OPTICS, CAMERAS
from xarm_twin.base_offset import offset_base
from xarm_twin.plane_hand_eye import solve_plane_hand_eye
from xarm_twin.wrist_calibration import bench_from_base_lab, pose_delta

# The training views must reproduce fit.json's mount, or the checks would judge a different mount.
REFIT_TOLERANCE_MM = 0.01
REFIT_TOLERANCE_DEG = 0.001


def depth_pair(text):
    capture, separator, tape = text.rpartition("=")
    try:
        tape_mm = float(tape)
    except ValueError:
        tape_mm = None
    if not separator or not capture or tape_mm is None or not np.isfinite(tape_mm) or tape_mm <= 0:
        raise argparse.ArgumentTypeError(f"expected CAPTURE=TAPE_MM with a positive height in mm, got {text!r}")
    return Path(capture), tape_mm


def to_bench(bench_from_camera, points):
    return points @ bench_from_camera[:3, :3].T + bench_from_camera[:3, 3]


def sensor_cloud(pose, role):
    """Native depth cloud (ACT camera frame, metres) of ``role`` in a loaded RGB-D capture."""
    serial = CAMERAS[role]
    if serial not in pose.probes:
        raise ValueError(f"no {role} probe ({serial}) in {pose.rgbd_root / 'cameras.json'}")
    try:
        return Capture(pose.rgbd_root, serial, pose.probes[serial], role).cloud
    except (KeyError, OSError) as error:
        raise ValueError(f"unreadable {role} depth ({error!r})") from error


def find_top(points_bench, cube_xy):
    """``(centroid, None)`` or ``(None, reason)``."""
    top = checks.cube_top(points_bench, cube_xy)
    if top is None:
        return None, "no cube top (too few points near the cube's bench XY at cube height)"
    return top, None


def heldout_cube(capture, controller, status, mount, base_pose, cube_xy):
    """Cube-top centroids from both sensors in one held-out capture, and their agreement under each base."""
    detail = {"capture": str(capture)}
    try:
        view, _, pose, _ = load_capture(capture, controller, status, heldout=True)
    except ValueError as error:
        detail["reason"] = str(error)
        return detail
    tops = {}
    try:
        overhead = to_bench(np.asarray(ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"]),
                            sensor_cloud(pose, "top_cam"))
        tops["overhead"], reason = find_top(overhead, cube_xy)
    except ValueError as error:
        tops["overhead"], reason = None, str(error)
    if reason:
        detail["overhead_reason"] = reason
    bases = {"lab_base": bench_from_base_lab()}
    if base_pose is not None:
        bases["measured_base"] = base_pose
    try:
        wrist = sensor_cloud(pose, "gripper_cam")
    except ValueError as error:
        wrist, detail["wrist_reason"] = None, str(error)
    for key, bench_from_base in bases.items():
        if wrist is None:
            tops[f"wrist_{key}"] = None
            continue
        tops[f"wrist_{key}"], reason = find_top(to_bench(bench_from_base @ view.base_from_gripper @ mount, wrist),
                                                cube_xy)
        if reason:
            detail[f"wrist_{key}_reason"] = reason
    detail["cube_top_bench_m"] = {key: None if top is None else top.tolist() for key, top in tops.items()}
    for key in bases:
        if tops["overhead"] is None or tops[f"wrist_{key}"] is None:
            missing = [name for name in ("overhead", f"wrist_{key}") if tops[name] is None]
            detail[key] = {"reason": "; ".join(f"{name}: {detail.get(f'{name}_reason', detail.get('wrist_reason'))}"
                                               for name in missing)}
        else:
            detail[key] = checks.cube_agreement(tops[f"wrist_{key}"], tops["overhead"])
    return detail


def depth_scale(depth_pairs, controller):
    """Per-capture rows, the ``depth_scale_fit`` (or None) and the check (see ``checks.depth_check``)."""
    rows, pairs = {}, []
    for capture, tape_mm in depth_pairs:
        row = {"capture": str(capture), "tape_mm": tape_mm}
        try:
            pose = load_rgbd_pose(capture, controller)
            plane = table_plane_observation(pose.rgbd_root, pose.probes[CAMERAS["gripper_cam"]])
        except (ValueError, KeyError, OSError) as error:
            row["failure"] = str(error)
        else:
            row.update(plane_distance_m=plane.distance_m, check_rms_mm=plane.check_rms_mm, samples=plane.samples)
            pairs.append((plane.distance_m, tape_mm / 1000))
        rows[capture.name] = row
    failed = {name: row["failure"] for name, row in rows.items() if "failure" in row}
    fit, check = checks.depth_check(pairs, requested=len(depth_pairs), failures=failed)
    return rows, fit, check


def fail(output, result, error):
    result["error"] = str(error)
    result.update(checks.verdict({}, result.get("selected")))  # every verdict false: no check ran
    output.mkdir(parents=True, exist_ok=False)
    (output / "checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(f"Checks failed to run: {error} (details in {output / 'checks.json'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", type=Path, required=True, help="Output directory of fit_wrist_plane.py (fit.json).")
    parser.add_argument("--train", type=Path, nargs="+", required=True,
                        help="The training captures passed to fit_wrist_plane.py.")
    parser.add_argument("--heldout", type=Path, nargs="+", required=True,
                        help="Held-out captures with the cube on the bench, seen by both cameras.")
    parser.add_argument("--depth-pair", type=depth_pair, action="append", default=[], metavar="CAPTURE=TAPE_MM",
                        help="A wrist capture straight down at the table and its tape-measured height (repeatable).")
    parser.add_argument("--output", type=Path, required=True, help="New directory for checks.json.")
    parser.add_argument("--controller", type=Path, default=DEFAULT_CONTROLLER)
    parser.add_argument("--draws", type=int, default=200, help="Bootstrap draws.")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new output directory.")
    if args.draws < 1:
        parser.error("--draws must be at least 1.")
    duplicates = duplicate_capture_names([*args.train, *args.heldout])
    if duplicates:
        parser.error(f"captures must have distinct basenames across --train and --heldout: {', '.join(duplicates)}")
    fit_path = args.fit / "fit.json"
    fit_json = json.loads(fit_path.read_text(encoding="utf-8"))
    report = fit_json.get("report")
    if "error" in fit_json or not report:
        parser.error(f"{fit_path} holds no fitted mount ({fit_json.get('error', 'no report')}).")
    mount = np.asarray(report["plane_fit"]["color_to_gripper_opencv"], dtype=float)
    base = report.get("base_in_plane", {})
    base_pose = offset_base(base["dx_mm"], base["dy_mm"], base["dyaw_deg"]) if "dx_mm" in base else None

    status = json.loads(args.controller.read_text(encoding="utf-8"))["status"]
    result = {
        "inputs": {"fit": {"path": str(fit_path), "sha256": sha256(fit_path)},
                   "train": [str(p) for p in args.train], "heldout": [str(p) for p in args.heldout],
                   "depth_pairs": [{"capture": str(c), "tape_mm": t} for c, t in args.depth_pair],
                   "controller": {"path": str(args.controller), "sha256": sha256(args.controller)},
                   "bootstrap": {"draws": args.draws, "seed": args.seed}},
        "thresholds": {"loo_max_angle_deg": checks.LOO_MAX_ANGLE_DEG,
                       "loo_max_distance_mm": checks.LOO_MAX_DISTANCE_MM,
                       "boot_max_translation_mm": checks.BOOT_MAX_TRANSLATION_MM,
                       "boot_max_rotation_deg": checks.BOOT_MAX_ROTATION_DEG,
                       "depth_scale_tolerance": checks.DEPTH_SCALE_TOLERANCE,
                       "cube_agreement_mm": checks.CUBE_AGREEMENT_MM},
        "mount": {"color_to_gripper_opencv": mount.tolist(), "measured_base": base if base_pose is not None else None},
        "selected": report.get("selected"),
        "meets_5px_target": report.get("meets_5px_target"),
    }

    # 1. Training views, reloaded exactly as fit_wrist_plane.py does; failures are skipped.
    train, failures = [], {}
    for capture in args.train:
        try:
            view, record, _, _ = load_capture(capture, args.controller, status, heldout=False)
        except ValueError as error:
            failures[capture.name] = str(error)
            continue
        if view is None:
            failures[capture.name] = record["failure"]
            continue
        train.append(view)
    result["training_failures"] = failures
    try:
        refit = solve_plane_hand_eye(train).gripper_from_camera
    except ValueError as error:
        fail(args.output, result, f"the training views no longer solve: {error}")
    delta_mm, delta_deg = pose_delta(mount, refit)
    result["mount"]["refit_delta"] = {"mm": delta_mm, "deg": delta_deg}
    if delta_mm > REFIT_TOLERANCE_MM or delta_deg > REFIT_TOLERANCE_DEG:
        fail(args.output, result, f"the training views give a mount {delta_mm:.3f} mm / {delta_deg:.4f} deg from "
                                  f"{fit_path}; pass the same --train captures and --controller as the fit")
    loo = checks.leave_one_out(train)
    boot = checks.bootstrap_mount(train, draws=args.draws, seed=args.seed)
    result["leave_one_out"], result["bootstrap"] = loo, boot

    # 2. Cube top from the overhead camera and the calibrated wrist camera in each held-out capture.
    cube = {}
    if lab.CUBE_POS is None:
        cube_check = checks.not_run("lab.CUBE_POS is unavailable (no tabletop scan)")
    else:
        cube_xy = np.asarray(lab.CUBE_POS[:2], dtype=float)
        for capture in args.heldout:
            cube[capture.name] = heldout_cube(capture, args.controller, status, mount, base_pose, cube_xy)
        judged = {name: detail.get("lab_base", {"reason": detail.get("reason")}) for name, detail in cube.items()}
        cube_check = checks.judge_cube(judged)
    result["cube"] = cube

    # 3. Depth scale against tape-measured heights.
    result["depth_pairs"], result["depth_scale_fit"], depth_check = depth_scale(args.depth_pair, args.controller)

    # 4. Verdicts.
    result["checks"] = {"leave_one_out": checks.judge_leave_one_out(loo), "bootstrap": checks.judge_bootstrap(boot),
                        "depth_scale": depth_check, "cube_agreement": cube_check}
    result.update(checks.verdict(result["checks"], result["selected"]))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, check in result["checks"].items():
        verdict = check.get("status") or ("pass" if check["pass"] else "FAIL")
        reason = f"  ({check['reason']})" if check.get("reason") and check.get("status") is None else ""
        print(f"{name}: {verdict}  {json.dumps(check.get('value', check.get('reason')))}{reason}")
    print(f"self-consistent (leave-one-out + bootstrap): {result['self_consistent']}")
    print(f"overall pass (all four checks): {result['pass']}")
    print(f"fit.json selected: {result['selected']}  meets 5 px target: {result['meets_5px_target']}")
    print(f"promote: {result['promote']}")
    print(f"Wrote {args.output / 'checks.json'}")


if __name__ == "__main__":
    main()
