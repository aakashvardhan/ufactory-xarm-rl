"""Audit the Friday loaded development take and optionally render its phase endpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_cameras import frame_metrics, frame_times, nearest_indices
from xarm_twin.act_data import CAMERAS, gripper_closure, image_path, orient_usb_rgb
from xarm_twin.act_report import MAX_PAIR_S, _frames, _report

# Order of the eight motion stops in the loaded development program.
ENDPOINTS = (
    ("startup", None), ("approach", 850), ("pregrasp", 850), ("grasp_height", None),
    ("lift", 300), ("transfer", 300), ("release_height", None), ("retreat", 775),
)
LOADED_PROGRAM_SHA256 = "2d4c5ad10fdefe451da6b672b84ddf1707c0b7f69067de98942b3f72ae24e4ac"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def match_pose(query, controller_times, joints, camera_times):
    if not controller_times[0] <= query <= controller_times[-1]:
        raise ValueError("Comparison endpoint is outside controller coverage.")
    index = int(nearest_indices(controller_times, query))
    stamp = controller_times[index]
    if any(not stamps[0] <= stamp <= stamps[-1] for stamps in camera_times.values()):
        raise ValueError("Comparison endpoint is outside camera coverage.")
    wrist_row = int(nearest_indices(camera_times["gripper_cam"], stamp))
    wrist_time = camera_times["gripper_cam"][wrist_row]
    rows = {"gripper_cam": wrist_row, "top_cam": int(nearest_indices(camera_times["top_cam"], wrist_time))}
    camera_stamps = {key: float(camera_times[key][i]) for key, i in rows.items()}
    if max(camera_stamps.values()) - min(camera_stamps.values()) > MAX_PAIR_S:
        raise ValueError("Comparison RGB timestamps are too far apart.")
    window = (controller_times >= min(stamp, *camera_stamps.values()) - 0.04) & (
        controller_times <= max(stamp, *camera_stamps.values()) + 0.04)
    spread = np.rad2deg(np.ptp(joints[window], axis=0))
    if np.max(spread) > 0.2:
        raise ValueError("Comparison endpoint is not stationary (joint spread exceeds 0.2 degrees).")
    return {
        "controller_row": index,
        "controller_sample_unix_s": float(stamp),
        "camera_rows": rows,
        "camera_unix_s": camera_stamps,
        "camera_to_controller_ms": {key: 1000 * (time - stamp) for key, time in camera_stamps.items()},
        "joint_spread_deg": spread.tolist(),
        "joints_rad": joints[index].tolist(),
    }


def audit(trial, program, reset):
    analysis = read_json(trial / "controller-analysis.json")
    outcome = read_json(trial / "outcome.json")
    stops = analysis["motion_stops"]
    if sha256(program) != LOADED_PROGRAM_SHA256 or outcome["program_sha256"] != LOADED_PROGRAM_SHA256:
        raise ValueError("Program archive does not match the recorded trial.")
    # This pilot deliberately understands one program's ordered annotations.
    if len(stops) != len(ENDPOINTS) or not all(stop["target_match"] for stop in stops):
        raise ValueError("Expected the eight verified motion stops from the loaded development program.")
    report, joints = _report(trial / "controller-report")
    stamps = report["t_sample_unix_s"]
    cameras = trial / "cameras"
    streams, domain = _frames(cameras)
    times = {key: frame_times(rows) for key, rows in streams.items()}
    settled_through = stops[-1]["unix_s"] + float(outcome["cube_settled_s"])
    start = analysis["first_motion_unix_s"]
    if not all(values[0] <= start < settled_through <= values[-1] for values in (stamps, *times.values())):
        raise ValueError("Controller and both cameras must cover motion through recorded settling.")
    wrist = times["gripper_cam"]
    overlapping = wrist[(wrist >= times["top_cam"][0]) & (wrist <= times["top_cam"][-1])]
    pairs = nearest_indices(times["top_cam"], overlapping)
    skew_ms = 1000 * np.abs(times["top_cam"][pairs] - overlapping)
    if not len(skew_ms) or np.max(skew_ms) > 1000 * MAX_PAIR_S or np.any(np.diff(pairs) != 1):
        raise ValueError("The overlapping camera streams cannot be paired one-to-one.")
    inputs = [program, reset, trial / "outcome.json", trial / "controller-analysis.json", cameras / "capture.json",
              *(trial / "controller-report" / name for name in ("report.bin", "report-recv.csv", "summary.json"))]
    settings = read_json(trial / "controller-report" / "summary.json")
    if settings.get("bytes_sent") != 0:
        raise ValueError("Expected a receive-only controller recording.")
    reset_outcome = read_json(reset)
    preflight = trial / "run-context.json"
    inputs.append(preflight)
    start_deg = read_json(preflight)["joints"]
    reset_matches_loaded_start = bool(
        reset_outcome["all_targets_reached"]
        and len(reset_outcome["events"]) == 4
        and 0 <= start - reset_outcome["events"][-1]["unix_s"]
        and np.allclose(reset_outcome["final_joints"], start_deg, atol=0.2, rtol=0)
    )
    endpoints = []
    previous = start
    for (phase, jaw), stop in zip(ENDPOINTS, stops, strict=True):
        stamp = stop["unix_s"]
        if not previous < stamp:
            raise ValueError("Motion stops are out of order.")
        pose = match_pose(stamp + 0.14, stamps, joints, times)
        segment = (stamps >= previous) & (stamps <= stamp)
        pose.update(phase=phase, commanded_jaw_ui=jaw, stop_unix_s=stamp,
                    duration_from_previous_stop_s=stamp - previous,
                    controller_phase_rows=np.flatnonzero(segment)[[0, -1]].tolist(),
                    measured_joint_range_deg=np.rad2deg(np.ptp(joints[segment], axis=0)).tolist(),
                    controller_tcp_mm_rpy_deg=report["tcp"][pose["controller_row"]].tolist(),
                    camera_frame_numbers={k: streams[k][i][0] for k, i in pose["camera_rows"].items()})
        previous = stamp
        endpoints.append(pose)
    camera_audit = {}
    for key, rows in streams.items():
        metrics = frame_metrics(rows, times[key][-1] - times[key][0])
        digest = hashlib.sha256()
        for row in range(len(rows)):
            digest.update(bytes.fromhex(sha256(image_path(cameras, key, row))))
        camera_audit[key] = {**metrics, "ordered_frame_sha256_digest": digest.hexdigest(),
                             "first_unix_s": float(times[key][0]), "last_unix_s": float(times[key][-1])}
    return {
        "trial": str(trial), "raw_sha256": {str(path): sha256(path) for path in inputs},
        "command": [sys.executable, *sys.argv],
        "controller_packet_count": len(stamps), "controller_sample_timing": report["sample_timing"],
        "camera_timestamp_domain": domain, "cameras": camera_audit,
        "camera_pair_max_ms": float(np.max(skew_ms)), "camera_pair_p95_ms": float(np.percentile(skew_ms, 95)),
        "coverage_unix_s": [start, settled_through], "reset_outcome": reset_outcome,
        "reset_matches_loaded_start": reset_matches_loaded_start,
        "camera_report_alignment": "Nominal shared host clock. Physical offset and drift unvalidated.",
        "measured_jaw": False, "act_ready": False, "endpoints": endpoints,
    }


def render_endpoints(args, report):
    from isaaclab.app import launch_simulation
    from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg

    from scripts.diagnostics.render_studio_pose import render, write_comparison
    from xarm_twin.act_sim import CAMERA_ENTITIES, ActSimCfg

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.object.spawn.collision_props = CollisionPropertiesCfg(collision_enabled=False)
    cfg.scene.object.spawn.rigid_props = RigidBodyPropertiesCfg(disable_gravity=True)
    for name in CAMERA_ENTITIES.values():
        getattr(cfg.scene, name).update_latest_camera_pose = True
    with launch_simulation(cfg, args):
        for pose in report["endpoints"]:
            # Positions at command boundaries are ambiguous. Use a neutral open render there.
            jaw = pose["commanded_jaw_ui"]
            closure = float(gripper_closure(jaw if jaw is not None else 850, 850, 0))
            real = {key: orient_usb_rgb(key, np.load(image_path(args.trial / "cameras", key, row),
                                                    allow_pickle=False))
                    for key, row in pose["camera_rows"].items()}
            simulated, sim_report = render(cfg, np.r_[pose["joints_rad"], closure])
            write_comparison(args.output / pose["phase"], args.trial, real, simulated, {
                **pose, **sim_report, "nominal_jaw_closure": closure,
                "camera_geometry": "Prior calibration; current overhead and wrist extrinsics unvalidated.",
                "simulation_scope": "Fixed-cube pose rendering, with nominal jaw and no simulated manipulation.",
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("program", type=Path)
    parser.add_argument("reset", type=Path, help="Controller analysis JSON from the previously tested reset.")
    parser.add_argument("output", type=Path, help="New output directory outside the raw trial.")
    parser.add_argument("--render", action="store_true", help="Render and compare both views with Isaac Lab.")
    if "--render" in sys.argv:
        import torch  # Load before Isaac Kit.
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.trial.resolve()):
        parser.error("Use an output directory outside the raw trial.")
    if args.output.exists():
        parser.error("Use a new output directory.")
    report = audit(args.trial, args.program, args.reset)
    args.output.mkdir(parents=True)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output / 'audit.json'}", flush=True)
    if args.render:
        render_endpoints(args, report)


if __name__ == "__main__":
    main()
