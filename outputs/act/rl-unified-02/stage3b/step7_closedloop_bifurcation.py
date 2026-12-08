"""Stage 3b Step 7: Closed-Loop PhysX jaw_meas Bifurcation Rollout in Isaac Lab 3 (Item 4).

Strictly offline/sim. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Asserts pinned SHA-256 of v5_s43_stage3b_actor.pt (76a11daaaf3debfb...) before running.

Starts at static q_grasp_rad on an empty table (cube moved off table), injects an initial
gripper closure perturbation j_pert in {0.00, 0.08, 0.095, 0.105, 0.115, 0.13, 0.15},
and runs 60 closed-loop ticks (6 replan chunks) in Isaac Lab 3 PhysX to verify whether
empirical self-latching matches analytical j* = 0.10515.
Saves raw per-tick (60, 2) [jaw_meas, jaw_cmd] .npy traces for independent verification.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import REPLAN, query_worker, set_joints_and_render, start_worker
from audit_v2_common import file_record, sha256_file

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"
ANALYTICAL_J_STAR = 0.10515


def run_perturbed_empty_rollout(
    env, worker, q_grasp_rad: np.ndarray, j_pert: float, trace_path: Path, n_ticks: int = 60
) -> dict:
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN

    env.reset()
    env._sim_step_counter = 0
    robot, cube = env.scene["robot"], env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

    # Empty-table condition: move cube far off table
    far_pose = cube.data.default_root_pose.torch.clone()
    far_pose[:, 0], far_pose[:, 1], far_pose[:, 2] = 5.0, 5.0, -1.0
    cube.write_root_pose_to_sim_index(root_pose=far_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))

    q8_init = np.concatenate([q_grasp_rad, [j_pert]]).astype(np.float32)
    set_joints_and_render(env, robot, joints, q8_init)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    jaw_meas_hist = []
    jaw_cmd_hist = []
    action_chunk = None
    for step in range(n_ticks):
        coordinates = robot.data.joint_pos.torch[0, joints]
        closure = float(((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1).item())
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            action_chunk = query_worker(worker, step, state, images)
        command = action_chunk[step % REPLAN]
        jaw_meas_hist.append(closure)
        jaw_cmd_hist.append(float(command[7]))
        env.step(absolute_action(command, env.device))

    arr = np.column_stack([jaw_meas_hist, jaw_cmd_hist]).astype(np.float64)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, arr, allow_pickle=False)

    final_meas = round(jaw_meas_hist[-1], 4)
    final_cmd = round(jaw_cmd_hist[-1], 4)
    max_meas = round(max(jaw_meas_hist), 4)
    max_cmd = round(max(jaw_cmd_hist), 4)
    latched = bool(final_meas > 0.20 or final_cmd > 0.25)
    return {
        "j_pert": round(float(j_pert), 4),
        "tick0_jaw_meas": round(jaw_meas_hist[0], 4),
        "tick0_jaw_cmd": round(jaw_cmd_hist[0], 4),
        "final_jaw_meas": final_meas,
        "final_jaw_cmd": final_cmd,
        "max_jaw_meas": max_meas,
        "max_jaw_cmd": max_cmd,
        "self_latched": latched,
        "jaw_meas_every10": [round(x, 4) for x in jaw_meas_hist[::10]],
        "jaw_cmd_every10": [round(x, 4) for x in jaw_cmd_hist[::10]],
        "trace_path": str(trace_path.relative_to(ROOT)).replace("\\", "/"),
        "trace_sha256": sha256_file(trace_path),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=STAGE3B_CKPT)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, default=STAGE3B_DIR / "stage3b_closedloop_bifurcation.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    actual_sha = sha256_file(args.checkpoint)
    assert actual_sha.startswith(EXPECTED_CKPT_PREFIX), (
        f"Checkpoint SHA-256 mismatch: expected prefix {EXPECTED_CKPT_PREFIX}, got {actual_sha}"
    )
    print(f"Verified pinned checkpoint SHA-256: {actual_sha}", flush=True)

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(encoding="utf-8")
    )
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], np.deg2rad(start_deg).tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = 10.0
    cfg.sim.render_interval = cfg.decimation * REPLAN

    j_perts = [0.00, 0.08, 0.095, 0.105, 0.115, 0.13, 0.15]
    trace_dir = STAGE3B_DIR / "sim_traces" / "bifurcation_60tick"

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        worker = start_worker(
            args.lerobot_python, args.checkpoint, masked_jaw=True, domain_flag=None,
            worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
        )
        try:
            print("\n=== Stage 3b Item 4: Closed-Loop PhysX jaw_meas Bifurcation (v5-s43-stage3b) ===", flush=True)
            rows = []
            for jp in j_perts:
                tp = trace_dir / f"jpert_{jp:.3f}.npy"
                r = run_perturbed_empty_rollout(u, worker, q_grasp_rad, jp, tp, n_ticks=60)
                rows.append(r)
                print(
                    f"  j_pert={jp:.3f} | t0_meas={r['tick0_jaw_meas']:.4f} -> t0_cmd={r['tick0_jaw_cmd']:.4f} | "
                    f"final_meas={r['final_jaw_meas']:.4f} final_cmd={r['final_jaw_cmd']:.4f} | latched={r['self_latched']}",
                    flush=True,
                )
            unlatched = [r["j_pert"] for r in rows if not r["self_latched"]]
            latched = [r["j_pert"] for r in rows if r["self_latched"]]
            hi_unlatched = max(unlatched) if unlatched else None
            lo_latched = min(latched) if latched else None
            matches_analytical = bool(
                hi_unlatched is not None
                and lo_latched is not None
                and hi_unlatched <= ANALYTICAL_J_STAR <= lo_latched
            )
            report = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "hardware_mode": "strictly_offline_sim_only",
                "checkpoint": file_record(args.checkpoint),
                "analytical_j_star": ANALYTICAL_J_STAR,
                "q_grasp_rad": [float(x) for x in q_grasp_rad],
                "j_pert_grid": j_perts,
                "n_closed_loop_ticks": 60,
                "rollouts": rows,
                "highest_non_latching_j_pert": hi_unlatched,
                "lowest_latching_j_pert": lo_latched,
                "empirical_bracket": [hi_unlatched, lo_latched],
                "matches_analytical_j_star": matches_analytical,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                f"\nBifurcation bracket: [{hi_unlatched}, {lo_latched}] vs analytical j*={ANALYTICAL_J_STAR} "
                f"-> matches_analytical={matches_analytical}\nWrote -> {args.output}",
                flush=True,
            )
        finally:
            try:
                worker.stdin.close()
            except Exception:
                pass
            worker.wait(timeout=15)
            env.close()


if __name__ == "__main__":
    main()
