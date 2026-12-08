"""Audit 3b (v2): Closed-loop empty-table jaw_meas hysteresis bifurcation verification in Isaac Lab.

Starts at static q_grasp_rad on an empty table (cube moved off table), injects a brief perturbation
to the gripper drive_joint (jaw_meas = j_pert in {0.00, 0.08, 0.095, 0.105, 0.115, 0.13, 0.15}),
then runs 60 closed-loop ticks (6 replan chunks) to verify whether the gripper relaxes back to ~0
(sub-threshold) or self-latches to ~0.41 (super-threshold) around the predicted bifurcation j* ~ 0.105.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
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
from audit_v2_common import V4_S42_FINAL, V5_S43_FINAL, build_sha256_manifest


def run_perturbed_empty_rollout(env, worker, q_grasp_rad: np.ndarray, j_pert: float, n_ticks: int = 60) -> dict:
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN

    env.reset()
    env._sim_step_counter = 0
    robot, cube = env.scene["robot"], env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

    # Move cube far off table (empty-table condition)
    far_pose = cube.data.default_root_pose.torch.clone()
    far_pose[:, 0], far_pose[:, 1], far_pose[:, 2] = 5.0, 5.0, -1.0
    cube.write_root_pose_to_sim_index(root_pose=far_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))

    # Place arm at q_grasp_rad with initial perturbed gripper closure j_pert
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
        jaw_meas_hist.append(round(closure, 4))
        jaw_cmd_hist.append(round(float(command[7]), 4))
        env.step(absolute_action(command, env.device))

    final_meas = jaw_meas_hist[-1]
    final_cmd = jaw_cmd_hist[-1]
    max_meas = max(jaw_meas_hist)
    max_cmd = max(jaw_cmd_hist)
    latched = bool(final_meas > 0.20 or final_cmd > 0.25)
    return {
        "j_pert": round(float(j_pert), 4),
        "tick0_jaw_meas": jaw_meas_hist[0],
        "tick0_jaw_cmd": jaw_cmd_hist[0],
        "final_jaw_meas": final_meas,
        "final_jaw_cmd": final_cmd,
        "max_jaw_meas": max_meas,
        "max_jaw_cmd": max_cmd,
        "self_latched": latched,
        "jaw_meas_every10": jaw_meas_hist[::10],
        "jaw_cmd_every10": jaw_cmd_hist[::10],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "v2_gate_b_bifurcation_closedloop.json")
    add_launcher_args(ap)
    args = ap.parse_args()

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
    checkpoints = [
        ("v5-s43-final", V5_S43_FINAL),
        ("v4-s42-final", V4_S42_FINAL),
    ]

    report = {
        "sha256_manifest": build_sha256_manifest(),
        "q_grasp_rad": [float(x) for x in q_grasp_rad],
        "j_pert_grid": j_perts,
        "n_closed_loop_ticks": 60,
        "models": {},
    }

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            for name, ckpt in checkpoints:
                print(f"\n=== Audit 3b v2: Closed-Loop Empty-Table Bifurcation ({name}) ===", flush=True)
                worker = start_worker(
                    args.lerobot_python, ckpt, masked_jaw=True, domain_flag=None,
                    worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
                )
                try:
                    rows = []
                    for jp in j_perts:
                        r = run_perturbed_empty_rollout(u, worker, q_grasp_rad, jp, n_ticks=60)
                        rows.append(r)
                        print(
                            f"  [{name}] j_pert={jp:.3f} | t0_meas={r['tick0_jaw_meas']:.3f} -> t0_cmd={r['tick0_jaw_cmd']:.4f} | "
                            f"final_meas={r['final_jaw_meas']:.4f} final_cmd={r['final_jaw_cmd']:.4f} | latched={r['self_latched']}",
                            flush=True,
                        )
                    unlatched = [r["j_pert"] for r in rows if not r["self_latched"]]
                    latched = [r["j_pert"] for r in rows if r["self_latched"]]
                    report["models"][name] = {
                        "rollouts": rows,
                        "highest_non_latching_j_pert": max(unlatched) if unlatched else None,
                        "lowest_latching_j_pert": min(latched) if latched else None,
                    }
                finally:
                    worker.stdin.close()
                    worker.wait(timeout=15)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote Audit 3b v2 bifurcation report -> {args.output}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
