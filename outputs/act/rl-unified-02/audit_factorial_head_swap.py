"""2x2 factorial head-swap causal attribution audit + raw sim RGB frame capture for feature-shift audit.

Runs all 4 cells:
  arm_net in {r18pt-30k (base), ppo-s42-20it (rl)} x jaw_head in {r18pt-30k (base), ppo-s42-20it (rl)}
on the 10 HELDOUT_POSES in a single headless Isaac Lab session.

For every trial, saves:
  - Raw 20-column trace.npy (scored independently via independent_scorer.py)
  - Raw per-tick jaw diagnostic array jaw_diag.npy with columns:
      [t, a_bc_jaw, dg_jaw, jaw_cmd, jaw_meas, f_L, f_R, between]
  - Also captures raw uncompressed wrist RGB frames during A1_J0 (clean trajectory) and empty-table sweeps
    into raw_sim_frames.npz for the ResNet-18 layer4 feature-shift audit (Part 1b).
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, set_joints_and_render


def start_factorial_worker(lerobot_python: Path, rl_ckpt: Path, arm_mode: str, jaw_mode: str):
    cmd = [
        str(lerobot_python),
        str(UNIFIED_DIR / "factorial_policy_worker.py"),
        str(rl_ckpt),
        "--arm-mode",
        arm_mode,
        "--jaw-mode",
        jaw_mode,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def query_factorial_worker(worker, step: int, state8: np.ndarray, images: dict):
    from xarm_twin.act_data import CAMERAS

    worker.stdin.write(step.to_bytes(4, "little", signed=True))
    worker.stdin.write(state8.astype("<f4").tobytes())
    for cam in CAMERAS:
        worker.stdin.write(np.ascontiguousarray(images[cam], dtype=np.uint8).tobytes())
    worker.stdin.flush()
    buf = worker.stdout.read(REPLAN * 8 * 4 + REPLAN * 4 + REPLAN * 4)
    expected = REPLAN * 10 * 4
    if len(buf) != expected:
        raise RuntimeError(f"Worker returned {len(buf)} bytes, expected {expected}")
    chunk = np.frombuffer(buf[: REPLAN * 8 * 4], dtype="<f4").reshape(REPLAN, 8).copy()
    a_bc_jaw = np.frombuffer(buf[REPLAN * 8 * 4 : REPLAN * 9 * 4], dtype="<f4").copy()
    dg_jaw = np.frombuffer(buf[REPLAN * 9 * 4 :], dtype="<f4").copy()
    return chunk, a_bc_jaw, dg_jaw


def run_trial_with_diag(
    env,
    worker,
    offsets,
    dx_m: float,
    dy_m: float,
    dyaw_deg: float,
    trace_path: Path,
    diag_path: Path,
    capture_frames: dict | None = None,
):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.reset_render import settle_render_after_reset
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH
    from independent_scorer import score_raw_trace

    env.reset()
    env._sim_step_counter = 0
    robot, cube, bowl = (env.scene[name] for name in ("robot", "object", "bowl"))
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    cube_pose = cube.data.default_root_pose.torch.clone()
    cube_pose[:, 0] += dx_m
    cube_pose[:, 1] += dy_m
    theta = math.radians(dyaw_deg)
    cube_pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=cube_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    trace = []
    jaw_diag = []
    settled = 0
    action_chunk = None
    a_bc_jaw_chunk = None
    dg_jaw_chunk = None

    for step in range(MAX_STEPS):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            action_chunk, a_bc_jaw_chunk, dg_jaw_chunk = query_factorial_worker(worker, step, state, images)
            if capture_frames is not None:
                if 15 <= step <= 29:
                    capture_frames["sim_grasp_wrist"].append(images["gripper_cam"].copy())
                elif 30 <= step <= 60:
                    capture_frames["sim_mid_lift_wrist"].append(images["gripper_cam"].copy())
        k = step % REPLAN
        command = action_chunk[k]
        contact = [
            torch.linalg.vector_norm(env.scene[name].data.normal_force_matrix_w_history.torch, dim=-1).amax()
            for name in FINGERS
        ]
        frame = env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[:, 0]
        obj = cube.data.root_pos_w.torch
        centre, _ = subtract_frame_transforms(bowl.data.root_pos_w.torch, bowl.data.root_quat_w.torch, obj)
        speed = torch.linalg.norm(cube.data.root_lin_vel_w.torch)
        released = (
            (centre[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH)
            & (centre[0, 2] > lab.BOWL_FLOOR)
            & (centre[0, 2] < lab.BOWL_H)
            & (torch.linalg.norm(obj - tcp) > 0.06)
        )
        pads = robot.data.body_link_pos_w.torch[0, fingers] + quat_apply(
            robot.data.body_link_quat_w.torch[0, fingers], offsets_t
        )
        axis = pads[1] - pads[0]
        span = torch.linalg.norm(axis)
        axis /= span.clamp_min(1e-6)
        across = torch.dot(obj[0] - pads.mean(0), axis).abs()
        tool_z = matrix_from_quat(frame.target_quat_w.torch[0, 0])[:, 2]
        depth = tool_z - torch.dot(tool_z, axis) * axis
        depth /= torch.linalg.norm(depth).clamp_min(1e-6)
        side = torch.linalg.cross(axis, depth)
        directions = torch.stack([side, depth])
        offsets_from_tcp = (directions @ (obj[0] - tcp[0])).abs()
        cube_axes = matrix_from_quat(cube.data.root_quat_w.torch[0])
        half_cube = (directions @ cube_axes).abs().sum(dim=1) * (lab.CUBE_EDGE / 2)
        reach = half_cube + torch.as_tensor([0.016, 0.006], device=env.device)
        between = (across < span / 2 + 0.001) & (offsets_from_tcp <= reach).all()
        closure = ((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1)
        sample = torch.cat((
            torch.stack([closure, *contact, between.float(), released.float(), speed]),
            obj[0], tcp[0], torch.stack([across, span / 2]), offsets_from_tcp, reach,
        )).cpu().tolist()
        trace.append([step / 30.0, float(command[7]), *sample])
        jaw_diag.append([
            float(step),
            float(a_bc_jaw_chunk[k]),
            float(dg_jaw_chunk[k]),
            float(command[7]),
            float(sample[0]),   # jaw_meas (closure)
            float(sample[1]),   # f_L
            float(sample[2]),   # f_R
            float(sample[3]),   # between
        ])
        settled = settled + 1 if sample[4] and sample[5] < 0.01 else 0
        if settled >= 31:
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            break

    trace_arr = np.asarray(trace, dtype=np.float64)
    diag_arr = np.asarray(jaw_diag, dtype=np.float64)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, trace_arr, allow_pickle=False)
    np.save(diag_path, diag_arr, allow_pickle=False)

    sc = score_raw_trace(trace_path)
    # Phase statistics directly from raw trace + jaw_diag
    def phase_stats(t0: int, t1: int):
        sl = diag_arr[(diag_arr[:, 0] >= t0) & (diag_arr[:, 0] <= t1)]
        if len(sl) == 0:
            return {"n": 0}
        return {
            "n": int(len(sl)),
            "a_bc_jaw_mean": round(float(sl[:, 1].mean()), 4),
            "dg_jaw_mean": round(float(sl[:, 2].mean()), 4),
            "dg_jaw_min": round(float(sl[:, 2].min()), 4),
            "jaw_cmd_mean": round(float(sl[:, 3].mean()), 4),
            "jaw_cmd_min": round(float(sl[:, 3].min()), 4),
            "jaw_meas_mean": round(float(sl[:, 4].mean()), 4),
            "f_L_mean": round(float(sl[:, 5].mean()), 3),
            "f_R_mean": round(float(sl[:, 6].mean()), 3),
            "both_force_frac": round(float(((sl[:, 5] > 0.2) & (sl[:, 6] > 0.2)).mean()), 3),
            "between_frac": round(float(sl[:, 7].mean()), 3),
        }

    sc["phase_grasp_entry_15_29"] = phase_stats(15, 29)
    sc["phase_mid_lift_30_60"] = phase_stats(30, 60)
    sc["diag_path"] = str(diag_path)
    return sc


def capture_static_sim_frames(env, q_grasp_rad: np.ndarray, capture_frames: dict):
    """Capture static Z=17.2mm cube_present and empty_table (+ J1 sweep) wrist frames."""
    from xarm_twin.act_sim import SIM_JOINTS, rgb_views

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

    # 1. Static cube_present at Z=17.2mm (centered) + 4 J1 offsets
    for j1_off in (0.0, -0.06, +0.06, -0.03, +0.03):
        env.reset()
        default_cube = cube.data.default_root_pose.torch.clone()
        far = default_cube.clone()
        far[:, 0], far[:, 1], far[:, 2] = 5.0, 5.0, -1.0
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
        q_j = q_grasp_rad.copy()
        q_j[0] += j1_off
        q8 = np.concatenate([q_j, [0.0]]).astype(np.float32)
        set_joints_and_render(env, robot, joints, q8)
        capture_frames["sim_empty_wrist"].append(rgb_views(env)["gripper_cam"].copy())

        # Now place cube directly under TCP
        tcp_ref = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].clone()
        centered = default_cube.clone()
        centered[:, 0] = tcp_ref[0]
        centered[:, 1] = tcp_ref[1]
        cube.write_root_pose_to_sim_index(root_pose=centered)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
        set_joints_and_render(env, robot, joints, q8)
        capture_frames["sim_static_cube_wrist"].append(rgb_views(env)["gripper_cam"].copy())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument(
        "--rl-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/rl-pilot-01/runs/ppo-s42-20it/final_actor.pt",
    )
    ap.add_argument("--output", type=Path, default=UNIFIED_DIR / "factorial_head_swap_audit.json")
    ap.add_argument("--frames-out", type=Path, default=UNIFIED_DIR / "raw_sim_frames.npz")
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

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
    cfg.episode_length_s = (MAX_STEPS + 5) / 30.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    cfg.scene.robot.spawn.activate_contact_sensors = True
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            history_length=4,
        ))

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)

    cells = [
        ("arm_base__jaw_base", "base", "base"),
        ("arm_rl__jaw_base", "rl", "base"),
        ("arm_base__jaw_rl", "base", "rl"),
        ("arm_rl__jaw_rl", "rl", "rl"),
    ]
    capture_frames = {
        "sim_grasp_wrist": [],
        "sim_mid_lift_wrist": [],
        "sim_empty_wrist": [],
        "sim_static_cube_wrist": [],
    }
    results = {
        "rl_checkpoint": str(args.rl_checkpoint),
        "heldout_poses": HELDOUT_POSES,
        "cells": {},
    }

    with launch_simulation(cfg, args):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(robot_path))
        bbox = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        offsets = [
            tuple(
                bbox.ComputeUntransformedBound(
                    stage.GetPrimAtPath(f"/UF_ROBOT/gripper/{fname}")
                ).ComputeAlignedRange().GetMidpoint()
            )
            for fname in FINGERS
        ]
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            capture_static_sim_frames(u, q_grasp_rad, capture_frames)

            for cell_name, arm_mode, jaw_mode in cells:
                print(f"\n=== 2x2 Factorial Cell: {cell_name} (arm={arm_mode}, jaw={jaw_mode}) ===", flush=True)
                worker = start_factorial_worker(args.lerobot_python, args.rl_checkpoint, arm_mode, jaw_mode)
                try:
                    trials = []
                    cap = capture_frames if cell_name == "arm_rl__jaw_base" else None
                    for idx, (dx, dy, dyaw) in enumerate(HELDOUT_POSES):
                        tpath = UNIFIED_DIR / "factorial_traces" / cell_name / f"pose-{idx:02d}.npy"
                        dpath = UNIFIED_DIR / "factorial_traces" / cell_name / f"pose-{idx:02d}_jaw_diag.npy"
                        sc = run_trial_with_diag(u, worker, offsets, dx, dy, dyaw, tpath, dpath, capture_frames=cap)
                        sc["pose_idx"] = idx
                        sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                        sc["trace_path"] = str(tpath)
                        trials.append(sc)
                        p1 = sc["phase_grasp_entry_15_29"]
                        p2 = sc["phase_mid_lift_30_60"]
                        print(
                            f"  p{idx:02d}: pass={sc['proposed_grasp_timing_gate_pass'] and sc['settled_1s_in_bowl']} "
                            f"settled={sc['settled_1s_in_bowl']} "
                            f"| t15-29: a_bc={p1.get('a_bc_jaw_mean', 0):.3f} dg={p1.get('dg_jaw_mean', 0):+.3f} "
                            f"cmd={p1.get('jaw_cmd_mean', 0):.3f} btw={p1.get('between_frac', 0):.2f} "
                            f"| t30-60: a_bc={p2.get('a_bc_jaw_mean', 0):.3f} dg={p2.get('dg_jaw_mean', 0):+.3f} "
                            f"cmd={p2.get('jaw_cmd_mean', 0):.3f} fL={p2.get('f_L_mean', 0):.1f} fR={p2.get('f_R_mean', 0):.1f}",
                            flush=True,
                        )
                    n_pass = sum(1 for t in trials if t["proposed_grasp_timing_gate_pass"] and t["settled_1s_in_bowl"])
                    n_settled = sum(1 for t in trials if t["settled_1s_in_bowl"])
                    mean_dg_15_29 = float(np.mean([t["phase_grasp_entry_15_29"]["dg_jaw_mean"] for t in trials if t["phase_grasp_entry_15_29"]["n"] > 0]))
                    mean_dg_30_60 = float(np.mean([t["phase_mid_lift_30_60"]["dg_jaw_mean"] for t in trials if t["phase_mid_lift_30_60"]["n"] > 0]))
                    mean_cmd_15_29 = float(np.mean([t["phase_grasp_entry_15_29"]["jaw_cmd_mean"] for t in trials if t["phase_grasp_entry_15_29"]["n"] > 0]))
                    mean_cmd_30_60 = float(np.mean([t["phase_mid_lift_30_60"]["jaw_cmd_mean"] for t in trials if t["phase_mid_lift_30_60"]["n"] > 0]))
                    results["cells"][cell_name] = {
                        "arm_mode": arm_mode,
                        "jaw_mode": jaw_mode,
                        "full_gate_pass": n_pass,
                        "settled_in_bowl": n_settled,
                        "n_poses": len(trials),
                        "mean_dg_jaw_15_29": round(mean_dg_15_29, 4),
                        "mean_dg_jaw_30_60": round(mean_dg_30_60, 4),
                        "mean_jaw_cmd_15_29": round(mean_cmd_15_29, 4),
                        "mean_jaw_cmd_30_60": round(mean_cmd_30_60, 4),
                        "trials": trials,
                    }
                    print(
                        f"  ==> {cell_name}: {n_pass}/10 full_pass ({n_settled}/10 settled) | "
                        f"dg[15..29]={mean_dg_15_29:+.3f} (cmd={mean_cmd_15_29:.3f}) | "
                        f"dg[30..60]={mean_dg_30_60:+.3f} (cmd={mean_cmd_30_60:.3f})",
                        flush=True,
                    )
                finally:
                    worker.stdin.close()
                    worker.wait(timeout=15)
        finally:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            np.savez_compressed(
                args.frames_out,
                sim_grasp_wrist=np.asarray(capture_frames["sim_grasp_wrist"], dtype=np.uint8),
                sim_mid_lift_wrist=np.asarray(capture_frames["sim_mid_lift_wrist"], dtype=np.uint8),
                sim_empty_wrist=np.asarray(capture_frames["sim_empty_wrist"], dtype=np.uint8),
                sim_static_cube_wrist=np.asarray(capture_frames["sim_static_cube_wrist"], dtype=np.uint8),
            )
            print(f"\nWrote factorial audit -> {args.output}", flush=True)
            print(
                f"Saved raw sim frames -> {args.frames_out} "
                f"(grasp={len(capture_frames['sim_grasp_wrist'])}, "
                f"mid_lift={len(capture_frames['sim_mid_lift_wrist'])}, "
                f"empty={len(capture_frames['sim_empty_wrist'])}, "
                f"static_cube={len(capture_frames['sim_static_cube_wrist'])})",
                flush=True,
            )
            env.close()


if __name__ == "__main__":
    main()
