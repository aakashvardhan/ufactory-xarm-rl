"""Run Isaac branching interventions (positive control, unchanged, sham, diagnostic rescue,
and reverse injection) in one headless Isaac session and save raw traces + raw frames."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(JAW_EXP))
sys.path.insert(0, str(ROOT))

from isaaclab.app import add_launcher_args, launch_simulation
from raw_audit import CAMERAS, read_json
from sim import FINGERS, REPLAN, STEPS, apply_perturbation, config as base_config, sustained


def run_branch(env, worker, offsets, yaw, max_steps, mode_name, worker_mode, replay=None, save_frames_dir=None, delta=None):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH

    env.reset()
    env._sim_step_counter = 0
    delta_vec = np.zeros(6) if delta is None else np.asarray(delta, dtype=np.float64)
    residual = apply_perturbation(env, delta_vec, yaw)

    robot, cube, bowl = (env.scene[name] for name in ("robot", "object", "bowl"))
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    if worker is not None:
        worker.stdin.write((-1).to_bytes(4, "little", signed=True))
        worker.stdin.flush()

    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)
    saved_frame_ticks = []

    trace = []
    joints_meas_log = []
    joints_cmd_log = []
    settled = 0
    reason = "timeout"
    action_chunk = None
    delta_chunk = None

    for step in range(max_steps):
        if step and step % 600 == 0:
            print(f"  [{mode_name}] {step / 30:.0f} s", flush=True)
        coordinates = robot.data.joint_pos.torch[0, joints]
        state = normalized_state(coordinates)

        if step % REPLAN == 0:
            images = rgb_views(env)
            # Save sparse raw RGB8 frames for blinded geometric-entry review:
            # early divergence window (0..120 every 30), descent/entry window (1170..1470 every 30), plus any tick where between_fingers flips
            if save_frames_dir is not None and (
                (step <= 120 and step % 30 == 0)
                or (1170 <= step <= 1470 and step % 30 == 0)
            ):
                np.save(save_frames_dir / f"tick_{step:04d}_top.npy", images["top_cam"])
                np.save(save_frames_dir / f"tick_{step:04d}_wrist.npy", images["gripper_cam"])
                saved_frame_ticks.append(step)

            if worker is not None and worker_mode is not None:
                worker.stdin.write(int(worker_mode).to_bytes(4, "little", signed=True))
                worker.stdin.write(int(step).to_bytes(4, "little", signed=True))
                worker.stdin.write(state.astype("<f4").tobytes())
                for view in CAMERAS:
                    worker.stdin.write(images[view].tobytes())
                worker.stdin.flush()
                msg = worker.stdout.read(REPLAN * 8 * 4)
                if len(msg) != REPLAN * 8 * 4:
                    raise RuntimeError(f"Worker failed at step {step} in {mode_name}")
                chunk = np.frombuffer(msg, dtype="<f4").reshape(REPLAN, 8)
                if worker_mode == 3:
                    delta_chunk = chunk
                else:
                    action_chunk = chunk

        if replay is not None and worker_mode is None:
            command = replay[min(step + 1, len(replay) - 1)]
        elif replay is not None and worker_mode == 3:
            base_cmd = replay[min(step + 1, len(replay) - 1)].copy()
            command = base_cmd + delta_chunk[step % REPLAN]
            command[7] = float(np.clip(command[7], 0.0, 1.0))
        else:
            command = action_chunk[step % REPLAN]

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

        sample = torch.cat(
            (
                torch.stack([closure, *contact, between.float(), released.float(), speed]),
                obj[0],
                tcp[0],
                torch.stack([across, span / 2]),
                offsets_from_tcp,
                reach,
            )
        ).cpu().tolist()
        trace.append([step / 30.0, float(command[7]), *sample])
        joints_meas_log.append(state.tolist())
        joints_cmd_log.append([float(x) for x in command])

        settled = settled + 1 if sample[4] and sample[5] < 0.01 else 0
        if settled >= 31:
            reason = "settled_in_bowl"
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            reason = "terminated"
            break

    trace = np.asarray(trace, dtype=np.float64)
    first = lambda idx: int(idx[0]) if len(idx) else None
    measured = sustained(trace[:, 2] >= trace[0, 2] + 0.05)
    command_t = sustained(trace[:, 1] >= 0.05)
    contact_t = first(np.flatnonzero(trace[:, 3:5].max(axis=1) > 0.2))
    between_t = first(np.flatnonzero(trace[:, 5]))
    lift_t = first(np.flatnonzero(trace[:, 10] > trace[0, 10] + 0.020))

    proposed_gate = bool(
        between_t is not None
        and command_t is not None
        and command_t > between_t
        and contact_t is not None
        and lift_t is not None
        and contact_t < lift_t
    )
    original_force_first_pass = not (measured is not None and (contact_t is None or measured + 1 < contact_t))

    summary = {
        "branch": mode_name,
        "success": reason == "settled_in_bowl",
        "reason": reason,
        "steps": len(trace),
        "start_ik_error_mm": 1000.0 * residual,
        "first_geometric_entry_tick": between_t,
        "first_command_tick": command_t,
        "first_measured_close_tick": measured,
        "first_force_contact_tick": contact_t,
        "first_lift_20mm_tick": lift_t,
        "max_cube_z_mm": float(1000.0 * trace[:, 10].max()),
        "start_cube_z_mm": float(1000.0 * trace[0, 10]),
        "min_tcp_to_cube_mm": float(1000.0 * np.linalg.norm(trace[:, 11:14] - trace[:, 8:11], axis=1).min()),
        "proposed_grasp_timing_gate_pass": proposed_gate,
        "original_force_first_pass": original_force_first_pass,
        "saved_frame_ticks": saved_frame_ticks,
    }
    return summary, trace, np.asarray(joints_meas_log, dtype=np.float32), np.asarray(joints_cmd_log, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--max-steps", type=int, default=STEPS)
    ap.add_argument("--branches", nargs="+", default=["positive_control", "unchanged", "sham", "rescue_real_rgb", "reverse_inject"])
    add_launcher_args(ap)
    args = ap.parse_args()
    args.mode = "rollout"  # keep camera rendering at replan cadence + contact sensors

    os.environ.update(OMNI_KIT_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, str(JAW_EXP / "sim.py"), "local-robot"], check=True)
    asset = read_json(JAW_EXP / "offline-robot.json")
    cfg, yaw = base_config(args, Path(asset["robot"]))

    with np.load(JAW_EXP / "audit/trial-00.npz") as data:
        jaw = ((850.0 - data["measured"]) / 854.0).clip(0.0, 1.0)
        pilot_replay = np.column_stack((data["joint"], jaw)).astype(np.float32)

    args.output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((args.checkpoint / "model.safetensors").read_bytes()).hexdigest()

    env_vars = dict(os.environ)
    env_vars.pop("PYTHONHOME", None)
    worker_cmd = [
        str(args.lerobot_python.resolve()),
        "-u",
        str(OUT / "policy_worker.py"),
        "--checkpoint",
        str(args.checkpoint.resolve()),
    ]

    results = {"seed": args.seed, "checkpoint": str(args.checkpoint.resolve()), "sha256": digest, "branches": {}}
    for existing in ("positive_control", "unchanged", "sham", "rescue_real_rgb", "reverse_inject"):
        rp = args.output / existing / "result.json"
        if rp.exists():
            results["branches"][existing] = read_json(rp)

    with launch_simulation(cfg, args):
        import gymnasium as gym
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        try:
            with subprocess.Popen(worker_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env_vars) as worker:
                specs = {
                    "positive_control": (None, pilot_replay, min(args.max_steps, len(pilot_replay) - 1)),
                    "unchanged": (0, None, args.max_steps),
                    "sham": (1, None, args.max_steps),
                    "rescue_real_rgb": (2, None, min(args.max_steps, len(pilot_replay) - 1)),
                    "reverse_inject": (3, pilot_replay, min(args.max_steps, len(pilot_replay) - 1)),
                }
                for bname in args.branches:
                    wmode, rep, msteps = specs[bname]
                    print(f"=== Running branch: {bname} (seed={args.seed}, max_steps={msteps}) ===", flush=True)
                    bdir = args.output / bname
                    bdir.mkdir(parents=True, exist_ok=True)
                    summary, trace, jmeas, jcmd = run_branch(
                        env.unwrapped,
                        worker if wmode is not None else None,
                        asset["offsets"],
                        yaw,
                        msteps,
                        bname,
                        wmode,
                        replay=rep,
                        save_frames_dir=bdir / "frames",
                    )
                    np.save(bdir / "trace.npy", trace)
                    np.save(bdir / "joints_meas.npy", jmeas)
                    np.save(bdir / "joints_cmd.npy", jcmd)
                    (bdir / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    results["branches"][bname] = summary
                    print(f"DONE {bname}: {summary}", flush=True)
                worker.stdin.close()
        finally:
            env.close()

    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
