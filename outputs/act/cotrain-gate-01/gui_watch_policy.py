"""Persistent looping Isaac Lab GUI viewer for closed-loop ACT policy rollouts on held-out poses.

Stays open until the user closes the Isaac Sim window. Renders smoothly every sim step (30 Hz).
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

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE_DIR))

from isaaclab.app import add_launcher_args, launch_simulation

HELDOUT_POSES = [
    (0.000, 0.000, 0.0),
    (+0.035, 0.000, 0.0),
    (-0.035, 0.000, 0.0),
    (0.000, +0.035, 0.0),
    (0.000, -0.035, 0.0),
    (+0.040, +0.030, +20.0),
    (-0.040, -0.030, -20.0),
    (+0.030, -0.040, -25.0),
    (-0.030, +0.040, +25.0),
    (+0.045, -0.020, +15.0),
]

REPLAN = 10
MAX_STEPS = 30 * 10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--masked-jaw", action="store_true")
    ap.add_argument("--domain-flag", type=float, default=None)
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_data import CAMERAS
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS, absolute_action, normalized_state, rgb_views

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
    cfg.sim.render_interval = cfg.decimation  # smooth 30 Hz GUI rendering

    cmd = [str(args.lerobot_python), str(GATE_DIR / "policy_worker_gate.py"), str(args.checkpoint)]
    if args.masked_jaw:
        cmd.append("--masked-jaw")
    if args.domain_flag is not None:
        cmd.extend(["--domain-flag", str(args.domain_flag)])

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            robot, cube = u.scene["robot"], u.scene["object"]
            joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
            pose_idx = 0
            while u.sim.is_running():
                dx, dy, dyaw = HELDOUT_POSES[pose_idx % len(HELDOUT_POSES)]
                print(
                    f"[GUI WATCH] Pose {pose_idx % len(HELDOUT_POSES):02d} "
                    f"(dx={dx*100:+.1f} cm, dy={dy*100:+.1f} cm, yaw={dyaw:+.0f} deg)",
                    flush=True,
                )
                env.reset()
                cube_pose = cube.data.default_root_pose.torch.clone()
                cube_pose[:, 0] += dx
                cube_pose[:, 1] += dy
                theta = math.radians(dyaw)
                cube_pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=u.device)
                cube.write_root_pose_to_sim_index(root_pose=cube_pose)
                cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=u.device))
                u.scene.write_data_to_sim()
                for _ in range(3):
                    u.sim.render()
                    u.scene.update(u.step_dt)

                worker.stdin.write((-1).to_bytes(4, "little", signed=True))
                worker.stdin.flush()
                chunk = None
                for step in range(MAX_STEPS):
                    if not u.sim.is_running():
                        break
                    if step % REPLAN == 0:
                        state = normalized_state(robot.data.joint_pos.torch[0, joints])
                        imgs = rgb_views(u)
                        worker.stdin.write(step.to_bytes(4, "little", signed=True))
                        worker.stdin.write(state.astype("<f4").tobytes())
                        for cam in CAMERAS:
                            worker.stdin.write(np.ascontiguousarray(imgs[cam], dtype=np.uint8).tobytes())
                        worker.stdin.flush()
                        buf = worker.stdout.read(REPLAN * 8 * 4)
                        if len(buf) != REPLAN * 8 * 4:
                            return
                        chunk = np.frombuffer(buf, dtype="<f4").reshape(REPLAN, 8).copy()
                    _, _, terminated, _, _ = env.step(absolute_action(chunk[step % REPLAN], u.device))
                    if bool(terminated[0]):
                        break
                pose_idx += 1
        finally:
            try:
                worker.stdin.close()
                worker.wait(timeout=5)
            except Exception:
                worker.kill()
            env.close()


if __name__ == "__main__":
    main()
