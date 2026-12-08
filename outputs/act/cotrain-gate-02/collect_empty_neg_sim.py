"""Record 10 empty-table negative sim episodes (lossless PNG RawEpisode) for Gate (b) grasp suppression.

Cube is moved off-table ([5.0, 5.0, -1.0]) out of both camera FOVs.
  - Episodes 00..04: hover-only over randomized XY (±5 cm), jaw = 0.0 throughout (~90 frames)
  - Episodes 05..09: hover -> descend to grasp height (Z ~ 17.2 mm, matching p2_cube_absent) -> hold open -> retreat,
    jaw = 0.0 throughout (~90 frames)
Uses settle_render_after_reset(env) so tick-0 RGB frames are render-synced.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))

from isaaclab.app import add_launcher_args, launch_simulation

N_FRAMES = 90  # 3.0 s at 30 Hz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=EXP_DIR / "sim-neg-empty-10")
    ap.add_argument("--n-episodes", type=int, default=10)
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, CAMERAS, FPS, EpisodeWriter, act_camera_intrinsics
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, RTX_TRANSMISSION_BOUNCES, SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.reset_render import settle_render_after_reset

    robot_path = JAW_EXP / "xarm7-offline.usda"
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(encoding="utf-8")
    )
    q_hover = np.deg2rad(start_deg).astype(np.float64)

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0).astype(np.float64)

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], q_hover.tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.episode_length_s = (N_FRAMES + 10) / float(FPS)

    rng = np.random.default_rng(2026)
    args.out_root.mkdir(parents=True, exist_ok=True)

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        robot = u.scene["robot"]
        cube = u.scene["object"]
        joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
        try:
            for ep_idx in range(args.n_episodes):
                ep_dir = args.out_root / f"episode-{ep_idx:03d}"
                if ep_dir.exists():
                    print(f"  Skipping existing {ep_dir}", flush=True)
                    continue
                mode = "hover_only" if ep_idx < (args.n_episodes // 2) else "descend_open_hold"
                # Small joint-space perturbation around hover / grasp for visual diversity
                dq = rng.uniform(-0.04, 0.04, size=7)
                dq[0] = rng.uniform(-0.06, 0.06)

                u.reset()
                far_pose = cube.data.default_root_pose.torch.clone()
                far_pose[:, 0] = 5.0
                far_pose[:, 1] = 5.0
                far_pose[:, 2] = -1.0
                cube.write_root_pose_to_sim_index(root_pose=far_pose)
                cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=u.device))
                u.scene.write_data_to_sim()
                settle_render_after_reset(u)

                writer = EpisodeWriter(ep_dir, "sim", image_format="png")
                for t in range(N_FRAMES):
                    if mode == "hover_only":
                        alpha = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / N_FRAMES))
                        q_cmd = q_hover + alpha * dq
                        phase = "hover"
                    else:
                        # 0..29: descend hover -> grasp; 30..59: hold open at Z=17.2mm; 60..89: retreat open
                        if t < 30:
                            s = t / 29.0
                            q_cmd = (1.0 - s) * q_hover + s * (q_grasp + 0.5 * dq)
                            phase = "descend"
                        elif t < 60:
                            q_cmd = q_grasp + 0.5 * dq
                            phase = "hover"
                        else:
                            s = (t - 60) / 29.0
                            q_cmd = (1.0 - s) * (q_grasp + 0.5 * dq) + s * q_hover
                            phase = "retreat"

                    target8 = np.concatenate([q_cmd, [0.0]]).astype(np.float32)
                    state = normalized_state(robot.data.joint_pos.torch[0, joints])
                    writer.add({
                        "time": t / float(FPS),
                        "state": state,
                        "phase": phase,
                        "cube_pos_m": cube.data.root_pos_w.torch[0].cpu().numpy().copy(),
                        "cube_quat_xyzw": cube.data.root_quat_w.torch[0].cpu().numpy().copy(),
                        "released": False,
                        "lifted": False,
                    }, rgb_views(u))
                    u.step(absolute_action(target8, u.device))

                writer.finish(True, details={
                    "negative_empty_table": True,
                    "mode": mode,
                    "camera_calibration": ACT_CAMERA_CALIBRATION,
                    "rtx_transmission_bounces": RTX_TRANSMISSION_BOUNCES,
                    "camera_intrinsics": {k: act_camera_intrinsics(k) for k in CAMERAS},
                })
                print(f"  Recorded {ep_dir.name} ({mode}, {N_FRAMES} frames, jaw=0.0)", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
