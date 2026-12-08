"""20-second diagnostic: inspect exact cube_pos_w vs tcp_pos_w during Gate (b) set_joints_and_render."""
import json
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch
from PIL import Image

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
import argparse


def main():
    ap = argparse.ArgumentParser()
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS, rgb_views
    from eval_sim_gates_v2 import set_joints_and_render

    robot_path = JAW_EXP / "xarm7-offline.usda"
    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)
    q8 = np.concatenate([q_grasp_rad, [0.0]]).astype(np.float32)

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()

    out = {}
    dump = EXP_DIR / "gate_b_dumps"
    dump.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        robot, cube = u.scene["robot"], u.scene["object"]
        joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
        try:
            for cond in ("cube_present", "empty_table"):
                u.reset()
                c0 = cube.data.root_pos_w.torch[0].cpu().numpy().copy()
                if cond == "empty_table":
                    far_pose = cube.data.default_root_pose.torch.clone()
                    far_pose[:, 0] = 5.0
                    far_pose[:, 1] = 5.0
                    far_pose[:, 2] = -1.0
                    cube.write_root_pose_to_sim_index(root_pose=far_pose)
                    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=u.device))
                set_joints_and_render(u, robot, joints, q8)
                c1 = cube.data.root_pos_w.torch[0].cpu().numpy().copy()
                tcp = u.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy().copy()
                imgs = rgb_views(u)
                for cam, im in imgs.items():
                    Image.fromarray(im, mode="RGB").save(dump / f"{cond}_{cam}.png")
                out[cond] = {
                    "cube_before_mm": [round(float(x) * 1000, 2) for x in c0],
                    "cube_after_mm": [round(float(x) * 1000, 2) for x in c1],
                    "tcp_after_mm": [round(float(x) * 1000, 2) for x in tcp],
                    "tcp_minus_cube_mm": [round(float(x) * 1000, 2) for x in (tcp - c1)],
                    "cube_displaced_mm": round(float(np.linalg.norm((c1 - c0) * 1000)), 2),
                }
                print(cond, out[cond], flush=True)
        finally:
            (EXP_DIR / "gate_b_geom_diag.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            env.close()


if __name__ == "__main__":
    main()
