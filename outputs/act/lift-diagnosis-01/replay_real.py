"""Contact-enabled Isaac replay of one recorded REAL episode (measured joints + measured or estimated jaw).

Target at tick t is the measured state at t+lead (lead 1 = next measured state), exactly as --label-lead in
lab_place_expert.py, but for a real raw episode. The scene is the repo's fixed scene unless --cube-xy is given,
which is a labelled counterfactual (cube moved, nothing else changed). Writes a raw sim episode (RGB + samples)
plus trace.npz / summary.json. Never touches hardware.

  C:/IsaacLab3/.venv/Scripts/python.exe replay_real.py EPISODE OUT [--cube-xy X Y] --enable_cameras
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = r"C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl"
sys.path.insert(0, ROOT)
import torch  # noqa: E402,F401
import tensordict  # noqa: E402,F401
import h5py  # noqa: E402,F401

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--lead", type=int, default=1)
parser.add_argument("--cube-xy", type=float, nargs=2)
parser.add_argument("--bowl-xy", type=float, nargs=2)
parser.add_argument("--jaw-scale", type=float, default=1.0, help="Multiply the replayed jaw closure (diagnostic).")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

import xarm_twin  # noqa: E402,F401
from xarm_twin import lab  # noqa: E402
from xarm_twin.act_data import FPS, RawEpisode  # noqa: E402
from xarm_twin.act_sim import SIM_JOINTS, ActSimCfg, CaptureCfg, absolute_action, normalized_state  # noqa: E402

TASK = "XArm7-LabPlace-IK-v0"


def main():
    ep = RawEpisode(args.episode)
    state = np.asarray(ep.samples["state"], dtype=np.float64)
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.recorders = CaptureCfg()
    cfg.episode_length_s = ep.count / FPS + 2.0
    from xarm_twin.act_data import JOINTS
    cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, state[0, :7].tolist(), strict=True))
    if args.cube_xy:
        cfg.scene.object.init_state.pos = (args.cube_xy[0], args.cube_xy[1], lab.CUBE_EDGE / 2)
    if args.bowl_xy:
        cfg.scene.bowl.init_state.pos = (args.bowl_xy[0], args.bowl_xy[1], 0.0)
    cfg.use_absolute_joints()
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        u = env.unwrapped
        try:
            env.reset()
            u.act_capture.begin(args.out / "replay")
            robot = u.scene["robot"]
            joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
            origin = u.scene.env_origins[0].cpu().numpy()
            tcp, cube, jaw = [], [], []
            def log():
                tcp.append(u.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy() - origin)
                cube.append(u.scene["object"].data.root_pos_w.torch[0].cpu().numpy() - origin)
                jaw.append(normalized_state(robot.data.joint_pos.torch[0, joints])[7])
            log()
            for step in range(ep.count - 1):
                target = state[min(step + args.lead, ep.count - 1)].copy()
                target[7] = np.clip(target[7] * args.jaw_scale, 0, 1)
                action = absolute_action(target, u.device)
                u.act_capture.before_action(action, "unlabeled")
                _, _, term, trunc, _ = env.step(action)
                log()
                if term[0] or trunc[0]:
                    break
            u.act_capture.finish(bool(term[0]), cfg.seed, "real-replay", np.degrees(state[0, :7]).tolist())
            summarize(state, tcp, cube, jaw)  # Kit ends the process at app close: write results first.
        finally:
            env.close()


def summarize(state, tcp, cube, jaw):
    tcp, cube, jaw = map(np.asarray, (tcp, cube, jaw))
    n = len(tcp)
    src_jaw = state[:n, 7]
    k = int(np.argmax(src_jaw > 0.3))
    rise = cube[:, 2] - cube[0, 2]
    summary = {
        "episode": str(args.episode), "lead": args.lead, "jaw_scale": args.jaw_scale,
        "cube_xy_override": args.cube_xy, "bowl_xy_override": args.bowl_xy, "cube_start_m": cube[0].tolist(), "ticks": n,
        "source_first_jaw_gt_0.3_s": k / FPS, "tcp_at_source_grasp_m": tcp[k].tolist(),
        "tcp_to_cube_at_source_grasp_m": (tcp[k] - cube[k]).tolist(),
        "sim_jaw_at_source_grasp_plus_1s": float(jaw[min(k + FPS, n - 1)]),
        "source_jaw_at_source_grasp_plus_1s": float(src_jaw[min(k + FPS, n - 1)]),
        "max_cube_rise_mm": float(1000 * rise.max()), "first_rise_gt_20mm_s": (
            float(np.argmax(rise > 0.02) / FPS) if (rise > 0.02).any() else None),
        "max_cube_translation_mm": float(1000 * np.linalg.norm(cube - cube[0], axis=1).max()),
        "final_cube_m": cube[-1].tolist(),
    }
    np.savez(args.out / "trace.npz", tcp=tcp, cube=cube, sim_jaw=jaw, source_jaw=src_jaw,
             source_state=state[:n], time=np.arange(n) / FPS)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("REAL_REPLAY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
