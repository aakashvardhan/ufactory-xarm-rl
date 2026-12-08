"""Stage 3c Step 3b: On-policy Round-1 DAgger closed-loop rollout harvester in Isaac Lab 3.

Runs v5_s43_stage3c_r1_actor.pt closed-loop (empty_table nominal + +/-4 cm XY offsets, and
5 cube-present poses distinct from HELDOUT_POSES), saving raw (100, 480, 640, 3) uint8 RGB
frames + joint_pos + TCP XYZ + 3D cube_between_fingers labels into harvest_r1/ for Round 2.

Strictly offline/sim. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py  # noqa: F401
import numpy as np

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(STAGE3C_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import start_worker
from step1_harvest_cl100_frames import compute_finger_pad_offsets, harvest_rollout, solve_start_xy_shift
from audit_v2_common import sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--checkpoint", type=Path, default=STAGE3C_DIR / "v5_s43_stage3c_r1_actor.pt")
    ap.add_argument("--output", type=Path, default=STAGE3C_DIR / "stage3c_dagger_r1_harvest.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    ckpt_sha = sha256_file(args.checkpoint)
    print(f"Round-1 DAgger harvesting with checkpoint {args.checkpoint.name} (SHA={ckpt_sha[:16]}...)", flush=True)

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(
            encoding="utf-8"
        )
    )
    q_start_rad = np.deg2rad(start_deg).astype(np.float64)
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], q_start_rad.tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = 10.0
    cfg.sim.render_interval = cfg.decimation

    harvest_dir = STAGE3C_DIR / "harvest_r1"
    worker_script = STAGE3C_DIR / "rl_policy_worker_stage3c.py"

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            offsets = compute_finger_pad_offsets(robot_path)
            robot = u.scene["robot"]
            joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

            xy_starts = {
                "nom": None,
                "dx+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, +0.04, 0.0),
                "dx-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, -0.04, 0.0),
                "dy+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, +0.04),
                "dy-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, -0.04),
            }

            worker = start_worker(
                args.lerobot_python, args.checkpoint, masked_jaw=True, domain_flag=None, worker_script=worker_script
            )
            records = []
            try:
                print("\n=== Round-1 On-Policy Empty-Table cl100 Rollouts ===", flush=True)
                for tag, q_ov in xy_starts.items():
                    records.append(
                        harvest_rollout(
                            u, worker, offsets,
                            name=f"empty_{tag}_r1",
                            empty_table=True, force_open_jaw=False, start_q7_override=q_ov,
                            cube_dx_m=0.0, cube_dy_m=0.0, cube_dyaw_deg=0.0,
                            out_npz=harvest_dir / f"empty_{tag}_r1.npz", save_top_cam=False,
                        )
                    )

                print("\n=== Round-1 On-Policy Cube-Present cl100 Rollouts ===", flush=True)
                cube_specs = [
                    ("cube_nom_r1", 0.0, 0.0, 0.0),
                    ("cube_d1_r1", +0.030, +0.015, +15.0),
                    ("cube_d2_r1", -0.030, -0.015, -15.0),
                    ("cube_d3_r1", +0.015, -0.030, -20.0),
                    ("cube_d4_r1", -0.015, +0.030, +20.0),
                ]
                for cname, dx, dy, dyaw in cube_specs:
                    records.append(
                        harvest_rollout(
                            u, worker, offsets,
                            name=cname,
                            empty_table=False, force_open_jaw=False, start_q7_override=None,
                            cube_dx_m=dx, cube_dy_m=dy, cube_dyaw_deg=dyaw,
                            out_npz=harvest_dir / f"{cname}.npz", save_top_cam=False,
                        )
                    )
            finally:
                worker.stdin.close()
                worker.wait(timeout=30)
        finally:
            env.close()

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "r1_checkpoint": str(args.checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "r1_checkpoint_sha256": ckpt_sha,
        "rollouts": records,
    }
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Round-1 DAgger harvest manifest -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
