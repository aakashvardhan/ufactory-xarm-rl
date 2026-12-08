"""Capture an OmniPVD .ovd physics trace on a newly recovered pose (pose 07 or pose 09) using an ACT+RL checkpoint.

Run with:
  C:\\IsaacLab3\\.venv\\Scripts\\python.exe outputs\\act\\rl-pilot-01\\capture_pvd_recovered.py `
    --rl-checkpoint <path.pt> --pose-idx 7 --output outputs\\act\\rl-pilot-01\\pvd_recovered_summary.json `
    --kit_args "--/persistent/physics/omniPvdOvdRecordingDirectory=C:/Users/GUA-ADMIN/Desktop/Aakash/ufactory-xarm-rl/outputs/act/rl-pilot-01/pvd --/physics/omniPvdOutputEnabled=true"
"""
import argparse
import json
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, run_closed_loop_trial, start_worker


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--rl-checkpoint", type=Path, required=True)
    ap.add_argument("--pose-idx", type=int, default=7, choices=[7, 9])
    ap.add_argument("--pvd-dir", type=Path, default=RL_DIR / "pvd")
    ap.add_argument("--output", type=Path, default=RL_DIR / "pvd_recovered_summary.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    args.pvd_dir.mkdir(parents=True, exist_ok=True)
    before_ovds = {p.name for p in args.pvd_dir.glob("*.ovd")}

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

    dx, dy, dyaw = HELDOUT_POSES[args.pose_idx]
    trace_path = RL_DIR / f"pvd_pose{args.pose_idx:02d}_trace.npy"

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
        worker = start_worker(
            args.lerobot_python, args.rl_checkpoint, masked_jaw=True, domain_flag=None,
            worker_script=RL_DIR / "rl_policy_worker.py",
        )
        try:
            score = run_closed_loop_trial(env.unwrapped, worker, offsets, dx, dy, dyaw, trace_path)
        finally:
            worker.stdin.close()
            worker.wait(timeout=15)
            env.close()

    after_ovds = sorted(args.pvd_dir.glob("*.ovd"), key=lambda p: p.stat().st_mtime)
    new_ovds = [p for p in after_ovds if p.name not in before_ovds]
    ovd_info = [
        {"path": str(p), "bytes": p.stat().st_size}
        for p in (new_ovds if new_ovds else after_ovds[-1:])
    ]
    summary = {
        "rl_checkpoint": str(args.rl_checkpoint),
        "pose_idx": args.pose_idx,
        "pose_dx_dy_dyaw": [dx, dy, dyaw],
        "trace_path": str(trace_path),
        "independent_score": score,
        "ovd_files": ovd_info,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
