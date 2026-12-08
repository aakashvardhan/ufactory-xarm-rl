"""Use the repository's ACT rollout with the calibrated Isaac scene."""

import hashlib
import json
from pathlib import Path

import numpy as np

from render import OUT, apply_scene
from scripts import lab_place_expert as expert
from xarm_twin.act_data import JOINTS
from xarm_twin.act_sim import ActSimCfg, CaptureCfg


def main():
    args = expert.args
    if not all((args.policy, args.policy_seconds, args.lerobot_python, args.start_joints, args.record_root)):
        expert.parser.error("Supply --policy, --policy-seconds, --lerobot-python, --start-joints and --record-root.")
    if args.episodes not in (None, 1) or not np.isfinite(args.policy_seconds) or args.policy_seconds <= 0:
        expert.parser.error("Supply one episode with a finite positive simulation duration.")
    args.start_degrees = json.loads(args.start_joints.read_text(encoding="utf-8"))
    degrees = np.asarray(args.start_degrees, dtype=float)
    if degrees.shape != (7,) or not np.isfinite(degrees).all() or np.any(np.abs(degrees) > 360):
        expert.parser.error("Supply seven valid starting joint angles in degrees.")

    candidate_path = OUT / "scene-candidate.json"
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    verified = json.loads((OUT / "isaac-final/pose-audit.json").read_text(encoding="utf-8"))
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.recorders = CaptureCfg()
    cfg.episode_length_s = args.policy_seconds
    cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, np.deg2rad(degrees).tolist(), strict=True))
    cfg.use_absolute_joints()
    apply_scene(cfg, candidate, np.deg2rad(verified["applied_cube_yaw_degrees"]))
    files = [candidate_path, args.policy / "model.safetensors", *OUT.glob("*.usda"),
             *OUT.glob("isaac-*.png")]
    manifest = {"scene": str(candidate_path), "checkpoint": str(args.policy.resolve(strict=True)),
                "seconds": args.policy_seconds, "start_joints_deg": degrees.tolist(),
                "cube_yaw_deg": verified["applied_cube_yaw_degrees"],
                "sha256": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
                "scope": "Isaac simulation only"}
    args.record_root.mkdir(parents=True, exist_ok=False)
    (args.record_root / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with expert.launch_simulation(cfg, args):
        expert.playback(cfg)


if __name__ == "__main__":
    main()
