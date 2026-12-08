"""Verify the reset-render fix in Isaac: Capture's frame 0 now shows the start pose, and the held step moves < 1 mrad.
  C:/IsaacLab3/.venv/Scripts/python.exe verify_frame0.py"""
import json
import shutil
import sys
from pathlib import Path

ROOT = r"C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl"
sys.path.insert(0, ROOT)
import torch  # noqa: E402,F401
import h5py  # noqa: E402,F401
import argparse  # noqa: E402
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import xarm_twin  # noqa: E402,F401
from xarm_twin.act_data import JOINTS, RawEpisode  # noqa: E402
from xarm_twin.act_sim import SIM_JOINTS, ActSimCfg, CaptureCfg  # noqa: E402

OUT = Path(__file__).resolve().parent
good = RawEpisode(OUT / "A-fixed-scene/replay").images(1)
start = RawEpisode(Path(ROOT) / "outputs/act/studio-jaw-pilot-01/episode").samples["state"][0, :7]
cfg = ActSimCfg()
cfg.sim.device = args.device
cfg.recorders = CaptureCfg()
cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, start.tolist(), strict=True))
cfg.use_absolute_joints()
target = OUT / "verify-frame0" / "episode"
shutil.rmtree(target.parent, ignore_errors=True)
with launch_simulation(cfg, args):
    env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
    u = env.unwrapped
    env.reset()
    robot = u.scene["robot"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    u.act_capture.begin(target)  # settles, then records frame 0
    writer = u.act_capture.writer
    frame0 = {k: np.load(writer.root / k / f"{0:06d}.npy") if (writer.root / k / f"{0:06d}.npy").exists()
              else np.load(sorted((writer.root / k).glob("*.npy"))[0]) for k in good}
    res = {"frame0_mae_vs_correct_frame": {k: round(float(np.abs(frame0[k].astype(int) - good[k].astype(int)).mean()), 2)
                                           for k in good},
           "before_fix_mae": {"top_cam": 10.33, "gripper_cam": 10.0},
           "joint_error_after_settle_deg": float(np.degrees(np.abs(
               robot.data.joint_pos.torch[0, joints[:7]].cpu().numpy() - start)).max())}
    print("VERIFY_FRAME0", json.dumps(res), flush=True)
    (OUT / "verify_frame0.json").write_text(json.dumps(res, indent=1))
    env.close()
