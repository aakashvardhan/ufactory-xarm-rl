"""Root cause of the stale frame 0: what refreshes the camera buffers after env.reset()? Sim only, no hardware.
  C:/IsaacLab3/.venv/Scripts/python.exe frame0_probe.py"""
import json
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
from xarm_twin.act_sim import CAMERA_ENTITIES, ActSimCfg, rgb_views  # noqa: E402

OUT = Path(__file__).resolve().parent
good = RawEpisode(OUT / "A-fixed-scene/replay").images(1)


def mae(views):
    return {k: round(float(np.abs(views[k].astype(int) - good[k].astype(int)).mean()), 2) for k in good}


cfg = ActSimCfg()
cfg.sim.device = args.device
start = RawEpisode(Path(ROOT) / "outputs/act/studio-jaw-pilot-01/episode").samples["state"][0, :7]
cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, start.tolist(), strict=True))
cfg.use_absolute_joints()
with launch_simulation(cfg, args):
    env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
    u = env.unwrapped
    env.reset()
    res = {"after_reset": mae(rgb_views(u))}
    for name in CAMERA_ENTITIES.values():
        u.scene[name].update(dt=0.0, force_recompute=True)
    res["after_forced_sensor_update"] = mae(rgb_views(u))
    u.sim.render()
    for name in CAMERA_ENTITIES.values():
        u.scene[name].update(dt=0.0, force_recompute=True)
    res["after_render_and_forced_update"] = mae(rgb_views(u))
    robot = u.scene["robot"]
    q0 = robot.data.joint_pos.torch[0, :7].clone()
    u.scene.write_data_to_sim()
    u.sim.step(render=True)
    u.scene.update(u.physics_dt)
    res["after_one_physics_step"] = mae(rgb_views(u))
    res["joint_motion_in_step_deg"] = float(torch.rad2deg((robot.data.joint_pos.torch[0, :7] - q0).abs().max()))
    print("FRAME0_PROBE", json.dumps(res), flush=True)
    (OUT / "frame0_probe.json").write_text(json.dumps(res, indent=1))
    env.close()
