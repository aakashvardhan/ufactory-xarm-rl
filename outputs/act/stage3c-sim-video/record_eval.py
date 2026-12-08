"""Record new camera footage while running the existing Stage 3C simulator gates."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
STAGE3C = ROOT / "outputs/act/rl-unified-02/stage3c"
sys.path.insert(0, str(STAGE3C))

from step4_eval_sim_gates import (
    FINGERS, HELDOUT_POSES, JAW_EXP, add_launcher_args,
    compute_finger_pad_offsets, launch_simulation,
    run_cl100_gate_b, run_closed_loop_trial_with_substeps, sha256_file, start_worker,
)


def record(env, destination, evaluate):
    from xarm_twin.act_sim import rgb_views

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1280x480",
        "-framerate", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
        "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(destination),
    ]
    frames = 0
    original_step = env.step
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def video_step(action):
            nonlocal frames
            cameras = rgb_views(env)
            image = np.concatenate((cameras["top_cam"], cameras["gripper_cam"]), axis=1)
            if image.shape != (480, 1280, 3) or image.dtype != np.uint8:
                raise ValueError(f"Invalid RGB view: {image.shape}, {image.dtype}")
            encoder.stdin.write(image.tobytes())
            frames += 1
            return original_step(action)

        env.step = video_step
        try:
            result = evaluate()
        finally:
            env.step = original_step
            encoder.stdin.close()
        if encoder.wait() != 0 or frames == 0:
            raise RuntimeError(f"Failed to encode {destination.name}")
    return {"video": destination.name, "frames": frames, **result}


def main():
    parser = ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args = parser.parse_args()
    import gymnasium as gym
    import xarm_twin
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    checkpoint = STAGE3C / "v5_s43_stage3c_actor.pt"
    digest = sha256_file(checkpoint)
    if digest != "5abeb39ba0f62a2ac29f534a76cda089ccc4fae5a2fe0897843728b513d55a33":
        raise ValueError("The checkpoint does not match the published Stage 3C report.")
    print(f"Stage 3C checkpoint: {digest}", flush=True)

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    cfg.scene.robot.spawn.activate_contact_sensors = True
    start_path = ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json"
    start_deg = json.loads(start_path.read_text(encoding="utf-8"))
    cfg.scene.robot.init_state.joint_pos.update(zip(
        SIM_JOINTS[:7], np.deg2rad(start_deg).tolist(), strict=True,
    ))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = 16.0
    cfg.sim.render_interval = cfg.decimation
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            update_period=0.0, history_length=4,
        ))

    rng = np.random.default_rng(20261207)
    fresh_poses = [
        (round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-30.0, 30.0)), 2))
        for _ in range(20)
    ]
    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        offsets = compute_finger_pad_offsets(robot_path)
        worker = start_worker(
            ROOT / ".venv/Scripts/python.exe", checkpoint, True, None,
            worker_script=STAGE3C / "rl_policy_worker_stage3c.py",
        )
        trials = []
        try:
            for label, pose in (("heldout-p06", HELDOUT_POSES[6]), ("fresh-p18", fresh_poses[18])):
                print(f"Recording {label}: {pose}", flush=True)
                result = record(env.unwrapped, OUTPUT / f"{label}.mp4", lambda:
                    run_closed_loop_trial_with_substeps(
                        env.unwrapped, worker, offsets, *pose,
                        OUTPUT / f"{label}.npy", OUTPUT / f"{label}-substeps.npy",
                    ))
                trials.append({"pose": pose, **result})
                print(json.dumps(trials[-1]), flush=True)
            label = "empty-table"
            print(f"Recording {label}", flush=True)
            result = record(env.unwrapped, OUTPUT / f"{label}.mp4", lambda:
                run_cl100_gate_b(
                    env.unwrapped, worker, empty_table=True, start_q7_override=None,
                    trace_path=OUTPUT / f"{label}.npy",
                ))
            trials.append(result)
            print(json.dumps(result), flush=True)
            (OUTPUT / "recording-summary.json").write_text(json.dumps({
                "checkpoint": checkpoint.name, "checkpoint_sha256": digest,
                "capture": "new closed-loop evaluation, with rendering at 30 Hz",
                "trials": trials,
            }, indent=2) + "\n", encoding="utf-8")
        finally:
            worker.stdin.close()
            worker.wait(timeout=30)
            env.close()


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
    main()
