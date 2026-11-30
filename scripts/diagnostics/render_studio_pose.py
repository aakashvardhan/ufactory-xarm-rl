"""Render both Isaac Lab views at the joint angles of a stationary Studio capture."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_cameras import frame_times, nearest_indices
from xarm_twin.act_data import (
    ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, CAMERAS, FPS, JOINTS, continuous_radians, gripper_closure, image_path,
    orient_usb_rgb,
)


def select_stationary_pose(capture):
    cameras = capture / "cameras"
    manifest = json.loads((cameras / "capture.json").read_text(encoding="utf-8"))
    if any(manifest["report"][key]["clock_domains"] != ["timestamp_domain.system_time"] for key in CAMERAS):
        raise ValueError("Both USB RGB streams must use the system clock.")
    times = {key: frame_times(manifest["frames"][key]) for key in CAMERAS}
    start = max(stamps[0] for stamps in times.values())
    stop = min(stamps[-1] for stamps in times.values())
    samples = [json.loads(line) for line in (capture / "studio-pose.jsonl").read_text(encoding="utf-8").splitlines()]
    stamps = np.asarray([row["host_unix_ms"] for row in samples]) / 1000
    if stop <= start or len(samples) < 3 or np.any(np.diff(stamps) <= 0) or stamps[0] > start or stamps[-1] < stop:
        raise ValueError("Studio readings must bracket both USB streams on the same clock.")
    first = np.searchsorted(stamps, start, side="right") - 1
    last = np.searchsorted(stamps, stop, side="left")
    window = samples[first:last + 1]
    if len(window) < 3 or any(row["state"] != "Normal" for row in window):
        raise ValueError("At least three Normal Studio updates are required during the stationary capture.")
    full_angles = continuous_radians([row["joints_deg"] for row in window])
    spread_deg = np.rad2deg(np.ptp(full_angles, axis=0))
    if full_angles.shape[1:] != (len(JOINTS),) or np.any(spread_deg > 0.2):
        raise ValueError("The seven displayed joints must remain within 0.2 degrees during capture.")
    center = (start + stop) / 2
    adjacent = int(nearest_indices(stamps[first:last + 1], center))
    observed = window[adjacent]
    if observed["end_effector"] != "Gripper" or any(row["gripper_position_ui"] != observed["gripper_position_ui"]
                                                     for row in window):
        raise ValueError("Studio's stock gripper position control must remain steady.")
    if observed["gripper_position_ui"] is None:
        raise ValueError("The opened Studio gripper panel must show a position value.")
    ui_position = float(observed["gripper_position_ui"])
    if not -10 <= ui_position <= 850:
        raise ValueError("Studio gripper display is outside the stock command range.")
    # The panel is a command control. Represent its nominal jaw opening and preserve its provenance.
    nominal_closure = float(np.clip(gripper_closure(ui_position, 850, 0), 0.0, 1.0))
    overhead_row = int(nearest_indices(times["top_cam"], center))
    overhead_stamp = times["top_cam"][overhead_row]
    wrist_row = int(nearest_indices(times["gripper_cam"], overhead_stamp))
    rows = {"top_cam": overhead_row, "gripper_cam": wrist_row}
    pair_skew_s = abs(overhead_stamp - times["gripper_cam"][wrist_row])
    if pair_skew_s > 1 / FPS:
        raise ValueError("Selected RGB frames differ by more than one frame period.")
    images = {key: orient_usb_rgb(key, np.load(image_path(cameras, key, row), allow_pickle=False))
              for key, row in rows.items()}
    report = {"studio_sample": observed, "studio_sample_index": int(first + adjacent),
              "checked_studio_rows_inclusive": [int(first), int(last)], "measured_joint_spread_deg": spread_deg.tolist(),
              "camera_rows": rows, "camera_timestamp_skew_ms": float(1000 * pair_skew_s),
              "gripper_ui_value_semantics": "Displayed position control. Encoder feedback unverified.",
              "nominal_gripper_closure": nominal_closure, "nominal_gripper_endpoints_ui": [850, 0]}
    return np.r_[full_angles[adjacent], nominal_closure], images, report


def render(cfg, state):
    import gymnasium as gym
    import torch

    from xarm_twin.cameras import quat_matrix
    from xarm_twin.act_sim import CAMERA_ENTITIES, SIM_JOINTS, absolute_action, normalized_state, rgb_views

    target = absolute_action(state, cfg.sim.device)
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS, target[0].tolist(), strict=True))
    env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
    try:
        env.reset()
        sim = env.unwrapped
        robot = sim.scene["robot"]
        cube = sim.scene["object"]
        joint_ids, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
        hold = robot.data.default_joint_pos.torch.clone()
        hold[:, joint_ids] = target
        cube_at_reset = cube.data.root_pos_w.torch[0].clone()
        robot.write_joint_position_to_sim_index(position=hold)
        for _ in range(100):
            robot.actuators.target_command.set_position_index(value=hold)
            sim.scene.write_data_to_sim()
            sim.sim.step(render=False)
            sim.scene.update(sim.physics_dt)
        for _ in range(5):
            sim.sim.render()
            sim.scene.update(sim.step_dt)
        measured = normalized_state(robot.data.joint_pos.torch[0, joint_ids])
        error_deg = np.rad2deg(measured[:7] - state[:7])
        np.testing.assert_allclose(error_deg, 0.0, atol=0.35, rtol=0, err_msg="Simulated arm pose differs from Studio")
        optics = {}
        for key, name in CAMERA_ENTITIES.items():
            sensor = sim.scene[name].data
            x, y, z, w = sensor.quat_w_ros.torch[0].cpu().numpy()
            color_to_bench = np.eye(4)
            color_to_bench[:3, :3] = quat_matrix((w, x, y, z))
            color_to_bench[:3, 3] = sensor.pos_w.torch[0].cpu().numpy()
            optics[key] = {"intrinsics_px": sensor.intrinsic_matrices.torch[0].cpu().tolist(),
                           "color_to_bench_opencv": color_to_bench.tolist()}
        return ({key: value.copy() for key, value in rgb_views(sim).items()}, {
            "simulated_joints_deg": np.rad2deg(measured[:7]).tolist(),
            "simulated_joint_error_deg": error_deg.tolist(), "simulated_gripper_closure": float(measured[7]),
            "simulated_cube_motion_since_reset_mm": float(1000 * torch.linalg.vector_norm(
                cube.data.root_pos_w.torch[0] - cube_at_reset).item()),
            "simulated_cameras": optics,
            "act_camera_calibration": ACT_CAMERA_CALIBRATION,
            "color_to_gripper_opencv": ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"],
        })
    finally:
        env.close()


def write_comparison(output, capture, real, simulated, report):
    from PIL import Image, ImageDraw

    output.mkdir(parents=True, exist_ok=False)
    canvas = Image.new("RGB", (1280, 1008), "#171717")
    text = ImageDraw.Draw(canvas)
    for row, key in enumerate(CAMERAS):
        for col, (label, image) in enumerate((("Real USB", real[key]), ("Isaac Lab", simulated[key]))):
            x, y = col * 640, row * 504
            text.text((x + 8, y + 5), f"{label} | {key}", fill="white")
            Image.fromarray(image).save(output / f"{key}-{label.lower().replace(' ', '-')}.png")
            canvas.paste(Image.fromarray(image), (x, y + 24))
    canvas.save(output / "comparison.png")
    (output / "pose-audit.json").write_text(
        json.dumps({"capture": str(capture), **report}, indent=2) + "\n", encoding="utf-8")


def main():
    import torch  # Load before Isaac Kit.
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed-cube", action="store_true", help="Keep the cube at the surveyed start pose during rendering.")
    add_launcher_args(parser)
    args = parser.parse_args()
    state, real, report = select_stationary_pose(args.capture)
    from xarm_twin.act_sim import CAMERA_ENTITIES, ActSimCfg

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    for name in CAMERA_ENTITIES.values():
        getattr(cfg.scene, name).update_latest_camera_pose = True
    if args.fixed_cube:
        from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg

        cfg.scene.object.spawn.collision_props = CollisionPropertiesCfg(collision_enabled=False)
        cfg.scene.object.spawn.rigid_props = RigidBodyPropertiesCfg(disable_gravity=True)
    with launch_simulation(cfg, args):
        simulated, sim_report = render(cfg, state)
        if args.fixed_cube and sim_report["simulated_cube_motion_since_reset_mm"] > 0.1:
            raise RuntimeError("The fixed cube moved during the camera comparison.")
        sim_report["cube_fixed_at_surveyed_start"] = args.fixed_cube
        write_comparison(args.output, args.capture, real, simulated, {**report, **sim_report})
        print(f"Wrote the matched-pose comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
