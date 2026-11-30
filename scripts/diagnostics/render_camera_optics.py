"""Read back ACT intrinsics, pose and RGB-D from Isaac Lab at the stationary Studio pose."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch  # Load before starting Kit.

from isaaclab.app import add_launcher_args, launch_simulation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--glass-bounces", type=int, help="Test a different RTX transmission bounce budget.")
    add_launcher_args(parser)
    args = parser.parse_args()
    from xarm_twin import cameras
    from xarm_twin.act_data import ACT_CAMERA_OPTICS, JOINTS
    from xarm_twin.act_sim import CAMERA_ENTITIES, ActSimCfg
    from isaaclab_tasks.utils.presets import set_isaac_rtx_global_settings

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    joints = ACT_CAMERA_OPTICS["studio_pose"]["joints_deg"]
    cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, np.radians(joints).tolist(), strict=True))
    before = {"top_cam": (cameras.OVERHEAD_POS, cameras.OVERHEAD_QUAT),
              "gripper_cam": (cameras.WRIST_POS, cameras.WRIST_QUAT)}
    for key, entity in CAMERA_ENTITIES.items():
        camera = getattr(cfg.scene, entity)
        camera.data_types = ["rgb", "distance_to_image_plane"]
        camera.update_latest_camera_pose = True
        if args.glass_bounces is not None:
            set_isaac_rtx_global_settings(camera.renderer_cfg, enable_translucency=True, max_bounces=args.glass_bounces)
        pos, quat = before[key]
        setattr(cfg.scene, entity + "_before", camera.replace(
            prim_path=camera.prim_path + "_before", offset=camera.offset.replace(pos=pos, rot=cameras.xyzw(quat))))
    with launch_simulation(cfg, args):
        run(cfg, args.capture, args.output)


def measure(sensor):
    from xarm_twin import cameras, lab

    data = sensor.data
    matrix = data.intrinsic_matrices.torch[0].cpu().numpy().astype(float)
    position = data.pos_w.torch[0].cpu().numpy().astype(float)
    x, y, z, w = data.quat_w_ros.torch[0].cpu().numpy().astype(float)
    rotation = np.array(cameras.quat_matrix((w, x, y, z)))
    rgb = data.output["rgb"].torch[0, ..., :3].cpu().numpy().copy()
    depth = data.output["distance_to_image_plane"].torch[0, ..., 0].cpu().numpy().copy()
    rows, cols = np.indices(depth.shape)
    direction = np.stack((cols, rows, np.ones_like(cols)), -1) @ np.linalg.inv(matrix).T @ rotation.T
    plane_depth = -position[2] / direction[..., 2]
    with np.errstate(invalid="ignore"):
        points = direction * depth[..., None] + position
    valid = np.isfinite(depth) & (depth > 0)
    bx, by, bz = np.moveaxis(points, -1, 0)
    table = valid & (np.abs(bz) < 0.005) & (bx > lab.BENCH_X0 + 0.02) & (by > lab.BENCH_Y0 + 0.02) \
        & (bx < lab.BENCH_X0 + lab.BENCH_SIZE[0] - 0.02) & (by < lab.BENCH_Y0 + lab.BENCH_SIZE[1] - 0.02)
    residual = np.abs(depth[table] - plane_depth[table]) * 1000
    height, width = depth.shape
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    fov = np.degrees([np.arctan((cx + 0.5) / fx) + np.arctan((width - 0.5 - cx) / fx),
                      np.arctan((cy + 0.5) / fy) + np.arctan((height - 0.5 - cy) / fy)])
    info = {"K_px": matrix.tolist(), "color_center_in_bench_m": position.tolist(),
            "color_rotation_in_bench_opencv": rotation.tolist(), "fov_hv_deg": fov.tolist(),
            "table_pixels": int(table.sum()),
            "renderer_plane_p90_mm": float(np.percentile(residual, 90)) if len(residual) else None}
    return rgb, depth, plane_depth, table, info


def run(cfg, real_root, output):
    import gymnasium as gym
    import carb
    from PIL import Image, ImageDraw

    from xarm_twin.act_data import ACT_CAMERA_OPTICS, CAMERAS, USB_TO_ACT_ROTATION_DEG, act_camera_intrinsics, orient_usb_rgb
    from xarm_twin.act_sim import CAMERA_ENTITIES

    output.mkdir(parents=True, exist_ok=True)
    env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
    try:
        env.reset()
        u = env.unwrapped
        robot = u.scene["robot"]
        hold = robot.data.default_joint_pos.torch.clone()
        joint_ids, _ = robot.find_joints([f"joint{i}" for i in range(1, 8)], preserve_order=True)
        joints = ACT_CAMERA_OPTICS["studio_pose"]["joints_deg"]
        hold[0, joint_ids] = torch.as_tensor(np.radians(joints), dtype=hold.dtype, device=hold.device)
        robot.write_joint_position_to_sim_index(position=hold)
        for _ in range(100):
            robot.actuators.target_command.set_position_index(value=hold)
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(u.physics_dt)
        np.testing.assert_allclose(np.degrees(robot.data.joint_pos.torch[0, joint_ids].cpu().numpy()),
                                   joints, atol=0.35, rtol=0)
        for _ in range(5):
            u.sim.render()
            u.scene.update(u.step_dt)
        summary = {}
        canvas = Image.new("RGB", (640 * 3, 506 * 2), "#171717")
        draw = ImageDraw.Draw(canvas)
        for row, (key, scene_name) in enumerate(CAMERA_ENTITIES.items()):
            native_path = real_root / f"{CAMERAS[key]}_rgbd.npz"
            with np.load(native_path, allow_pickle=False) as raw:
                real_rgb = orient_usb_rgb(key, raw["rgb"][len(raw["rgb"]) // 2])
                z16 = np.ma.median(np.ma.masked_equal(raw["aligned_depth_z16"], 0), axis=0).filled(0)
                real_depth = z16 * ACT_CAMERA_OPTICS[key]["depth_scale_m"]
            if USB_TO_ACT_ROTATION_DEG[key] == 180:
                real_depth = real_depth[::-1, ::-1]
            summary[key] = {}
            canvas.paste(Image.fromarray(real_rgb), (0, row * 506 + 26))
            draw.text((8, row * 506 + 6), f"{key} | real USB RGB", fill="white")
            for col, (label, entity) in enumerate((("previous", scene_name + "_before"), ("fitted", scene_name)), 1):
                rgb, depth, plane_depth, table, info = measure(u.scene[entity])
                common = table & (real_depth > 0) & (np.abs(real_depth - plane_depth) < 0.03)
                if common.any():
                    delta = (depth[common] - real_depth[common]) * 1000
                    info["shared_table_pixels"] = int(common.sum())
                    info["render_minus_aligned_real_p90_mm"] = float(np.percentile(abs(delta), 90))
                fx, fy, cx, cy = act_camera_intrinsics(key)
                np.testing.assert_allclose(info["K_px"], [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], atol=1e-4, rtol=0)
                summary[key][label] = info
                canvas.paste(Image.fromarray(rgb), (col * 640, row * 506 + 26))
                draw.text((col * 640 + 8, row * 506 + 6), f"Isaac Lab | {label} mount", fill="white")
                Image.fromarray(rgb).save(output / f"{key}-{label}.png")
                np.save(output / f"{key}-{label}-depth-m.npy", depth, allow_pickle=False)
        canvas.save(output / "camera-comparison.png")
        summary["rtx_translucency"] = bool(carb.settings.get_settings().get("/rtx/translucency/enabled"))
        summary["rtx_max_bounces"] = carb.settings.get_settings().get("/rtx/rtpt/maxBounces")
        (output / "renderer-optics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for key in CAMERAS:
            info = summary[key]["fitted"]
            expected = np.asarray(ACT_CAMERA_OPTICS[key]["color_to_bench_opencv"])
            np.testing.assert_allclose(info["color_center_in_bench_m"], expected[:3, 3], atol=0.006, rtol=0,
                                       err_msg=f"{key} renderer camera center")
            np.testing.assert_allclose(info["color_rotation_in_bench_opencv"], expected[:3, :3], atol=0.02, rtol=0,
                                       err_msg=f"{key} renderer camera rotation")
        print("ACT_CAMERA_OPTICS_OK", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
