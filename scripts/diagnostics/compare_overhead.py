"""Compare the simulated overhead D435i with the real one. Sends nothing to the robot or the cameras.

Uses XArm7-LabPlace-Cameras-v0 (photo-detailed bench, scanned camera pose and intrinsics) and two real captures:

1. Depth, against the 20-frame median depth of the tabletop scan (logs/physical_scan/134322070512_depth.npz,
   A and B at their scanned positions, robot out of view). The robot is hidden in the render.
   - bench top: rendered depth vs real, on pixels that see the bench top away from A and B;
   - renderer: rendered depth vs the analytic pinhole depth of the bench plane, which shows whether the
     calibrated principal point (cx, cy) is honoured;
   - outline: pixels where one image sees the bench top and the other sees past its edge;
   - cube A: the real depth on the pixels where the render sees A's top face.
2. Arm, against the colour image of the 2026-11-13 hardware record: the arm at the joint angles the controller
   reported 2.4 minutes before that image (assumes it did not move), A hidden (it had been moved), its outline drawn
   on the real image.

Writes logs/overhead_compare_depth.png and logs/overhead_compare_arm.png.

Usage: C:\IsaacLab3\.venv\Scripts\python.exe scripts\diagnostics\compare_overhead.py
"""
import argparse
import glob
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import xarm_twin  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "XArm7-LabPlace-Cameras-v0"
LOGS = os.path.join(ROOT, "logs")
SCAN_DEPTH = os.path.join(LOGS, "physical_scan", "134322070512_depth.npz")
HARDWARE = sorted(glob.glob(os.path.join(ROOT, "assets", "calibration", "hardware", "2*")))[-1]


def fit_base_offset(real_rgb, arm_points, fx, fy, cx, cy, transform, lab):
    """Grid-search the base shift (bench x, y, yaw about J1) that best aligns the simulated arm with the real one.

    Real arm mask: the white shell (the image has a green cast; wood has a low blue channel). Score: fraction of
    the real white shell covered by the shifted, re-projected simulated arm, minus the fraction of the simulated
    arm that lands on clearly visible wood. Camera extrinsics (~1 cm) and any arm motion between the joint report
    and the image limit what this can say; read it as an estimate, not a survey.
    """
    from scipy import ndimage

    h, w = real_rgb.shape[:2]
    r, g, b = real_rgb[..., 0], real_rgb[..., 1], real_rgb[..., 2]
    shell = ndimage.binary_opening((b > 110) & (g > 140))
    labels, count = ndimage.label(shell)
    keep = np.zeros_like(shell)
    for i in range(1, count + 1):
        component = labels == i
        if component.sum() > 300 and component[-1].any():  # the arm enters from the bottom of the image
            keep |= component
    shell = ndimage.binary_fill_holes(keep)
    wood = (b < 100) & (r > 120) & (g > 120)
    world_to_cam = np.linalg.inv(transform)
    base = np.array([lab.ROBOT_X, lab.ROBOT_Y])

    def project(dx, dy, dyaw):
        c, s = np.cos(dyaw), np.sin(dyaw)
        p = arm_points.copy()
        xy = p[:, :2] - base
        p[:, 0] = c * xy[:, 0] - s * xy[:, 1] + base[0] + dx
        p[:, 1] = s * xy[:, 0] + c * xy[:, 1] + base[1] + dy
        q = p @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
        u = np.round(fx * q[:, 0] / q[:, 2] + cx).astype(int)
        v = np.round(fy * q[:, 1] / q[:, 2] + cy).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        sim = np.zeros((h, w), bool)
        sim[v[ok], u[ok]] = True
        return ndimage.binary_closing(sim, iterations=2)

    def score(dx, dy, dyaw):
        sim = project(dx, dy, dyaw)
        return (sim & shell).sum() / max(shell.sum(), 1) - (sim & wood).sum() / max(sim.sum(), 1)

    steps = np.arange(-0.06, 0.0601, 0.005)
    yaws = np.radians(np.arange(-10, 10.01, 1.0))
    nominal = score(0.0, 0.0, 0.0)
    best = max(((score(dx, dy, a), dx, dy, a) for dx in steps for dy in steps for a in yaws), key=lambda t: t[0])
    print(f"OVERHEAD base fit: score at the modelled base {nominal:.3f}; best {best[0]:.3f} with the base shifted "
          f"dx {100 * best[1]:+.1f} cm, dy {100 * best[2]:+.1f} cm (bench frame), yaw {np.degrees(best[3]):+.0f} deg. "
          f"An estimate only: unsurveyed, and the arm may have moved between report and image.", flush=True)
    from PIL import Image

    image = real_rgb.astype(np.uint8).copy()
    for sim, color in ((project(0.0, 0.0, 0.0), (255, 0, 0)), (project(*best[1:]), (0, 255, 255))):
        image[sim & ~ndimage.binary_erosion(sim)] = color
    Image.fromarray(image).resize((2 * w, 2 * h), Image.NEAREST).save(os.path.join(LOGS, "overhead_compare_arm_fit.png"))


def main():
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    for term in ("reset_object_position", "reset_bowl_position"):  # A and B exactly at their scanned poses
        getattr(cfg.events, term).params["pose_range"] = {}
    with launch_simulation(cfg, args):
        run(cfg)


def run(cfg):
    import gymnasium as gym
    from PIL import Image, ImageDraw
    from pxr import UsdGeom

    import isaaclab.sim as sim_utils

    from xarm_twin import cameras as cams
    from xarm_twin import lab

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    env.reset()
    robot, cube, cam = u.scene["robot"], u.scene["object"], u.scene["overhead_cam"]
    stage = sim_utils.get_current_stage()
    robot_prim = UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Robot"))
    dev = u.device

    def settle(joints=None, steps=120):
        q = robot.data.default_joint_pos.torch.clone()
        if joints is not None:
            for name, value in joints.items():
                q[0, robot.joint_names.index(name)] = value
            robot.write_joint_position_to_sim_index(position=q)
        for _ in range(steps):
            robot.actuators.target_command.set_position_index(value=q)
            u.scene.write_data_to_sim()
            u.sim.step(render=True)
            u.scene.update(u.physics_dt)

    def shot():
        rgb = cam.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        depth = cam.data.output["distance_to_image_plane"].torch[0, ..., 0].cpu().numpy().astype(np.float64)
        return rgb, depth

    fx, fy, cx, cy = cams.OVERHEAD_LENS.intrinsics()
    h, w = cams.HEIGHT, cams.WIDTH
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays_cv = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu, dtype=float)], -1)  # z = 1: image-plane depth
    transform = np.array(lab.SCAN["camera_to_table_transform"])
    rays = rays_cv @ transform[:3, :3].T
    origin = transform[:3, 3]

    def bench_points(depth):
        return origin + rays * depth[..., None]

    # ---- 1. depth vs the scan -------------------------------------------------------------------------
    robot_prim.MakeInvisible()
    settle()
    rgb_sim, depth_sim = shot()
    scan = np.load(SCAN_DEPTH)
    real = np.where(scan["valid_count"] > 0, scan["depth_m"], np.nan).astype(np.float64)
    real = np.nanmean(real.reshape(h, 2, w, 2), axis=(1, 3))  # 1280x720 -> 640x360, same optical centre

    pts = bench_points(np.where(np.isfinite(depth_sim), depth_sim, np.nan))
    on_bench = (np.abs(pts[..., 2]) < 0.002) & (pts[..., 0] > lab.BENCH_X0) & (pts[..., 0] < lab.BENCH_X0 + lab.BENCH_SIZE[0]) \
        & (pts[..., 1] > lab.BENCH_Y0) & (pts[..., 1] < lab.BENCH_Y0 + lab.BENCH_SIZE[1])
    cube_w = cube.data.root_pos_w.torch[0].cpu().numpy() - u.scene.env_origins[0].cpu().numpy()
    bowl_w = u.scene["bowl"].data.root_pos_w.torch[0].cpu().numpy() - u.scene.env_origins[0].cpu().numpy()
    clear = (np.abs(pts[..., 0] - cube_w[0]) > 0.06) | (np.abs(pts[..., 1] - cube_w[1]) > 0.06)
    clear &= (np.abs(pts[..., 0] - bowl_w[0]) > 0.11) | (np.abs(pts[..., 1] - bowl_w[1]) > 0.11)
    bench_px = on_bench & clear & np.isfinite(real)
    d_bench = depth_sim[bench_px] - real[bench_px]

    plane_t = -origin[2] / rays[..., 2]  # analytic depth of the z = 0 plane
    d_render = depth_sim[on_bench & clear] - plane_t[on_bench & clear]

    real_pts = bench_points(real)
    real_on_bench = np.isfinite(real) & (np.abs(real_pts[..., 2]) < 0.01)
    sim_beyond = np.isfinite(depth_sim) & (pts[..., 2] < -0.05)
    real_beyond = np.isfinite(real) & (real_pts[..., 2] < -0.05)
    outline_disagree = (on_bench & real_beyond) | (real_on_bench & sim_beyond)

    top = (np.abs(pts[..., 2] - lab.CUBE_EDGE) < 0.002) & (np.abs(pts[..., 0] - cube_w[0]) < 0.03) \
        & (np.abs(pts[..., 1] - cube_w[1]) < 0.03)
    real_top = real_pts[top & np.isfinite(real), 2]

    print(f"OVERHEAD bench top: {bench_px.sum()} px, rendered - real depth median {1000 * np.median(d_bench):+.1f} mm, "
          f"|.| p90 {1000 * np.percentile(np.abs(d_bench), 90):.1f} mm", flush=True)
    print(f"OVERHEAD renderer vs analytic pinhole depth on the bench plane: median {1000 * np.median(d_render):+.2f} mm, "
          f"|.| p99 {1000 * np.percentile(np.abs(d_render), 99):.2f} mm", flush=True)
    print(f"OVERHEAD outline: {outline_disagree.sum()} px ({100 * outline_disagree.sum() / max(on_bench.sum(), 1):.1f}% "
          f"of bench pixels) see the bench top in one image and past its edge in the other", flush=True)
    if real_top.size:
        print(f"OVERHEAD cube A top: modelled {1000 * lab.CUBE_EDGE:.0f} mm above the bench; real depth on those "
              f"{real_top.size} px puts it at median {1000 * np.median(real_top):.0f} mm", flush=True)

    diff = np.where(np.isfinite(real) & np.isfinite(depth_sim), np.abs(depth_sim - real), np.nan)
    heat = np.clip(np.nan_to_num(diff, nan=0.0) / 0.05, 0, 1)  # 0 .. 5 cm
    heat_rgb = np.stack([255 * heat, 255 * (1 - heat) * np.isfinite(diff), np.zeros_like(heat)], -1).astype(np.uint8)
    heat_rgb[outline_disagree] = (255, 0, 255)
    real_rgb = np.asarray(Image.open(os.path.join(LOGS, "physical_scan", "134322070512_rgb.png")).convert("RGB").resize((w, h)))
    Image.fromarray(np.concatenate([real_rgb, rgb_sim, heat_rgb], 1)).save(os.path.join(LOGS, "overhead_compare_depth.png"))

    # ---- 2. arm overlay on the hardware-record image ------------------------------------------------
    with open(os.path.join(HARDWARE, "arm_reports.jsonl"), encoding="utf-8") as f:
        status = [json.loads(line)["message"]["data"] for line in f
                  if json.loads(line)["message"].get("cmd") == "devices_status_report"][0]
    joints = {f"joint{i + 1}": float(np.radians(a)) for i, a in enumerate(status[18])}
    with open(os.path.join(HARDWARE, "gripper.json"), encoding="utf-8") as f:
        gripper_text = f.read()
    # Gripper units: 850 open, 0 closed (approximate linear map onto the 0..0.85 rad drive joint).
    joints["drive_joint"] = float(np.clip((850 - 553) / 1000.0, 0.0, 0.85)) if "553" in gripper_text else 0.0
    far = torch.tensor([[0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 1.0]], device=dev)
    far[0, :3] += u.scene.env_origins[0]
    cube.write_root_pose_to_sim_index(root_pose=far)  # A had been moved; keep it out of the picture
    robot_prim.MakeVisible()
    settle(joints, steps=150)
    _, depth_arm = shot()
    held = np.degrees(robot.data.joint_pos.torch[0, [robot.joint_names.index(f"joint{i}") for i in range(1, 8)]].cpu().numpy())
    print(f"OVERHEAD arm: reported joints {np.round(status[18], 1)} deg, simulated {np.round(held, 1)} deg", flush=True)
    arm_mask = np.isfinite(depth_arm) & (~np.isfinite(depth_sim) | (depth_arm < depth_sim - 0.02))
    real_now = Image.open(os.path.join(HARDWARE, "134322070512_rgb.png")).convert("RGB").resize((w, h))
    edge = arm_mask & ~(np.roll(arm_mask, 1, 0) & np.roll(arm_mask, -1, 0) & np.roll(arm_mask, 1, 1) & np.roll(arm_mask, -1, 1))
    overlay = np.asarray(real_now).copy()
    overlay[edge] = (255, 0, 0)
    out = Image.fromarray(overlay).resize((2 * w, 2 * h), Image.NEAREST)
    ImageDraw.Draw(out).text((10, 10), "red: simulated arm at the controller-reported joints", fill=(255, 255, 0))
    out.save(os.path.join(LOGS, "overhead_compare_arm.png"))
    print(f"OVERHEAD arm silhouette: {arm_mask.sum()} px; images in {LOGS}\\overhead_compare_*.png", flush=True)
    fit_base_offset(np.asarray(real_now).astype(float), bench_points(depth_arm)[arm_mask], fx, fy, cx, cy, transform, lab)
    print("COMPARE_OVERHEAD DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)  # closing Kit can hang on Windows once a SimulationContext exists


if __name__ == "__main__":
    main()
