"""Stage 2b Step 1: Isaac Lab render-sync parity & OmniPVD physics sanity diagnostic.

Tests:
1. Tick-0 RGB render parity for pose 01 (+3.5 cm X) vs pose 02 (-3.5 cm X) under:
   - Mode A: exact eval_sim_gates.py reset (write_root_pose + write_data_to_sim + 3x sim.render(), NO physics step)
   - Mode B: with settle_render_after_reset (held sim.step(render=True) + scene.update(physics_dt))
   Compares measured cube-ROI pixel shift against exact act_camera_intrinsics pinhole projection.
2. Closed-loop rollouts of sim-mask-jaw-s42-raw on pose 01 (succeeding) and pose 02 (failing)
   with OmniPVD recording enabled (--kit_args), plus step-10 render-interval parity check.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch
from PIL import Image

DIAG_DIR = Path(__file__).resolve().parent
ROOT = DIAG_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(JAW_EXP))
sys.path.insert(0, str(GRASP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation

REPLAN = 10
MAX_STEPS = 30 * 14
FINGERS = ("left_finger", "right_finger")
POSE_01 = (+0.035, 0.000, 0.0)
POSE_02 = (-0.035, 0.000, 0.0)


def project_world_point_pinhole(pt_w: np.ndarray, cam_pos_w: np.ndarray, cam_quat_ros_xyzw: np.ndarray, intrinsics):
    """Project a 3D world point into pixel (u, v) using ROS/OpenCV camera convention (+Z forward, +Y down, +X right)."""
    # quat_ros is (x, y, z, w) in Isaac Lab 3: maps camera-frame vector to world-frame vector.
    x, y, z, w = [float(v) for v in cam_quat_ros_xyzw]
    # Rotation matrix R_wc (camera -> world)
    R_wc = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    p_c = R_wc.T @ (np.asarray(pt_w, dtype=np.float64) - np.asarray(cam_pos_w, dtype=np.float64))
    fx, fy, cx, cy = intrinsics
    u = fx * (p_c[0] / p_c[2]) + cx
    v = fy * (p_c[1] / p_c[2]) + cy
    return float(u), float(v), float(p_c[2])


def measure_cube_shift_ncc(img1: np.ndarray, img2: np.ndarray, uv1: tuple[float, float], half_patch: int = 32, search_r: int = 60):
    """Measure pixel shift (du, dv) of the cube ROI from img1 to img2 via zero-mean NCC + diff centroid."""
    h, w, _ = img1.shape
    g1 = img1.astype(np.float32).mean(axis=2)
    g2 = img2.astype(np.float32).mean(axis=2)

    # Raw pixel diff stats across full frame
    diff = img1.astype(np.float32) - img2.astype(np.float32)
    abs_diff = np.abs(diff).mean(axis=2)
    max_abs_diff = float(abs_diff.max())
    mean_abs_diff = float(abs_diff.mean())
    frac_changed_gt5 = float((abs_diff > 5.0).mean())

    in_bounds = (0 <= uv1[0] < w) and (0 <= uv1[1] < h)
    u0 = int(np.clip(round(uv1[0]), half_patch, w - half_patch - 1))
    v0 = int(np.clip(round(uv1[1]), half_patch, h - half_patch - 1))
    y1a, y1b = max(0, v0 - half_patch), min(h, v0 + half_patch)
    x1a, x1b = max(0, u0 - half_patch), min(w, u0 + half_patch)
    tmpl = g1[y1a:y1b, x1a:x1b]
    tmpl_zm = tmpl - tmpl.mean()
    tmpl_norm = float(np.linalg.norm(tmpl_zm)) + 1e-8
    ph, pw = tmpl.shape

    best_score = -1e9
    best_du, best_dv = 0, 0
    for dv in range(-search_r, search_r + 1):
        ya = y1a + dv
        yb = ya + ph
        if ya < 0 or yb > h:
            continue
        for du in range(-search_r, search_r + 1):
            xa = x1a + du
            xb = xa + pw
            if xa < 0 or xb > w:
                continue
            cand = g2[ya:yb, xa:xb]
            cand_zm = cand - cand.mean()
            score = float(np.sum(tmpl_zm * cand_zm)) / (tmpl_norm * (float(np.linalg.norm(cand_zm)) + 1e-8))
            if score > best_score:
                best_score = score
                best_du, best_dv = du, dv

    # Compute positive/negative diff centroids across the full image (robust even if uv1 is near edge)
    full_diff = g1 - g2
    pos_mask = np.clip(full_diff - 15.0, 0.0, None)
    neg_mask = np.clip(-full_diff - 15.0, 0.0, None)
    yy, xx = np.mgrid[0:h, 0:w]
    pos_centroid = (
        [float((xx * pos_mask).sum() / pos_mask.sum()), float((yy * pos_mask).sum() / pos_mask.sum())]
        if pos_mask.sum() > 1e-3 else None
    )
    neg_centroid = (
        [float((xx * neg_mask).sum() / neg_mask.sum()), float((yy * neg_mask).sum() / neg_mask.sum())]
        if neg_mask.sum() > 1e-3 else None
    )
    diff_centroid_shift = (
        [round(neg_centroid[0] - pos_centroid[0], 2), round(neg_centroid[1] - pos_centroid[1], 2)]
        if (pos_centroid is not None and neg_centroid is not None) else None
    )

    return {
        "uv1_in_bounds": bool(in_bounds),
        "max_abs_diff_rgb": round(max_abs_diff, 3),
        "mean_abs_diff_rgb": round(mean_abs_diff, 4),
        "frac_pixels_diff_gt5": round(frac_changed_gt5, 6),
        "ncc_shift_p01_to_p02_px": [int(best_du), int(best_dv)],
        "ncc_peak_score": round(best_score, 4),
        "diff_pos_centroid_p01_px": [round(x, 2) for x in pos_centroid] if pos_centroid else None,
        "diff_neg_centroid_p02_px": [round(x, 2) for x in neg_centroid] if neg_centroid else None,
        "diff_centroid_shift_p01_to_p02_px": diff_centroid_shift,
    }


def place_cube_and_capture(env, dx_m: float, dy_m: float, dyaw_deg: float, mode: str):
    from xarm_twin.act_sim import CAMERA_ENTITIES, rgb_views
    from xarm_twin.reset_render import settle_render_after_reset

    env.reset()
    env._sim_step_counter = 0
    cube = env.scene["object"]
    cube_pose = cube.data.default_root_pose.torch.clone()
    cube_pose[:, 0] += dx_m
    cube_pose[:, 1] += dy_m
    theta = math.radians(dyaw_deg)
    cube_pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=cube_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    env.scene.write_data_to_sim()

    if mode == "eval_sim_gates_as_is":
        for _ in range(3):
            env.sim.render()
            env.scene.update(env.step_dt)
    elif mode == "with_settle_step":
        settle_render_after_reset(env)
        for _ in range(2):
            env.sim.render()
            env.scene.update(env.step_dt)
    else:
        raise ValueError(mode)

    imgs = rgb_views(env)
    cube_pos_w = cube.data.root_pos_w.torch[0].cpu().numpy().copy()
    cam_poses = {}
    for cam_name, ent_name in CAMERA_ENTITIES.items():
        cam = env.scene[ent_name]
        cam_poses[cam_name] = {
            "pos_w": cam.data.pos_w.torch[0].cpu().numpy().copy(),
            "quat_w_ros": cam.data.quat_w_ros.torch[0].cpu().numpy().copy(),
        }
    return imgs, cube_pos_w, cam_poses


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--checkpoint", type=Path,
                    default=GATE1_DIR / "fits/sim-mask-jaw-s42-raw/checkpoints/005000/pretrained_model")
    ap.add_argument("--output", type=Path, default=DIAG_DIR / "render_sync_diag.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_data import CAMERAS, act_camera_intrinsics
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS
    from eval_sim_gates import run_closed_loop_trial, start_worker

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

    dump_dir = DIAG_DIR / "tick0_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    report = {"modes": {}, "rollouts": {}}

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
        u = env.unwrapped
        try:
            # --- Part 1: Tick-0 RGB render parity check ---
            for mode in ("eval_sim_gates_as_is", "with_settle_step"):
                imgs1, pos1, cpos1 = place_cube_and_capture(u, *POSE_01, mode=mode)
                imgs2, pos2, cpos2 = place_cube_and_capture(u, *POSE_02, mode=mode)

                mode_res = {
                    "pose01_cube_pos_w": [round(float(x), 5) for x in pos1],
                    "pose02_cube_pos_w": [round(float(x), 5) for x in pos2],
                    "cube_delta_w_mm": [round(float(x) * 1000.0, 3) for x in (pos2 - pos1)],
                    "cameras": {},
                }
                for cam_name in CAMERAS:
                    Image.fromarray(imgs1[cam_name], mode="RGB").save(dump_dir / f"{mode}_pose01_{cam_name}.png")
                    Image.fromarray(imgs2[cam_name], mode="RGB").save(dump_dir / f"{mode}_pose02_{cam_name}.png")
                    intr = act_camera_intrinsics(cam_name)
                    uv1 = project_world_point_pinhole(pos1, cpos1[cam_name]["pos_w"], cpos1[cam_name]["quat_w_ros"], intr)
                    uv2 = project_world_point_pinhole(pos2, cpos2[cam_name]["pos_w"], cpos2[cam_name]["quat_w_ros"], intr)
                    expected_du = uv2[0] - uv1[0]
                    expected_dv = uv2[1] - uv1[1]
                    meas = measure_cube_shift_ncc(imgs1[cam_name], imgs2[cam_name], uv1[:2])
                    ncc_du, ncc_dv = meas["ncc_shift_p01_to_p02_px"]
                    err_px = math.hypot(ncc_du - expected_du, ncc_dv - expected_dv)
                    mode_res["cameras"][cam_name] = {
                        "intrinsics_fx_fy_cx_cy": [round(float(x), 3) for x in intr],
                        "pinhole_uv_pose01": [round(uv1[0], 2), round(uv1[1], 2), round(uv1[2], 4)],
                        "pinhole_uv_pose02": [round(uv2[0], 2), round(uv2[1], 2), round(uv2[2], 4)],
                        "expected_shift_p01_to_p02_px": [round(expected_du, 2), round(expected_dv, 2)],
                        "measured": meas,
                        "ncc_vs_pinhole_error_px": round(err_px, 2),
                    }
                    print(
                        f"[{mode}] {cam_name}: expected=({expected_du:+.2f},{expected_dv:+.2f})px "
                        f"ncc=({ncc_du:+d},{ncc_dv:+d})px err={err_px:.2f}px "
                        f"diff_centroid={meas['diff_centroid_shift_p01_to_p02_px']} "
                        f"max_diff={meas['max_abs_diff_rgb']}",
                        flush=True,
                    )
                report["modes"][mode] = mode_res

            # --- Part 2: Failing (pose 02) & Succeeding (pose 01) rollouts with OmniPVD recording ---
            worker = start_worker(args.lerobot_python, args.checkpoint, masked_jaw=True, domain_flag=None)
            try:
                for label, pose in (("pose01_succeed", POSE_01), ("pose02_fail", POSE_02)):
                    tpath = DIAG_DIR / "pvd_traces" / f"{label}.npy"
                    sc = run_closed_loop_trial(u, worker, offsets, *pose, tpath)
                    report["rollouts"][label] = sc
                    print(
                        f"[PVD rollout {label}] steps={sc['steps']} entry={sc['geometric_entry_tick']} "
                        f"cmd={sc['first_close_request_tick']} force={sc['first_finger_force_tick']} "
                        f"peak_F={sc['peak_force_n']} lift={sc['first_lift_20mm_tick']} "
                        f"settled={sc['settled_1s_in_bowl']}",
                        flush=True,
                    )
            finally:
                worker.stdin.close()
                worker.wait(timeout=15)
        finally:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote render-sync diagnostic -> {args.output}", flush=True)
            env.close()


if __name__ == "__main__":
    main()
