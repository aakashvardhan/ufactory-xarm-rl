"""Audit 1: RTX render-noise & repeatability floor on pose 00 and pose 07 (3x repeats).

Measures:
  - Exact tick-0 pixel L1 mean / Linf / % nonzero pixels across 3 back-to-back resets
    for both top_cam and gripper_cam (after 1 warm-up reset+render).
  - Full closed-loop 3x repeat variance using init_actor_control.pt:
      event ticks (entry, close_cmd, finger_force, both_fingers_force, lift_20mm),
      max pairwise TCP and cube drift (mm), and strict Gate (a) pass rate.
  - Supports --mode default vs --mode deterministic (with deterministic RTX kit flags)
    and also captures static q_grasp_rad (cube_present + empty_table) frames + gripper kinematics
    if --save-static-grasp is passed, avoiding an extra Isaac Lab launch for Audits 2 & 3.
"""
import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import (
    FINGERS,
    HELDOUT_POSES,
    MAX_STEPS,
    REPLAN,
    query_worker,
    set_joints_and_render,
    start_worker,
)
from independent_scorer import score_raw_trace


def run_trial_with_tick0(env, worker, offsets, dx_m: float, dy_m: float, dyaw_deg: float, trace_path: Path):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.reset_render import settle_render_after_reset
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH

    env.reset()
    env._sim_step_counter = 0
    robot, cube, bowl = (env.scene[name] for name in ("robot", "object", "bowl"))
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    cube_pose = cube.data.default_root_pose.torch.clone()
    cube_pose[:, 0] += dx_m
    cube_pose[:, 1] += dy_m
    theta = math.radians(dyaw_deg)
    cube_pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=cube_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    tick0_imgs = None
    trace = []
    settled = 0
    action_chunk = None
    for step in range(MAX_STEPS):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            if step == 0:
                tick0_imgs = {k: v.copy() for k, v in images.items()}
            action_chunk = query_worker(worker, step, state, images)
        command = action_chunk[step % REPLAN]
        contact = [
            torch.linalg.vector_norm(env.scene[name].data.normal_force_matrix_w_history.torch, dim=-1).amax()
            for name in FINGERS
        ]
        frame = env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[:, 0]
        obj = cube.data.root_pos_w.torch
        centre, _ = subtract_frame_transforms(bowl.data.root_pos_w.torch, bowl.data.root_quat_w.torch, obj)
        speed = torch.linalg.norm(cube.data.root_lin_vel_w.torch)
        released = (
            (centre[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH)
            & (centre[0, 2] > lab.BOWL_FLOOR)
            & (centre[0, 2] < lab.BOWL_H)
            & (torch.linalg.norm(obj - tcp) > 0.06)
        )
        pads = robot.data.body_link_pos_w.torch[0, fingers] + quat_apply(
            robot.data.body_link_quat_w.torch[0, fingers], offsets_t
        )
        axis = pads[1] - pads[0]
        span = torch.linalg.norm(axis)
        axis /= span.clamp_min(1e-6)
        across = torch.dot(obj[0] - pads.mean(0), axis).abs()
        tool_z = matrix_from_quat(frame.target_quat_w.torch[0, 0])[:, 2]
        depth = tool_z - torch.dot(tool_z, axis) * axis
        depth /= torch.linalg.norm(depth).clamp_min(1e-6)
        side = torch.linalg.cross(axis, depth)
        directions = torch.stack([side, depth])
        offsets_from_tcp = (directions @ (obj[0] - tcp[0])).abs()
        cube_axes = matrix_from_quat(cube.data.root_quat_w.torch[0])
        half_cube = (directions @ cube_axes).abs().sum(dim=1) * (lab.CUBE_EDGE / 2)
        reach = half_cube + torch.as_tensor([0.016, 0.006], device=env.device)
        between = (across < span / 2 + 0.001) & (offsets_from_tcp <= reach).all()
        closure = ((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1)
        sample = torch.cat((
            torch.stack([closure, *contact, between.float(), released.float(), speed]),
            obj[0], tcp[0], torch.stack([across, span / 2]), offsets_from_tcp, reach,
        )).cpu().tolist()
        trace.append([step / 30.0, float(command[7]), *sample])
        settled = settled + 1 if sample[4] and sample[5] < 0.01 else 0
        if settled >= 31:
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            break

    trace_arr = np.asarray(trace, dtype=np.float64)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, trace_arr, allow_pickle=False)
    sc = score_raw_trace(trace_path)
    both_before_lift = (
        sc.get("first_both_fingers_force_tick") is not None
        and sc.get("first_lift_20mm_tick") is not None
        and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
    )
    sc["both_fingers_force_before_lift"] = bool(both_before_lift)
    sc["strict_gate_a_pass"] = bool(sc["close_follows_entry"] and both_before_lift and sc["settled_1s_in_bowl"])
    return sc, trace_arr, tick0_imgs


def capture_static_grasp_bundle(env, offsets, out_npz: Path, out_json: Path):
    """Capture static q_grasp_rad (cube_present + empty_table) RGB frames and exact gripper-frame geometry."""
    from isaaclab.utils.math import matrix_from_quat, quat_apply
    from xarm_twin.act_sim import SIM_JOINTS, normalized_state, rgb_views

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_idx = int(ee_ids[0])
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    q8 = np.concatenate([q_grasp_rad, [0.0]]).astype(np.float32)
    bundle = {}
    meta = {"q_grasp_rad": [float(x) for x in q_grasp_rad]}

    for cond in ("cube_present", "empty_table"):
        env.reset()
        default_cube_pose = cube.data.default_root_pose.torch.clone()
        far_pose = default_cube_pose.clone()
        far_pose[:, 0], far_pose[:, 1], far_pose[:, 2] = 5.0, 5.0, -1.0
        cube.write_root_pose_to_sim_index(root_pose=far_pose)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
        set_joints_and_render(env, robot, joints, q8)
        if cond == "cube_present":
            tcp_ref = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].clone()
            centered = default_cube_pose.clone()
            centered[:, 0] = tcp_ref[0]
            centered[:, 1] = tcp_ref[1]
            cube.write_root_pose_to_sim_index(root_pose=centered)
            cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
            set_joints_and_render(env, robot, joints, q8)

        state = normalized_state(robot.data.joint_pos.torch[0, joints])
        state[7] = 0.0
        imgs = rgb_views(env)
        bundle[f"{cond}_state"] = state.astype(np.float32)
        bundle[f"{cond}_top_cam"] = imgs["top_cam"].copy()
        bundle[f"{cond}_gripper_cam"] = imgs["gripper_cam"].copy()

        # Exact gripper-frame 3D coordinates of cube center, cube rotation, TCP, and finger-pad centers
        grip_pos_w = robot.data.body_link_pos_w.torch[0, ee_idx].cpu().numpy()
        grip_quat_w = robot.data.body_link_quat_w.torch[0, ee_idx]  # (x,y,z,w) in Isaac Lab 3
        R_w_g = matrix_from_quat(grip_quat_w).cpu().numpy()  # world_from_gripper

        tcp_w = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        cube_w = cube.data.root_pos_w.torch[0].cpu().numpy()
        cube_R_w = matrix_from_quat(cube.data.root_quat_w.torch[0]).cpu().numpy()
        pads_w = (
            robot.data.body_link_pos_w.torch[0, fingers]
            + quat_apply(robot.data.body_link_quat_w.torch[0, fingers], offsets_t)
        ).cpu().numpy()

        def to_gripper(p_w):
            return (R_w_g.T @ (p_w - grip_pos_w)).tolist()

        meta[cond] = {
            "gripper_pos_w_m": grip_pos_w.tolist(),
            "R_world_from_gripper": R_w_g.tolist(),
            "tcp_in_gripper_m": to_gripper(tcp_w),
            "cube_center_in_gripper_m": to_gripper(cube_w),
            "cube_R_in_gripper": (R_w_g.T @ cube_R_w).tolist(),
            "left_finger_pad_in_gripper_m": to_gripper(pads_w[0]),
            "right_finger_pad_in_gripper_m": to_gripper(pads_w[1]),
            "tcp_w_mm": (tcp_w * 1000.0).tolist(),
            "cube_w_mm": (cube_w * 1000.0).tolist(),
            "tcp_minus_cube_xy_mm": float(np.linalg.norm((tcp_w[:2] - cube_w[:2]) * 1000.0)),
        }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **bundle)
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved static q_grasp bundle -> {out_npz} and {out_json}", flush=True)


def pixel_diff_stats(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16))
    return {
        "l1_mean": round(float(diff.mean()), 6),
        "linf": int(diff.max()),
        "pct_nonzero_pixels": round(float((diff.max(axis=-1) > 0).mean() * 100.0), 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--rl-checkpoint", type=Path, default=UNIFIED_DIR / "init_actor_control.pt")
    ap.add_argument("--mode", choices=("default", "deterministic"), default="default")
    ap.add_argument("--poses", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--save-static-grasp", action="store_true")
    add_launcher_args(ap)
    args = ap.parse_args()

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
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = (MAX_STEPS + 5) / 30.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    cfg.scene.robot.spawn.activate_contact_sensors = True
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            history_length=4,
        ))

    trace_dir = AUDIT_DIR / "rtx_traces" / args.mode
    report = {
        "mode": args.mode,
        "kit_args": getattr(args, "kit_args", ""),
        "checkpoint": str(args.rl_checkpoint),
        "repeats": args.repeats,
        "poses": {},
    }

    with launch_simulation(cfg, args):
        import carb.settings
        from pxr import Usd, UsdGeom

        settings = carb.settings.get_settings()
        rtx_snapshot = {
            k: settings.get(k)
            for k in (
                "/rtx/rendermode",
                "/rtx/post/aa/op",
                "/rtx/post/dlss/execMode",
                "/rtx/pathtracing/spp",
                "/rtx/pathtracing/totalSpp",
                "/rtx/pathtracing/optixDenoiser/enabled",
                "/rtx/pathtracing/useFixedSeed",
                "/rtx/reflections/enabled",
                "/rtx/indirectDiffuse/enabled",
                "/rtx/ambientOcclusion/enabled",
                "/rtx/directLighting/sampledLighting/enabled",
            )
        }
        report["rtx_settings_snapshot"] = rtx_snapshot
        print(f"[{args.mode}] RTX settings: {json.dumps(rtx_snapshot)}", flush=True)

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

        if args.save_static_grasp:
            capture_static_grasp_bundle(
                u,
                offsets,
                AUDIT_DIR / "static_q_grasp_frames.npz",
                AUDIT_DIR / "static_q_grasp_kinematics.json",
            )

        worker = start_worker(
            args.lerobot_python,
            args.rl_checkpoint,
            masked_jaw=True,
            domain_flag=None,
            worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
        )
        try:
            # Warm-up reset+render before timed repeats
            dx0, dy0, dyaw0 = HELDOUT_POSES[args.poses[0]]
            _ = run_trial_with_tick0(u, worker, offsets, dx0, dy0, dyaw0, trace_dir / "warmup.npy")

            tick_keys = [
                "geometric_entry_tick",
                "first_close_request_tick",
                "first_finger_force_tick",
                "first_both_fingers_force_tick",
                "first_lift_20mm_tick",
            ]

            for pidx in args.poses:
                dx, dy, dyaw = HELDOUT_POSES[pidx]
                scores, traces, t0_imgs = [], [], []
                for rep in range(args.repeats):
                    tpath = trace_dir / f"pose-{pidx:02d}-rep{rep}.npy"
                    sc, tr, imgs0 = run_trial_with_tick0(u, worker, offsets, dx, dy, dyaw, tpath)
                    scores.append(sc)
                    traces.append(tr)
                    t0_imgs.append(imgs0)
                    print(
                        f"  [{args.mode} pose {pidx:02d} rep {rep}] len={len(tr)} "
                        f"entry={sc['geometric_entry_tick']} cmd={sc['first_close_request_tick']} "
                        f"bothF={sc['first_both_fingers_force_tick']} lift={sc['first_lift_20mm_tick']} "
                        f"settled={sc['settled_1s_in_bowl']} pass={sc['strict_gate_a_pass']}",
                        flush=True,
                    )

                # Pairwise tick-0 pixel diffs and trajectory drifts
                pix_pairs = {"top_cam": [], "gripper_cam": []}
                traj_pairs = []
                for i, j in combinations(range(args.repeats), 2):
                    for cam in ("top_cam", "gripper_cam"):
                        st = pixel_diff_stats(t0_imgs[i][cam], t0_imgs[j][cam])
                        st["pair"] = f"{i}-{j}"
                        pix_pairs[cam].append(st)
                    n_min = min(len(traces[i]), len(traces[j]))
                    cube_drift = float(np.linalg.norm(traces[i][:n_min, 8:11] - traces[j][:n_min, 8:11], axis=-1).max() * 1000.0)
                    tcp_drift = float(np.linalg.norm(traces[i][:n_min, 11:14] - traces[j][:n_min, 11:14], axis=-1).max() * 1000.0)
                    jaw_drift = float(np.abs(traces[i][:n_min, 1] - traces[j][:n_min, 1]).max())
                    traj_pairs.append({
                        "pair": f"{i}-{j}",
                        "len_diff_ticks": int(abs(len(traces[i]) - len(traces[j]))),
                        "max_tcp_drift_mm": round(tcp_drift, 6),
                        "max_cube_drift_mm": round(cube_drift, 6),
                        "max_jaw_cmd_drift": round(jaw_drift, 6),
                    })

                event_summary = {}
                for k in tick_keys:
                    vals = [s.get(k) for s in scores]
                    non_none = [v for v in vals if v is not None]
                    spread = (max(non_none) - min(non_none)) if len(non_none) == len(vals) else None
                    event_summary[k] = {"values": vals, "spread_ticks": spread}

                n_pass = sum(1 for s in scores if s["strict_gate_a_pass"])
                report["poses"][f"pose_{pidx:02d}"] = {
                    "pose_dx_dy_dyaw": [dx, dy, dyaw],
                    "pass_count": n_pass,
                    "pass_rate": round(n_pass / args.repeats, 4),
                    "lengths": [len(t) for t in traces],
                    "tick0_pixel_diffs": {
                        cam: {
                            "pairs": pix_pairs[cam],
                            "max_l1_mean": max(p["l1_mean"] for p in pix_pairs[cam]),
                            "max_linf": max(p["linf"] for p in pix_pairs[cam]),
                            "max_pct_nonzero_pixels": max(p["pct_nonzero_pixels"] for p in pix_pairs[cam]),
                        }
                        for cam in ("top_cam", "gripper_cam")
                    },
                    "trajectory_pairs": traj_pairs,
                    "max_tcp_drift_mm": max(p["max_tcp_drift_mm"] for p in traj_pairs),
                    "max_cube_drift_mm": max(p["max_cube_drift_mm"] for p in traj_pairs),
                    "event_ticks": event_summary,
                    "per_repeat_scores": scores,
                }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote RTX repeatability report -> {args.output}", flush=True)
        finally:
            worker.stdin.close()
            worker.wait(timeout=15)
            env.close()


if __name__ == "__main__":
    main()
