"""Audit 1 (v2): RTX render-noise & repeatability floor with renderer-vs-physics isolation.

Measures:
  1. Exact tick-0 pixel L1 / Linf / % nonzero diffs on top_cam and gripper_cam across 3 back-to-back
     resets (after 1 warm-up) of pose 00 and pose 07 (init_actor_control.pt), plus 3x closed-loop
     variance (event ticks, max pairwise TCP/cube drift in mm, pass rate).
  2. Live post-launch carb.settings readback under both default and deterministic RTX flags,
     explicitly testing programmatic post-init carb.settings overrides when launch_simulation
     overwrites CLI --kit_args.
  3. Open-loop frozen-RGB replay control into the policy worker + PhysX (3x back-to-back resets
     fed the exact recorded RGB sequence from repeat 0) to prove policy/physics drift is 0.000 mm
     and isolate 100% of closed-loop variance to RTX rendering.
  4. Optional --capture-approach: captures closed-loop approach kinematics + gripper_cam frames
     (t = 0..close_cmd+5) on pose 00 with v5-s43-final for Audit 2's approach-trajectory 3D ROI check.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, query_worker, start_worker
from independent_scorer import score_raw_trace
from audit_v2_common import V5_S43_FINAL, build_sha256_manifest

RTX_KEYS = (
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

DETERMINISTIC_OVERRIDES = {
    "/rtx/rendermode": "RayTracedLighting",
    "/rtx/post/aa/op": 0,
    "/rtx/post/dlss/execMode": 0,
    "/rtx/pathtracing/spp": 1,
    "/rtx/pathtracing/totalSpp": 1,
    "/rtx/pathtracing/optixDenoiser/enabled": False,
    "/rtx/pathtracing/useFixedSeed": True,
    "/rtx/reflections/enabled": False,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
    "/rtx/directLighting/sampledLighting/enabled": False,
}


def snapshot_rtx_settings(settings) -> dict:
    return {k: settings.get(k) for k in RTX_KEYS}


def pixel_diff_stats(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16))
    return {
        "l1_mean": round(float(diff.mean()), 6),
        "linf": int(diff.max()),
        "pct_nonzero_pixels": round(float((diff.max(axis=-1) > 0).mean() * 100.0), 4),
    }


def run_trial(
    env,
    worker,
    offsets,
    dx_m: float,
    dy_m: float,
    dyaw_deg: float,
    trace_path: Path,
    record_replan_imgs: bool = False,
    frozen_replan_imgs: dict | None = None,
):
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
    recorded_imgs = {} if record_replan_imgs else None
    trace = []
    settled = 0
    action_chunk = None
    for step in range(MAX_STEPS):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            if frozen_replan_imgs is not None:
                # Use exact frozen RGB frames from recorded sequence (fallback to last if longer)
                use_step = step if step in frozen_replan_imgs else max(frozen_replan_imgs.keys())
                images = frozen_replan_imgs[use_step]
            else:
                images = rgb_views(env)
                if step == 0:
                    tick0_imgs = {k: v.copy() for k, v in images.items()}
                if record_replan_imgs:
                    recorded_imgs[step] = {k: v.copy() for k, v in images.items()}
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
    return sc, trace_arr, tick0_imgs, recorded_imgs


def capture_approach_trajectory(env, worker, offsets, dx_m: float, dy_m: float, dyaw_deg: float, out_json: Path, out_npz: Path):
    """Capture per-tick 3D kinematics (t = 0..close_cmd+5) on pose 00 for Audit 2 approach ROI projection."""
    from isaaclab.utils.math import matrix_from_quat, quat_apply
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.reset_render import settle_render_after_reset

    env.reset()
    env._sim_step_counter = 0
    robot, cube = env.scene["robot"], env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_idx = int(ee_ids[0])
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

    ticks = []
    wrist_frames = []
    action_chunk = None
    first_close_tick = None
    for step in range(80):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            action_chunk = query_worker(worker, step, state, images)
        command = action_chunk[step % REPLAN]
        if first_close_tick is None and float(command[7]) > 0.1:
            first_close_tick = step

        grip_pos_w = robot.data.body_link_pos_w.torch[0, ee_idx].cpu().numpy()
        R_w_g = matrix_from_quat(robot.data.body_link_quat_w.torch[0, ee_idx]).cpu().numpy()
        tcp_w = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        cube_w = cube.data.root_pos_w.torch[0].cpu().numpy()
        cube_R_w = matrix_from_quat(cube.data.root_quat_w.torch[0]).cpu().numpy()
        pads_w = (
            robot.data.body_link_pos_w.torch[0, fingers]
            + quat_apply(robot.data.body_link_quat_w.torch[0, fingers], offsets_t)
        ).cpu().numpy()
        closure = float(((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1).item())

        def to_g(p):
            return (R_w_g.T @ (p - grip_pos_w)).tolist()

        ticks.append({
            "tick": int(step),
            "jaw_cmd": round(float(command[7]), 5),
            "jaw_meas": round(closure, 5),
            "tcp_z_mm": round(float(tcp_w[2] * 1000.0), 3),
            "tcp_to_cube_xy_mm": round(float(np.linalg.norm((tcp_w[:2] - cube_w[:2]) * 1000.0)), 3),
            "cube_center_in_gripper_m": to_g(cube_w),
            "cube_R_in_gripper": (R_w_g.T @ cube_R_w).tolist(),
            "left_finger_pad_in_gripper_m": to_g(pads_w[0]),
            "right_finger_pad_in_gripper_m": to_g(pads_w[1]),
            "tcp_in_gripper_m": to_g(tcp_w),
        })
        if step % REPLAN == 0 or (first_close_tick is not None and step == first_close_tick):
            env.sim.render()
            wrist_frames.append((step, rgb_views(env)["gripper_cam"].copy()))

        if first_close_tick is not None and step >= first_close_tick + 5:
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            break

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "pose_dx_dy_dyaw": [dx_m, dy_m, dyaw_deg],
                "first_close_cmd_tick": first_close_tick,
                "ticks": ticks,
                "sha256_manifest": build_sha256_manifest(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        out_npz,
        ticks=np.array([t for t, _ in wrist_frames], dtype=np.int32),
        gripper_cam=np.stack([im for _, im in wrist_frames], axis=0),
    )
    print(f"Captured approach trajectory (ticks=0..{ticks[-1]['tick']}, close_cmd={first_close_tick}) -> {out_json}", flush=True)


def summarize_repeats(scores, traces, t0_imgs, repeats: int):
    tick_keys = [
        "geometric_entry_tick",
        "first_close_request_tick",
        "first_finger_force_tick",
        "first_both_fingers_force_tick",
        "first_lift_20mm_tick",
    ]
    pix_pairs = {"top_cam": [], "gripper_cam": []}
    traj_pairs = []
    for i, j in combinations(range(repeats), 2):
        if t0_imgs is not None:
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
    out = {
        "pass_count": n_pass,
        "pass_rate": round(n_pass / repeats, 4),
        "lengths": [len(t) for t in traces],
        "trajectory_pairs": traj_pairs,
        "max_tcp_drift_mm": max(p["max_tcp_drift_mm"] for p in traj_pairs),
        "max_cube_drift_mm": max(p["max_cube_drift_mm"] for p in traj_pairs),
        "max_jaw_cmd_drift": max(p["max_jaw_cmd_drift"] for p in traj_pairs),
        "event_ticks": event_summary,
        "per_repeat_scores": scores,
    }
    if t0_imgs is not None:
        out["tick0_pixel_diffs"] = {
            cam: {
                "pairs": pix_pairs[cam],
                "max_l1_mean": max(p["l1_mean"] for p in pix_pairs[cam]),
                "max_linf": max(p["linf"] for p in pix_pairs[cam]),
                "max_pct_nonzero_pixels": max(p["pct_nonzero_pixels"] for p in pix_pairs[cam]),
            }
            for cam in ("top_cam", "gripper_cam")
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--rl-checkpoint", type=Path, default=UNIFIED_DIR / "init_actor_control.pt")
    ap.add_argument("--mode", choices=("default", "deterministic_post_init"), default="default")
    ap.add_argument("--poses", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--run-frozen-rgb-control", action="store_true")
    ap.add_argument("--capture-approach", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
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

    trace_dir = AUDIT_DIR / "v2_rtx_traces" / args.mode
    report = {
        "mode": args.mode,
        "kit_args": getattr(args, "kit_args", ""),
        "checkpoint": str(args.rl_checkpoint),
        "repeats": args.repeats,
        "sha256_manifest": build_sha256_manifest(),
        "rtx_settings": {},
        "poses": {},
        "frozen_rgb_replay_control": {},
    }

    with launch_simulation(cfg, args):
        import carb.settings
        from pxr import Usd, UsdGeom

        settings = carb.settings.get_settings()
        snap_before = snapshot_rtx_settings(settings)
        report["rtx_settings"]["post_launch_before_override"] = snap_before
        print(f"[{args.mode}] post-launch carb.settings: {json.dumps(snap_before)}", flush=True)

        if args.mode == "deterministic_post_init":
            overwritten_by_launch = {
                k: {"expected": v, "actual": snap_before.get(k)}
                for k, v in DETERMINISTIC_OVERRIDES.items()
                if snap_before.get(k) != v
            }
            report["rtx_settings"]["overwritten_by_launch_simulation"] = overwritten_by_launch
            for k, v in DETERMINISTIC_OVERRIDES.items():
                settings.set(k, v)
            snap_after_set = snapshot_rtx_settings(settings)
            report["rtx_settings"]["post_override_before_env_make"] = snap_after_set
            print(f"[{args.mode}] post-override carb.settings (before env): {json.dumps(snap_after_set)}", flush=True)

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

        if args.mode == "deterministic_post_init":
            # Re-apply after env creation & render to test if Viewport/Renderer re-overwrites them
            for k, v in DETERMINISTIC_OVERRIDES.items():
                settings.set(k, v)
            u.reset()
            u.sim.render()
            snap_after_render = snapshot_rtx_settings(settings)
            report["rtx_settings"]["post_override_after_render"] = snap_after_render
            print(f"[{args.mode}] post-override carb.settings (after render): {json.dumps(snap_after_render)}", flush=True)

        worker = start_worker(
            args.lerobot_python,
            args.rl_checkpoint,
            masked_jaw=True,
            domain_flag=None,
            worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
        )
        try:
            # 1 warm-up reset+render before timed repeats
            dx0, dy0, dyaw0 = HELDOUT_POSES[args.poses[0]]
            _ = run_trial(u, worker, offsets, dx0, dy0, dyaw0, trace_dir / "warmup.npy")

            for pidx in args.poses:
                dx, dy, dyaw = HELDOUT_POSES[pidx]
                scores, traces, t0_imgs = [], [], []
                recorded_seq = None
                for rep in range(args.repeats):
                    tpath = trace_dir / f"pose-{pidx:02d}-rep{rep}.npy"
                    sc, tr, imgs0, rec = run_trial(
                        u, worker, offsets, dx, dy, dyaw, tpath,
                        record_replan_imgs=(args.run_frozen_rgb_control and rep == 0),
                    )
                    if rep == 0 and rec is not None:
                        recorded_seq = rec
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

                p_rep = summarize_repeats(scores, traces, t0_imgs, args.repeats)
                p_rep["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                report["poses"][f"pose_{pidx:02d}"] = p_rep

                if args.run_frozen_rgb_control and recorded_seq is not None:
                    f_scores, f_traces = [], []
                    for rep in range(args.repeats):
                        tpath = trace_dir / f"pose-{pidx:02d}-frozen-rep{rep}.npy"
                        sc, tr, _, _ = run_trial(
                            u, worker, offsets, dx, dy, dyaw, tpath,
                            frozen_replan_imgs=recorded_seq,
                        )
                        f_scores.append(sc)
                        f_traces.append(tr)
                    f_rep = summarize_repeats(f_scores, f_traces, None, args.repeats)
                    f_rep["n_frozen_replan_frames"] = len(recorded_seq)
                    f_rep["exact_zero_drift"] = bool(
                        f_rep["max_tcp_drift_mm"] == 0.0 and f_rep["max_cube_drift_mm"] == 0.0
                    )
                    report["frozen_rgb_replay_control"][f"pose_{pidx:02d}"] = f_rep
                    print(
                        f"  [FROZEN-RGB pose {pidx:02d}] pass={f_rep['pass_count']}/{args.repeats} "
                        f"max_tcp_drift={f_rep['max_tcp_drift_mm']:.6f}mm "
                        f"max_cube_drift={f_rep['max_cube_drift_mm']:.6f}mm "
                        f"max_jaw_drift={f_rep['max_jaw_cmd_drift']:.6f}",
                        flush=True,
                    )
        finally:
            worker.stdin.close()
            worker.wait(timeout=15)

        if args.capture_approach:
            v5_worker = start_worker(
                args.lerobot_python,
                V5_S43_FINAL,
                masked_jaw=True,
                domain_flag=None,
                worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
            )
            try:
                dx0, dy0, dyaw0 = HELDOUT_POSES[0]
                capture_approach_trajectory(
                    u,
                    v5_worker,
                    offsets,
                    dx0,
                    dy0,
                    dyaw0,
                    AUDIT_DIR / "v2_approach_pose00_kinematics.json",
                    AUDIT_DIR / "v2_approach_pose00_frames.npz",
                )
            finally:
                v5_worker.stdin.close()
                v5_worker.wait(timeout=15)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote Audit 1 v2 report -> {args.output}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
