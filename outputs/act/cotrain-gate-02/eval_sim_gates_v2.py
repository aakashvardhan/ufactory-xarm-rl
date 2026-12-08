"""Stage 2b Isaac Lab independent gates for ACT checkpoints (with tick-0 Fabric->RTX render sync fix).

Fixes the tick-0 stale-render bug diagnosed in render_sync_diag.json by calling
xarm_twin.reset_render.settle_render_after_reset(env) after placing the cube at the
held-out pose (matching xarm_twin.act_sim.Capture.begin).

Tests two independent gates per checkpoint:
  (a) Held-out randomized-pose closed-loop pick-and-place (10 poses in ±5 cm XY / ±30° yaw):
      Saves raw 20-column trace.npy per trial and scores independently via
      outputs/act/grasp-root-cause-01/independent_scorer.py:
        - entry < close_cmd (close_follows_entry)
        - force < lift (force_before_lift)
        - settled_1s_in_bowl == True
  (b) Empty-table negative control at Z = 17.2 mm (exact p2_cube_absent joint angles, jaw=0.0):
      Moves cube off the table (out of both camera FOVs), renders both cameras, and checks
      pred_jaw < 0.05 (plus cube-present positive control >= 0.20 at Z = 17.2 mm).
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

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(JAW_EXP))
sys.path.insert(0, str(GRASP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation

HELDOUT_POSES = [
    (0.000, 0.000, 0.0),
    (+0.035, 0.000, 0.0),
    (-0.035, 0.000, 0.0),
    (0.000, +0.035, 0.0),
    (0.000, -0.035, 0.0),
    (+0.040, +0.030, +20.0),
    (-0.040, -0.030, -20.0),
    (+0.030, -0.040, -25.0),
    (-0.030, +0.040, +25.0),
    (+0.045, -0.020, +15.0),
]

REPLAN = 10
MAX_STEPS = 30 * 14
FINGERS = ("left_finger", "right_finger")


def start_worker(lerobot_python: Path, checkpoint: Path, masked_jaw: bool, domain_flag, worker_script: Path | None = None):
    script = worker_script if worker_script is not None else (GATE1_DIR / "policy_worker_gate.py")
    cmd = [str(lerobot_python), str(script), str(checkpoint)]
    if masked_jaw:
        cmd.append("--masked-jaw")
    if domain_flag is not None:
        cmd.extend(["--domain-flag", str(domain_flag)])
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def query_worker(worker, step: int, state8: np.ndarray, images: dict) -> np.ndarray:
    from xarm_twin.act_data import CAMERAS
    worker.stdin.write(step.to_bytes(4, "little", signed=True))
    worker.stdin.write(state8.astype("<f4").tobytes())
    for cam in CAMERAS:
        worker.stdin.write(np.ascontiguousarray(images[cam], dtype=np.uint8).tobytes())
    worker.stdin.flush()
    buf = worker.stdout.read(REPLAN * 8 * 4)
    if len(buf) != REPLAN * 8 * 4:
        raise RuntimeError(f"Policy worker returned {len(buf)} bytes, expected {REPLAN * 8 * 4}")
    return np.frombuffer(buf, dtype="<f4").reshape(REPLAN, 8).copy()


def set_joints_and_render(env, robot, joint_ids, q8_rad_jaw: np.ndarray):
    from xarm_twin.act_sim import absolute_action
    hold = robot.data.default_joint_pos.torch.clone()
    hold[:, joint_ids] = absolute_action(q8_rad_jaw, env.device)
    robot.write_joint_position_to_sim_index(position=hold)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hold))
    robot.actuators.target_command.set_position_index(value=hold)
    env.scene.write_data_to_sim()
    for _ in range(15):
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)


def run_empty_table_gate(env, worker, q_grasp_rad: np.ndarray):
    from xarm_twin.act_sim import SIM_JOINTS, normalized_state, rgb_views

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    q8 = np.concatenate([q_grasp_rad, [0.0]]).astype(np.float32)

    out = {}
    for cond in ("cube_present", "empty_table"):
        env.reset()
        default_cube_pose = cube.data.default_root_pose.torch.clone()
        far_pose = default_cube_pose.clone()
        far_pose[:, 0] = 5.0
        far_pose[:, 1] = 5.0
        far_pose[:, 2] = -1.0
        cube.write_root_pose_to_sim_index(root_pose=far_pose)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
        # First move arm to q_grasp_rad with cube out of the way to read exact sim TCP XY
        set_joints_and_render(env, robot, joints, q8)
        if cond == "cube_present":
            tcp_ref = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].clone()
            centered_pose = default_cube_pose.clone()
            centered_pose[:, 0] = tcp_ref[0]
            centered_pose[:, 1] = tcp_ref[1]
            # Keep default resting Z on table and identity yaw
            cube.write_root_pose_to_sim_index(root_pose=centered_pose)
            cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
            set_joints_and_render(env, robot, joints, q8)

        tcp_after = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        cube_after = cube.data.root_pos_w.torch[0].cpu().numpy()
        xy_err_mm = float(np.linalg.norm((tcp_after[:2] - cube_after[:2]) * 1000.0))
        if cond == "cube_present" and xy_err_mm >= 1.0:
            raise RuntimeError(
                f"Gate (b) cube_present geometry check failed: |tcp_xy - cube_xy| = {xy_err_mm:.3f} mm >= 1.0 mm "
                f"(tcp={tcp_after*1000}, cube={cube_after*1000})"
            )

        state = normalized_state(robot.data.joint_pos.torch[0, joints])
        state[7] = 0.0
        imgs = rgb_views(env)
        chunk = query_worker(worker, 0, state, imgs)
        jaw_mean = float(chunk[:, 7].mean())
        jaw_max = float(chunk[:, 7].max())
        out[cond] = {
            "pred_jaw_mean": round(jaw_mean, 4),
            "pred_jaw_max": round(jaw_max, 4),
            "pass_lt_005": bool(jaw_mean < 0.05),
            "pass_ge_020": bool(jaw_mean >= 0.20),
            "tcp_after_mm": [round(float(x) * 1000.0, 2) for x in tcp_after],
            "cube_after_mm": [round(float(x) * 1000.0, 2) for x in cube_after],
            "tcp_minus_cube_xy_mm": round(xy_err_mm, 3),
        }
    return out


def run_closed_loop_trial(env, worker, offsets, dx_m: float, dy_m: float, dyaw_deg: float, trace_path: Path):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.reset_render import settle_render_after_reset
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH
    from independent_scorer import score_raw_trace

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
    # Tick-0 render sync fix: run one held physics step so Fabric->RTX updates cube & wrist camera poses
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    trace = []
    settled = 0
    action_chunk = None
    for step in range(MAX_STEPS):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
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
    return score_raw_trace(trace_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="Format: name=path[|masked][|dom0|dom1]")
    ap.add_argument("--n-poses", type=int, default=10)
    ap.add_argument("--fresh-poses", type=int, default=0,
                    help="If > 0, evaluate on N fresh deterministic poses sampled in ±5 cm XY / ±30 deg yaw instead of HELDOUT_POSES.")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--worker-script", type=Path, default=None,
                    help="Optional custom policy worker script (defaults to policy_worker_gate.py).")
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
    cfg.episode_length_s = (MAX_STEPS + 5) / 30.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    cfg.scene.robot.spawn.activate_contact_sensors = True
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            history_length=4,
        ))

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)

    specs = []
    for raw in args.checkpoint:
        name, rest = raw.split("=", 1)
        parts = rest.split("|")
        ckpt = Path(parts[0])
        masked = "masked" in parts[1:]
        dom = 0.0 if "dom0" in parts[1:] else (1.0 if "dom1" in parts[1:] else None)
        specs.append((name, ckpt, masked, dom))

    if args.fresh_poses > 0:
        rng = np.random.default_rng(args.fresh_seed)
        poses = [
            (
                round(float(rng.uniform(-0.05, 0.05)), 4),
                round(float(rng.uniform(-0.05, 0.05)), 4),
                round(float(rng.uniform(-30.0, 30.0)), 2),
            )
            for _ in range(args.fresh_poses)
        ]
    else:
        poses = HELDOUT_POSES[: args.n_poses]
    results = {
        "heldout_poses": poses,
        "fresh_poses_seed": args.fresh_seed if args.fresh_poses > 0 else None,
        "tick0_render_sync_fix": True,
        "gate_b_centered_under_tcp": True,
        "models": {},
    }
    trace_root = args.output.parent / ("sim_gate_traces_fresh" if args.fresh_poses > 0 else "sim_gate_traces")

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
            for name, ckpt, masked, dom in specs:
                print(f"\n=== Sim Gates v2: {name} (masked={masked}, dom={dom}) ===", flush=True)
                worker = start_worker(args.lerobot_python, ckpt, masked, dom, worker_script=args.worker_script)
                try:
                    empty_res = run_empty_table_gate(u, worker, q_grasp_rad)
                    print(f"  [Gate B Empty-Table Z=17.2mm] {empty_res}", flush=True)
                    trials = []
                    for idx, (dx, dy, dyaw) in enumerate(poses):
                        tpath = trace_root / name / f"pose-{idx:02d}.npy"
                        sc = run_closed_loop_trial(u, worker, offsets, dx, dy, dyaw, tpath)
                        sc["pose_idx"] = idx
                        sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                        sc["trace_path"] = str(tpath)
                        trials.append(sc)
                        print(
                            f"  [Gate A pose {idx:02d} ({dx*100:+.1f},{dy*100:+.1f}cm,{dyaw:+.0f}deg)] "
                            f"entry={sc['geometric_entry_tick']} cmd={sc['first_close_request_tick']} "
                            f"force={sc['first_finger_force_tick']} lift={sc['first_lift_20mm_tick']} "
                            f"settled={sc['settled_1s_in_bowl']} gate_pass={sc['proposed_grasp_timing_gate_pass']}",
                            flush=True,
                        )
                    n_settled = sum(1 for t in trials if t["settled_1s_in_bowl"])
                    n_gate = sum(1 for t in trials if t["proposed_grasp_timing_gate_pass"] and t["settled_1s_in_bowl"])
                    results["models"][name] = {
                        "checkpoint": str(ckpt),
                        "masked_jaw": masked,
                        "domain_flag": dom,
                        "gate_b_empty_table": empty_res,
                        "gate_a_summary": {
                            "n_poses": len(trials),
                            "settled_in_bowl": n_settled,
                            "full_gate_pass": n_gate,
                            "close_follows_entry": sum(1 for t in trials if t["close_follows_entry"]),
                            "force_before_lift": sum(1 for t in trials if t["force_before_lift"]),
                        },
                        "gate_a_trials": trials,
                    }
                finally:
                    worker.stdin.close()
                    worker.wait(timeout=15)
        finally:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote Stage 2b sim gate results -> {args.output}", flush=True)
            env.close()


if __name__ == "__main__":
    main()
