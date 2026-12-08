"""Stage 3c Step 1: Harvest raw uncompressed (100, 480, 640, 3) uint8 RGB frames + joint_pos +
TCP XYZ + 3D cube_between_fingers labels from Isaac Lab 3 closed-loop cl100 empty-table and
cube-present rollouts (Z = 168 -> 17 mm), plus a height-matched empty-table Z-ladder.

Strictly offline/sim. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
Read-only on v5_s43_stage3b_actor.pt (asserts pinned SHA-256 prefix 76a11daaaf3debfb).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, REPLAN, query_worker, set_joints_and_render, start_worker
from audit_v2_common import sha256_file
from analyze_shadow_audit import fk_tcp_mm

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"


def compute_finger_pad_offsets(robot_path: Path) -> list[tuple[float, float, float]]:
    """Compute exact finger pad offsets in finger link frames (matching eval_sim_gates_v2)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(robot_path))
    bbox = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
    return [
        tuple(
            bbox.ComputeUntransformedBound(
                stage.GetPrimAtPath(f"/UF_ROBOT/gripper/{fname}")
            ).ComputeAlignedRange().GetMidpoint()
        )
        for fname in FINGERS
    ]


def solve_start_xy_shift(env, robot, joints, q_start_7: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """6-DoF DLS IK shifting initial TCP XY by (dx_m, dy_m) while holding Z and orientation."""
    if abs(dx_m) < 1e-6 and abs(dy_m) < 1e-6:
        return q_start_7.astype(np.float32)

    from xarm_twin.act_sim import absolute_action
    from isaaclab.utils.math import matrix_from_quat

    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_idx = int(ee_ids[0])
    q7 = q_start_7.astype(np.float64).copy()

    def eval_pose(q_arr: np.ndarray):
        q8 = np.concatenate([q_arr, [0.0]]).astype(np.float32)
        hold = robot.data.default_joint_pos.torch.clone()
        hold[:, joints] = absolute_action(q8, env.device)
        robot.write_joint_position_to_sim_index(position=hold)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hold))
        robot.actuators.target_command.set_position_index(value=hold)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        tcp = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy().astype(np.float64)
        quat_wxyz = robot.data.body_quat_w.torch[0, ee_idx].unsqueeze(0)
        rot_m = matrix_from_quat(quat_wxyz)[0].cpu().numpy().astype(np.float64)
        return tcp, rot_m

    def rot_err_vec(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
        R_err = R_tgt @ R_cur.T
        return 0.5 * np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=np.float64,
        )

    tcp_init, R_init = eval_pose(q7)
    target_tcp = tcp_init.copy()
    target_tcp[0] += dx_m
    target_tcp[1] += dy_m

    for _ in range(8):
        tcp0, R0 = eval_pose(q7)
        e_pos = target_tcp - tcp0
        e_rot = rot_err_vec(R0, R_init)
        if np.linalg.norm(e_pos) < 0.0005 and np.linalg.norm(e_rot) < 0.005:
            break
        err6 = np.concatenate([e_pos, 0.25 * e_rot])
        eps = 0.005
        jac = np.zeros((6, 7), dtype=np.float64)
        for j in range(7):
            qp = q7.copy()
            qp[j] += eps
            tp, Rp = eval_pose(qp)
            jac[:3, j] = (tp - tcp0) / eps
            jac[3:, j] = 0.25 * rot_err_vec(R0, Rp) / eps
        dq = jac.T @ np.linalg.inv(jac @ jac.T + (0.015 ** 2) * np.eye(6)) @ err6
        q7 = q7 + np.clip(dq, -0.15, 0.15)
    return q7.astype(np.float32)


def harvest_rollout(
    env,
    worker,
    offsets,
    *,
    name: str,
    empty_table: bool,
    force_open_jaw: bool,
    start_q7_override: np.ndarray | None,
    cube_dx_m: float,
    cube_dy_m: float,
    cube_dyaw_deg: float,
    out_npz: Path,
    save_top_cam: bool = False,
    n_ticks: int = 100,
) -> dict:
    from isaaclab.utils.math import matrix_from_quat, quat_apply
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.reset_render import settle_render_after_reset

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    env.reset()
    env._sim_step_counter = 0
    default_cube = cube.data.default_root_pose.torch.clone()
    zero_vel = torch.zeros((1, 6), device=env.device)

    if start_q7_override is not None:
        q8_init = np.concatenate([start_q7_override, [0.0]]).astype(np.float32)
        hold = robot.data.default_joint_pos.torch.clone()
        hold[:, joints] = absolute_action(q8_init, env.device)
        robot.write_joint_position_to_sim_index(position=hold)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hold))
        robot.actuators.target_command.set_position_index(value=hold)

    if empty_table:
        far = default_cube.clone()
        far[:, 0], far[:, 1], far[:, 2] = -5.0, -5.0, 5.0
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
    else:
        pose = default_cube.clone()
        pose[:, 0] = lab.CUBE_POS[0] + cube_dx_m
        pose[:, 1] = lab.CUBE_POS[1] + cube_dy_m
        pose[:, 2] = lab.CUBE_POS[2]
        theta = math.radians(cube_dyaw_deg)
        pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=env.device)
        cube.write_root_pose_to_sim_index(root_pose=pose)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)

    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    wrist_frames = []
    top_frames = [] if save_top_cam else None
    states = []
    tcp_w_list = []
    tcp_fk_mm_list = []
    cube_w_list = []
    between_list = []
    geom6_list = []
    jaw_cmd_list = []
    jaw_meas_list = []

    action_chunk = None
    for step in range(n_ticks):
        if empty_table:
            cube.write_root_pose_to_sim_index(root_pose=far)
            cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)

        coords = robot.data.joint_pos.torch[0, joints]
        state = normalized_state(coords)
        imgs = rgb_views(env)

        if step % REPLAN == 0:
            action_chunk = query_worker(worker, step, state, imgs)
        cmd = action_chunk[step % REPLAN].copy()
        if force_open_jaw:
            cmd[7] = 0.0

        # 3D finger-pad geometry (exact parity with eval_v2_paired_interleaved.py / independent_scorer.py)
        frame = env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[0, 0]
        obj = cube.data.root_pos_w.torch[0]
        pads = robot.data.body_link_pos_w.torch[0, fingers] + quat_apply(
            robot.data.body_link_quat_w.torch[0, fingers], offsets_t
        )
        axis = pads[1] - pads[0]
        span = torch.linalg.norm(axis)
        axis = axis / span.clamp_min(1e-6)
        across = torch.dot(obj - pads.mean(0), axis).abs()
        tool_z = matrix_from_quat(frame.target_quat_w.torch[0, 0])[:, 2]
        depth = tool_z - torch.dot(tool_z, axis) * axis
        depth = depth / torch.linalg.norm(depth).clamp_min(1e-6)
        side = torch.linalg.cross(axis, depth)
        directions = torch.stack([side, depth])
        offsets_from_tcp = (directions @ (obj - tcp)).abs()
        cube_axes = matrix_from_quat(cube.data.root_quat_w.torch[0])
        half_cube = (directions @ cube_axes).abs().sum(dim=1) * (lab.CUBE_EDGE / 2)
        reach = half_cube + torch.as_tensor([0.016, 0.006], device=env.device)
        between = bool((not empty_table) and bool((across < span / 2 + 0.001) & (offsets_from_tcp <= reach).all()))

        wrist_frames.append(imgs["gripper_cam"].copy())
        if save_top_cam:
            top_frames.append(imgs["top_cam"].copy())
        states.append(state.astype(np.float32))
        tcp_w_list.append(tcp.cpu().numpy().astype(np.float64))
        tcp_fk_mm_list.append(fk_tcp_mm(state[:7]))
        cube_w_list.append(obj.cpu().numpy().astype(np.float64))
        between_list.append(between)
        geom6_list.append(
            [
                float(across.item()),
                float((span / 2).item()),
                float(offsets_from_tcp[0].item()),
                float(offsets_from_tcp[1].item()),
                float(reach[0].item()),
                float(reach[1].item()),
            ]
        )
        jaw_cmd_list.append(float(cmd[7]))
        jaw_meas_list.append(float(state[7]))

        _, _, terminated, _, _ = env.step(absolute_action(cmd, env.device))
        if bool(terminated[0]):
            break

    wrist_arr = np.stack(wrist_frames, axis=0)  # (T, 480, 640, 3) uint8
    states_arr = np.stack(states, axis=0)
    tcp_w_arr = np.stack(tcp_w_list, axis=0)
    tcp_fk_arr = np.stack(tcp_fk_mm_list, axis=0)
    cube_w_arr = np.stack(cube_w_list, axis=0)
    between_arr = np.asarray(between_list, dtype=bool)
    geom6_arr = np.asarray(geom6_list, dtype=np.float64)
    jaw_cmd_arr = np.asarray(jaw_cmd_list, dtype=np.float64)
    jaw_meas_arr = np.asarray(jaw_meas_list, dtype=np.float64)

    payload = {
        "gripper_cam": wrist_arr,
        "state": states_arr,
        "tcp_w_m": tcp_w_arr,
        "tcp_base_fk_mm": tcp_fk_arr,
        "cube_w_m": cube_w_arr,
        "cube_between_fingers": between_arr,
        "geom6": geom6_arr,
        "jaw_cmd": jaw_cmd_arr,
        "jaw_meas": jaw_meas_arr,
        "empty_table": np.array(empty_table),
        "force_open_jaw": np.array(force_open_jaw),
    }
    if save_top_cam:
        payload["top_cam"] = np.stack(top_frames, axis=0)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    z_base_sim_mm = (tcp_w_arr[:, 2] - lab.ROBOT_Z) * 1000.0
    fk_z_err_mm = float(np.max(np.abs(tcp_fk_arr[:, 2] - z_base_sim_mm)))
    rec = {
        "name": name,
        "npz_path": str(out_npz.relative_to(ROOT)).replace("\\", "/"),
        "npz_sha256": sha256_file(out_npz),
        "shape": list(wrist_arr.shape),
        "dtype": str(wrist_arr.dtype),
        "empty_table": bool(empty_table),
        "force_open_jaw": bool(force_open_jaw),
        "ticks": int(len(wrist_arr)),
        "z_base_min_mm": round(float(z_base_sim_mm.min()), 2),
        "z_base_max_mm": round(float(z_base_sim_mm.max()), 2),
        "fk_vs_sim_z_max_abs_err_mm": round(fk_z_err_mm, 3),
        "between_count": int(between_arr.sum()),
        "first_between_tick": int(np.flatnonzero(between_arr)[0]) if between_arr.any() else None,
        "first_between_z_base_mm": (
            round(float(z_base_sim_mm[np.flatnonzero(between_arr)[0]]), 2) if between_arr.any() else None
        ),
        "max_jaw_cmd": round(float(jaw_cmd_arr.max()), 4),
        "max_jaw_meas": round(float(jaw_meas_arr.max()), 4),
    }
    print(
        f"  [{name}] ticks={rec['ticks']} Z=[{rec['z_base_max_mm']:.1f}->{rec['z_base_min_mm']:.1f}]mm "
        f"fk_err={rec['fk_vs_sim_z_max_abs_err_mm']:.2f}mm between={rec['between_count']} "
        f"(first_t={rec['first_between_tick']}@{rec['first_between_z_base_mm']}mm) "
        f"max_cmd={rec['max_jaw_cmd']:.4f}",
        flush=True,
    )
    return rec


def capture_empty_zladder(env, src_zladder_npz: Path, out_npz: Path) -> dict:
    """Render height-matched empty-table frames at exact joint angles of sim_zladder_frames.npz."""
    from xarm_twin.act_sim import SIM_JOINTS, normalized_state, rgb_views

    src = np.load(src_zladder_npz)
    src_states = src["state"]
    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    zero_vel = torch.zeros((1, 6), device=env.device)

    top_list, wrist_list, st_list, tcp_w_list = [], [], [], []
    for i in range(len(src_states)):
        env.reset()
        far = cube.data.default_root_pose.torch.clone()
        far[:, 0], far[:, 1], far[:, 2] = -5.0, -5.0, 5.0
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        q8 = src_states[i].astype(np.float32).copy()
        q8[7] = 0.0
        set_joints_and_render(env, robot, joints, q8)
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        env.scene.write_data_to_sim()
        for _ in range(2):
            env.sim.render()
            env.scene.update(env.step_dt)
        imgs = rgb_views(env)
        coords = robot.data.joint_pos.torch[0, joints]
        st = normalized_state(coords)
        st[7] = 0.0
        tcp_w = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy().astype(np.float64)
        top_list.append(imgs["top_cam"].copy())
        wrist_list.append(imgs["gripper_cam"].copy())
        st_list.append(st.astype(np.float32))
        tcp_w_list.append(tcp_w)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        top_cam=np.stack(top_list),
        gripper_cam=np.stack(wrist_list),
        state=np.stack(st_list),
        tcp_w_m=np.stack(tcp_w_list),
        z_base_target_mm=src["z_base_target_mm"],
        z_base_actual_mm=src["z_base_actual_mm"],
    )
    print(f"  [sim_zladder_empty] captured {len(wrist_list)} levels -> {out_npz.name}", flush=True)
    return {
        "npz_path": str(out_npz.relative_to(ROOT)).replace("\\", "/"),
        "npz_sha256": sha256_file(out_npz),
        "n_levels": int(len(wrist_list)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, default=STAGE3C_DIR / "stage3c_harvest_manifest.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    actual_sha = sha256_file(STAGE3B_CKPT)
    assert actual_sha.startswith(EXPECTED_CKPT_PREFIX), f"SHA mismatch: {actual_sha}"
    print(f"Verified read-only Stage 3b checkpoint SHA-256: {actual_sha}", flush=True)

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(
            encoding="utf-8"
        )
    )
    q_start_rad = np.deg2rad(start_deg).astype(np.float64)
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], q_start_rad.tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = 10.0
    # Render EVERY 30 Hz control tick so all 100 frames are fresh (no stale tick 1..9 frames!)
    cfg.sim.render_interval = cfg.decimation

    harvest_dir = STAGE3C_DIR / "harvest_r0"
    worker_script = UNIFIED_DIR / "rl_policy_worker_unified.py"
    zladder_src = STAGE3B_DIR / "sim_traces" / "zladder" / "sim_zladder_frames.npz"

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            offsets = compute_finger_pad_offsets(robot_path)
            robot = u.scene["robot"]
            joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

            # Precompute +/-4 cm XY-shifted start joint angles for empty-table coverage
            xy_starts = {
                "nom": None,
                "dx+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, +0.04, 0.0),
                "dx-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, -0.04, 0.0),
                "dy+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, +0.04),
                "dy-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, -0.04),
            }

            worker = start_worker(
                args.lerobot_python, STAGE3B_CKPT, masked_jaw=True, domain_flag=None, worker_script=worker_script
            )
            records = []
            try:
                # 1. Empty-table closed-loop rollouts
                print("\n=== Harvesting Empty-Table cl100 Rollouts ===", flush=True)
                records.append(
                    harvest_rollout(
                        u, worker, offsets,
                        name="empty_nom_s3b",
                        empty_table=True, force_open_jaw=False, start_q7_override=None,
                        cube_dx_m=0.0, cube_dy_m=0.0, cube_dyaw_deg=0.0,
                        out_npz=harvest_dir / "empty_nom_s3b.npz", save_top_cam=True,
                    )
                )
                for tag, q_ov in xy_starts.items():
                    records.append(
                        harvest_rollout(
                            u, worker, offsets,
                            name=f"empty_{tag}_open",
                            empty_table=True, force_open_jaw=True, start_q7_override=q_ov,
                            cube_dx_m=0.0, cube_dy_m=0.0, cube_dyaw_deg=0.0,
                            out_npz=harvest_dir / f"empty_{tag}_open.npz", save_top_cam=(tag == "nom"),
                        )
                    )

                # 2. Cube-present closed-loop rollouts (distinct from HELDOUT_POSES)
                print("\n=== Harvesting Cube-Present cl100 Rollouts ===", flush=True)
                cube_specs = [
                    ("cube_nom_s3b", 0.0, 0.0, 0.0, True),
                    ("cube_p1_s3b", +0.025, +0.025, +12.0, False),
                    ("cube_p2_s3b", -0.025, -0.025, -12.0, False),
                    ("cube_p3_s3b", +0.025, -0.025, -18.0, False),
                    ("cube_p4_s3b", -0.025, +0.025, +18.0, False),
                ]
                for cname, dx, dy, dyaw, stp in cube_specs:
                    records.append(
                        harvest_rollout(
                            u, worker, offsets,
                            name=cname,
                            empty_table=False, force_open_jaw=False, start_q7_override=None,
                            cube_dx_m=dx, cube_dy_m=dy, cube_dyaw_deg=dyaw,
                            out_npz=harvest_dir / f"{cname}.npz", save_top_cam=stp,
                        )
                    )
            finally:
                worker.stdin.close()
                worker.wait(timeout=30)

            # 3. Height-matched empty-table Z-ladder
            print("\n=== Capturing Height-Matched Empty Z-Ladder ===", flush=True)
            zl_empty = capture_empty_zladder(u, zladder_src, harvest_dir / "sim_zladder_empty_frames.npz")
        finally:
            env.close()

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(STAGE3B_CKPT.relative_to(ROOT)).replace("\\", "/"),
        "source_checkpoint_sha256": actual_sha,
        "rollouts": records,
        "sim_zladder_empty": zl_empty,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved harvest manifest -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
