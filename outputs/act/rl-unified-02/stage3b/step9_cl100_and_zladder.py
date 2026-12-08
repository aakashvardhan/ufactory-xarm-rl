"""Stage 3b Step 9: Fixed 100-Tick Closed-Loop Empty-Table Descent + Cube-Present Positive Control
and Quasi-Static Sim Z-Ladder (Z = 75 -> 17 mm) Capture in Isaac Lab 3.

Strictly offline/sim. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Asserts pinned SHA-256 of v5_s43_stage3b_actor.pt (76a11daaaf3debfb...) before running.

Outputs:
  1. outputs/act/rl-unified-02/stage3b/sim_traces/gate_b/empty_table_100tick_cl.npy
       (100, 4) [tick, jaw_cmd, jaw_meas, tcp_z_mm] for v5-s43-stage3b
  2. outputs/act/rl-unified-02/stage3b/sim_traces/gate_b/empty_table_100tick_cl_v5final.npy
       (100, 4) [tick, jaw_cmd, jaw_meas, tcp_z_mm] for v5-s43-final
  3. outputs/act/rl-unified-02/stage3b/sim_traces/gate_b/cube_present_100tick_cl_posctrl.npy
       (100, 4) [tick, jaw_cmd, jaw_meas, tcp_z_mm] for v5-s43-stage3b (cube-present positive control)
  4. outputs/act/rl-unified-02/stage3b/sim_traces/zladder/sim_zladder_frames.npz
       Quasi-static Z-ladder (Z_base = 75 -> 17 mm in 5 mm steps) raw top/wrist RGB + states + kinematics
  5. outputs/act/rl-unified-02/stage3b/stage3b_cl100_fixed.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import REPLAN, query_worker, set_joints_and_render, start_worker
from audit_v2_common import V5_S43_FINAL, file_record, sha256_file

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"

# Z_base_mm ladder (robot base frame, where Z_world = Z_base + lab.ROBOT_Z*1000 = Z_base + 10.0 mm)
Z_LADDER_BASE_MM = [75.0, 70.0, 65.0, 60.0, 55.0, 50.0, 45.0, 40.0, 35.0, 30.0, 25.0, 20.0, 17.0]


def run_cl100_rollout(env, worker, *, empty_table: bool, trace_path: Path, n_ticks: int = 100) -> dict:
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.reset_render import settle_render_after_reset

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

    env.reset()
    env._sim_step_counter = 0
    default_cube = cube.data.default_root_pose.torch.clone()
    zero_vel = torch.zeros((1, 6), device=env.device)

    if empty_table:
        # Park cube behind both downward-facing cameras and well above object_dropping minimum_height (-0.05 m)
        far = default_cube.clone()
        far[:, 0], far[:, 1], far[:, 2] = -5.0, -5.0, 5.0
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
    else:
        # Positive control: place cube at nominal scanned pose on the bench
        nom = default_cube.clone()
        nom[:, 0], nom[:, 1], nom[:, 2] = lab.CUBE_POS[0], lab.CUBE_POS[1], lab.CUBE_POS[2]
        cube.write_root_pose_to_sim_index(root_pose=nom)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)

    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    rows = []
    action_chunk = None
    terminated_early = False
    for step in range(n_ticks):
        if empty_table:
            # Re-park each tick so gravity cannot drop the cube below -0.05 m
            cube.write_root_pose_to_sim_index(root_pose=far)
            cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        coords = robot.data.joint_pos.torch[0, joints]
        state = normalized_state(coords)
        if step % REPLAN == 0:
            imgs = rgb_views(env)
            action_chunk = query_worker(worker, step, state, imgs)
        cmd = action_chunk[step % REPLAN]
        tcp = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        rows.append([float(step), float(cmd[7]), float(state[7]), float(tcp[2] * 1000.0)])
        _, _, terminated, _, _ = env.step(absolute_action(cmd, env.device))
        if bool(terminated[0]):
            terminated_early = True
            break

    arr = np.asarray(rows, dtype=np.float64)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, arr, allow_pickle=False)

    ticks = int(arr.shape[0])
    max_cmd = float(arr[:, 1].max())
    mean_cmd = float(arr[:, 1].mean())
    max_meas = float(arr[:, 2].max())
    min_z = float(arr[:, 3].min())
    t_min_z = int(np.argmin(arr[:, 3]))
    final_z = float(arr[-1, 3])
    return {
        "empty_table": bool(empty_table),
        "ticks": ticks,
        "terminated_early": bool(terminated_early),
        "max_jaw_cmd": round(max_cmd, 4),
        "mean_jaw_cmd": round(mean_cmd, 4),
        "max_jaw_meas": round(max_meas, 4),
        "min_tcp_z_mm": round(min_z, 2),
        "min_tcp_z_tick": t_min_z,
        "final_tcp_z_mm": round(final_z, 2),
        "pass_ticks_100": bool(ticks == 100),
        "pass_descent_lt_35mm": bool(min_z < 35.0),
        "pass_empty_lt_005": bool(ticks == 100 and min_z < 35.0 and max_cmd < 0.05 and max_meas < 0.05) if empty_table else None,
        "pass_posctrl_ge_030": bool(ticks == 100 and max_cmd >= 0.30 and max_meas >= 0.30) if not empty_table else None,
        "trace_path": str(trace_path.relative_to(ROOT)).replace("\\", "/"),
        "trace_sha256": sha256_file(trace_path),
    }


def solve_z_shift_at_grasp_xy(env, robot, joints, q_seed_7: np.ndarray, target_tcp_w: np.ndarray, target_rot_mat: np.ndarray) -> np.ndarray:
    """6-DoF DLS numerical Jacobian IK holding TCP XY and gripper orientation while setting TCP Z."""
    from xarm_twin.act_sim import absolute_action
    from isaaclab.utils.math import matrix_from_quat

    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_idx = int(ee_ids[0])
    q7 = q_seed_7.astype(np.float64).copy()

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
        return 0.5 * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]], dtype=np.float64)

    for _ in range(8):
        tcp0, R0 = eval_pose(q7)
        e_pos = target_tcp_w - tcp0
        e_rot = rot_err_vec(R0, target_rot_mat)
        if np.linalg.norm(e_pos) < 0.0003 and np.linalg.norm(e_rot) < 0.005:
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


def capture_sim_zladder(env, q_grasp_rad: np.ndarray, npz_path: Path) -> dict:
    """Capture quasi-static Z-ladder (Z_base = 75 -> 17 mm) with cube present at q_grasp_xy."""
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, normalized_state, rgb_views
    from isaaclab.utils.math import matrix_from_quat

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_idx = int(ee_ids[0])

    # First place robot at q_grasp_rad to read exact grasp XY and gripper orientation
    env.reset()
    q8_base = np.concatenate([q_grasp_rad, [0.0]]).astype(np.float32)
    set_joints_and_render(env, robot, joints, q8_base)
    tcp_base_w = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy().astype(np.float64)
    R_base_w = matrix_from_quat(robot.data.body_quat_w.torch[0, ee_idx].unsqueeze(0))[0].cpu().numpy().astype(np.float64)

    # Cube resting on bench directly under q_grasp_xy
    cube_pose = cube.data.default_root_pose.torch.clone()
    cube_pose[:, 0] = float(tcp_base_w[0])
    cube_pose[:, 1] = float(tcp_base_w[1])
    cube_pose[:, 2] = float(lab.CUBE_EDGE / 2.0)  # 0.029 m resting on z=0 bench
    cube_pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    zero_vel = torch.zeros((1, 6), device=env.device)

    top_list, wrist_list, state_list = [], [], []
    tcp_w_list, z_base_target_list, z_base_actual_list = [], [], []
    cube_c_g_list, cube_R_g_list, pad_L_g_list, pad_R_g_list, tcp_g_list = [], [], [], [], []

    # Warm-start IK from q_grasp_rad going upward, then store in descending Z order
    q_cur = q_grasp_rad.astype(np.float64).copy()
    z_asc = sorted(Z_LADDER_BASE_MM)
    q_by_z = {}
    for zb in z_asc:
        target_tcp = tcp_base_w.copy()
        target_tcp[2] = (zb / 1000.0) + lab.ROBOT_Z
        q_cur = solve_z_shift_at_grasp_xy(env, robot, joints, q_cur, target_tcp, R_base_w).astype(np.float64)
        q_by_z[zb] = q_cur.copy()

    # Now render descending 75 -> 17 mm with cube placed directly under q_grasp_xy
    for zb in Z_LADDER_BASE_MM:
        env.reset()
        cube.write_root_pose_to_sim_index(root_pose=cube_pose)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        q8 = np.concatenate([q_by_z[zb], [0.0]]).astype(np.float32)
        set_joints_and_render(env, robot, joints, q8)
        # Re-assert cube pose in case physics nudged it during render settle
        cube.write_root_pose_to_sim_index(root_pose=cube_pose)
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
        g_pos_w = robot.data.body_pos_w.torch[0, ee_idx].cpu().numpy().astype(np.float64)
        R_wg = matrix_from_quat(robot.data.body_quat_w.torch[0, ee_idx].unsqueeze(0))[0].cpu().numpy().astype(np.float64)
        c_pos_w = cube.data.root_pos_w.torch[0].cpu().numpy().astype(np.float64)
        R_wc = matrix_from_quat(cube.data.root_quat_w.torch[0].unsqueeze(0))[0].cpu().numpy().astype(np.float64)

        cube_c_g = R_wg.T @ (c_pos_w - g_pos_w)
        cube_R_g = R_wg.T @ R_wc
        tcp_g = R_wg.T @ (tcp_w - g_pos_w)

        top_list.append(imgs["top_cam"])
        wrist_list.append(imgs["gripper_cam"])
        state_list.append(st.astype(np.float32))
        tcp_w_list.append(tcp_w)
        z_base_target_list.append(zb)
        z_base_actual_list.append((tcp_w[2] - lab.ROBOT_Z) * 1000.0)
        cube_c_g_list.append(cube_c_g)
        cube_R_g_list.append(cube_R_g)
        tcp_g_list.append(tcp_g)
        pad_L_g_list.append(np.array([0.0, 0.0604, 0.1287], dtype=np.float64))
        pad_R_g_list.append(np.array([0.0, -0.0604, 0.1287], dtype=np.float64))
        xy_err_mm = float(np.linalg.norm((tcp_w[:2] - tcp_base_w[:2]) * 1000.0))
        print(
            f"  [Z-ladder] target_Z_base={zb:4.1f} mm | actual_Z_base={(tcp_w[2]-lab.ROBOT_Z)*1000.0:5.2f} mm "
            f"(Z_world={tcp_w[2]*1000.0:5.2f} mm) | xy_err={xy_err_mm:.2f} mm",
            flush=True,
        )

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        top_cam=np.stack(top_list),
        gripper_cam=np.stack(wrist_list),
        state=np.stack(state_list),
        tcp_w_m=np.stack(tcp_w_list),
        z_base_target_mm=np.asarray(z_base_target_list, dtype=np.float64),
        z_base_actual_mm=np.asarray(z_base_actual_list, dtype=np.float64),
        cube_c_in_gripper_m=np.stack(cube_c_g_list),
        cube_R_in_gripper=np.stack(cube_R_g_list),
        tcp_in_gripper_m=np.stack(tcp_g_list),
        pad_L_in_gripper_m=np.stack(pad_L_g_list),
        pad_R_in_gripper_m=np.stack(pad_R_g_list),
    )
    return {
        "npz_path": str(npz_path.relative_to(ROOT)).replace("\\", "/"),
        "npz_sha256": sha256_file(npz_path),
        "n_levels": len(Z_LADDER_BASE_MM),
        "z_base_target_mm": Z_LADDER_BASE_MM,
        "z_base_actual_mm": [round(float(x), 2) for x in z_base_actual_list],
        "z_world_actual_mm": [round(float(t[2] * 1000.0), 2) for t in tcp_w_list],
        "max_xy_err_mm": round(max(float(np.linalg.norm((t[:2] - tcp_base_w[:2]) * 1000.0)) for t in tcp_w_list), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, default=STAGE3B_DIR / "stage3b_cl100_fixed.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    actual_sha = sha256_file(STAGE3B_CKPT)
    assert actual_sha.startswith(EXPECTED_CKPT_PREFIX), (
        f"Checkpoint SHA-256 mismatch: expected prefix {EXPECTED_CKPT_PREFIX}, got {actual_sha}"
    )
    print(f"Verified pinned checkpoint SHA-256: {actual_sha}", flush=True)

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_present/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.array(p2_meta["steps"][0]["joints_rad"], dtype=np.float64)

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
    cfg.episode_length_s = 10.0
    cfg.sim.render_interval = cfg.decimation * REPLAN

    gate_b_dir = STAGE3B_DIR / "sim_traces" / "gate_b"
    zladder_npz = STAGE3B_DIR / "sim_traces" / "zladder" / "sim_zladder_frames.npz"
    worker_script = UNIFIED_DIR / "rl_policy_worker_unified.py"

    with launch_simulation(cfg, args):
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            # 1a. v5-s43-stage3b: 100-tick empty-table descent + cube-present positive control
            print("\n=== [1/3] 100-tick closed-loop empty-table descent & positive control (v5-s43-stage3b) ===", flush=True)
            w_s3b = start_worker(args.lerobot_python, STAGE3B_CKPT, masked_jaw=True, domain_flag=None, worker_script=worker_script)
            try:
                s3b_empty = run_cl100_rollout(u, w_s3b, empty_table=True, trace_path=gate_b_dir / "empty_table_100tick_cl.npy")
                print(f"  [stage3b empty] ticks={s3b_empty['ticks']} min_z={s3b_empty['min_tcp_z_mm']}mm max_cmd={s3b_empty['max_jaw_cmd']} max_meas={s3b_empty['max_jaw_meas']} pass={s3b_empty['pass_empty_lt_005']}", flush=True)
                s3b_pos = run_cl100_rollout(u, w_s3b, empty_table=False, trace_path=gate_b_dir / "cube_present_100tick_cl_posctrl.npy")
                print(f"  [stage3b posctrl] ticks={s3b_pos['ticks']} min_z={s3b_pos['min_tcp_z_mm']}mm max_cmd={s3b_pos['max_jaw_cmd']} max_meas={s3b_pos['max_jaw_meas']} pass={s3b_pos['pass_posctrl_ge_030']}", flush=True)
            finally:
                w_s3b.stdin.close()
                w_s3b.wait(timeout=15)

            # 1b. v5-s43-final: 100-tick empty-table descent
            print("\n=== [2/3] 100-tick closed-loop empty-table descent (v5-s43-final) ===", flush=True)
            w_v5 = start_worker(args.lerobot_python, V5_S43_FINAL, masked_jaw=True, domain_flag=None, worker_script=worker_script)
            try:
                v5_empty = run_cl100_rollout(u, w_v5, empty_table=True, trace_path=gate_b_dir / "empty_table_100tick_cl_v5final.npy")
                print(f"  [v5final empty] ticks={v5_empty['ticks']} min_z={v5_empty['min_tcp_z_mm']}mm max_cmd={v5_empty['max_jaw_cmd']} max_meas={v5_empty['max_jaw_meas']} pass={v5_empty['pass_empty_lt_005']}", flush=True)
            finally:
                w_v5.stdin.close()
                w_v5.wait(timeout=15)

            # 2. Quasi-static Z-ladder capture
            print("\n=== [3/3] Quasi-static Sim Z-Ladder Capture (Z_base = 75 -> 17 mm) ===", flush=True)
            zl_meta = capture_sim_zladder(u, q_grasp_rad, zladder_npz)

            report = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "hardware_mode": "strictly_offline_sim_only",
                "pinned_checkpoint": file_record(STAGE3B_CKPT),
                "reference_checkpoint": file_record(V5_S43_FINAL),
                "fix_summary": "Parked cube at (-5, -5, +5) m and re-parked each tick so object_dropping (minimum_height=-0.05 m) does not terminate on tick 0.",
                "cl100_empty_v5_s43_stage3b": s3b_empty,
                "cl100_empty_v5_s43_final": v5_empty,
                "cl100_posctrl_cube_present_v5_s43_stage3b": s3b_pos,
                "sim_zladder_capture": zl_meta,
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

            # Also update stage3b_sim_nonregression.json's closed_loop_100tick_empty section so it stays consistent
            nonreg_path = STAGE3B_DIR / "stage3b_sim_nonregression.json"
            if nonreg_path.exists():
                nr = json.loads(nonreg_path.read_text(encoding="utf-8"))
                nr["strengthened_gate_b"]["closed_loop_100tick_empty"] = {
                    "ticks": s3b_empty["ticks"],
                    "max_jaw_cmd": s3b_empty["max_jaw_cmd"],
                    "mean_jaw_cmd": s3b_empty["mean_jaw_cmd"],
                    "max_jaw_meas": s3b_empty["max_jaw_meas"],
                    "min_tcp_z_mm": s3b_empty["min_tcp_z_mm"],
                    "pass_ticks_100": s3b_empty["pass_ticks_100"],
                    "pass_descent_lt_35mm": s3b_empty["pass_descent_lt_35mm"],
                    "pass_max_lt_005": s3b_empty["pass_empty_lt_005"],
                    "trace_path": str(gate_b_dir / "empty_table_100tick_cl.npy"),
                }
                gb = nr["strengthened_gate_b"]
                gb["gate_b_strengthened_all_pass"] = bool(
                    gb["static_q_grasp"]["cube_present"]["pass_ge_020"]
                    and gb["static_q_grasp"]["empty_table"]["pass_lt_005"]
                    and gb["sweep_5pt_4cm"]["all_pass_lt_005"]
                    and gb["closed_loop_100tick_empty"]["pass_max_lt_005"]
                )
                nonreg_path.write_text(json.dumps(nr, indent=2) + "\n", encoding="utf-8")

            print(f"\nWrote fixed cl100 + Z-ladder capture -> {args.output}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
