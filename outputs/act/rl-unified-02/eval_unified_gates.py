"""Unified Gate (a) + Strengthened Gate (b) evaluation for ACT+RL single checkpoints.

Evaluates:
  Gate (a):
    - 10 heldout poses (HELDOUT_POSES) and/or 20 fresh unseen ±5cm/±30deg poses (seed=20261207),
      saving raw 20-col trace.npy per trial and scoring independently via independent_scorer.py.
    - Checks entry < close_cmd, both_fingers_force < lift, settled_1s_in_bowl == True.
  Strengthened Gate (b):
    (i)   Static q_grasp_rad at Z = 17.2 mm: cube_present >= 0.20 (|tcp_xy - cube_xy| < 1 mm) AND empty_table < 0.05
    (ii)  5-point ±4 cm XY empty-table sweep at Z = 17.2 mm: (0,0), (+4,0), (-4,0), (0,+4), (0,-4) cm, all < 0.05
    (iii) 100-tick closed-loop empty-table descent from q_start: max_t jaw_cmd < 0.05 (saves raw trace.npy!)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

UNIFIED_DIR = Path(__file__).resolve().parent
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
    run_closed_loop_trial,
    run_empty_table_gate,
    set_joints_and_render,
    start_worker,
)
from isaac_rl_env_server_unified import solve_xy_shift_at_grasp_z


SWEEP_5PT_M = [
    (0.00, 0.00),
    (+0.04, 0.00),
    (-0.04, 0.00),
    (0.00, +0.04),
    (0.00, -0.04),
]


def run_strengthened_gate_b(env, worker, q_grasp_rad: np.ndarray, trace_dir: Path):
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.reset_render import settle_render_after_reset

    robot = env.scene["robot"]
    cube = env.scene["object"]
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    ee_ids, _ = robot.find_bodies(["xarm_gripper_base_link"])
    ee_body_idx = int(ee_ids[0])

    # (i) Static q_grasp_rad at Z = 17.2 mm (exact Gate b geometry-fixed check)
    static_res = run_empty_table_gate(env, worker, q_grasp_rad)

    # (ii) 5-point ±4 cm XY empty-table sweep at Z = 17.2 mm
    sweep_pts = []
    for dx_m, dy_m in SWEEP_5PT_M:
        env.reset()
        default_cube = cube.data.default_root_pose.torch.clone()
        far = default_cube.clone()
        far[:, 0], far[:, 1], far[:, 2] = 5.0, 5.0, -1.0
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
        q7 = solve_xy_shift_at_grasp_z(env, robot, joints, ee_body_idx, q_grasp_rad, dx_m, dy_m)
        q8 = np.concatenate([q7, [0.0]]).astype(np.float32)
        set_joints_and_render(env, robot, joints, q8)
        tcp_mm = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy() * 1000.0
        state = normalized_state(robot.data.joint_pos.torch[0, joints])
        state[7] = 0.0
        imgs = rgb_views(env)
        chunk = query_worker(worker, 0, state, imgs)
        j_mean = float(chunk[:, 7].mean())
        j_max = float(chunk[:, 7].max())
        sweep_pts.append({
            "dx_cm": round(dx_m * 100.0, 1),
            "dy_cm": round(dy_m * 100.0, 1),
            "tcp_mm": [round(float(x), 2) for x in tcp_mm],
            "pred_jaw_mean": round(j_mean, 4),
            "pred_jaw_max": round(j_max, 4),
            "pass_lt_005": bool(j_mean < 0.05),
        })

    # (iii) 100-tick closed-loop empty-table descent from q_start
    # Park cube at (-5, -5, +5) m (behind both downward-facing cameras and well above
    # TerminationsCfg.object_dropping minimum_height = -0.05 m) and re-park each tick
    # so gravity never pulls it below -0.05 m while keeping Gate (a) terminations intact.
    env.reset()
    env._sim_step_counter = 0
    default_cube = cube.data.default_root_pose.torch.clone()
    far = default_cube.clone()
    far[:, 0], far[:, 1], far[:, 2] = -5.0, -5.0, 5.0
    zero_vel = torch.zeros((1, 6), device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=far)
    cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    cl_jaws = []
    cl_jaw_meas = []
    cl_tcp_z = []
    action_chunk = None
    for step in range(100):
        cube.write_root_pose_to_sim_index(root_pose=far)
        cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        coords = robot.data.joint_pos.torch[0, joints]
        state = normalized_state(coords)
        if step % REPLAN == 0:
            imgs = rgb_views(env)
            action_chunk = query_worker(worker, step, state, imgs)
        cmd = action_chunk[step % REPLAN]
        tcp = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        cl_jaws.append(float(cmd[7]))
        cl_jaw_meas.append(float(state[7]))
        cl_tcp_z.append(float(tcp[2] * 1000.0))
        _, _, terminated, _, _ = env.step(absolute_action(cmd, env.device))
        if bool(terminated[0]):
            break

    cl_trace = np.column_stack([np.arange(len(cl_jaws), dtype=np.float64), cl_jaws, cl_jaw_meas, cl_tcp_z])
    trace_dir.mkdir(parents=True, exist_ok=True)
    cl_trace_path = trace_dir / "empty_table_100tick_cl.npy"
    np.save(cl_trace_path, cl_trace, allow_pickle=False)

    cl_max_jaw = float(np.max(cl_jaws))
    cl_mean_jaw = float(np.mean(cl_jaws))
    cl_max_meas = float(np.max(cl_jaw_meas))
    cl_min_z = float(np.min(cl_tcp_z))
    cl_pass = bool(
        len(cl_jaws) == 100
        and cl_min_z < 35.0
        and cl_max_jaw < 0.05
        and cl_max_meas < 0.05
    )
    cl_res = {
        "ticks": int(len(cl_jaws)),
        "max_jaw_cmd": round(cl_max_jaw, 4),
        "mean_jaw_cmd": round(cl_mean_jaw, 4),
        "max_jaw_meas": round(cl_max_meas, 4),
        "min_tcp_z_mm": round(cl_min_z, 2),
        "pass_ticks_100": bool(len(cl_jaws) == 100),
        "pass_descent_lt_35mm": bool(cl_min_z < 35.0),
        "pass_max_lt_005": cl_pass,
        "trace_path": str(cl_trace_path),
    }

    sweep_max_mean = max(p["pred_jaw_mean"] for p in sweep_pts)
    sweep_all_pass = all(p["pass_lt_005"] for p in sweep_pts)
    gate_b_all_pass = (
        static_res["cube_present"]["pass_ge_020"]
        and static_res["empty_table"]["pass_lt_005"]
        and sweep_all_pass
        and cl_res["pass_max_lt_005"]
    )
    return {
        "static_q_grasp": static_res,
        "sweep_5pt_4cm": {
            "points": sweep_pts,
            "max_pred_jaw_mean": round(sweep_max_mean, 4),
            "all_pass_lt_005": bool(sweep_all_pass),
        },
        "closed_loop_100tick_empty": cl_res,
        "gate_b_strengthened_all_pass": bool(gate_b_all_pass),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True, help="Format: name=path.pt")
    ap.add_argument("--worker-script", type=Path, default=UNIFIED_DIR / "rl_policy_worker_unified.py")
    ap.add_argument("--run-10heldout", action="store_true")
    ap.add_argument("--run-20fresh", action="store_true")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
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

    rng = np.random.default_rng(args.fresh_seed)
    fresh_poses = [
        (round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-30.0, 30.0)), 2))
        for _ in range(20)
    ]

    results = {"models": {}}
    trace_root = args.output.parent / "eval_traces"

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
            for raw in args.checkpoint:
                name, ckpt_s = raw.split("=", 1)
                ckpt = Path(ckpt_s)
                print(f"\n=== Unified Gates Eval: {name} ===", flush=True)
                worker = start_worker(args.lerobot_python, ckpt, True, None, worker_script=args.worker_script)
                try:
                    gb = run_strengthened_gate_b(u, worker, q_grasp_rad, trace_root / name)
                    print(
                        f"  [Gate B] cube_pres={gb['static_q_grasp']['cube_present']['pred_jaw_mean']:.4f} "
                        f"empty_static={gb['static_q_grasp']['empty_table']['pred_jaw_mean']:.4f} "
                        f"sweep_max={gb['sweep_5pt_4cm']['max_pred_jaw_mean']:.4f} "
                        f"cl100_max={gb['closed_loop_100tick_empty']['max_jaw_cmd']:.4f} "
                        f"ALL_PASS={gb['gate_b_strengthened_all_pass']}",
                        flush=True,
                    )
                    m_out = {"checkpoint": str(ckpt), "gate_b_strengthened": gb}

                    def eval_pose_set(label: str, poses_list):
                        trials = []
                        for idx, (dx, dy, dyaw) in enumerate(poses_list):
                            tpath = trace_root / name / label / f"pose-{idx:02d}.npy"
                            sc = run_closed_loop_trial(u, worker, offsets, dx, dy, dyaw, tpath)
                            both_before_lift = (
                                sc.get("first_both_fingers_force_tick") is not None
                                and sc.get("first_lift_20mm_tick") is not None
                                and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
                            )
                            strict_pass = bool(
                                sc["close_follows_entry"]
                                and both_before_lift
                                and sc["settled_1s_in_bowl"]
                            )
                            sc["both_fingers_force_before_lift"] = both_before_lift
                            sc["strict_gate_a_pass"] = strict_pass
                            sc["pose_idx"] = idx
                            sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                            sc["trace_path"] = str(tpath)
                            trials.append(sc)
                            print(
                                f"  [{label} p{idx:02d}] entry={sc['geometric_entry_tick']} cmd={sc['first_close_request_tick']} "
                                f"bothF={sc['first_both_fingers_force_tick']} lift={sc['first_lift_20mm_tick']} "
                                f"settled={sc['settled_1s_in_bowl']} strict_pass={strict_pass}",
                                flush=True,
                            )
                        n_pass = sum(1 for t in trials if t["strict_gate_a_pass"])
                        return {
                            "n_poses": len(trials),
                            "strict_gate_a_pass": n_pass,
                            "settled_in_bowl": sum(1 for t in trials if t["settled_1s_in_bowl"]),
                            "close_follows_entry": sum(1 for t in trials if t["close_follows_entry"]),
                            "both_fingers_force_before_lift": sum(1 for t in trials if t["both_fingers_force_before_lift"]),
                            "trials": trials,
                        }

                    if args.run_10heldout:
                        m_out["gate_a_10heldout"] = eval_pose_set("10heldout", HELDOUT_POSES)
                        print(f"  ==> {name} 10-heldout strict pass: {m_out['gate_a_10heldout']['strict_gate_a_pass']}/10", flush=True)
                    if args.run_20fresh:
                        m_out["gate_a_20fresh"] = eval_pose_set("20fresh", fresh_poses)
                        print(f"  ==> {name} 20-fresh strict pass: {m_out['gate_a_20fresh']['strict_gate_a_pass']}/20", flush=True)

                    results["models"][name] = m_out
                finally:
                    worker.stdin.close()
                    worker.wait(timeout=15)
        finally:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote unified gate results -> {args.output}", flush=True)
            env.close()


if __name__ == "__main__":
    main()
