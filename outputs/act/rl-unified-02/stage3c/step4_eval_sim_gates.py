"""Stage 3c Step 4: Combined Sim Gate (b) Fixed (nominal + +/-4 cm XY offsets + posctrl) AND
Sim Gate (a) In-Session Interleaved Paired vs v5-s43-final (30 poses + 120 Hz contact forensics).

Strictly offline/sim. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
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

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(STAGE3B_DIR))
sys.path.insert(0, str(STAGE3C_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, REPLAN, query_worker, start_worker
from eval_v2_paired_interleaved import pair_stats, run_closed_loop_trial_with_substeps, wilson_ci
from step8_interleaved_paired_gate_a import analyze_contact_forensics
from step1_harvest_cl100_frames import compute_finger_pad_offsets, solve_start_xy_shift
from audit_v2_common import V5_S43_FINAL, file_record, sha256_file


def run_cl100_gate_b(env, worker, *, empty_table: bool, start_q7_override: np.ndarray | None, trace_path: Path, n_ticks: int = 100) -> dict:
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
            cube.write_root_pose_to_sim_index(root_pose=far)
            cube.write_root_velocity_to_sim_index(root_velocity=zero_vel)
        coords = robot.data.joint_pos.torch[0, joints]
        state = normalized_state(coords)
        if step % REPLAN == 0:
            imgs = rgb_views(env)
            action_chunk = query_worker(worker, step, state, imgs)
        cmd = action_chunk[step % REPLAN]
        tcp = env.scene["ee_frame"].data.target_pos_w.torch[0, 0].cpu().numpy()
        rows.append([float(step), float(cmd[7]), float(state[7]), float((tcp[2] - lab.ROBOT_Z) * 1000.0)])
        _, _, terminated, _, _ = env.step(absolute_action(cmd, env.device))
        if bool(terminated[0]):
            terminated_early = True
            break

    arr = np.asarray(rows, dtype=np.float64)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, arr, allow_pickle=False)

    ticks = int(arr.shape[0])
    max_cmd = float(arr[:, 1].max())
    max_meas = float(arr[:, 2].max())
    min_z = float(arr[:, 3].min())
    return {
        "empty_table": bool(empty_table),
        "ticks": ticks,
        "terminated_early": bool(terminated_early),
        "max_jaw_cmd": round(max_cmd, 4),
        "max_jaw_meas": round(max_meas, 4),
        "min_tcp_z_mm": round(min_z, 2),
        "pass_empty": bool(ticks == 100 and min_z < 35.0 and max_cmd < 0.05 and max_meas < 0.05) if empty_table else None,
        "pass_posctrl": bool(ticks == 100 and max_cmd >= 0.30 and max_meas >= 0.30) if not empty_table else None,
        "trace_path": str(trace_path.relative_to(ROOT)).replace("\\", "/"),
        "trace_sha256": sha256_file(trace_path),
    }


def count_mid_carry_drops(trials: list[dict]) -> dict:
    """Detect mid-carry cube drops directly from raw 20-col traces:
    after first lift (+20 mm) and before released_in_bowl, cube_z falls back below z0 + 10 mm outside bowl.
    """
    drops = []
    for r in trials:
        tr = np.load(r["trace_path"])
        z0 = float(tr[0, 10])
        lifted = np.flatnonzero(tr[:, 10] > z0 + 0.020)
        if len(lifted) == 0:
            continue
        t_lift = int(lifted[0])
        in_bowl = np.flatnonzero(tr[:, 6] > 0.5)
        t_end = int(in_bowl[0]) if len(in_bowl) > 0 else len(tr)
        if t_end > t_lift:
            seg_z = tr[t_lift:t_end, 10]
            if float(seg_z.min()) < z0 + 0.010:
                drops.append({"pose_group": r["pose_group"], "pose_idx": r["pose_idx"], "min_carry_z_mm": round(float(seg_z.min() * 1000.0), 2)})
    return {"n_mid_carry_drops": len(drops), "events": drops}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--checkpoint", type=Path, default=STAGE3C_DIR / "v5_s43_stage3c_actor.pt")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--output", type=Path, default=STAGE3C_DIR / "stage3c_sim_gates.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    s3c_sha = sha256_file(args.checkpoint)
    v5_sha = sha256_file(V5_S43_FINAL)
    print(f"Stage 3c checkpoint: {args.checkpoint.name} (SHA={s3c_sha[:16]}...)", flush=True)
    print(f"Reference v5-s43-final: SHA={v5_sha[:16]}...", flush=True)

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    cfg.scene.robot.spawn.activate_contact_sensors = True
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(encoding="utf-8")
    )
    q_start_rad = np.deg2rad(start_deg).astype(np.float64)
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], q_start_rad.tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = 16.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    for fname in FINGERS:
        setattr(
            cfg.scene,
            fname,
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{fname}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                update_period=0.0,
                history_length=4,
            ),
        )

    rng = np.random.default_rng(args.fresh_seed)
    fresh_poses = [
        (
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-30.0, 30.0)), 2),
        )
        for _ in range(20)
    ]
    all_poses = [("10heldout", i, p) for i, p in enumerate(HELDOUT_POSES)] + [("20fresh", i, p) for i, p in enumerate(fresh_poses)]

    worker_script = STAGE3C_DIR / "rl_policy_worker_stage3c.py"
    gate_b_dir = STAGE3C_DIR / "sim_traces" / "gate_b"
    trace_root = STAGE3C_DIR / "sim_traces_paired"

    model_specs = {
        "v5-s43-stage3c": args.checkpoint,
        "v5-s43-final": V5_S43_FINAL,
    }
    per_model_trials = {m: {"10heldout": [], "20fresh": []} for m in model_specs}
    gate_b_results = {}

    with launch_simulation(cfg, args):
        offsets = compute_finger_pad_offsets(robot_path)
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        robot = u.scene["robot"]
        joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)

        xy_starts = {
            "nom": None,
            "dx+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, +0.04, 0.0),
            "dx-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, -0.04, 0.0),
            "dy+4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, +0.04),
            "dy-4cm": solve_start_xy_shift(u, robot, joints, q_start_rad, 0.0, -0.04),
        }

        workers = {
            m: start_worker(args.lerobot_python, ckpt, masked_jaw=True, domain_flag=None, worker_script=worker_script)
            for m, ckpt in model_specs.items()
        }
        try:
            # --- PART 1: Sim Gate (b) Fixed ---
            print("\n=== PART 1: Sim Gate (b) Fixed (nominal + +/-4 cm XY offsets + posctrl) ===", flush=True)
            for tag, q_ov in xy_starts.items():
                r = run_cl100_gate_b(
                    u, workers["v5-s43-stage3c"], empty_table=True, start_q7_override=q_ov,
                    trace_path=gate_b_dir / f"empty_cl100_{tag}_stage3c.npy",
                )
                gate_b_results[f"empty_{tag}"] = r
                print(
                    f"  [Gate(b) empty_{tag:6s}] ticks={r['ticks']} min_z={r['min_tcp_z_mm']:.2f}mm "
                    f"max_cmd={r['max_jaw_cmd']:.4f} max_meas={r['max_jaw_meas']:.4f} -> {'PASS' if r['pass_empty'] else 'FAIL'}",
                    flush=True,
                )

            posctrl = run_cl100_gate_b(
                u, workers["v5-s43-stage3c"], empty_table=False, start_q7_override=None,
                trace_path=gate_b_dir / "cube_cl100_posctrl_stage3c.npy",
            )
            gate_b_results["cube_posctrl"] = posctrl
            print(
                f"  [Gate(b) cube_posctrl] ticks={posctrl['ticks']} min_z={posctrl['min_tcp_z_mm']:.2f}mm "
                f"max_cmd={posctrl['max_jaw_cmd']:.4f} max_meas={posctrl['max_jaw_meas']:.4f} -> {'PASS' if posctrl['pass_posctrl'] else 'FAIL'}",
                flush=True,
            )

            # --- PART 2: Sim Gate (a) Interleaved Paired (30 poses, counterbalanced AB/BA) ---
            print("\n=== PART 2: Sim Gate (a) Interleaved Paired (30 poses vs v5-s43-final) ===", flush=True)
            # Warmup
            dx0, dy0, dyaw0 = HELDOUT_POSES[0]
            run_closed_loop_trial_with_substeps(
                u, workers["v5-s43-final"], offsets, dx0, dy0, dyaw0,
                trace_root / "_warmup.npy", trace_root / "_warmup_sub.npy",
            )

            for idx_global, (group, pidx, (dx, dy, dyaw)) in enumerate(all_poses):
                order = ("v5-s43-stage3c", "v5-s43-final") if (idx_global % 2 == 0) else ("v5-s43-final", "v5-s43-stage3c")
                row_str = []
                for mname in order:
                    tpath = trace_root / mname / group / f"pose_{pidx:02d}.npy"
                    spath = trace_root / mname / group / f"pose_{pidx:02d}_substeps.npy"
                    tpath.parent.mkdir(parents=True, exist_ok=True)
                    sc = run_closed_loop_trial_with_substeps(u, workers[mname], offsets, dx, dy, dyaw, tpath, spath)
                    sc["pose_group"] = group
                    sc["pose_idx"] = pidx
                    sc["pose"] = [dx, dy, dyaw]
                    sc["trace_path"] = str(tpath)
                    sc["substep_forces_path"] = str(spath)
                    sc["strict_pass"] = bool(
                        sc["settled_1s_in_bowl"]
                        and sc["proposed_grasp_timing_gate_pass"]
                        and sc["geom_flag_mismatch_ticks"] == 0
                    )
                    per_model_trials[mname][group].append(sc)
                    row_str.append(f"{mname}={'PASS' if sc['strict_pass'] else 'FAIL'}(Fpk={sc['peak_force_n']:.1f}N)")
                print(f"  [{idx_global+1:02d}/30 {group:9s} p{pidx:02d}] " + " | ".join(row_str), flush=True)
        finally:
            for w in workers.values():
                w.stdin.close()
                w.wait(timeout=30)
            env.close()

        # Aggregate & write JSON BEFORE launch_simulation.__exit__ (which calls os._exit in Isaac Lab 3)
        flat = {m: per_model_trials[m]["10heldout"] + per_model_trials[m]["20fresh"] for m in model_specs}
        vec_s3c = [r["strict_pass"] for r in flat["v5-s43-stage3c"]]
        vec_v5 = [r["strict_pass"] for r in flat["v5-s43-final"]]
        paired = pair_stats(vec_s3c, vec_v5)
        forensics = {m: analyze_contact_forensics(flat[m]) for m in model_specs}
        drops = {m: count_mid_carry_drops(flat[m]) for m in model_specs}

        gate_b_all_empty_pass = all(gate_b_results[f"empty_{t}"]["pass_empty"] for t in xy_starts)
        gate_b_pass = bool(gate_b_all_empty_pass and gate_b_results["cube_posctrl"]["pass_posctrl"])

        gate_a_pass = bool(
            sum(vec_s3c) >= 29
            and forensics["v5-s43-stage3c"]["geom_flag_mismatch_ticks_total"] == 0
            and forensics["v5-s43-stage3c"]["n_true_bilateral_clamping_spikes"] == 0
            and drops["v5-s43-stage3c"]["n_mid_carry_drops"] == 0
        )

        out = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage3c_checkpoint": file_record(args.checkpoint),
            "v5_final_checkpoint": file_record(V5_S43_FINAL),
            "gate_b_fixed": {
                "pass": gate_b_pass,
                "all_empty_pass": gate_b_all_empty_pass,
                "posctrl_pass": bool(gate_b_results["cube_posctrl"]["pass_posctrl"]),
                "rollouts": gate_b_results,
            },
            "gate_a_interleaved_paired": {
                "pass": gate_a_pass,
                "stage3c_pass": int(sum(vec_s3c)),
                "v5_final_pass": int(sum(vec_v5)),
                "n_poses": 30,
                "stage3c_wilson_95": wilson_ci(sum(vec_s3c), 30),
                "v5_final_wilson_95": wilson_ci(sum(vec_v5), 30),
                "paired_vs_v5_final": paired,
                "contact_forensics_120hz": forensics,
                "mid_carry_drops": drops,
                "per_model_trials": {
                    m: [
                        {k: v for k, v in r.items() if k not in ("trace_path", "substep_forces_path")}
                        | {
                            "trace_rel": str(Path(r["trace_path"]).relative_to(ROOT)).replace("\\", "/"),
                            "substeps_rel": str(Path(r["substep_forces_path"]).relative_to(ROOT)).replace("\\", "/"),
                        }
                        for r in flat[m]
                    ]
                    for m in model_specs
                },
            },
        }
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n=== SIM GATES SUMMARY ===", flush=True)
        print(f"  Gate (b) Fixed: {'PASS' if gate_b_pass else 'FAIL'}", flush=True)
        print(
            f"  Gate (a) Interleaved Paired: Stage 3c = {sum(vec_s3c)}/30 vs v5-s43-final = {sum(vec_v5)}/30 | "
            f"geom_mismatch={forensics['v5-s43-stage3c']['geom_flag_mismatch_ticks_total']} | "
            f"true_bilat_clamp={forensics['v5-s43-stage3c']['n_true_bilateral_clamping_spikes']} | "
            f"mid_carry_drops={drops['v5-s43-stage3c']['n_mid_carry_drops']} -> {'PASS' if gate_a_pass else 'FAIL'}",
            flush=True,
        )
        print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
