"""Stage 3b Step 4: Sim Non-Regression Evaluation in Isaac Lab 3 (Check 5).

Strictly offline/sim. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Evaluates v5_s43_stage3b_actor.pt in one Isaac Lab session on:
  1. Strengthened Gate (b):
       (i)   static q_grasp_rad cube_present (>= 0.20) & empty_table (< 0.05)
       (ii)  5-pt +/-4 cm XY empty-table sweep at Z = 17.2 mm (all < 0.05)
       (iii) 100-tick closed-loop empty-table descent (max < 0.05, saves empty_table_100tick_cl.npy)
  2. 30-pose Gate (a) (10 held-out + 20 fresh seed=20261207):
       - Saves raw 20-col pose-*.npy AND 120 Hz substep force vectors pose-*_substep_forces.npy
       - Scores every trace via independent_scorer.py (geom_flag_mismatch_ticks == 0)
  3. Definition A >30 N contact impulse audit from raw 120 Hz substep force arrays.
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
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, start_worker
from eval_unified_gates import run_strengthened_gate_b
from eval_v2_paired_interleaved import run_closed_loop_trial_with_substeps, wilson_ci
from audit_v2_common import BASE_MODEL_DIR, file_record

DT_SUB = 1.0 / 120.0


def compute_def_a_impulse_summary(trials: list[dict]) -> dict:
    """Compute Definition A >30 N contact impulse summary directly from saved raw traces & 120 Hz substep arrays."""
    events = []
    geom_mismatch_total = 0
    for r in trials:
        geom_mismatch_total += int(r["geom_flag_mismatch_ticks"])
        tr = np.load(r["trace_path"])
        sub_f = np.load(r["substep_forces_path"])  # (T, 2, 4, 3)
        fL_tr, fR_tr = tr[:, 3], tr[:, 4]
        f_max = np.maximum(fL_tr, fR_tr)
        spike_ticks = np.flatnonzero(f_max > 30.0)
        if len(spike_ticks) == 0:
            continue
        sub_norms = np.linalg.norm(sub_f, axis=-1)  # (T, 2, 4)
        t_pk = int(spike_ticks[np.argmax(f_max[spike_ticks])])
        fL_pk, fR_pk = float(fL_tr[t_pk]), float(fR_tr[t_pk])
        dom_idx = 1 if fR_pk >= fL_pk else 0
        k_pk = int(np.argmax(sub_norms[t_pk, dom_idx]))
        vec_pk = sub_f[t_pk, dom_idx, k_pk]
        nrm_pk = float(sub_norms[t_pk, dom_idx, k_pk])
        abs_fz_frac = abs(float(vec_pk[2])) / max(nrm_pk, 1e-6)

        # Definition A: scalar sum ||F_sub|| * (1/120) over all 4 substeps of all >30 N ticks
        j_L = float(sub_norms[spike_ticks, 0, :].sum() * DT_SUB)
        j_R = float(sub_norms[spike_ticks, 1, :].sum() * DT_SUB)
        j_dom = j_R if dom_idx == 1 else j_L
        j_both = j_L + j_R

        bilat = any(float(fL_tr[t]) >= 5.0 and float(fR_tr[t]) >= 5.0 for t in spike_ticks)
        events.append({
            "split": r["split"],
            "pose_idx": r["pose_idx"],
            "n_gt30_ticks": int(len(spike_ticks)),
            "t_pk": t_pk,
            "peak_fL_N": round(fL_pk, 3),
            "peak_fR_N": round(fR_pk, 3),
            "bilateral_ge5N": bool(bilat),
            "peak_substep_abs_Fz_fraction": round(abs_fz_frac, 4),
            "def_a_impulse_dom_Ns": round(j_dom, 4),
            "def_a_impulse_both_Ns": round(j_both, 4),
        })

    dom_vals = [e["def_a_impulse_dom_Ns"] for e in events]
    fz_vals = [e["peak_substep_abs_Fz_fraction"] for e in events]
    n_bilat = sum(1 for e in events if e["bilateral_ge5N"])
    return {
        "n_trials": len(trials),
        "geom_flag_mismatch_ticks_total": int(geom_mismatch_total),
        "n_gt30N_spike_trials": len(events),
        "n_unilateral": int(len(events) - n_bilat),
        "n_bilateral_ge5N": int(n_bilat),
        "def_a_impulse_dom_median_Ns": round(float(np.median(dom_vals)), 4) if dom_vals else 0.0,
        "def_a_impulse_dom_max_Ns": round(float(np.max(dom_vals)), 4) if dom_vals else 0.0,
        "abs_fz_fraction_median": round(float(np.median(fz_vals)), 4) if fz_vals else None,
        "events": events,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=STAGE3B_DIR / "v5_s43_stage3b_actor.pt")
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--output", type=Path, default=STAGE3B_DIR / "stage3b_sim_nonregression.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    from eval_sim_gates_v2 import MAX_STEPS, REPLAN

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
        setattr(
            cfg.scene,
            name,
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                history_length=4,
            ),
        )

    # q_grasp_rad from p2_cube_present capture_meta.json (exact same pose as Gate b)
    p2_meta = json.loads((SHADOW_DIR / "p2_cube_present/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.array(p2_meta["steps"][0]["joints_rad"], dtype=np.float64)

    # Generate the exact 20 fresh poses (seed=20261207) matching eval_v2_paired_interleaved.py
    rng = np.random.default_rng(args.fresh_seed)
    fresh_poses = [
        (
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-30.0, 30.0)), 2),
        )
        for _ in range(20)
    ]

    trace_root = STAGE3B_DIR / "sim_traces"
    worker_script = UNIFIED_DIR / "rl_policy_worker_unified.py"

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
        worker = start_worker(
            args.lerobot_python, args.checkpoint, masked_jaw=True, domain_flag=None, worker_script=worker_script
        )

        try:
            print("\n=== Stage 3b Sim Non-Regression: Strengthened Gate (b) ===", flush=True)
            gb = run_strengthened_gate_b(u, worker, q_grasp_rad, trace_root / "gate_b")
            print(
                f"  [Gate (b)] static_cube={gb['static_q_grasp']['cube_present']['pred_jaw_mean']:.4f} | "
                f"static_empty={gb['static_q_grasp']['empty_table']['pred_jaw_mean']:.4f} | "
                f"sweep_max={gb['sweep_5pt_4cm']['max_pred_jaw_mean']:.4f} | "
                f"cl100_max={gb['closed_loop_100tick_empty']['max_jaw_cmd']:.4f} | "
                f"ALL_PASS={gb['gate_b_strengthened_all_pass']}",
                flush=True,
            )

            print("\n=== Stage 3b Sim Non-Regression: 10 Held-Out Poses (Gate a) ===", flush=True)
            heldout_trials = []
            for idx, (dx, dy, dyaw) in enumerate(HELDOUT_POSES):
                tr_p = trace_root / "10heldout" / f"pose-{idx:02d}.npy"
                sub_p = trace_root / "10heldout" / f"pose-{idx:02d}_substep_forces.npy"
                sc = run_closed_loop_trial_with_substeps(u, worker, offsets, dx, dy, dyaw, tr_p, sub_p)
                sc["split"] = "10heldout"
                sc["pose_idx"] = idx
                sc["pose"] = [dx, dy, dyaw]
                heldout_trials.append(sc)
                print(
                    f"  [10h p{idx:02d}] pass={sc['strict_gate_a_pass']} mismatch={sc['geom_flag_mismatch_ticks']} "
                    f"entry={sc['geometric_entry_tick']} close={sc['first_close_request_tick']} "
                    f"bothF={sc['first_both_fingers_force_tick']} lift={sc['first_lift_20mm_tick']} settled={sc['settled_1s_in_bowl']}",
                    flush=True,
                )

            print("\n=== Stage 3b Sim Non-Regression: 20 Fresh Poses (seed=20261207, Gate a) ===", flush=True)
            fresh_trials = []
            for idx, (dx, dy, dyaw) in enumerate(fresh_poses):
                tr_p = trace_root / "20fresh" / f"pose-{idx:02d}.npy"
                sub_p = trace_root / "20fresh" / f"pose-{idx:02d}_substep_forces.npy"
                sc = run_closed_loop_trial_with_substeps(u, worker, offsets, dx, dy, dyaw, tr_p, sub_p)
                sc["split"] = "20fresh"
                sc["pose_idx"] = idx
                sc["pose"] = [dx, dy, dyaw]
                fresh_trials.append(sc)
                print(
                    f"  [20f p{idx:02d}] pass={sc['strict_gate_a_pass']} mismatch={sc['geom_flag_mismatch_ticks']} "
                    f"entry={sc['geometric_entry_tick']} close={sc['first_close_request_tick']} "
                    f"bothF={sc['first_both_fingers_force_tick']} lift={sc['first_lift_20mm_tick']} settled={sc['settled_1s_in_bowl']}",
                    flush=True,
                )
        finally:
            try:
                worker.stdin.close()
            except Exception:
                pass
            worker.wait(timeout=30)

        all_trials = heldout_trials + fresh_trials
        h_pass = sum(1 for r in heldout_trials if r["strict_gate_a_pass"])
        f_pass = sum(1 for r in fresh_trials if r["strict_gate_a_pass"])
        tot_pass = h_pass + f_pass
        impulse_summary = compute_def_a_impulse_summary(all_trials)

        report = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "hardware_mode": "strictly_offline_sim_only",
            "checkpoint": file_record(args.checkpoint),
            "fresh_seed": int(args.fresh_seed),
            "strengthened_gate_b": gb,
            "gate_a_summary": {
                "heldout_10_pass": int(h_pass),
                "heldout_10_n": 10,
                "fresh_20_pass": int(f_pass),
                "fresh_20_n": 20,
                "combined_30_pass": int(tot_pass),
                "combined_30_n": 30,
                "combined_30_rate": round(tot_pass / 30.0, 4),
                "combined_30_wilson_95": wilson_ci(tot_pass, 30),
                "geom_flag_mismatch_ticks_total": impulse_summary["geom_flag_mismatch_ticks_total"],
            },
            "def_a_gt30N_impulse": impulse_summary,
            "heldout_10_trials": heldout_trials,
            "fresh_20_trials": fresh_trials,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        manifest_path = STAGE3B_DIR / "stage3b_sha256_manifest.json"
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            m.setdefault("outputs", {})["stage3b_sim_nonregression.json"] = file_record(args.output)
            manifest_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

        print("\n=== Stage 3b Sim Non-Regression Summary ===", flush=True)
        print(f"Gate (b) ALL_PASS: {gb['gate_b_strengthened_all_pass']}", flush=True)
        print(f"Gate (a): {h_pass}/10 heldout + {f_pass}/20 fresh = {tot_pass}/30 ({100*tot_pass/30:.1f}%, Wilson {wilson_ci(tot_pass, 30)}), geom_mismatch={impulse_summary['geom_flag_mismatch_ticks_total']}", flush=True)
        print(
            f"Def A >30N impulse: spikes={impulse_summary['n_gt30N_spike_trials']}/30 "
            f"(uni={impulse_summary['n_unilateral']}, bilat={impulse_summary['n_bilateral_ge5N']}), "
            f"median={impulse_summary['def_a_impulse_dom_median_Ns']} N*s, max={impulse_summary['def_a_impulse_dom_max_Ns']} N*s",
            flush=True,
        )
        env.close()


if __name__ == "__main__":
    main()
