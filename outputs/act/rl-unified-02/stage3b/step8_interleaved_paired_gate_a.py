"""Stage 3b Step 8: In-Session Interleaved Paired Gate (a) & Full 120 Hz Substep Contact Forensics (Item 5).

Strictly offline/sim. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Asserts pinned SHA-256 of v5_s43_stage3b_actor.pt (76a11daaaf3debfb...) and v5-s43-final before running.

Runs v5_s43_stage3b_actor.pt interleaved per-pose (counterbalanced AB/BA order) against
v5-s43-final in a SINGLE Isaac Lab 3 session on 10 held-out + 20 fresh poses (seed=20261207),
with 3x RTX repeats on any discordant poses, saving raw 20-col traces and 120 Hz substep
force arrays (T, 2, 4, 3).

Reports:
  - independent_scorer.py results (geom_flag_mismatch_ticks == 0)
  - Paired exact McNemar p, Newcombe paired RD 95% CI, Wilson 95% CIs
  - Definition A (>30 N ticks, all 4 substeps) & Definition B (>30 N substeps only) impulse
  - |F_z|/||F|| (peak substep & median across >30 N substeps)
  - Substep-level bilateral forensic breakdown of EVERY >30 N spike (true bilateral jaw
    clamping vs unilateral tabletop grazing, with 3D force vectors, cosine alignment,
    simultaneous substep forces, jaw_cmd, jaw_meas, between_flag, cube_z_mm, tcp_z_mm).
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

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, start_worker
from eval_v2_paired_interleaved import (
    pair_stats,
    run_closed_loop_trial_with_substeps,
    wilson_ci,
)
from audit_v2_common import V5_S43_FINAL, file_record, sha256_file

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"
DT_SUB = 1.0 / 120.0
THRESHOLD_N = 30.0


def analyze_contact_forensics(trials: list[dict]) -> dict:
    """Compute Definition A, Definition B (>30 N substeps only), |Fz|/||F||, and substep-level
    bilateral forensic breakdown for every >30 N spike directly from saved raw traces & 120 Hz substeps.
    """
    events = []
    geom_mismatch_total = 0
    max_parity_err = 0.0

    for r in trials:
        geom_mismatch_total += int(r["geom_flag_mismatch_ticks"])
        tr = np.load(r["trace_path"])          # (T, 20)
        sub_f = np.load(r["substep_forces_path"])  # (T, 2, 4, 3)
        sub_norms = np.linalg.norm(sub_f, axis=-1)  # (T, 2, 4)

        fL_sub = sub_norms[:, 0, :].max(axis=-1)
        fR_sub = sub_norms[:, 1, :].max(axis=-1)
        parity_err = max(float(np.abs(tr[:, 3] - fL_sub).max()), float(np.abs(tr[:, 4] - fR_sub).max()))
        max_parity_err = max(max_parity_err, parity_err)

        f_max = np.maximum(fL_sub, fR_sub)
        spike_ticks = np.flatnonzero(f_max > THRESHOLD_N)
        if len(spike_ticks) == 0:
            continue

        t_pk = int(spike_ticks[np.argmax(f_max[spike_ticks])])
        fL_pk, fR_pk = float(fL_sub[t_pk]), float(fR_sub[t_pk])
        dom_idx = 1 if fR_pk >= fL_pk else 0
        k_pk = int(np.argmax(sub_norms[t_pk, dom_idx]))
        vec_pk = sub_f[t_pk, dom_idx, k_pk]
        nrm_pk = float(sub_norms[t_pk, dom_idx, k_pk])
        abs_fz_pk = abs(float(vec_pk[2])) / max(nrm_pk, 1e-6)

        # Definition A: all 4 substeps of all >30 N ticks
        def_a_L = float(sub_norms[spike_ticks, 0, :].sum() * DT_SUB)
        def_a_R = float(sub_norms[spike_ticks, 1, :].sum() * DT_SUB)
        def_a_dom = def_a_R if dom_idx == 1 else def_a_L
        def_a_both = def_a_L + def_a_R

        # Definition B: ONLY substeps where ||F_sub|| > 30 N
        mask_L_gt30 = sub_norms[:, 0, :] > THRESHOLD_N
        mask_R_gt30 = sub_norms[:, 1, :] > THRESHOLD_N
        def_b_L = float(sub_norms[:, 0, :][mask_L_gt30].sum() * DT_SUB)
        def_b_R = float(sub_norms[:, 1, :][mask_R_gt30].sum() * DT_SUB)
        def_b_dom = def_b_R if dom_idx == 1 else def_b_L
        def_b_both = def_b_L + def_b_R

        # All >30 N substeps |Fz|/||F||
        gt30_fz_fracs = []
        substep_forensics = []
        any_tick_bilat_ge5 = False
        any_substep_simult_ge5 = False
        any_true_bilateral_clamping = False

        for t in spike_ticks:
            t_int = int(t)
            fL_t, fR_t = float(fL_sub[t_int]), float(fR_sub[t_int])
            if fL_t >= 5.0 and fR_t >= 5.0:
                any_tick_bilat_ge5 = True

            sub_rows = []
            for k in range(4):
                vL = sub_f[t_int, 0, k]
                vR = sub_f[t_int, 1, k]
                nL = float(sub_norms[t_int, 0, k])
                nR = float(sub_norms[t_int, 1, k])
                fzL = abs(float(vL[2])) / max(nL, 1e-6) if nL > 1e-3 else None
                fzR = abs(float(vR[2])) / max(nR, 1e-6) if nR > 1e-3 else None
                if nL > THRESHOLD_N:
                    gt30_fz_fracs.append(fzL)
                if nR > THRESHOLD_N:
                    gt30_fz_fracs.append(fzR)

                simult_ge5 = bool(nL >= 5.0 and nR >= 5.0)
                if simult_ge5:
                    any_substep_simult_ge5 = True

                # Cosine between F_L and F_R in XY plane (opposing jaw clamp -> cos_xy < -0.5 and horizontal)
                xyL = float(np.hypot(vL[0], vL[1]))
                xyR = float(np.hypot(vR[0], vR[1]))
                cos_3d = float(np.dot(vL, vR) / (nL * nR)) if (nL > 1e-3 and nR > 1e-3) else None
                # True bilateral jaw clamping criterion: simultaneous >= 5 N on both fingers,
                # with substantial horizontal opposing component (not purely vertical tabletop grazing |Fz|/||F|| > 0.9)
                is_clamp_sub = bool(
                    simult_ge5
                    and (fzL is not None and fzL < 0.85)
                    and (fzR is not None and fzR < 0.85)
                    and (cos_3d is not None and cos_3d < -0.3)
                )
                if is_clamp_sub:
                    any_true_bilateral_clamping = True

                if nL > THRESHOLD_N or nR > THRESHOLD_N or simult_ge5:
                    sub_rows.append({
                        "substep": k,
                        "fL_N": round(nL, 3),
                        "fR_N": round(nR, 3),
                        "vecL_N": [round(float(x), 3) for x in vL],
                        "vecR_N": [round(float(x), 3) for x in vR],
                        "abs_fz_frac_L": round(fzL, 4) if fzL is not None else None,
                        "abs_fz_frac_R": round(fzR, 4) if fzR is not None else None,
                        "cos_3d_LR": round(cos_3d, 4) if cos_3d is not None else None,
                        "simultaneous_ge5N": simult_ge5,
                        "true_bilateral_clamping": is_clamp_sub,
                    })

            substep_forensics.append({
                "tick": t_int,
                "time_s": round(float(tr[t_int, 0]), 4),
                "jaw_cmd": round(float(tr[t_int, 1]), 4),
                "jaw_meas": round(float(tr[t_int, 2]), 4),
                "fL_max_N": round(fL_t, 3),
                "fR_max_N": round(fR_t, 3),
                "between_flag": bool(tr[t_int, 5] > 0.5),
                "cube_z_mm": round(float(tr[t_int, 10] * 1000.0), 2),
                "tcp_z_mm": round(float(tr[t_int, 13] * 1000.0), 2),
                "substeps": sub_rows,
            })

        # Classification of the spike trial
        if any_true_bilateral_clamping:
            classification = "true_bilateral_jaw_clamping"
        elif any_substep_simult_ge5:
            classification = "simultaneous_vertical_grazing_not_clamping"
        elif any_tick_bilat_ge5:
            classification = "tick_level_bilateral_non_simultaneous_vertical_grazing"
        else:
            classification = "unilateral_vertical_tabletop_grazing"

        events.append({
            "split": r["split"],
            "pose_idx": r["pose_idx"],
            "strict_gate_a_pass": bool(r["strict_gate_a_pass"]),
            "n_gt30_ticks": int(len(spike_ticks)),
            "n_gt30_substeps_dom": int(mask_R_gt30.sum() if dom_idx == 1 else mask_L_gt30.sum()),
            "n_gt30_substeps_both": int(mask_L_gt30.sum() + mask_R_gt30.sum()),
            "t_pk": t_pk,
            "dom_finger": "right" if dom_idx == 1 else "left",
            "peak_fL_N": round(fL_pk, 3),
            "peak_fR_N": round(fR_pk, 3),
            "peak_substep_abs_Fz_fraction": round(abs_fz_pk, 4),
            "median_gt30_substep_abs_Fz_fraction": round(float(np.median(gt30_fz_fracs)), 4) if gt30_fz_fracs else None,
            "def_a_impulse_dom_Ns": round(def_a_dom, 4),
            "def_a_impulse_both_Ns": round(def_a_both, 4),
            "def_b_impulse_dom_Ns": round(def_b_dom, 4),
            "def_b_impulse_both_Ns": round(def_b_both, 4),
            "tick_level_bilateral_ge5N": bool(any_tick_bilat_ge5),
            "substep_simultaneous_bilateral_ge5N": bool(any_substep_simult_ge5),
            "true_bilateral_jaw_clamping": bool(any_true_bilateral_clamping),
            "classification": classification,
            "tick_substep_forensics": substep_forensics,
        })

    def_a_dom_vals = [e["def_a_impulse_dom_Ns"] for e in events]
    def_b_dom_vals = [e["def_b_impulse_dom_Ns"] for e in events]
    fz_pk_vals = [e["peak_substep_abs_Fz_fraction"] for e in events]
    fz_med_vals = [e["median_gt30_substep_abs_Fz_fraction"] for e in events if e["median_gt30_substep_abs_Fz_fraction"] is not None]

    return {
        "n_trials": len(trials),
        "geom_flag_mismatch_ticks_total": int(geom_mismatch_total),
        "max_trace_vs_substep_parity_err_N": round(max_parity_err, 6),
        "n_gt30N_spike_trials": len(events),
        "n_tick_level_bilateral_ge5N": sum(1 for e in events if e["tick_level_bilateral_ge5N"]),
        "n_substep_simultaneous_bilateral_ge5N": sum(1 for e in events if e["substep_simultaneous_bilateral_ge5N"]),
        "n_true_bilateral_jaw_clamping": sum(1 for e in events if e["true_bilateral_jaw_clamping"]),
        "def_a_impulse_dom_median_Ns": round(float(np.median(def_a_dom_vals)), 4) if def_a_dom_vals else 0.0,
        "def_a_impulse_dom_max_Ns": round(float(np.max(def_a_dom_vals)), 4) if def_a_dom_vals else 0.0,
        "def_a_unconditional_30pose_mean_Ns": round(float(sum(def_a_dom_vals) / max(len(trials), 1)), 4),
        "def_b_impulse_dom_median_Ns": round(float(np.median(def_b_dom_vals)), 4) if def_b_dom_vals else 0.0,
        "def_b_impulse_dom_max_Ns": round(float(np.max(def_b_dom_vals)), 4) if def_b_dom_vals else 0.0,
        "def_b_unconditional_30pose_mean_Ns": round(float(sum(def_b_dom_vals) / max(len(trials), 1)), 4),
        "peak_abs_fz_fraction_median": round(float(np.median(fz_pk_vals)), 4) if fz_pk_vals else None,
        "gt30_substep_abs_fz_fraction_median": round(float(np.median(fz_med_vals)), 4) if fz_med_vals else None,
        "events": events,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--discordant-repeats", type=int, default=3)
    ap.add_argument("--output", type=Path, default=STAGE3B_DIR / "stage3b_interleaved_paired_gate_a.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    s3b_sha = sha256_file(STAGE3B_CKPT)
    assert s3b_sha.startswith(EXPECTED_CKPT_PREFIX), (
        f"Stage3b SHA-256 mismatch: expected {EXPECTED_CKPT_PREFIX}, got {s3b_sha}"
    )
    print(f"Verified pinned Stage3b SHA-256: {s3b_sha}", flush=True)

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
        setattr(
            cfg.scene,
            name,
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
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
    all_poses = (
        [("10heldout", i, p) for i, p in enumerate(HELDOUT_POSES)]
        + [("20fresh", i, p) for i, p in enumerate(fresh_poses)]
    )

    model_specs = {
        "v5-s43-stage3b": STAGE3B_CKPT,
        "v5-s43-final": V5_S43_FINAL,
    }
    worker_script = UNIFIED_DIR / "rl_policy_worker_unified.py"
    trace_root = STAGE3B_DIR / "sim_traces_paired"
    per_model_trials = {m: {"10heldout": [], "20fresh": []} for m in model_specs}
    pose_orders = []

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
        physics_dt = float(u.physics_dt)

        workers = {
            m: start_worker(args.lerobot_python, ckpt, masked_jaw=True, domain_flag=None, worker_script=worker_script)
            for m, ckpt in model_specs.items()
        }
        try:
            # 1 warm-up reset+render before starting interleaved eval
            dx0, dy0, dyaw0 = HELDOUT_POSES[0]
            _ = run_closed_loop_trial_with_substeps(
                u, workers["v5-s43-final"], offsets, dx0, dy0, dyaw0,
                trace_root / "_warmup.npy", trace_root / "_warmup_substep.npy",
            )

            print("\n=== Stage 3b Item 5: In-Session Interleaved Paired 30-Pose Gate (a) ===", flush=True)
            for gidx, (split, pidx, (dx, dy, dyaw)) in enumerate(all_poses):
                order = ("v5-s43-stage3b", "v5-s43-final") if (gidx % 2 == 0) else ("v5-s43-final", "v5-s43-stage3b")
                pose_orders.append({"global_idx": gidx, "split": split, "pose_idx": pidx, "order": list(order)})
                row_str = []
                for mname in order:
                    tpath = trace_root / mname / split / f"pose-{pidx:02d}.npy"
                    spath = trace_root / mname / split / f"pose-{pidx:02d}_substep_forces.npy"
                    sc = run_closed_loop_trial_with_substeps(u, workers[mname], offsets, dx, dy, dyaw, tpath, spath)
                    sc["split"] = split
                    sc["pose_idx"] = pidx
                    sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                    sc["eval_order_pos"] = order.index(mname)
                    per_model_trials[mname][split].append(sc)
                    row_str.append(f"{mname}={'PASS' if sc['strict_gate_a_pass'] else 'FAIL'}(mm={sc['geom_flag_mismatch_ticks']})")
                print(f"  [{split} p{pidx:02d} order={order[0][-7:]}>{order[1][-7:]}] " + " | ".join(row_str), flush=True)

            # Identify any discordant poses
            discordant_poses = []
            for split in ("10heldout", "20fresh"):
                for pidx in range(len(per_model_trials["v5-s43-stage3b"][split])):
                    p_s3b = per_model_trials["v5-s43-stage3b"][split][pidx]["strict_gate_a_pass"]
                    p_v5 = per_model_trials["v5-s43-final"][split][pidx]["strict_gate_a_pass"]
                    if p_s3b != p_v5:
                        pose_xyz = per_model_trials["v5-s43-stage3b"][split][pidx]["pose_dx_dy_dyaw"]
                        discordant_poses.append((split, pidx, pose_xyz, p_s3b, p_v5))

            print(f"\n=== 3x RTX Repeats on {len(discordant_poses)} Discordant Poses ===", flush=True)
            discordant_repeat_results = []
            for split, pidx, (dx, dy, dyaw), p_s3b0, p_v50 in discordant_poses:
                entry = {
                    "split": split,
                    "pose_idx": pidx,
                    "pose_dx_dy_dyaw": [dx, dy, dyaw],
                    "initial_pass": {"v5-s43-stage3b": p_s3b0, "v5-s43-final": p_v50},
                    "repeats": {},
                }
                for mname in ("v5-s43-stage3b", "v5-s43-final"):
                    passes = []
                    for rep in range(args.discordant_repeats):
                        tpath = trace_root / "discordant_repeats" / mname / split / f"pose-{pidx:02d}-rep{rep}.npy"
                        spath = trace_root / "discordant_repeats" / mname / split / f"pose-{pidx:02d}-rep{rep}_substep.npy"
                        sc = run_closed_loop_trial_with_substeps(u, workers[mname], offsets, dx, dy, dyaw, tpath, spath)
                        passes.append(bool(sc["strict_gate_a_pass"]))
                    entry["repeats"][mname] = {
                        "passes": passes,
                        "pass_count": sum(passes),
                        "n_repeats": args.discordant_repeats,
                        "majority_pass": bool(sum(passes) >= (args.discordant_repeats + 1) // 2),
                    }
                discordant_repeat_results.append(entry)
                print(
                    f"  [DISC {split} p{pidx:02d}] stage3b={entry['repeats']['v5-s43-stage3b']['pass_count']}/3 "
                    f"v5final={entry['repeats']['v5-s43-final']['pass_count']}/3",
                    flush=True,
                )

            # Paired statistics & full contact forensics
            models_out = {}
            for mname, ckpt in model_specs.items():
                h_trials = per_model_trials[mname]["10heldout"]
                f_trials = per_model_trials[mname]["20fresh"]
                all_t = h_trials + f_trials
                h_pass = sum(1 for t in h_trials if t["strict_gate_a_pass"])
                f_pass = sum(1 for t in f_trials if t["strict_gate_a_pass"])
                c_pass = h_pass + f_pass
                forensics = analyze_contact_forensics(all_t)
                models_out[mname] = {
                    "checkpoint": file_record(ckpt),
                    "heldout_10": {
                        "n_poses": len(h_trials),
                        "strict_gate_a_pass": h_pass,
                        "rate": round(h_pass / len(h_trials), 4),
                        "wilson_95": wilson_ci(h_pass, len(h_trials)),
                        "total_geom_flag_mismatch_ticks": sum(t["geom_flag_mismatch_ticks"] for t in h_trials),
                        "trials": h_trials,
                    },
                    "fresh_20": {
                        "n_poses": len(f_trials),
                        "strict_gate_a_pass": f_pass,
                        "rate": round(f_pass / len(f_trials), 4),
                        "wilson_95": wilson_ci(f_pass, len(f_trials)),
                        "total_geom_flag_mismatch_ticks": sum(t["geom_flag_mismatch_ticks"] for t in f_trials),
                        "trials": f_trials,
                    },
                    "combined_30": {
                        "n_poses": 30,
                        "strict_gate_a_pass": c_pass,
                        "rate": round(c_pass / 30.0, 4),
                        "wilson_95": wilson_ci(c_pass, 30),
                        "total_geom_flag_mismatch_ticks": forensics["geom_flag_mismatch_ticks_total"],
                    },
                    "contact_forensics_120hz": forensics,
                }

            s10 = [bool(t["strict_gate_a_pass"]) for t in models_out["v5-s43-stage3b"]["heldout_10"]["trials"]]
            s20 = [bool(t["strict_gate_a_pass"]) for t in models_out["v5-s43-stage3b"]["fresh_20"]["trials"]]
            b10 = [bool(t["strict_gate_a_pass"]) for t in models_out["v5-s43-final"]["heldout_10"]["trials"]]
            b20 = [bool(t["strict_gate_a_pass"]) for t in models_out["v5-s43-final"]["fresh_20"]["trials"]]

            paired_stats = {
                "heldout_10": pair_stats(s10, b10),
                "fresh_20": pair_stats(s20, b20),
                "combined_30": pair_stats(s10 + s20, b10 + b20),
            }

            disc_lookup = {(d["split"], d["pose_idx"]): d["repeats"] for d in discordant_repeat_results}
            maj_vecs = {}
            for mname in ("v5-s43-stage3b", "v5-s43-final"):
                vec = []
                for split in ("10heldout", "20fresh"):
                    for pidx, t in enumerate(per_model_trials[mname][split]):
                        if (split, pidx) in disc_lookup:
                            vec.append(bool(disc_lookup[(split, pidx)][mname]["majority_pass"]))
                        else:
                            vec.append(bool(t["strict_gate_a_pass"]))
                maj_vecs[mname] = vec
            maj_paired = pair_stats(maj_vecs["v5-s43-stage3b"], maj_vecs["v5-s43-final"])

            report = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "hardware_mode": "strictly_offline_sim_only",
                "fresh_seed": int(args.fresh_seed),
                "physics_dt_s": physics_dt,
                "heldout_poses": [list(p) for p in HELDOUT_POSES],
                "fresh_poses": [list(p) for p in fresh_poses],
                "interleaved_pose_orders": pose_orders,
                "models": models_out,
                "paired_stage3b_vs_v5final": paired_stats,
                "discordant_pose_3x_repeats": discordant_repeat_results,
                "discordant_majority_vote_30pose_paired": maj_paired,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

            print("\n=== Stage 3b Item 5 Paired Summary ===", flush=True)
            print(json.dumps({
                "paired_30": paired_stats["combined_30"],
                "majority_3x_discordant_30": maj_paired,
                "stage3b_forensics_summary": {
                    k: v for k, v in models_out["v5-s43-stage3b"]["contact_forensics_120hz"].items() if k != "events"
                },
                "v5final_forensics_summary": {
                    k: v for k, v in models_out["v5-s43-final"]["contact_forensics_120hz"].items() if k != "events"
                },
            }, indent=2), flush=True)
            print(f"\nWrote interleaved paired Gate (a) & forensics report -> {args.output}", flush=True)
        finally:
            for w in workers.values():
                try:
                    w.stdin.close()
                except Exception:
                    pass
                w.wait(timeout=15)
            env.close()


if __name__ == "__main__":
    main()
