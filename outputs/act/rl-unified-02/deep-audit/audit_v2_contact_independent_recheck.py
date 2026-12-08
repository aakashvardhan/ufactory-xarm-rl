"""Independent Python/NumPy forensic reconstructor for Audit 5 (all 34 >30 N spikes in the 90 interleaved trials).

Uses ONLY existing captures:
  - outputs/act/rl-unified-02/deep-audit/v2_interleaved_traces/{v5-s43-final,v4-s42-final,r18pt-30k}/{10heldout,20fresh}/pose-*.npy
  - companion *_substep_forces.npy (T, 2, 4, 3) from ContactSensorCfg filtered to {ENV_REGEX_NS}/Object
  - outputs/act/rl-unified-02/pvd_pose09_trace.npy and outputs/act/rl-unified-02/pvd/*.ovd

Produces a 34-row ledger with exact timestamps, contacting body pairs, jaw state, signed F_z / |F_z|/||F||,
finger-to-cube vertical clearance geometry, per-pair impulses under explicit definitions, and independent
classification (tabletop_grazing | bilateral_cube_clamping | other_contact | mixed | unresolved).
"""
import json
import sys
from pathlib import Path

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from independent_scorer import score_raw_trace
from audit_v2_common import build_sha256_manifest

DT_SUB = 1.0 / 120.0  # 120 Hz PhysX substep (decimation=4 at 30 Hz control)
CUBE_EDGE = 0.058     # 58 mm paper cube


def check_substep_nonoverlap(sub_f: np.ndarray) -> dict:
    """Verify whether consecutive 30 Hz ticks share overlapping substeps (history_length=4, decimation=4)."""
    # Compare tick t's last 3 substeps with tick t+1's first 3 substeps (for non-zero ticks)
    nz = np.linalg.norm(sub_f, axis=-1).max(axis=(1, 2)) > 1.0
    nz_idx = np.flatnonzero(nz)
    exact_shift_matches = 0
    checked = 0
    for t in nz_idx:
        if t + 1 < len(sub_f) and nz[t + 1]:
            checked += 1
            if np.allclose(sub_f[t, :, 1:, :], sub_f[t + 1, :, :-1, :], atol=1e-5):
                exact_shift_matches += 1
    return {"checked_adjacent_nonzero_pairs": int(checked), "exact_shift_overlap_matches": int(exact_shift_matches)}


def analyze_event(tr: np.ndarray, sub_f: np.ndarray, model: str, split: str, pose_idx: int) -> dict | None:
    fL_tr = tr[:, 3]
    fR_tr = tr[:, 4]
    f_max_tr = np.maximum(fL_tr, fR_tr)
    spike_ticks = np.flatnonzero(f_max_tr > 30.0)
    if len(spike_ticks) == 0:
        return None

    # Verify trace.npy col 3/4 matches max substep norm in sub_f
    sub_norms = np.linalg.norm(sub_f, axis=-1)  # (T, 2, 4)
    fL_sub_max = sub_norms[:, 0, :].max(axis=-1)
    fR_sub_max = sub_norms[:, 1, :].max(axis=-1)
    parity_err_L = float(np.abs(fL_tr - fL_sub_max).max())
    parity_err_R = float(np.abs(fR_tr - fR_sub_max).max())

    sc = score_raw_trace(
        AUDIT_DIR / "v2_interleaved_traces" / model / split / f"pose-{pose_idx:02d}.npy"
    )
    close_t = sc.get("first_close_request_tick")
    both_t = sc.get("first_both_fingers_force_tick")
    lift_t = sc.get("first_lift_20mm_tick")

    # Peak tick across the >30 N ticks
    t_pk = int(spike_ticks[np.argmax(f_max_tr[spike_ticks])])
    t0_s = float(tr[spike_ticks[0], 0])
    t1_s = float(tr[spike_ticks[-1], 0])
    t_pk_s = float(tr[t_pk, 0])

    # Per-tick bilateral check across ALL >30 N ticks (not just peak tick!)
    # Check both tick-level (max over 4 substeps) AND substep-level (simultaneous in same 120 Hz substep)
    bilat_ticks_gt5 = []
    bilat_ticks_gt1 = []
    bilat_substeps_gt5 = 0
    bilat_substeps_gt1 = 0
    horiz_ticks = []  # ticks where |Fz|/||F|| < 0.5 at peak substep

    for t in spike_ticks:
        fl, fr = float(fL_tr[t]), float(fR_tr[t])
        if fl >= 5.0 and fr >= 5.0:
            bilat_ticks_gt5.append(int(t))
        if fl >= 1.0 and fr >= 1.0:
            bilat_ticks_gt1.append(int(t))
        for k in range(4):
            nl, nr = float(sub_norms[t, 0, k]), float(sub_norms[t, 1, k])
            if max(nl, nr) > 30.0:
                if min(nl, nr) >= 5.0:
                    bilat_substeps_gt5 += 1
                if min(nl, nr) >= 1.0:
                    bilat_substeps_gt1 += 1
        dom_i = 1 if fr >= fl else 0
        k_m = int(np.argmax(sub_norms[t, dom_i]))
        vec = sub_f[t, dom_i, k_m]
        nrm = float(sub_norms[t, dom_i, k_m])
        if nrm > 1e-6 and abs(float(vec[2])) / nrm < 0.5:
            horiz_ticks.append(int(t))

    # Peak substep vector details at t_pk
    fL_pk, fR_pk = float(fL_tr[t_pk]), float(fR_tr[t_pk])
    dom_idx = 1 if fR_pk >= fL_pk else 0
    dom_name = "right_finger" if dom_idx == 1 else "left_finger"
    oth_idx = 1 - dom_idx
    oth_name = "left_finger" if dom_idx == 1 else "right_finger"

    k_pk = int(np.argmax(sub_norms[t_pk, dom_idx]))
    vec_dom_pk = sub_f[t_pk, dom_idx, k_pk]
    norm_dom_pk = float(sub_norms[t_pk, dom_idx, k_pk])
    fxy_dom_pk = float(np.linalg.norm(vec_dom_pk[:2]))
    fz_dom_pk = float(vec_dom_pk[2])
    abs_fz_frac = abs(fz_dom_pk) / max(norm_dom_pk, 1e-6)
    vec_oth_pk = sub_f[t_pk, oth_idx, k_pk]
    norm_oth_same_sub = float(sub_norms[t_pk, oth_idx, k_pk])

    # Impulse calculations (explicit definitions):
    # Def A (Audit 5 v2 original): scalar sum ||F_sub|| * (1/120) over all 4 substeps of all >30 N ticks, per finger pair
    J_L_all_gt30ticks = float(sub_norms[spike_ticks, 0, :].sum() * DT_SUB)
    J_R_all_gt30ticks = float(sub_norms[spike_ticks, 1, :].sum() * DT_SUB)
    J_dom_all_gt30ticks = J_R_all_gt30ticks if dom_idx == 1 else J_L_all_gt30ticks
    J_total_both_gt30ticks = J_L_all_gt30ticks + J_R_all_gt30ticks

    # Def B (strict >30 N substeps only): scalar sum ||F_sub|| * (1/120) ONLY over substeps with ||F_sub|| > 30 N
    sub_L_all = sub_norms[spike_ticks, 0, :]
    sub_R_all = sub_norms[spike_ticks, 1, :]
    J_L_gt30sub = float(sub_L_all[sub_L_all > 30.0].sum() * DT_SUB)
    J_R_gt30sub = float(sub_R_all[sub_R_all > 30.0].sum() * DT_SUB)
    J_total_gt30sub = J_L_gt30sub + J_R_gt30sub

    # Def C (contiguous contact episode around peak): expand from spike_ticks while max(fL, fR) > 1.0 N
    # (or full grasp window)
    # Vector impulse over >30 N ticks for dominant finger
    Jvec_dom = sub_f[spike_ticks, dom_idx].reshape(-1, 3).sum(axis=0) * DT_SUB
    Jvec_L = sub_f[spike_ticks, 0].reshape(-1, 3).sum(axis=0) * DT_SUB
    Jvec_R = sub_f[spike_ticks, 1].reshape(-1, 3).sum(axis=0) * DT_SUB

    # Jaw state across the >30 N window
    jaw_cmd_first = float(tr[spike_ticks[0], 1])
    jaw_cmd_pk = float(tr[t_pk, 1])
    jaw_cmd_max = float(tr[spike_ticks, 1].max())
    jaw_meas_first = float(tr[spike_ticks[0], 2])
    jaw_meas_pk = float(tr[t_pk, 2])
    jaw_meas_max = float(tr[spike_ticks, 2].max())

    # Kinematics at t_pk
    cube_z_pk_mm = float(tr[t_pk, 10] * 1000.0)
    cube_lift_pk_mm = float((tr[t_pk, 10] - tr[0, 10]) * 1000.0)
    tcp_z_pk_mm = float(tr[t_pk, 13] * 1000.0)
    across_pk_mm = float(tr[t_pk, 14] * 1000.0)
    half_span_pk_mm = float(tr[t_pk, 15] * 1000.0)
    between_pk = bool(tr[t_pk, 5] > 0.5)

    # Which body pairs are active (> 1 N) during > 30 N ticks?
    active_pairs = []
    if fL_tr[spike_ticks].max() > 1.0:
        active_pairs.append("left_finger<->Object(cube)")
    if fR_tr[spike_ticks].max() > 1.0:
        active_pairs.append("right_finger<->Object(cube)")

    # Independent classification:
    # CRITICAL FACT: ContactSensor is filtered strictly to {ENV_REGEX_NS}/Object (the paper cube).
    # It NEVER reports direct finger<->tabletop forces! Every nonzero force here is finger<->cube.
    # Let's distinguish:
    #   - bilateral_cube_clamping: both fingers contact cube simultaneously (>=5 N on both at >30 N substep/tick)
    #     with jaw closing/closed (jaw_meas > 0.05 or jaw_cmd > 0.1) and significant horizontal clamping or bilateral squeeze.
    #   - mixed: some >30 N ticks are unilateral vertical finger-on-cube-top crush AND other >30 N ticks have bilateral contact (>=5 N on both).
    #   - other_contact: unilateral finger-to-cube vertical top-face crush/pinch (finger pressing down on cube top against table, Fz > 0, |Fz|/||F|| > 0.85, other finger < 1 N).
    #     NOTE: NOT direct finger-to-tabletop grazing, because sensor is filtered to Object (cube)!
    #     (Direct finger-to-tabletop contact is unobservable in these 90 captures because no table sensor or .ovd exists.)
    has_bilat_5N_tick = len(bilat_ticks_gt5) > 0
    has_bilat_5N_sub = bilat_substeps_gt5 > 0
    all_ticks_bilat_5N = len(bilat_ticks_gt5) == len(spike_ticks)

    if all_ticks_bilat_5N and has_bilat_5N_sub:
        cls = "bilateral_cube_clamping"
        rationale = "Both fingers simultaneously >=5 N on Object(cube) across all >30 N ticks"
    elif has_bilat_5N_tick:
        cls = "mixed"
        rationale = (
            f"Unilateral finger-on-cube vertical press ({dom_name}<->Object, Fz={fz_dom_pk:+.1f}N, |Fz|/||F||={abs_fz_frac:.3f}) "
            f"plus {len(bilat_ticks_gt5)}/{len(spike_ticks)} >30 N ticks with bilateral >=5 N cube contact "
            f"({bilat_substeps_gt5} simultaneous bilateral >30 N substeps; jaw_meas_max={jaw_meas_max:.3f})"
        )
    elif abs_fz_frac >= 0.85 and fz_dom_pk > 0.0 and cube_lift_pk_mm < 5.0:
        cls = "other_contact"
        rationale = (
            f"Unilateral {dom_name}<->Object(cube) vertical top-face press/pinch against table "
            f"(Fz={fz_dom_pk:+.1f}N upward on finger, |Fz|/||F||={abs_fz_frac:.3f}, other_finger={norm_oth_same_sub:.2f}N, "
            f"cube_lift={cube_lift_pk_mm:.2f}mm, jaw_meas_pk={jaw_meas_pk:.3f}). "
            f"NOT direct finger<->tabletop grazing (sensor is filtered exclusively to Object)."
        )
    else:
        cls = "other_contact"
        rationale = (
            f"Unilateral {dom_name}<->Object(cube) oblique/side contact "
            f"(Fz={fz_dom_pk:+.1f}N, Fxy={fxy_dom_pk:.1f}N, |Fz|/||F||={abs_fz_frac:.3f}, "
            f"other_finger={norm_oth_same_sub:.2f}N, cube_lift={cube_lift_pk_mm:.2f}mm)"
        )

    return {
        "model": model,
        "split": split,
        "pose_idx": pose_idx,
        "trial_id": f"{model}/{split}/pose-{pose_idx:02d}",
        "strict_pass": bool(sc["close_follows_entry"] and sc.get("first_both_fingers_force_tick") is not None and sc.get("first_lift_20mm_tick") is not None and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"] and sc["settled_1s_in_bowl"] and sc["geom_flag_mismatch_ticks"] == 0),
        "n_ticks_gt_30N": int(len(spike_ticks)),
        "tick_range_gt_30N": [int(spike_ticks[0]), int(spike_ticks[-1])],
        "t_range_s": [round(t0_s, 3), round(t1_s, 3)],
        "peak_tick": t_pk,
        "peak_t_s": round(t_pk_s, 3),
        "close_cmd_tick": close_t,
        "both_fingers_tick": both_t,
        "lift_20mm_tick": lift_t,
        "active_body_pairs": active_pairs,
        "dom_finger": dom_name,
        "fL_pk_N": round(fL_pk, 3),
        "fR_pk_N": round(fR_pk, 3),
        "pk_substep_vec_dom_N": [round(float(x), 3) for x in vec_dom_pk],
        "pk_substep_Fz_N": round(fz_dom_pk, 3),
        "pk_substep_Fxy_N": round(fxy_dom_pk, 3),
        "pk_substep_abs_Fz_ratio": round(abs_fz_frac, 4),
        "pk_substep_other_N": round(norm_oth_same_sub, 3),
        "jaw_cmd_first_pk_max": [round(jaw_cmd_first, 4), round(jaw_cmd_pk, 4), round(jaw_cmd_max, 4)],
        "jaw_meas_first_pk_max": [round(jaw_meas_first, 4), round(jaw_meas_pk, 4), round(jaw_meas_max, 4)],
        "between_at_pk": between_pk,
        "cube_lift_pk_mm": round(cube_lift_pk_mm, 2),
        "cube_z_pk_mm": round(cube_z_pk_mm, 2),
        "tcp_z_pk_mm": round(tcp_z_pk_mm, 2),
        "across_pk_mm": round(across_pk_mm, 2),
        "half_span_pk_mm": round(half_span_pk_mm, 2),
        "n_bilat_ticks_ge5N": len(bilat_ticks_gt5),
        "n_bilat_ticks_ge1N": len(bilat_ticks_gt1),
        "n_bilat_substeps_ge5N_during_gt30N": bilat_substeps_gt5,
        "n_bilat_substeps_ge1N_during_gt30N": bilat_substeps_gt1,
        "n_horiz_ticks": len(horiz_ticks),
        "impulse_defA_L_Ns": round(J_L_all_gt30ticks, 4),
        "impulse_defA_R_Ns": round(J_R_all_gt30ticks, 4),
        "impulse_defA_dom_Ns": round(J_dom_all_gt30ticks, 4),
        "impulse_defA_both_Ns": round(J_total_both_gt30ticks, 4),
        "impulse_defB_gt30sub_L_Ns": round(J_L_gt30sub, 4),
        "impulse_defB_gt30sub_R_Ns": round(J_R_gt30sub, 4),
        "impulse_defB_gt30sub_both_Ns": round(J_total_gt30sub, 4),
        "impulse_vec_dom_Jz_Ns": round(float(Jvec_dom[2]), 4),
        "impulse_vec_dom_Jxy_Ns": round(float(np.linalg.norm(Jvec_dom[:2])), 4),
        "trace_vs_substep_parity_err_N": round(max(parity_err_L, parity_err_R), 6),
        "classification": cls,
        "rationale": rationale,
    }


def main():
    root_traces = AUDIT_DIR / "v2_interleaved_traces"
    ledger = []
    overlap_checks = []
    for model in ("v5-s43-final", "v4-s42-final", "r18pt-30k"):
        for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
            for idx in range(n_poses):
                tp = root_traces / model / split / f"pose-{idx:02d}.npy"
                sp = root_traces / model / split / f"pose-{idx:02d}_substep_forces.npy"
                tr = np.load(tp)
                sub_f = np.load(sp)
                ev = analyze_event(tr, sub_f, model, split, idx)
                if ev is not None:
                    ledger.append(ev)
                    overlap_checks.append(check_substep_nonoverlap(sub_f))

    # Summarize per model
    summary = {}
    for model in ("v5-s43-final", "v4-s42-final", "r18pt-30k"):
        rows = [r for r in ledger if r["model"] == model]
        summary[model] = {
            "n_events": len(rows),
            "class_counts": {c: sum(1 for r in rows if r["classification"] == c) for c in sorted(set(r["classification"] for r in rows))},
            "n_any_bilat_ge5N_tick": sum(1 for r in rows if r["n_bilat_ticks_ge5N"] > 0),
            "n_any_bilat_ge5N_substep": sum(1 for r in rows if r["n_bilat_substeps_ge5N_during_gt30N"] > 0),
            "median_defA_dom_Ns": round(float(np.median([r["impulse_defA_dom_Ns"] for r in rows])), 4),
            "median_defA_both_Ns": round(float(np.median([r["impulse_defA_both_Ns"] for r in rows])), 4),
            "median_defB_gt30sub_both_Ns": round(float(np.median([r["impulse_defB_gt30sub_both_Ns"] for r in rows])), 4),
            "median_abs_Fz_ratio": round(float(np.median([r["pk_substep_abs_Fz_ratio"] for r in rows])), 4),
            "n_Fz_positive": sum(1 for r in rows if r["pk_substep_Fz_N"] > 0),
        }

    ratios = {
        "r18_over_v5_defA_dom": round(summary["r18pt-30k"]["median_defA_dom_Ns"] / summary["v5-s43-final"]["median_defA_dom_Ns"], 3),
        "r18_over_v5_defA_both": round(summary["r18pt-30k"]["median_defA_both_Ns"] / summary["v5-s43-final"]["median_defA_both_Ns"], 3),
        "r18_over_v5_defB_gt30sub_both": round(summary["r18pt-30k"]["median_defB_gt30sub_both_Ns"] / summary["v5-s43-final"]["median_defB_gt30sub_both_Ns"], 3),
    }

    total_checked_pairs = sum(x["checked_adjacent_nonzero_pairs"] for x in overlap_checks)
    total_overlap_matches = sum(x["exact_shift_overlap_matches"] for x in overlap_checks)

    out = {
        "sha256_manifest": build_sha256_manifest(),
        "sensor_filter_fact": {
            "contact_sensor_prim_paths": [
                "{ENV_REGEX_NS}/Robot/gripper/left_finger",
                "{ENV_REGEX_NS}/Robot/gripper/right_finger",
            ],
            "filter_prim_paths_expr": ["{ENV_REGEX_NS}/Object"],
            "observes_direct_tabletop_contact": False,
            "ovd_captures_exist_for_90_interleaved_trials": False,
            "existing_ovd_files": [
                "outputs/act/rl-unified-02/pvd/2026_12_08_02_01_32_01_rec.ovd (pvd_pose07, 15.13 MB)",
                "outputs/act/rl-unified-02/pvd/2026_12_08_02_02_47_01_rec.ovd (pvd_pose09, 5.88 MB)",
                "outputs/act/rl-unified-02/pvd/tmp.ovd (33.1 KB)",
            ],
        },
        "substep_nonoverlap_check": {
            "checked_adjacent_nonzero_pairs": total_checked_pairs,
            "exact_shift_overlap_matches": total_overlap_matches,
        },
        "n_total_gt30N_events": len(ledger),
        "per_model_summary": summary,
        "impulse_ratios_r18_over_v5": ratios,
        "ledger_34_events": ledger,
    }

    out_path = AUDIT_DIR / "v2_audit5_independent_recheck.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Total >30 N events: {len(ledger)}")
    print("Substep non-overlap check:", out["substep_nonoverlap_check"])
    print("Per-model summary:", json.dumps(summary, indent=2))
    print("Ratios (r18 / v5):", json.dumps(ratios, indent=2))
    print("\n--- 34-ROW LEDGER PREVIEW ---")
    for i, r in enumerate(ledger, 1):
        print(
            f"{i:2d}. {r['trial_id']:32s} t={r['peak_t_s']:5.3f}s (tk {r['tick_range_gt_30N'][0]:2d}-{r['tick_range_gt_30N'][1]:2d}, n={r['n_ticks_gt_30N']:2d}) | "
            f"L={r['fL_pk_N']:5.1f} R={r['fR_pk_N']:5.1f} | Fz={r['pk_substep_Fz_N']:+6.1f} (|Fz|/F={r['pk_substep_abs_Fz_ratio']:.3f}) | "
            f"jaw={r['jaw_cmd_first_pk_max'][1]:.2f}/{r['jaw_meas_first_pk_max'][1]:.2f} | "
            f"bi5={r['n_bilat_ticks_ge5N']}/{r['n_bilat_substeps_ge5N_during_gt30N']} | "
            f"JA_L={r['impulse_defA_L_Ns']:.3f} JA_R={r['impulse_defA_R_Ns']:.3f} JB={r['impulse_defB_gt30sub_both_Ns']:.3f} | {r['classification']}"
        )


if __name__ == "__main__":
    main()
