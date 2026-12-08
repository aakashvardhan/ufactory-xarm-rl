"""Audit 5 (v2): Substep contact-mechanics & OmniPVD .ovd impulse audit.

Audits:
  - pvd_pose09_trace.npy (+ .ovd integrity, SHA-256, and binary contact-record inspection in pvd/)
  - All 30 interleaved paired traces for v5-s43-final, v4-s42-final, and r18pt-30k together with
    their companion 120 Hz substep 3D force-vector arrays (T, 2, 4, 3).

For every > 30 N spike, separates unilateral open-finger tabletop grazing from bilateral jaw clamping
using:
  - Exact tick (relative to close_cmd, both_fingers_force, lift_20mm)
  - 120 Hz substep force-vector direction (F_z vs F_xy, |F_z|/||F|| verticality fraction)
  - Integrated contact impulse (N*s) over the spike window and full grasp
  - Cube lift and offset kinematics (cube_z_lift_mm, cube_across_mm, half_span_mm, jaw_meas, between).
"""
import argparse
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
from audit_v2_common import build_sha256_manifest, sha256_file

DT_SUBSTEP = 1.0 / 120.0  # 120 Hz PhysX substep (decimation=4 at 30 Hz control)


def inspect_ovd_file(path: Path) -> dict:
    raw = path.read_bytes()
    # Check OmniPVD ASCII/UTF-8 class tokens inside the binary stream
    tokens = {}
    for tok in (b"PxScene", b"PxRigidDynamic", b"PxShape", b"PxArticulation", b"PxContact", b"contact", b"OmniPvd"):
        tokens[tok.decode("ascii")] = int(raw.count(tok))
    return {
        "name": path.name,
        "path": str(path),
        "bytes": int(len(raw)),
        "sha256": sha256_file(path),
        "header_hex": raw[:16].hex(),
        "nonempty": bool(len(raw) > 0),
        "embedded_schema_token_counts": tokens,
    }


def substep_vector_metrics(sub_f: np.ndarray, spike_ticks: np.ndarray, t_rep: int, dom_finger_idx: int) -> dict:
    """Compute 120 Hz substep force-vector direction (F_z vs F_xy) & integrated contact impulse (N*s)."""
    # sub_f shape: (T, 2, 4, 3) -> world-frame normal force vectors in N
    # At representative spike tick t_rep, pick the peak substep for dominant finger
    f_sub_dom = sub_f[t_rep, dom_finger_idx]  # (4, 3)
    norms_dom = np.linalg.norm(f_sub_dom, axis=-1)
    k_pk = int(np.argmax(norms_dom))
    vec_pk = f_sub_dom[k_pk]  # (Fx, Fy, Fz)
    f_norm_pk = float(norms_dom[k_pk])
    f_xy_pk = float(np.linalg.norm(vec_pk[:2]))
    f_z_pk = float(vec_pk[2])
    abs_fz_frac = abs(f_z_pk) / max(f_norm_pk, 1e-6)
    fxy_frac = f_xy_pk / max(f_norm_pk, 1e-6)

    # Also compute both-finger peak tick substep vectors
    other_idx = 1 - dom_finger_idx
    f_sub_oth = sub_f[t_rep, other_idx]
    oth_norm_pk = float(np.linalg.norm(f_sub_oth, axis=-1).max())

    # Integrated contact impulse over all > 30 N spike ticks (N*s)
    # Scalar impulse = sum ||F_sub|| * dt_sub; vector impulse = sum F_sub * dt_sub
    sub_spike_dom = sub_f[spike_ticks, dom_finger_idx].reshape(-1, 3)
    sub_spike_oth = sub_f[spike_ticks, other_idx].reshape(-1, 3)
    j_scalar_spike_dom = float(np.linalg.norm(sub_spike_dom, axis=-1).sum() * DT_SUBSTEP)
    j_scalar_spike_oth = float(np.linalg.norm(sub_spike_oth, axis=-1).sum() * DT_SUBSTEP)
    j_vec_spike_dom = sub_spike_dom.sum(axis=0) * DT_SUBSTEP
    j_xy_spike_dom = float(np.linalg.norm(j_vec_spike_dom[:2]))
    j_z_spike_dom = float(j_vec_spike_dom[2])

    # Full-episode scalar impulse (N*s) per finger
    j_total_L = float(np.linalg.norm(sub_f[:, 0].reshape(-1, 3), axis=-1).sum() * DT_SUBSTEP)
    j_total_R = float(np.linalg.norm(sub_f[:, 1].reshape(-1, 3), axis=-1).sum() * DT_SUBSTEP)

    return {
        "peak_substep_idx_0to3": k_pk,
        "peak_substep_vec_N": [round(float(x), 3) for x in vec_pk],
        "peak_substep_norm_N": round(f_norm_pk, 3),
        "peak_substep_Fxy_N": round(f_xy_pk, 3),
        "peak_substep_Fz_N": round(f_z_pk, 3),
        "peak_substep_abs_Fz_fraction": round(abs_fz_frac, 4),
        "peak_substep_Fxy_fraction": round(fxy_frac, 4),
        "other_finger_peak_substep_norm_N": round(oth_norm_pk, 3),
        "spike_window_impulse_dom_Ns": round(j_scalar_spike_dom, 4),
        "spike_window_impulse_other_Ns": round(j_scalar_spike_oth, 4),
        "spike_window_impulse_dom_Jxy_Ns": round(j_xy_spike_dom, 4),
        "spike_window_impulse_dom_Jz_Ns": round(j_z_spike_dom, 4),
        "full_episode_impulse_L_Ns": round(j_total_L, 4),
        "full_episode_impulse_R_Ns": round(j_total_R, 4),
    }


def classify_spike(tr: np.ndarray, t_pk: int, sc: dict, sub_metrics: dict | None) -> str:
    fL, fR = float(tr[t_pk, 3]), float(tr[t_pk, 4])
    f_max, f_min = max(fL, fR), min(fL, fR)
    unilateral = (f_min < 5.0) or (f_max / max(f_min, 1e-6) > 3.0)
    dom_side = "right_finger" if fR >= fL else "left_finger"
    cube_lift_mm = float((tr[t_pk, 10] - tr[0, 10]) * 1000.0)
    close_t = sc.get("first_close_request_tick")
    both_t = sc.get("first_both_fingers_force_tick")
    lift_t = sc.get("first_lift_20mm_tick")

    dir_tag = ""
    if sub_metrics is not None:
        fz_fr = sub_metrics["peak_substep_abs_Fz_fraction"]
        dir_tag = f", |Fz|/||F||={fz_fr:.2f}, J_spike={sub_metrics['spike_window_impulse_dom_Ns']:.3f}N*s"

    if unilateral:
        if close_t is not None and t_pk < close_t:
            return f"unilateral_open_finger_pre_close_grazing ({dom_side}, lift={cube_lift_mm:.1f}mm{dir_tag})"
        if cube_lift_mm < 5.0 and (both_t is None or t_pk < both_t):
            return f"unilateral_tabletop_grazing_before_bilateral ({dom_side}, lift={cube_lift_mm:.1f}mm{dir_tag})"
        if lift_t is not None and t_pk >= lift_t:
            return f"unilateral_post_lift_shear_or_bowl ({dom_side}, lift={cube_lift_mm:.1f}mm{dir_tag})"
        return f"unilateral_mid_grasp_asymmetry ({dom_side}, lift={cube_lift_mm:.1f}mm{dir_tag})"
    else:
        if cube_lift_mm < 5.0:
            return f"bilateral_tabletop_jaw_clamp (lift={cube_lift_mm:.1f}mm{dir_tag})"
        return f"bilateral_carry_jaw_clamp (lift={cube_lift_mm:.1f}mm{dir_tag})"


def audit_trace(trace_path: Path, substep_path: Path | None, label: str) -> dict:
    tr = np.load(trace_path)
    sub_f = np.load(substep_path) if (substep_path is not None and substep_path.exists()) else None
    sc = score_raw_trace(trace_path)

    close_t = sc.get("first_close_request_tick")
    if close_t is not None:
        bump_mm = float(np.linalg.norm(tr[close_t, 8:10] - tr[0, 8:10]) * 1000.0)
        bump_pass = bool(bump_mm < 5.0)
    else:
        bump_mm, bump_pass = None, None

    fL, fR = tr[:, 3], tr[:, 4]
    f_max_series = np.maximum(fL, fR)
    peak_fL, peak_fR = float(fL.max()), float(fR.max())
    t_pk = int(np.argmax(f_max_series))
    peak_force = float(f_max_series[t_pk])
    fL_pk, fR_pk = float(fL[t_pk]), float(fR[t_pk])

    lr_peak_ratio = round(max(peak_fL, peak_fR) / max(min(peak_fL, peak_fR), 1e-6), 3) if max(peak_fL, peak_fR) > 0 else 1.0
    lr_at_peak_ratio = round(max(fL_pk, fR_pk) / max(min(fL_pk, fR_pk), 1e-6), 3) if max(fL_pk, fR_pk) > 0 else 1.0

    # Full-episode impulse even if no spike
    full_imp = None
    if sub_f is not None:
        full_imp = {
            "L_Ns": round(float(np.linalg.norm(sub_f[:, 0].reshape(-1, 3), axis=-1).sum() * DT_SUBSTEP), 4),
            "R_Ns": round(float(np.linalg.norm(sub_f[:, 1].reshape(-1, 3), axis=-1).sum() * DT_SUBSTEP), 4),
        }

    spike_ticks = np.flatnonzero(f_max_series > 30.0)
    spike_info = None
    unilateral_flag = False
    if len(spike_ticks) > 0:
        uni_ticks = [
            int(t) for t in spike_ticks
            if (min(float(fL[t]), float(fR[t])) < 5.0)
            or (max(float(fL[t]), float(fR[t])) / max(min(float(fL[t]), float(fR[t])), 1e-6) > 3.0)
        ]
        unilateral_flag = len(uni_ticks) > 0
        unilateral_at_pk = (min(fL_pk, fR_pk) < 5.0) or (lr_at_peak_ratio > 3.0)
        t_rep = t_pk if (unilateral_at_pk or not uni_ticks) else uni_ticks[int(np.argmax(f_max_series[uni_ticks]))]
        fL_r, fR_r = float(fL[t_rep]), float(fR[t_rep])
        dom_idx = 1 if fR_r >= fL_r else 0
        sub_metrics = substep_vector_metrics(sub_f, spike_ticks, t_rep, dom_idx) if sub_f is not None else None
        spike_info = {
            "n_ticks_gt_30N": int(len(spike_ticks)),
            "n_unilateral_ticks_gt_30N": int(len(uni_ticks)),
            "first_tick_gt_30N": int(spike_ticks[0]),
            "peak_tick": int(t_rep),
            "peak_t_s": round(float(tr[t_rep, 0]), 3),
            "fL_at_peak_N": round(fL_r, 3),
            "fR_at_peak_N": round(fR_r, 3),
            "lr_ratio_at_peak": round(max(fL_r, fR_r) / max(min(fL_r, fR_r), 1e-6), 3),
            "unilateral": bool(unilateral_flag),
            "jaw_cmd": round(float(tr[t_rep, 1]), 4),
            "jaw_meas": round(float(tr[t_rep, 2]), 4),
            "between_flag": bool(tr[t_rep, 5] > 0.5),
            "cube_z_lift_mm": round(float((tr[t_rep, 10] - tr[0, 10]) * 1000.0), 2),
            "cube_across_mm": round(float(tr[t_rep, 14] * 1000.0), 2),
            "half_span_mm": round(float(tr[t_rep, 15] * 1000.0), 2),
            "close_cmd_tick": close_t,
            "both_fingers_tick": sc.get("first_both_fingers_force_tick"),
            "lift_20mm_tick": sc.get("first_lift_20mm_tick"),
            "substep_120hz": sub_metrics,
            "classification": classify_spike(tr, t_rep, sc, sub_metrics),
        }

    both_before_lift = (
        sc.get("first_both_fingers_force_tick") is not None
        and sc.get("first_lift_20mm_tick") is not None
        and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
    )
    strict_pass = bool(
        sc["close_follows_entry"]
        and both_before_lift
        and sc["settled_1s_in_bowl"]
        and sc["geom_flag_mismatch_ticks"] == 0
    )

    return {
        "label": label,
        "trace_path": str(trace_path),
        "strict_gate_a_pass": strict_pass,
        "geom_flag_mismatch_ticks": int(sc["geom_flag_mismatch_ticks"]),
        "pre_close_bump_mm": None if bump_mm is None else round(bump_mm, 3),
        "pre_close_bump_lt_5mm": bump_pass,
        "peak_fL_N": round(peak_fL, 3),
        "peak_fR_N": round(peak_fR, 3),
        "peak_force_N": round(peak_force, 3),
        "lr_peak_asymmetry_ratio": lr_peak_ratio,
        "full_episode_impulse_Ns": full_imp,
        "any_spike_gt_30N": bool(len(spike_ticks) > 0),
        "unilateral_gt_30N": bool(unilateral_flag),
        "spike_detail": spike_info,
    }


def summarize_model(items: list[dict]) -> dict:
    bumps = [x["pre_close_bump_mm"] for x in items if x["pre_close_bump_mm"] is not None]
    mismatches = sum(x["geom_flag_mismatch_ticks"] for x in items)
    gt30 = [x for x in items if x["any_spike_gt_30N"]]
    uni = [x for x in items if x["unilateral_gt_30N"]]
    bilat = [x for x in gt30 if not x["unilateral_gt_30N"]]
    fz_fracs = [
        x["spike_detail"]["substep_120hz"]["peak_substep_abs_Fz_fraction"]
        for x in gt30
        if x["spike_detail"] and x["spike_detail"].get("substep_120hz")
    ]
    spike_imps = [
        x["spike_detail"]["substep_120hz"]["spike_window_impulse_dom_Ns"]
        for x in gt30
        if x["spike_detail"] and x["spike_detail"].get("substep_120hz")
    ]
    return {
        "n_traces": len(items),
        "n_strict_pass": sum(1 for x in items if x["strict_gate_a_pass"]),
        "total_geom_flag_mismatch_ticks": int(mismatches),
        "all_geom_mismatch_zero": bool(mismatches == 0),
        "pre_close_bump_mm_median": round(float(np.median(bumps)), 3) if bumps else None,
        "pre_close_bump_mm_max": round(float(np.max(bumps)), 3) if bumps else None,
        "n_bump_lt_5mm": sum(1 for x in items if x["pre_close_bump_lt_5mm"] is True),
        "n_bump_ge_5mm": sum(1 for x in items if x["pre_close_bump_lt_5mm"] is False),
        "peak_fL_N_median": round(float(np.median([x["peak_fL_N"] for x in items])), 3),
        "peak_fL_N_max": round(float(np.max([x["peak_fL_N"] for x in items])), 3),
        "peak_fR_N_median": round(float(np.median([x["peak_fR_N"] for x in items])), 3),
        "peak_fR_N_max": round(float(np.max([x["peak_fR_N"] for x in items])), 3),
        "lr_peak_asymmetry_median": round(float(np.median([x["lr_peak_asymmetry_ratio"] for x in items])), 3),
        "n_any_spike_gt_30N": len(gt30),
        "n_unilateral_gt_30N": len(uni),
        "n_bilateral_gt_30N": len(bilat),
        "spike_abs_Fz_fraction_median": round(float(np.median(fz_fracs)), 4) if fz_fracs else None,
        "spike_window_impulse_dom_Ns_median": round(float(np.median(spike_imps)), 4) if spike_imps else None,
        "spike_window_impulse_dom_Ns_max": round(float(np.max(spike_imps)), 4) if spike_imps else None,
        "flagged_gt_30N_labels": [x["label"] for x in gt30],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces-root", type=Path, default=AUDIT_DIR / "v2_interleaved_traces")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "v2_contact_mechanics_substep.json")
    args = ap.parse_args()

    pvd_trace = UNIFIED_DIR / "pvd_pose09_trace.npy"
    pvd_audit = audit_trace(pvd_trace, None, "pvd_pose09_v5_s43_final")
    pvd_dir = UNIFIED_DIR / "pvd"
    ovd_inventory = [inspect_ovd_file(f) for f in sorted(pvd_dir.glob("*.ovd"))] if pvd_dir.exists() else []

    models_out = {}
    for mname in ("v5-s43-final", "v4-s42-final", "r18pt-30k"):
        mdir = args.traces_root / mname
        items = []
        for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
            for idx in range(n_poses):
                tp = mdir / split / f"pose-{idx:02d}.npy"
                sp = mdir / split / f"pose-{idx:02d}_substep_forces.npy"
                if tp.exists():
                    items.append(audit_trace(tp, sp, f"{mname}/{split}/pose-{idx:02d}"))
        models_out[mname] = {
            "summary": summarize_model(items),
            "traces": items,
        }

    report = {
        "sha256_manifest": build_sha256_manifest(),
        "substep_dt_s": DT_SUBSTEP,
        "pvd_pose09_audit": pvd_audit,
        "pvd_ovd_inventory": ovd_inventory,
        "interleaved_30pose_models": models_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Audit 5 v2: Substep Contact-Mechanics & .ovd Impulse Summary ===", flush=True)
    print(f"pvd_pose09: bump={pvd_audit['pre_close_bump_mm']}mm, peak_fL={pvd_audit['peak_fL_N']}N, "
          f"peak_fR={pvd_audit['peak_fR_N']}N, mismatch={pvd_audit['geom_flag_mismatch_ticks']}", flush=True)
    for ovd in ovd_inventory:
        print(f"  OVD {ovd['name']}: {ovd['bytes']} bytes, sha256={ovd['sha256'][:16]}, tokens={ovd['embedded_schema_token_counts']}", flush=True)
    for mname, md in models_out.items():
        print(f"\n[{mname}] {json.dumps(md['summary'], indent=2)}", flush=True)
    print(f"\nWrote Audit 5 v2 report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
