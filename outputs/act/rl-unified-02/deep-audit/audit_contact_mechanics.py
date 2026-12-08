"""Audit 5: Contact-mechanics audit from raw 20-col trace.npy & OmniPVD .ovd files.

Audits:
  - outputs/act/rl-unified-02/pvd_pose09_trace.npy (+ .ovd metadata/integrity in outputs/act/rl-unified-02/pvd/)
  - All 30 in-session paired traces for v5-s43-final, r18pt-30k, and v4-s42-final

Computes per trace:
  - pre_close_bump_mm = ||cube_xy(close_cmd) - cube_xy(0)||_2 * 1000 (< 5 mm check)
  - peak_fL_N, peak_fR_N, peak_force_N, L/R peak asymmetry ratio, and at-peak L/R ratio
  - geom_flag_mismatch_ticks == 0
  - Flags every crushing spike (> 30 N), classifying unilateral vs bilateral and identifying
    exact tick and kinematic cause from raw cube/TCP/finger-span/jaw/lift columns.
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

from independent_scorer import score_raw_trace

# Raw trace.npy 20-column schema:
# 0:t_s, 1:jaw_cmd, 2:jaw_meas, 3:f_left_n, 4:f_right_n, 5:between_flag,
# 6:released_in_bowl, 7:cube_speed_mps, 8..10:cube_xyz, 11..13:tcp_xyz,
# 14:cube_across, 15:half_span, 16:cube_lateral, 17:cube_depth, 18:lateral_reach, 19:depth_reach


def classify_spike_cause(tr: np.ndarray, t_pk: int, sc: dict) -> str:
    fL = float(tr[t_pk, 3])
    fR = float(tr[t_pk, 4])
    f_max, f_min = max(fL, fR), min(fL, fR)
    unilateral = (f_min < 5.0) or (f_max / max(f_min, 1e-6) > 3.0)
    dom_side = "right_finger" if fR >= fL else "left_finger"

    cube_z_lift_mm = float((tr[t_pk, 10] - tr[0, 10]) * 1000.0)
    across_mm = float(tr[t_pk, 14] * 1000.0)
    half_span_mm = float(tr[t_pk, 15] * 1000.0)
    between = bool(tr[t_pk, 5] > 0.5)
    close_t = sc.get("first_close_request_tick")
    both_t = sc.get("first_both_fingers_force_tick")
    lift_t = sc.get("first_lift_20mm_tick")

    if unilateral:
        if close_t is not None and t_pk < close_t:
            return f"pre_close_unilateral_bump ({dom_side} contacts cube before close_cmd)"
        if cube_z_lift_mm < 5.0 and (both_t is None or t_pk < both_t):
            return (
                f"tabletop_unilateral_pinch_before_bilateral ({dom_side} pins cube against table/edge "
                f"while across={across_mm:.1f}mm, half_span={half_span_mm:.1f}mm, lift={cube_z_lift_mm:.1f}mm)"
            )
        if lift_t is not None and t_pk >= lift_t:
            return (
                f"post_lift_unilateral_shear_or_bowl_contact ({dom_side} spike at cube_lift={cube_z_lift_mm:.1f}mm, "
                f"between={between})"
            )
        return (
            f"mid_grasp_unilateral_asymmetry ({dom_side} spike at cube_lift={cube_z_lift_mm:.1f}mm, "
            f"across={across_mm:.1f}mm, half_span={half_span_mm:.1f}mm)"
        )
    else:
        if cube_z_lift_mm < 5.0:
            return f"bilateral_tabletop_clamp (both fingers high force at cube_lift={cube_z_lift_mm:.1f}mm)"
        return f"bilateral_lift_or_carry_clamp (cube_lift={cube_z_lift_mm:.1f}mm)"


def audit_single_trace(trace_path: Path, label: str) -> dict:
    tr = np.load(trace_path)
    sc = score_raw_trace(trace_path)

    close_t = sc.get("first_close_request_tick")
    if close_t is not None:
        bump_mm = float(np.linalg.norm(tr[close_t, 8:10] - tr[0, 8:10]) * 1000.0)
        bump_pass = bool(bump_mm < 5.0)
    else:
        bump_mm = None
        bump_pass = None

    fL = tr[:, 3]
    fR = tr[:, 4]
    f_max_series = np.maximum(fL, fR)
    peak_fL = float(fL.max())
    peak_fR = float(fR.max())
    t_pk = int(np.argmax(f_max_series))
    peak_force = float(f_max_series[t_pk])
    fL_pk, fR_pk = float(fL[t_pk]), float(fR[t_pk])

    lr_peak_ratio = round(max(peak_fL, peak_fR) / max(min(peak_fL, peak_fR), 1e-6), 3) if max(peak_fL, peak_fR) > 0 else 1.0
    lr_at_peak_ratio = round(max(fL_pk, fR_pk) / max(min(fL_pk, fR_pk), 1e-6), 3) if max(fL_pk, fR_pk) > 0 else 1.0

    # Check > 30 N spikes
    spike_ticks = np.flatnonzero(f_max_series > 30.0)
    spike_info = None
    unilateral_crush_flag = False
    if len(spike_ticks) > 0:
        unilateral_at_pk = (min(fL_pk, fR_pk) < 5.0) or (lr_at_peak_ratio > 3.0)
        # Also check if ANY >30N tick is unilateral
        uni_ticks = [
            int(t) for t in spike_ticks
            if (min(float(fL[t]), float(fR[t])) < 5.0) or (max(float(fL[t]), float(fR[t])) / max(min(float(fL[t]), float(fR[t])), 1e-6) > 3.0)
        ]
        unilateral_crush_flag = len(uni_ticks) > 0
        t_rep = t_pk if unilateral_at_pk or not uni_ticks else uni_ticks[int(np.argmax(f_max_series[uni_ticks]))]
        fL_r, fR_r = float(fL[t_rep]), float(fR[t_rep])
        spike_info = {
            "n_ticks_gt_30N": int(len(spike_ticks)),
            "n_unilateral_ticks_gt_30N": int(len(uni_ticks)),
            "first_tick_gt_30N": int(spike_ticks[0]),
            "peak_tick": int(t_rep),
            "peak_t_s": round(float(tr[t_rep, 0]), 3),
            "fL_at_peak_N": round(fL_r, 3),
            "fR_at_peak_N": round(fR_r, 3),
            "lr_ratio_at_peak": round(max(fL_r, fR_r) / max(min(fL_r, fR_r), 1e-6), 3),
            "unilateral": bool(unilateral_crush_flag),
            "jaw_cmd": round(float(tr[t_rep, 1]), 4),
            "jaw_meas": round(float(tr[t_rep, 2]), 4),
            "between_flag": bool(tr[t_rep, 5] > 0.5),
            "cube_z_lift_mm": round(float((tr[t_rep, 10] - tr[0, 10]) * 1000.0), 2),
            "tcp_z_mm": round(float(tr[t_rep, 13] * 1000.0), 2),
            "cube_across_mm": round(float(tr[t_rep, 14] * 1000.0), 2),
            "half_span_mm": round(float(tr[t_rep, 15] * 1000.0), 2),
            "cube_lateral_mm": round(float(tr[t_rep, 16] * 1000.0), 2),
            "cube_depth_mm": round(float(tr[t_rep, 17] * 1000.0), 2),
            "cube_speed_mps": round(float(tr[t_rep, 7]), 4),
            "close_cmd_tick": close_t,
            "both_fingers_tick": sc.get("first_both_fingers_force_tick"),
            "lift_20mm_tick": sc.get("first_lift_20mm_tick"),
            "kinematic_cause": classify_spike_cause(tr, t_rep, sc),
        }

    both_before_lift = (
        sc.get("first_both_fingers_force_tick") is not None
        and sc.get("first_lift_20mm_tick") is not None
        and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
    )
    strict_pass = bool(sc["close_follows_entry"] and both_before_lift and sc["settled_1s_in_bowl"])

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
        "lr_at_peak_ratio": lr_at_peak_ratio,
        "any_spike_gt_30N": bool(len(spike_ticks) > 0),
        "unilateral_crush_gt_30N": bool(unilateral_crush_flag),
        "spike_detail": spike_info,
    }


def summarize_model_traces(items: list[dict]) -> dict:
    bumps = [x["pre_close_bump_mm"] for x in items if x["pre_close_bump_mm"] is not None]
    mismatches = sum(x["geom_flag_mismatch_ticks"] for x in items)
    gt30 = [x for x in items if x["any_spike_gt_30N"]]
    uni_gt30 = [x for x in items if x["unilateral_crush_gt_30N"]]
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
        "n_unilateral_crush_gt_30N": len(uni_gt30),
        "flagged_gt_30N_labels": [x["label"] for x in gt30],
        "flagged_unilateral_gt_30N_labels": [x["label"] for x in uni_gt30],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paired-traces-root", type=Path, default=AUDIT_DIR / "paired_traces")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "contact_mechanics_audit.json")
    args = ap.parse_args()

    # 1. Audit pvd_pose09_trace.npy and inspect .ovd files in outputs/act/rl-unified-02/pvd/
    pvd_trace_path = UNIFIED_DIR / "pvd_pose09_trace.npy"
    pvd_audit = audit_single_trace(pvd_trace_path, "pvd_pose09_v5_s43_final")
    pvd_dir = UNIFIED_DIR / "pvd"
    ovd_inventory = []
    if pvd_dir.exists():
        for f in sorted(pvd_dir.glob("*.ovd")):
            header = f.read_bytes()[:32]
            ovd_inventory.append({
                "name": f.name,
                "path": str(f),
                "bytes": f.stat().st_size,
                "header_hex": header[:16].hex(),
                "nonempty": f.stat().st_size > 0,
            })

    # 2. Audit all 30 paired traces for v5-s43-final, r18pt-30k, and v4-s42-final
    models_out = {}
    for mname in ("v5-s43-final", "r18pt-30k", "v4-s42-final"):
        mdir = args.paired_traces_root / mname
        items = []
        for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
            for idx in range(n_poses):
                tp = mdir / split / f"pose-{idx:02d}.npy"
                if tp.exists():
                    items.append(audit_single_trace(tp, f"{mname}/{split}/pose-{idx:02d}"))
        models_out[mname] = {
            "summary": summarize_model_traces(items),
            "traces": items,
        }

    report = {
        "pvd_pose09_audit": pvd_audit,
        "pvd_ovd_inventory": ovd_inventory,
        "paired_30pose_models": models_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Audit 5: Contact-Mechanics Summary ===", flush=True)
    print(f"pvd_pose09: bump={pvd_audit['pre_close_bump_mm']}mm, peak_fL={pvd_audit['peak_fL_N']}N, "
          f"peak_fR={pvd_audit['peak_fR_N']}N, lr_ratio={pvd_audit['lr_peak_asymmetry_ratio']}, "
          f"mismatch={pvd_audit['geom_flag_mismatch_ticks']}, uni>30N={pvd_audit['unilateral_crush_gt_30N']}", flush=True)
    if pvd_audit["spike_detail"]:
        print("  pvd_pose09 spike:", json.dumps(pvd_audit["spike_detail"]), flush=True)
    for mname, md in models_out.items():
        print(f"\n[{mname}] {json.dumps(md['summary'], indent=2)}", flush=True)
        for tr_item in md["traces"]:
            if tr_item["any_spike_gt_30N"]:
                sd = tr_item["spike_detail"]
                print(
                    f"  SPIKE {tr_item['label']}: t={sd['peak_tick']} ({sd['peak_t_s']}s) "
                    f"fL={sd['fL_at_peak_N']}N fR={sd['fR_at_peak_N']}N uni={sd['unilateral']} "
                    f"cause={sd['kinematic_cause']}",
                    flush=True,
                )
    print(f"\nWrote contact-mechanics audit -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
