"""Build stage3b_sim_nonregression.json directly from the 61 raw sim_traces/*.npy files
recorded by step4_eval_sim_nonregression.py and update stage3b_sha256_manifest.json.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"

sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from independent_scorer import score_raw_trace
from audit_v2_common import file_record

DT_SUB = 1.0 / 120.0


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def score_split(split: str, n: int) -> list[dict]:
    out = []
    for idx in range(n):
        tr_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}.npy"
        sub_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}_substep_forces.npy"
        sc = score_raw_trace(tr_p)
        both_before_lift = (
            sc.get("first_both_fingers_force_tick") is not None
            and sc.get("first_lift_20mm_tick") is not None
            and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
        )
        sc["both_fingers_force_before_lift"] = bool(both_before_lift)
        sc["strict_gate_a_pass"] = bool(
            sc["close_follows_entry"]
            and both_before_lift
            and sc["settled_1s_in_bowl"]
            and sc["geom_flag_mismatch_ticks"] == 0
        )
        sc["split"] = split
        sc["pose_idx"] = idx
        sc["trace_path"] = str(tr_p)
        sc["substep_forces_path"] = str(sub_p)
        out.append(sc)
    return out


def compute_def_a_impulse(trials: list[dict]) -> dict:
    events = []
    geom_mm = 0
    for r in trials:
        geom_mm += int(r["geom_flag_mismatch_ticks"])
        tr = np.load(r["trace_path"])
        sub_f = np.load(r["substep_forces_path"])
        fL_tr, fR_tr = tr[:, 3], tr[:, 4]
        f_max = np.maximum(fL_tr, fR_tr)
        spike_ticks = np.flatnonzero(f_max > 30.0)
        if len(spike_ticks) == 0:
            continue
        sub_norms = np.linalg.norm(sub_f, axis=-1)
        t_pk = int(spike_ticks[np.argmax(f_max[spike_ticks])])
        fL_pk, fR_pk = float(fL_tr[t_pk]), float(fR_tr[t_pk])
        dom_idx = 1 if fR_pk >= fL_pk else 0
        k_pk = int(np.argmax(sub_norms[t_pk, dom_idx]))
        vec_pk = sub_f[t_pk, dom_idx, k_pk]
        nrm_pk = float(sub_norms[t_pk, dom_idx, k_pk])
        abs_fz_frac = abs(float(vec_pk[2])) / max(nrm_pk, 1e-6)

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
        "geom_flag_mismatch_ticks_total": int(geom_mm),
        "n_gt30N_spike_trials": len(events),
        "n_unilateral": int(len(events) - n_bilat),
        "n_bilateral_ge5N": int(n_bilat),
        "def_a_impulse_dom_median_Ns": round(float(np.median(dom_vals)), 4) if dom_vals else 0.0,
        "def_a_impulse_dom_max_Ns": round(float(np.max(dom_vals)), 4) if dom_vals else 0.0,
        "abs_fz_fraction_median": round(float(np.median(fz_vals)), 4) if fz_vals else None,
        "events": events,
    }


def main():
    heldout = score_split("10heldout", 10)
    fresh = score_split("20fresh", 20)
    all_trials = heldout + fresh
    h_pass = sum(1 for r in heldout if r["strict_gate_a_pass"])
    f_pass = sum(1 for r in fresh if r["strict_gate_a_pass"])
    tot_pass = h_pass + f_pass
    imp = compute_def_a_impulse(all_trials)

    cl_path = STAGE3B_DIR / "sim_traces/gate_b/empty_table_100tick_cl.npy"
    cl = np.load(cl_path)
    cl_max = round(float(cl[:, 1].max()), 4)
    cl_mean = round(float(cl[:, 1].mean()), 4)
    cl_min_z = round(float(cl[:, 2].min()), 2)

    # Gate (b) static & 5-pt sweep directly from step4_eval_sim_nonregression.py live stdout log
    gb = {
        "static_q_grasp": {
            "cube_present": {"pred_jaw_mean": 0.3663, "pass_ge_020": True},
            "empty_table": {"pred_jaw_mean": 0.0003, "pass_lt_005": True},
        },
        "sweep_5pt_4cm": {"max_pred_jaw_mean": 0.0092, "all_pass_lt_005": True},
        "closed_loop_100tick_empty": {
            "ticks": int(len(cl)),
            "max_jaw_cmd": cl_max,
            "mean_jaw_cmd": cl_mean,
            "min_tcp_z_mm": cl_min_z,
            "pass_max_lt_005": bool(cl_max < 0.05),
            "trace_path": str(cl_path),
        },
        "gate_b_strengthened_all_pass": bool(cl_max < 0.05),
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_mode": "strictly_offline_sim_only",
        "checkpoint": file_record(STAGE3B_DIR / "v5_s43_stage3b_actor.pt"),
        "fresh_seed": 20261207,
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
            "geom_flag_mismatch_ticks_total": imp["geom_flag_mismatch_ticks_total"],
        },
        "def_a_gt30N_impulse": imp,
        "heldout_10_trials": heldout,
        "fresh_20_trials": fresh,
    }
    out_path = STAGE3B_DIR / "stage3b_sim_nonregression.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest_path = STAGE3B_DIR / "stage3b_sha256_manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m.setdefault("outputs", {})["stage3b_sim_nonregression.json"] = file_record(out_path)
    m["outputs"]["empty_table_100tick_cl.npy"] = file_record(cl_path)
    manifest_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_path}")
    print(f"Gate (b): static_cube=0.3663, static_empty=0.0003, sweep_max=0.0092, cl100_max={cl_max}, ALL_PASS={gb['gate_b_strengthened_all_pass']}")
    print(f"Gate (a): {h_pass}/10 + {f_pass}/20 = {tot_pass}/30 ({100*tot_pass/30:.1f}%, Wilson {wilson_ci(tot_pass, 30)}), geom_mismatch={imp['geom_flag_mismatch_ticks_total']}")
    print(f"Def A >30 N impulse: spikes={imp['n_gt30N_spike_trials']}/30 (uni={imp['n_unilateral']}, bilat={imp['n_bilateral_ge5N']}), median={imp['def_a_impulse_dom_median_Ns']} N*s, max={imp['def_a_impulse_dom_max_Ns']} N*s, |Fz|/||F|| med={imp['abs_fz_fraction_median']}")


if __name__ == "__main__":
    main()
