"""Audit 5 (v2) paired 30-pose Definition A dominant-finger impulse analysis.

Computes V5 (v5-s43-final) minus ACT (r18pt-30k) dominant-finger integrated force magnitude
(Audit 5 Definition A) directly from the raw 120 Hz substep force arrays, matched via the
interleaved 30-pose manifest (v2_paired_interleaved_30pose.json).
"""
import json
import math
from pathlib import Path

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = AUDIT_DIR / "v2_paired_interleaved_30pose.json"
ORIG_RECHECK_PATH = AUDIT_DIR / "v2_audit5_independent_recheck.json"
OUT_PATH = AUDIT_DIR / "v2_paired_impulse_30pose.json"

THRESHOLD_N = 30.0


def compute_trial_defA(substep_path: Path, trace_path: Path, dt_sub: float) -> dict:
    sub_f = np.load(substep_path)  # (T, 2, 4, 3)
    tr = np.load(trace_path)       # (T, 20)
    assert sub_f.ndim == 4 and sub_f.shape[1:] == (2, 4, 3), f"Unexpected shape {sub_f.shape}"
    assert sub_f.shape[0] == tr.shape[0], f"Length mismatch {sub_f.shape[0]} vs {tr.shape[0]}"

    sub_norms = np.linalg.norm(sub_f, axis=-1)  # (T, 2, 4)
    fL_sub = sub_norms[:, 0, :].max(axis=-1)    # (T,)
    fR_sub = sub_norms[:, 1, :].max(axis=-1)    # (T,)
    f_max_sub = np.maximum(fL_sub, fR_sub)

    parity_err_L = float(np.abs(tr[:, 3] - fL_sub).max())
    parity_err_R = float(np.abs(tr[:, 4] - fR_sub).max())

    spike_ticks_sub = np.flatnonzero(f_max_sub > THRESHOLD_N)
    spike_ticks_tr = np.flatnonzero(np.maximum(tr[:, 3], tr[:, 4]) > THRESHOLD_N)
    ticks_exact_match = bool(np.array_equal(spike_ticks_sub, spike_ticks_tr))

    peak_force_N = float(f_max_sub.max())
    t_pk = int(np.argmax(f_max_sub))

    if len(spike_ticks_sub) == 0:
        return {
            "n_steps": int(sub_f.shape[0]),
            "crossed_30N": False,
            "n_ticks_gt30N": 0,
            "peak_tick": t_pk,
            "peak_force_N": peak_force_N,
            "dom_finger": "none",
            "dom_idx_t_pk_vs_t_rep_match": True,
            "impulse_defA_dom_Ns": 0.0,
            "impulse_defA_both_Ns": 0.0,
            "parity_err_max_N": max(parity_err_L, parity_err_R),
            "ticks_exact_match": ticks_exact_match,
            "init_cube_xyz": [float(x) for x in tr[0, 8:11]],
        }

    fL_pk, fR_pk = float(fL_sub[t_pk]), float(fR_sub[t_pk])
    dom_idx_pk = 1 if fR_pk >= fL_pk else 0

    uni_ticks = [
        int(t) for t in spike_ticks_sub
        if (min(float(fL_sub[t]), float(fR_sub[t])) < 5.0)
        or (max(float(fL_sub[t]), float(fR_sub[t])) / max(min(float(fL_sub[t]), float(fR_sub[t])), 1e-6) > 3.0)
    ]
    lr_at_pk = max(fL_pk, fR_pk) / max(min(fL_pk, fR_pk), 1e-6)
    unilateral_at_pk = (min(fL_pk, fR_pk) < 5.0) or (lr_at_pk > 3.0)
    t_rep = t_pk if (unilateral_at_pk or not uni_ticks) else uni_ticks[int(np.argmax(f_max_sub[uni_ticks]))]
    dom_idx_rep = 1 if float(fR_sub[t_rep]) >= float(fL_sub[t_rep]) else 0

    j_dom = float(sub_norms[spike_ticks_sub, dom_idx_pk, :].sum() * dt_sub)
    j_both = float(sub_norms[spike_ticks_sub, :, :].sum() * dt_sub)

    return {
        "n_steps": int(sub_f.shape[0]),
        "crossed_30N": True,
        "n_ticks_gt30N": int(len(spike_ticks_sub)),
        "peak_tick": t_pk,
        "peak_force_N": peak_force_N,
        "dom_finger": "right" if dom_idx_pk == 1 else "left",
        "dom_idx_t_pk_vs_t_rep_match": bool(dom_idx_pk == dom_idx_rep),
        "impulse_defA_dom_Ns": j_dom,
        "impulse_defA_both_Ns": j_both,
        "parity_err_max_N": max(parity_err_L, parity_err_R),
        "ticks_exact_match": ticks_exact_match,
        "init_cube_xyz": [float(x) for x in tr[0, 8:11]],
    }


def stratified_paired_bootstrap(
    diffs_heldout: np.ndarray,
    diffs_fresh: np.ndarray,
    n_boot: int = 100_000,
    seed: int = 20261208,
) -> dict:
    rng = np.random.default_rng(seed)
    n_h = len(diffs_heldout)
    n_f = len(diffs_fresh)
    n_tot = n_h + n_f

    idx_h = rng.integers(0, n_h, size=(n_boot, n_h))
    idx_f = rng.integers(0, n_f, size=(n_boot, n_f))
    boot_means = (diffs_heldout[idx_h].sum(axis=1) + diffs_fresh[idx_f].sum(axis=1)) / n_tot

    obs_mean = float((diffs_heldout.sum() + diffs_fresh.sum()) / n_tot)
    ci_pct = np.percentile(boot_means, [2.5, 97.5])
    se_boot = float(np.std(boot_means, ddof=1))

    jk_vals = []
    mean_h = float(diffs_heldout.mean())
    mean_f = float(diffs_fresh.mean())
    for i in range(n_h):
        mh_i = (diffs_heldout.sum() - diffs_heldout[i]) / (n_h - 1)
        jk_vals.append((n_h * mh_i + n_f * mean_f) / n_tot)
    for j in range(n_f):
        mf_j = (diffs_fresh.sum() - diffs_fresh[j]) / (n_f - 1)
        jk_vals.append((n_h * mean_h + n_f * mf_j) / n_tot)
    jk = np.array(jk_vals)
    jk_mean = jk.mean()
    num = np.sum((jk_mean - jk) ** 3)
    den = 6.0 * (np.sum((jk_mean - jk) ** 2) ** 1.5)
    accel = float(num / den) if den > 0 else 0.0

    def norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def norm_ppf(p: float) -> float:
        lo, hi = -10.0, 10.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    prop_lt = float(np.mean(boot_means < obs_mean))
    z0 = norm_ppf(min(max(prop_lt, 1e-9), 1.0 - 1e-9))
    z_lo = norm_ppf(0.025)
    z_hi = norm_ppf(0.975)
    a1 = norm_cdf(z0 + (z0 + z_lo) / (1.0 - accel * (z0 + z_lo)))
    a2 = norm_cdf(z0 + (z0 + z_hi) / (1.0 - accel * (z0 + z_hi)))
    ci_bca = np.quantile(boot_means, [a1, a2])

    return {
        "n_boot": n_boot,
        "seed": seed,
        "obs_mean_Ns": obs_mean,
        "boot_se_Ns": se_boot,
        "percentile_95_ci_Ns": [float(ci_pct[0]), float(ci_pct[1])],
        "bca_95_ci_Ns": [float(ci_bca[0]), float(ci_bca[1])],
        "boot_p_ge_0": float(np.mean(boot_means >= 0.0)),
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dt_sub = float(manifest["physics_dt_s"])
    assert abs(dt_sub - 1.0 / 120.0) < 1e-12, f"Unexpected physics_dt_s: {dt_sub}"

    heldout_poses = manifest["heldout_poses"]
    fresh_poses = manifest["fresh_poses"]
    assert len(heldout_poses) == 10 and len(fresh_poses) == 20

    trials_by_model = {}
    for m in ("v5-s43-final", "r18pt-30k"):
        m_map = {}
        for split_key, split_name, expected_poses in (
            ("heldout_10", "10heldout", heldout_poses),
            ("fresh_20", "20fresh", fresh_poses),
        ):
            tlist = manifest["models"][m][split_key]["trials"]
            assert len(tlist) == len(expected_poses)
            for t in tlist:
                pidx = int(t["pose_idx"])
                assert t["pose_dx_dy_dyaw"] == expected_poses[pidx]
                m_map[(split_name, pidx)] = t
        trials_by_model[m] = m_map

    ledger = []
    max_parity_err = 0.0
    max_init_cube_err_mm = 0.0
    all_ticks_match = True
    all_dom_match = True

    for order_entry in manifest["interleaved_pose_orders"]:
        gidx = int(order_entry["global_idx"])
        split = order_entry["split"]
        pidx = int(order_entry["pose_idx"])
        t_v5 = trials_by_model["v5-s43-final"][(split, pidx)]
        t_act = trials_by_model["r18pt-30k"][(split, pidx)]
        assert t_v5["pose_dx_dy_dyaw"] == t_act["pose_dx_dy_dyaw"]

        res_v5 = compute_trial_defA(Path(t_v5["substep_forces_path"]), Path(t_v5["trace_path"]), dt_sub)
        res_act = compute_trial_defA(Path(t_act["substep_forces_path"]), Path(t_act["trace_path"]), dt_sub)

        max_parity_err = max(max_parity_err, res_v5["parity_err_max_N"], res_act["parity_err_max_N"])
        all_ticks_match = all_ticks_match and res_v5["ticks_exact_match"] and res_act["ticks_exact_match"]
        all_dom_match = all_dom_match and res_v5["dom_idx_t_pk_vs_t_rep_match"] and res_act["dom_idx_t_pk_vs_t_rep_match"]

        init_diff_mm = float(
            np.linalg.norm(np.array(res_v5["init_cube_xyz"]) - np.array(res_act["init_cube_xyz"])) * 1000.0
        )
        max_init_cube_err_mm = max(max_init_cube_err_mm, init_diff_mm)

        j_v5 = res_v5["impulse_defA_dom_Ns"]
        j_act = res_act["impulse_defA_dom_Ns"]
        diff = j_v5 - j_act
        outcome = "improved" if diff < 0.0 else ("worsened" if diff > 0.0 else "tied")

        ledger.append({
            "global_idx": gidx,
            "split": split,
            "pose_idx": pidx,
            "pose_dx_dy_dyaw": t_v5["pose_dx_dy_dyaw"],
            "act_eval_pos": int(t_act["eval_order_pos"]),
            "v5_eval_pos": int(t_v5["eval_order_pos"]),
            "act_strict_pass": bool(t_act["strict_gate_a_pass"]),
            "v5_strict_pass": bool(t_v5["strict_gate_a_pass"]),
            "act_crossed_30N": res_act["crossed_30N"],
            "v5_crossed_30N": res_v5["crossed_30N"],
            "act_n_ticks_gt30N": res_act["n_ticks_gt30N"],
            "v5_n_ticks_gt30N": res_v5["n_ticks_gt30N"],
            "act_peak_force_N": res_act["peak_force_N"],
            "v5_peak_force_N": res_v5["peak_force_N"],
            "act_dom_finger": res_act["dom_finger"],
            "v5_dom_finger": res_v5["dom_finger"],
            "act_impulse_defA_dom_Ns": j_act,
            "v5_impulse_defA_dom_Ns": j_v5,
            "diff_v5_minus_act_Ns": diff,
            "outcome": outcome,
        })

    assert len(ledger) == 30

    act_cross = [r["act_impulse_defA_dom_Ns"] for r in ledger if r["act_crossed_30N"]]
    v5_cross = [r["v5_impulse_defA_dom_Ns"] for r in ledger if r["v5_crossed_30N"]]
    act_cond_med = float(np.median(act_cross))
    v5_cond_med = float(np.median(v5_cross))

    orig_recheck = json.loads(ORIG_RECHECK_PATH.read_text(encoding="utf-8"))
    recheck_map = {
        (r["model"], r["split"], r["pose_idx"]): r["impulse_defA_dom_Ns"]
        for r in orig_recheck["ledger_34_events"]
    }
    max_recheck_abs_diff = 0.0
    for r in ledger:
        if r["act_crossed_30N"]:
            ref = recheck_map[("r18pt-30k", r["split"], r["pose_idx"])]
            max_recheck_abs_diff = max(max_recheck_abs_diff, abs(round(r["act_impulse_defA_dom_Ns"], 4) - ref))
        if r["v5_crossed_30N"]:
            ref = recheck_map[("v5-s43-final", r["split"], r["pose_idx"])]
            max_recheck_abs_diff = max(max_recheck_abs_diff, abs(round(r["v5_impulse_defA_dom_Ns"], 4) - ref))

    d_all = np.array([r["diff_v5_minus_act_Ns"] for r in ledger], dtype=np.float64)
    d_h = np.array([r["diff_v5_minus_act_Ns"] for r in ledger if r["split"] == "10heldout"], dtype=np.float64)
    d_f = np.array([r["diff_v5_minus_act_Ns"] for r in ledger if r["split"] == "20fresh"], dtype=np.float64)
    j_act_all = np.array([r["act_impulse_defA_dom_Ns"] for r in ledger], dtype=np.float64)
    j_v5_all = np.array([r["v5_impulse_defA_dom_Ns"] for r in ledger], dtype=np.float64)

    boot = stratified_paired_bootstrap(d_h, d_f, n_boot=100_000, seed=20261208)

    def count_outcomes(rows):
        return {
            "n": len(rows),
            "improved": sum(1 for r in rows if r["outcome"] == "improved"),
            "tied": sum(1 for r in rows if r["outcome"] == "tied"),
            "worsened": sum(1 for r in rows if r["outcome"] == "worsened"),
        }

    results = {
        "integrity_checks": {
            "n_poses": len(ledger),
            "physics_dt_s": dt_sub,
            "max_trace_vs_substep_parity_err_N": max_parity_err,
            "max_init_cube_pose_diff_mm": max_init_cube_err_mm,
            "all_spike_ticks_exact_match": all_ticks_match,
            "all_dom_finger_t_pk_vs_t_rep_match": all_dom_match,
            "max_abs_diff_vs_orig_recheck_json_Ns": max_recheck_abs_diff,
        },
        "reproduction_checks": {
            "act_crossing_count": len(act_cross),
            "v5_crossing_count": len(v5_cross),
            "act_cond_median_defA_dom_Ns": act_cond_med,
            "v5_cond_median_defA_dom_Ns": v5_cond_med,
            "cond_median_ratio_act_over_v5": act_cond_med / v5_cond_med,
        },
        "unconditional_30pose_summary": {
            "act_mean_Ns": float(j_act_all.mean()),
            "v5_mean_Ns": float(j_v5_all.mean()),
            "mean_diff_v5_minus_act_Ns": float(d_all.mean()),
            "median_diff_v5_minus_act_Ns": float(np.median(d_all)),
            "heldout_10_mean_diff_Ns": float(d_h.mean()),
            "fresh_20_mean_diff_Ns": float(d_f.mean()),
        },
        "stratified_paired_bootstrap": boot,
        "outcome_counts": {
            "all_30": count_outcomes(ledger),
            "heldout_10": count_outcomes([r for r in ledger if r["split"] == "10heldout"]),
            "fresh_20": count_outcomes([r for r in ledger if r["split"] == "20fresh"]),
        },
        "ledger_30_poses": ledger,
    }

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (mean_diff={d_all.mean():.4f} N*s, 95% CI={boot['percentile_95_ci_Ns']})")


if __name__ == "__main__":
    main()
