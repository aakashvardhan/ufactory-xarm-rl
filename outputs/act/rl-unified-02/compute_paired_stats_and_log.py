"""Compute exact paired McNemar p-values & Wilson 95% CIs vs r18pt-30k (21/30) and log final summary to W&B."""
import json
import math
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
PILOT_DIR = ROOT / "outputs/act/rl-pilot-01"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b = RL pass & base fail, c = RL fail & base pass)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # P(X <= m) for X ~ Binomial(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def main():
    base_10 = json.loads((PILOT_DIR / "baseline_r18pt_30k_sim_gates.json").read_text(encoding="utf-8"))["models"]["r18pt-30k"]["gate_a_trials"]
    base_20 = json.loads((PILOT_DIR / "eval_20fresh_r18pt30k.json").read_text(encoding="utf-8"))["models"]["r18pt-30k"]["gate_a_trials"]
    base_10_vec = [bool(t["proposed_grasp_timing_gate_pass"] and t["settled_1s_in_bowl"]) for t in base_10]
    base_20_vec = [bool(t["proposed_grasp_timing_gate_pass"] and t["settled_1s_in_bowl"]) for t in base_20]
    base_30_vec = base_10_vec + base_20_vec

    ev = json.loads((UNIFIED_DIR / "eval_unified_full_30pose_gb.json").read_text(encoding="utf-8"))["models"]
    sh = json.loads((UNIFIED_DIR / "unified_shadow_eval.json").read_text(encoding="utf-8"))["models"]
    pvd = json.loads((UNIFIED_DIR / "pvd_recovered_summary.json").read_text(encoding="utf-8"))

    stats = {
        "baseline_r18pt_30k": {
            "heldout_10": {"pass": sum(base_10_vec), "n": 10, "rate": sum(base_10_vec) / 10, "wilson_95": list(wilson_ci(sum(base_10_vec), 10))},
            "fresh_20": {"pass": sum(base_20_vec), "n": 20, "rate": sum(base_20_vec) / 20, "wilson_95": list(wilson_ci(sum(base_20_vec), 20))},
            "combined_30": {"pass": sum(base_30_vec), "n": 30, "rate": round(sum(base_30_vec) / 30, 4), "wilson_95": list(wilson_ci(sum(base_30_vec), 30))},
        },
        "models": {},
    }

    for name, m in ev.items():
        v10 = [bool(t["strict_gate_a_pass"]) for t in m["gate_a_10heldout"]["trials"]]
        v20 = [bool(t["strict_gate_a_pass"]) for t in m["gate_a_20fresh"]["trials"]]
        v30 = v10 + v20

        def pair_stats(vec, bvec):
            k, n = sum(vec), len(vec)
            b = sum(1 for a, r in zip(vec, bvec) if a and not r)   # RL pass, base fail
            c = sum(1 for a, r in zip(vec, bvec) if (not a) and r) # RL fail, base pass
            both_p = sum(1 for a, r in zip(vec, bvec) if a and r)
            both_f = sum(1 for a, r in zip(vec, bvec) if (not a) and (not r))
            return {
                "pass": k,
                "n": n,
                "rate": round(k / n, 4),
                "wilson_95": list(wilson_ci(k, n)),
                "discordant_rl_pass_base_fail_b": b,
                "discordant_rl_fail_base_pass_c": c,
                "both_pass": both_p,
                "both_fail": both_f,
                "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 6),
            }

        gb = m["gate_b_strengthened"]
        sm = sh[name]["modes"]["none"]
        stats["models"][name] = {
            "heldout_10": pair_stats(v10, base_10_vec),
            "fresh_20": pair_stats(v20, base_20_vec),
            "combined_30": pair_stats(v30, base_30_vec),
            "gate_b_strengthened": {
                "cube_present": gb["static_q_grasp"]["cube_present"]["pred_jaw_mean"],
                "empty_static": gb["static_q_grasp"]["empty_table"]["pred_jaw_mean"],
                "sweep_5pt_max": gb["sweep_5pt_4cm"]["max_pred_jaw_mean"],
                "cl100_max": gb["closed_loop_100tick_empty"]["max_jaw_cmd"],
                "all_pass": gb["gate_b_strengthened_all_pass"],
            },
            "shadow_wb3200": {
                "p1_gain_t10": sm["probe1"]["mean_directional_gain_t10"],
                "p1_sign_agree": sm["probe1"]["sign_agreement"],
                "p1_frozen_null_mm": sm["image_swap_controls"]["p1_frozen_image_max_l2_mm"],
                "p2_pres_jaw": sm["probe2"]["p2_cube_present"]["jaw_0.00"]["pred_jaw_mean"],
                "p2_abs_jaw": sm["probe2"]["p2_cube_absent"]["jaw_0.00"]["pred_jaw_mean"],
                "p2_contrast": sm["probe2"]["contrasts"]["visual_cube_effect_jaw0"],
                "p3_abs_max_jaw": sm["probe3"]["p3_cube_absent"]["max_pred_jaw_chunk_mean"],
            },
        }

    stats["pvd_pose07"] = {
        "checkpoint": pvd["rl_checkpoint"],
        "pose_idx": pvd["pose_idx"],
        "peak_fL_N": pvd["peak_fL_N"],
        "peak_fR_N": pvd["peak_fR_N"],
        "ovd_files": pvd["ovd_files"],
        "independent_score": pvd["independent_score"],
    }

    out_path = UNIFIED_DIR / "paired_stats_and_summary.json"
    out_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)

    # Log to W&B
    os.environ.pop("WANDB_MODE", None)
    import wandb
    run = wandb.init(
        project="xarm7-act-cotrain",
        name="rl-unified-02-final-eval-summary",
        job_type="unified-eval-summary",
        config={"baseline": "r18pt-30k", "fresh_seed": 20261207},
    )
    cols = [
        "model", "10h_pass", "20f_pass", "30c_pass", "30c_rate", "30c_wilson_lo", "30c_wilson_hi",
        "mcnemar_b", "mcnemar_c", "mcnemar_p", "gb_cube", "gb_emp_static", "gb_sweep_max", "gb_cl100_max",
        "gb_all_pass", "wb3200_null_mm", "wb3200_p2_pres", "wb3200_p2_abs", "wb3200_p2_contrast", "wb3200_p3_abs_max",
    ]
    rows = []
    log_dict = {}
    for name, s in stats["models"].items():
        c30 = s["combined_30"]
        gb = s["gate_b_strengthened"]
        sw = s["shadow_wb3200"]
        rows.append([
            name, s["heldout_10"]["pass"], s["fresh_20"]["pass"], c30["pass"], c30["rate"],
            c30["wilson_95"][0], c30["wilson_95"][1], c30["discordant_rl_pass_base_fail_b"],
            c30["discordant_rl_fail_base_pass_c"], c30["mcnemar_exact_p"],
            gb["cube_present"], gb["empty_static"], gb["sweep_5pt_max"], gb["cl100_max"], gb["all_pass"],
            sw["p1_frozen_null_mm"], sw["p2_pres_jaw"], sw["p2_abs_jaw"], sw["p2_contrast"], sw["p3_abs_max_jaw"],
        ])
        log_dict[f"final/{name}/combined_30_pass"] = c30["pass"]
        log_dict[f"final/{name}/mcnemar_exact_p"] = c30["mcnemar_exact_p"]
        log_dict[f"final/{name}/gb_empty_static"] = gb["empty_static"]
        log_dict[f"final/{name}/gb_sweep_max"] = gb["sweep_5pt_max"]
        log_dict[f"final/{name}/gb_cl100_max"] = gb["cl100_max"]
        log_dict[f"final/{name}/wb3200_p2_contrast"] = sw["p2_contrast"]
    log_dict["final/unified_summary_table"] = wandb.Table(columns=cols, data=rows)
    wandb.log(log_dict)
    url = run.url
    (UNIFIED_DIR / "final_eval_wandb_url.txt").write_text(f"{url}\n", encoding="utf-8")
    run.finish()
    print(f"\n[W&B] Logged final unified eval summary -> {url}", flush=True)


if __name__ == "__main__":
    main()
