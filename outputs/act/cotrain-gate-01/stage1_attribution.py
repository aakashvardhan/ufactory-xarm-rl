"""Stage 1: WB=3200 Probe 1 audit + 2x2x2x2 factorial modality attribution.

Recomputes directly from untouched raw .npy frames, report.bin/report-recv.csv,
URDF FK, frozen ResNet-18 training reference, and saved checkpoints:
  - baseline-s42, baseline-s43, baseline-s44 (masked=False)
  - mask-jaw-s42, mask-jaw-s43, mask-jaw-s44 (masked=True)

Analyses:
  1. Hard stream integrity + ResNet-18/joint OOD for the new WB=3200 Probe 1 passes
     (comparing against WB=4600 Probe 1 and WB=3200 Probes 2 & 3).
  2. WB=3200 Probe 1 spatial-servoing gains (Δp̂_tcp / Δp_cube, sign agreement)
     for all 6 checkpoints (baseline-s42/43/44 + mask-jaw-s42/43/44).
  3. Full 2x2x2x2 factorial input-swap attribution (top_cam x gripper_cam x q_joints x jaw_in):
     (A) Cross-pose factorial: P1 WB=3200 center (Z=70.0 mm) vs P2 cube_present (Z=17.2 mm)
     (B) Counterfactual factorial: P2 cube_present vs P2 cube_absent (with q_joints ∈ {P1, P2})
     (C) Within-P1 spatial camera-swap: top-only vs wrist-only vs both on ±20 mm X/Y shifts
     Quantifies exact orthogonal ANOVA variance decomposition (% of total SS) and marginal
     main effects for TCP (mm via URDF FK) and predicted jaw.
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(JAW_EXP))
os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

from analyze_shadow_audit import (
    analyze_stream_integrity,
    build_or_load_train_ref,
    compute_ood,
    fk_batch_mm,
    load_pass_frames_and_states,
    predict_all_steps,
)
from evaluate import EARLY_CLOSE, REPLAN, Policy
from raw_audit import encoder

MODELS = {
    "baseline-s42": (ROOT / "outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model", False),
    "baseline-s43": (JAW_EXP / "fits/baseline-s43/checkpoints/005000/pretrained_model", False),
    "baseline-s44": (JAW_EXP / "fits/baseline-s44/checkpoints/005000/pretrained_model", False),
    "mask-jaw-s42": (JAW_EXP / "fits/mask-jaw-s42/checkpoints/005000/pretrained_model", True),
    "mask-jaw-s43": (JAW_EXP / "fits/mask-jaw-s43/checkpoints/005000/pretrained_model", True),
    "mask-jaw-s44": (JAW_EXP / "fits/mask-jaw-s44/checkpoints/005000/pretrained_model", True),
}

P1_WB3200 = {
    "center": "p1_wb3200_center_01",
    "x_plus20": "p1_wb3200_x_plus20",
    "x_minus20": "p1_wb3200_x_minus20",
    "y_plus20": "p1_wb3200_y_plus20",
    "y_minus20": "p1_wb3200_y_minus20",
}
P1_SHIFTS = {
    "x_plus20": (0, +20.0),
    "x_minus20": (0, -20.0),
    "y_plus20": (1, +20.0),
    "y_minus20": (1, -20.0),
}


def anova_2x2x2x2(grid: np.ndarray, factor_names=("top_cam", "gripper_cam", "q_joints", "jaw_in")) -> dict:
    """Exact orthogonal 2^4 ANOVA decomposition on a balanced (2,2,2,2,...) response array.

    For vector responses (e.g. XYZ mm with shape (2,2,2,2,3)), sums squared Euclidean
    norms across the trailing vector axes so total_ss = sum ||y - y_bar||^2.
    """
    arr = np.asarray(grid, dtype=np.float64)
    assert arr.shape[:4] == (2, 2, 2, 2), f"Expected (2,2,2,2,...), got {arr.shape}"
    # Center
    grand = arr.mean(axis=(0, 1, 2, 3), keepdims=True)
    centered = arr - grand
    total_ss = float(np.sum(centered ** 2))

    # Walsh-Hadamard / orthogonal contrast projection over 2^4 design
    # For each subset S of {0,1,2,3}, contrast weight is prod_{i in S} (-1)^(x_i)
    coords = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float64)  # (16, 4)
    flat = centered.reshape(16, -1)  # (16, D)

    ss_by_term = {}
    main_effect_l2 = {}
    main_effect_signed = {}
    for r in range(1, 5):
        for subset in itertools.combinations(range(4), r):
            w = np.prod(coords[:, list(subset)], axis=1)  # (16,) in {-1, +1}
            # Orthogonal projection onto span(w): coef = (w^T flat) / 16; ss = 16 * ||coef||^2
            coef = (w[:, None] * flat).sum(axis=0) / 16.0
            ss = float(16.0 * np.sum(coef ** 2))
            name = "*".join(factor_names[i] for i in subset)
            ss_by_term[name] = ss
            if r == 1:
                # Level 1 minus Level 0 = 2 * coef
                diff = 2.0 * coef
                main_effect_l2[name] = float(np.linalg.norm(diff))
                if diff.size == 1:
                    main_effect_signed[name] = float(diff[0])
                else:
                    main_effect_signed[name] = [round(float(x), 4) for x in diff]

    pct = {
        k: (round(100.0 * v / total_ss, 3) if total_ss > 1e-12 else 0.0)
        for k, v in ss_by_term.items()
    }
    main_pct = {k: pct[k] for k in factor_names}
    inter_pct = round(sum(v for k, v in pct.items() if "*" in k), 3)
    return {
        "total_ss": round(total_ss, 6),
        "rms_total": round(float(np.sqrt(total_ss / 16.0)), 4),
        "variance_pct_main": main_pct,
        "variance_pct_interactions_total": inter_pct,
        "variance_pct_all_terms": pct,
        "main_effect_l2": {k: round(v, 4) for k, v in main_effect_l2.items()},
        "main_effect_signed": main_effect_signed,
    }


def run_factorial_16(pol: Policy, top_pair, wri_pair, q_pair, jaw_pair=(0.0, 0.41)):
    """Evaluate all 16 combinations of (top_cam, gripper_cam, q_joints, jaw_in).

    Each item in top_pair/wri_pair/q_pair has N=15 frames from a stationary pass;
    we average across the 15 frames per cell to get low-noise cell means.
    """
    n = min(len(top_pair[0]), len(top_pair[1]), len(wri_pair[0]), len(wri_pair[1]), len(q_pair[0]), len(q_pair[1]))
    tcp_abs_grid = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)
    tcp_delta_grid = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)
    jaw_grid = np.zeros((2, 2, 2, 2), dtype=np.float64)
    cell_table = {}

    for it, iw, iq, ij in itertools.product((0, 1), repeat=4):
        q_rad = q_pair[iq][:n]
        chunks, _ = predict_all_steps(pol, top_pair[it][:n], wri_pair[iw][:n], q_rad, jaw_val=jaw_pair[ij])
        cur_fk = fk_batch_mm(q_rad)
        t10_fk = fk_batch_mm(chunks[:, 9, :7])
        d_t10 = t10_fk - cur_fk
        tcp_abs_grid[it, iw, iq, ij] = t10_fk.mean(axis=0)
        tcp_delta_grid[it, iw, iq, ij] = d_t10.mean(axis=0)
        jaw_grid[it, iw, iq, ij] = float(chunks[:, :, 7].mean())
        cell_table[f"t{it}_w{iw}_q{iq}_j{ij}"] = {
            "tcp_t10_abs_mm": [round(float(x), 3) for x in t10_fk.mean(axis=0)],
            "delta_tcp_t10_mm": [round(float(x), 3) for x in d_t10.mean(axis=0)],
            "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
            "frac_jaw_ge_005": round(float((chunks[:, :, 7].mean(axis=1) >= EARLY_CLOSE).mean()), 3),
        }

    return {
        "tcp_t10_abs_mm_anova": anova_2x2x2x2(tcp_abs_grid),
        "delta_tcp_t10_mm_anova": anova_2x2x2x2(tcp_delta_grid),
        "pred_jaw_anova": anova_2x2x2x2(jaw_grid),
        "cells": cell_table,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=GATE_DIR / "stage1_results.json")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref = build_or_load_train_ref(SHADOW_DIR / "train_ref_index.npz", stride=10)
    resnet = encoder(device)

    passes_to_load = [
        *P1_WB3200.values(),
        "p2_cube_present",
        "p2_cube_absent",
    ]
    pass_data = {}
    integrity_out = {}
    ood_out = {}

    print("=== 1. Stream Integrity & OOD (WB=3200 Probe 1 + Probe 2) ===", flush=True)
    for name in passes_to_load:
        pdir = SHADOW_DIR / name
        integ, _, _ = analyze_stream_integrity(pdir)
        meta, top_i, wri_i, q_rad, tcp_mm, elapsed_s = load_pass_frames_and_states(pdir)
        ood = compute_ood(resnet, device, ref, top_i, wri_i, q_rad)
        integrity_out[name] = integ
        ood_out[name] = ood
        pass_data[name] = (meta, top_i, wri_i, q_rad, tcp_mm, elapsed_s)
        wb_top = integ["camera_registers_before"]["top_cam"]["white_balance"]
        wb_wri = integ["camera_registers_before"]["gripper_cam"]["white_balance"]
        print(
            f"  {name:22s} | bytes_sent={integ['bytes_sent']} | WB={int(wb_top)}/{int(wb_wri)} | "
            f"skew_max={integ['pair_skew_ms']['max']:5.2f}ms | ok={integ['report_sample_times_ok']} | "
            f"top_ood={ood['top_cam_resnet18_cos_dist']['median']:.4f} | "
            f"wri_ood={ood['gripper_cam_resnet18_cos_dist']['median']:.4f} | "
            f"j_linf={ood['joint_linf_deg_to_train']['median']:.2f}deg",
            flush=True,
        )

    q_p1_center = pass_data[P1_WB3200["center"]][3].mean(axis=0)
    p1_constancy = {
        k: round(float(np.rad2deg(np.abs(pass_data[v][3] - q_p1_center)).max()), 4)
        for k, v in P1_WB3200.items()
    }
    print(f"  P1 WB=3200 arm pose constancy max deg: {p1_constancy}", flush=True)

    results = {
        "models": {k: {"checkpoint": str(v[0]), "masked_jaw": v[1]} for k, v in MODELS.items()},
        "p1_wb3200_passes": P1_WB3200,
        "p1_wb3200_arm_pose_constancy_max_deg": p1_constancy,
        "stream_integrity": integrity_out,
        "ood_distance": ood_out,
        "probe1_wb3200_servoing": {},
        "probe1_wb3200_camera_swap": {},
        "factorial_p1_vs_p2_present": {},
        "factorial_p2_present_vs_absent": {},
    }

    p1_c = pass_data[P1_WB3200["center"]]
    p2_p = pass_data["p2_cube_present"]
    p2_a = pass_data["p2_cube_absent"]

    for mname, (ckpt, masked) in MODELS.items():
        print(f"\n=== Model: {mname} (masked={masked}) ===", flush=True)
        pol = Policy(ckpt, masked=masked)

        # A. WB=3200 Probe 1 Spatial Servoing (standard + per-camera swap)
        conds = {}
        for cname, pname in P1_WB3200.items():
            _, ti, wi, qr, _, _ = pass_data[pname]
            chunks, inf_ms = predict_all_steps(pol, ti, wi, qr, jaw_val=0.0)
            cur_fk = fk_batch_mm(qr)
            t10_fk = fk_batch_mm(chunks[:, 9, :7])
            d_t10 = t10_fk - cur_fk
            d_mean = np.stack([fk_batch_mm(chunks[i, :, :7]) - cur_fk[i] for i in range(len(qr))]).mean(axis=1)
            conds[cname] = {
                "delta_tcp_t10_mean_mm": [round(float(x), 3) for x in d_t10.mean(axis=0)],
                "delta_tcp_t10_std_mm": [round(float(x), 3) for x in d_t10.std(axis=0)],
                "delta_tcp_chunk_mean_mm": [round(float(x), 3) for x in d_mean.mean(axis=0)],
                "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
                "mean_inf_ms": round(inf_ms, 2),
            }

        base_t10 = np.array(conds["center"]["delta_tcp_t10_mean_mm"])
        base_cm = np.array(conds["center"]["delta_tcp_chunk_mean_mm"])
        shifts_out = {}
        cam_swap_out = {}
        sign_hits = 0
        for sname, (axis, shift_mm) in P1_SHIFTS.items():
            resp_t10 = np.array(conds[sname]["delta_tcp_t10_mean_mm"]) - base_t10
            resp_cm = np.array(conds[sname]["delta_tcp_chunk_mean_mm"]) - base_cm
            gain_t10 = float(resp_t10[axis] / shift_mm)
            gain_cm = float(resp_cm[axis] / shift_mm)
            sign_ok = bool(np.sign(resp_t10[axis]) == np.sign(shift_mm) and abs(resp_t10[axis]) > 0.0)
            sign_hits += int(sign_ok)
            shifts_out[sname] = {
                "axis": "X" if axis == 0 else "Y",
                "cube_shift_mm": shift_mm,
                "resp_t10_xyz_mm": [round(float(x), 3) for x in resp_t10],
                "directional_gain_t10": round(gain_t10, 4),
                "directional_gain_chunk_mean": round(gain_cm, 4),
                "cross_axis_t10_mm": round(float(resp_t10[1 - axis]), 3),
                "sign_agreement": sign_ok,
            }
            # Camera-only swaps at fixed q_joints = center
            _, ti_s, wi_s, _, _, _ = pass_data[P1_WB3200[sname]]
            qr_c = p1_c[3]
            c_top, _ = predict_all_steps(pol, ti_s, p1_c[2], qr_c, jaw_val=0.0)
            c_wri, _ = predict_all_steps(pol, p1_c[1], wi_s, qr_c, jaw_val=0.0)
            cur_fk_c = fk_batch_mm(qr_c)
            r_top = (fk_batch_mm(c_top[:, 9, :7]) - cur_fk_c).mean(axis=0) - base_t10
            r_wri = (fk_batch_mm(c_wri[:, 9, :7]) - cur_fk_c).mean(axis=0) - base_t10
            cam_swap_out[sname] = {
                "top_only_gain_t10": round(float(r_top[axis] / shift_mm), 4),
                "wrist_only_gain_t10": round(float(r_wri[axis] / shift_mm), 4),
                "both_gain_t10": round(gain_t10, 4),
                "top_only_l2_mm": round(float(np.linalg.norm(r_top)), 3),
                "wrist_only_l2_mm": round(float(np.linalg.norm(r_wri)), 3),
            }

        mean_gain = float(np.mean([v["directional_gain_t10"] for v in shifts_out.values()]))
        results["probe1_wb3200_servoing"][mname] = {
            "conditions": conds,
            "shifts": shifts_out,
            "mean_directional_gain_t10": round(mean_gain, 4),
            "sign_agreement": f"{sign_hits}/4",
        }
        results["probe1_wb3200_camera_swap"][mname] = cam_swap_out
        print(
            f"  [P1 WB3200] mean_gain={mean_gain:+.4f} sign={sign_hits}/4 | "
            + ", ".join(f"{k}:{v['directional_gain_t10']:+.3f}" for k, v in shifts_out.items()),
            flush=True,
        )

        # B. Factorial (A): P1 WB=3200 center (level 0) vs P2 cube_present (level 1)
        fac_a = run_factorial_16(
            pol,
            top_pair=(p1_c[1], p2_p[1]),
            wri_pair=(p1_c[2], p2_p[2]),
            q_pair=(p1_c[3], p2_p[3]),
            jaw_pair=(0.0, 0.41),
        )
        results["factorial_p1_vs_p2_present"][mname] = fac_a
        print(
            f"  [FAC P1vP2] ΔTCP var%={fac_a['delta_tcp_t10_mm_anova']['variance_pct_main']} "
            f"(inter={fac_a['delta_tcp_t10_mm_anova']['variance_pct_interactions_total']}%) | "
            f"TCP_abs var%={fac_a['tcp_t10_abs_mm_anova']['variance_pct_main']} | "
            f"JAW var%={fac_a['pred_jaw_anova']['variance_pct_main']} "
            f"(inter={fac_a['pred_jaw_anova']['variance_pct_interactions_total']}%)",
            flush=True,
        )

        # C. Factorial (B): P2 cube_present (level 0) vs P2 cube_absent (level 1), q ∈ {P1, P2}
        fac_b = run_factorial_16(
            pol,
            top_pair=(p2_p[1], p2_a[1]),
            wri_pair=(p2_p[2], p2_a[2]),
            q_pair=(p1_c[3], p2_p[3]),
            jaw_pair=(0.0, 0.41),
        )
        results["factorial_p2_present_vs_absent"][mname] = fac_b
        print(
            f"  [FAC P2 P/A] ΔTCP var%={fac_b['delta_tcp_t10_mm_anova']['variance_pct_main']} | "
            f"JAW var%={fac_b['pred_jaw_anova']['variance_pct_main']} "
            f"(inter={fac_b['pred_jaw_anova']['variance_pct_interactions_total']}%)",
            flush=True,
        )

        # Negative control check for mask-jaw: jaw_in variance must be identically 0
        if masked:
            jaw_var_a = fac_a["pred_jaw_anova"]["variance_pct_main"]["jaw_in"]
            jaw_var_b = fac_b["pred_jaw_anova"]["variance_pct_main"]["jaw_in"]
            assert jaw_var_a == 0.0 and jaw_var_b == 0.0, (
                f"Mask-jaw negative control failed for {mname}: jaw_in var% = {jaw_var_a}, {jaw_var_b}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote Stage 1 results -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
