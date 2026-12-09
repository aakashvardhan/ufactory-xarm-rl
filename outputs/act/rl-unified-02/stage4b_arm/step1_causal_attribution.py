"""Stage 4b Step 1 — Strictly Offline Causal Attribution (Raw Primary Files Only).

Isolates the exact FK_urdf dX/dY/dZ error and t=0 phase-aliasing jump attributable to:
  1. top_cam (sim vs live / real studio)
  2. gripper_cam (sim vs live / real studio)
  3. arm_residual (r18pt-30k a_bc vs v5-s43-stage3c a_bc + res_arm)
  4. replan cadence (REPLAN=10 vs REPLAN=1 vs temporal ensembling m=0.01)
  5. visual servoing camera attribution on p1_wb3200_{center, x+/-20, y+/-20}
  6. joint-space residual reachability (exact |dq_i| required to cancel the real-vs-sim jump)

Strictly offline: zero hardware commands; never modifies stage3b/, stage3c/, or stage4_live/.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE4B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE4B_DIR.parent
STAGE3C_DIR = UNIFIED_DIR / "stage3c"
STAGE4_DIR = UNIFIED_DIR / "stage4_live"
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
STUDIO_EP = ROOT / "outputs/act/studio-jaw-pilot-01/episode"

for p in (ROOT, UNIFIED_DIR, STAGE3C_DIR, SHADOW_DIR, GATE1_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm, load_pass_frames_and_states
from eval_cotrain_shadow import P1_WB3200
from stage3c_model import load_stage3c_actor
from xarm_twin.act_data import orient_usb_rgb
from xarm_twin.controller_report import load_recording, sample_times

PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
L2_NOM_DIR = STAGE4_DIR / "gate_l2" / "l2_01_cube_nom"
SIM_NOM_NPZ = STAGE3C_DIR / "harvest_r0" / "cube_nom_s3b.npz"

Q_NOM_RAD = np.array([0.05061, 0.58992, -0.15708, 1.76976, 0.0, 1.17635, -0.02618], dtype=np.float64)
CUBE_NOM_XY_MM = np.array([622.4, -58.3], dtype=np.float64)


def load_l2_raw_primary(trial_dir: Path) -> dict:
    """Load raw uncompressed .npy frames and reconstruct joints directly from report.bin + ticks.npz cross-check."""
    top_raw = np.load(trial_dir / "top_cam_raw.npy", allow_pickle=False)
    wri_raw = np.load(trial_dir / "gripper_cam_raw.npy", allow_pickle=False)
    ticks = np.load(trial_dir / "ticks.npz", allow_pickle=False)

    # Direct raw report.bin parsing (zero-echo verification against ticks.npz)
    rec = load_recording(trial_dir)
    rep_q = np.asarray(rec["joints_rad"], dtype=np.float64)
    rep_t_unix = sample_times(rec["recv_unix_s"]) if "recv_unix_s" in rec else np.asarray(rec.get("time_unix_s", rec.get("host_unix_s", np.arange(len(rep_q)))), dtype=np.float64)

    # Match each tick's host_unix_s to nearest raw report.bin packet
    tick_unix = ticks["host_unix_s"]
    if len(rep_t_unix) == len(rep_q) and rep_t_unix[-1] > 1e9:
        idx = np.clip(np.searchsorted(rep_t_unix, tick_unix, side="right") - 1, 0, len(rep_q) - 1)
        q_from_bin = rep_q[idx]
    else:
        # Fallback: nearest packet in joint space to verify ticks.npz came from report.bin
        q_from_bin = np.array([rep_q[int(np.argmin(np.max(np.abs(rep_q - q), axis=1)))] for q in ticks["q_meas_rad"]])
    q_from_ticks = ticks["q_meas_rad"]
    max_q_diff_rad = float(np.max(np.abs(q_from_bin - q_from_ticks)))

    top_ori = np.stack([orient_usb_rgb("top_cam", f) for f in top_raw], axis=0)
    wri_ori = np.stack([orient_usb_rgb("gripper_cam", f) for f in wri_raw], axis=0)
    fk_meas = fk_batch_mm(q_from_ticks)
    return {
        "top_ori": top_ori,
        "wri_ori": wri_ori,
        "q_meas": q_from_ticks,
        "q_from_bin": q_from_bin,
        "max_q_bin_vs_ticks_rad": max_q_diff_rad,
        "jaw_meas": ticks["jaw_meas"],
        "tcp_ctrl_mm": ticks["tcp_ctrl_mm"],
        "fk_meas_mm": fk_meas,
        "elapsed_s": ticks["elapsed_s"],
        "n_report_packets": len(rep_q),
    }


def load_studio_frame(ep_dir: Path, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ACT-oriented raw .npy frame and state from studio-jaw-pilot-01/episode."""
    s = np.load(ep_dir / "samples.npz", allow_pickle=False)
    st8 = s["state"][idx].astype(np.float64)
    top = np.load(ep_dir / "top_cam" / f"{idx:06d}.npy", allow_pickle=False)
    wri = np.load(ep_dir / "gripper_cam" / f"{idx:06d}.npy", allow_pickle=False)
    return st8, top, wri


@torch.no_grad()
def predict_both(
    extractor, actor, q7: np.ndarray, jaw_meas: float, top_u8: np.ndarray, wri_u8: np.ndarray
) -> dict:
    st8 = np.append(q7.astype(np.float32), np.float32(jaw_meas))
    a_bc, feat = extractor.forward_numpy(st8, top_u8, wri_u8)
    res16, _, _ = actor.act(feat, deterministic=True)
    a_s3c = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))

    a_bc_np = a_bc[0].cpu().numpy().astype(np.float64)
    a_s3c_np = a_s3c[0].cpu().numpy().astype(np.float64)
    res_np = res16[0].cpu().numpy().astype(np.float64)

    fk_q0 = fk_tcp_mm(q7)
    fk_bc = fk_batch_mm(a_bc_np[:, :7])
    fk_s3c = fk_batch_mm(a_s3c_np[:, :7])

    return {
        "fk_q0": fk_q0,
        "a_bc": a_bc_np,
        "a_s3c": a_s3c_np,
        "res16": res_np,
        "fk_bc": fk_bc,
        "fk_s3c": fk_s3c,
        "jump0_bc": fk_bc[0] - fk_q0,
        "jump0_s3c": fk_s3c[0] - fk_q0,
        "res_diff0_mm": fk_s3c[0] - fk_bc[0],
        "res_diff9_mm": fk_s3c[9] - fk_bc[9],
        "xy_err9_bc_mm": float(np.linalg.norm(fk_bc[9, :2] - CUBE_NOM_XY_MM)),
        "xy_err9_s3c_mm": float(np.linalg.norm(fk_s3c[9, :2] - CUBE_NOM_XY_MM)),
    }


def summarize_cell(res: dict) -> dict:
    return {
        "fk_q0_mm": [round(float(x), 2) for x in res["fk_q0"]],
        "a_bc_0_mm": [round(float(x), 2) for x in res["fk_bc"][0]],
        "a_bc_9_mm": [round(float(x), 2) for x in res["fk_bc"][9]],
        "a_s3c_0_mm": [round(float(x), 2) for x in res["fk_s3c"][0]],
        "a_s3c_9_mm": [round(float(x), 2) for x in res["fk_s3c"][9]],
        "jump0_bc_mm": [round(float(x), 2) for x in res["jump0_bc"]],
        "jump0_s3c_mm": [round(float(x), 2) for x in res["jump0_s3c"]],
        "res_diff0_mm": [round(float(x), 2) for x in res["res_diff0_mm"]],
        "res_diff9_mm": [round(float(x), 2) for x in res["res_diff9_mm"]],
        "xy_err9_bc_mm": round(res["xy_err9_bc_mm"], 2),
        "xy_err9_s3c_mm": round(res["xy_err9_s3c_mm"], 2),
    }


def compute_2x2_effects(cells: dict, key: str) -> dict:
    """Given cells keyed by ('sim','sim'), ('sim','live'), ('live','sim'), ('live','live'),
    compute main effects of top_cam, gripper_cam, and interaction on vector `key`.
    """
    ss = np.array(cells["top=sim,wri=sim"][key], dtype=np.float64)
    sl = np.array(cells["top=sim,wri=live"][key], dtype=np.float64)
    ls = np.array(cells["top=live,wri=sim"][key], dtype=np.float64)
    ll = np.array(cells["top=live,wri=live"][key], dtype=np.float64)
    total = ll - ss
    top_main = 0.5 * ((ls - ss) + (ll - sl))
    wri_main = 0.5 * ((sl - ss) + (ll - ls))
    interaction = (ll - ls) - (sl - ss)
    return {
        "total_live_minus_sim": [round(float(x), 2) for x in total],
        "top_cam_main_effect": [round(float(x), 2) for x in top_main],
        "gripper_cam_main_effect": [round(float(x), 2) for x in wri_main],
        "interaction": [round(float(x), 2) for x in interaction],
    }


def main():
    STAGE4B_DIR.mkdir(parents=True, exist_ok=True)
    extractor, actor, _ = load_stage3c_actor(PINNED_STAGE3C_CKPT, device="cuda")

    print("Loading raw primary data...", flush=True)
    l2 = load_l2_raw_primary(L2_NOM_DIR)
    sim = np.load(SIM_NOM_NPZ, allow_pickle=False)
    studio_s = np.load(STUDIO_EP / "samples.npz", allow_pickle=False)
    studio_fk = fk_batch_mm(studio_s["state"][:, :7].astype(np.float64))

    # Load held-out shadow passes (p1_wb3200_* and p3_cube_present_v3)
    p1_data = {k: load_pass_frames_and_states(SHADOW_DIR / v) for k, v in P1_WB3200.items()}
    p3v3 = load_pass_frames_and_states(SHADOW_DIR / "p3_cube_present_v3")
    p3v3_fk = fk_batch_mm(p3v3[3])

    print(
        f"  l2_01_cube_nom: T={len(l2['q_meas'])}, report_pkts={l2['n_report_packets']}, "
        f"max |q_bin - q_ticks|={l2['max_q_bin_vs_ticks_rad']:.6f} rad",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 1. SIM x REAL 3-way camera-swap factorial at Q_NOM_RAD (k=0) & mid-descent
    # -------------------------------------------------------------------------
    # Find descent segments (before first min-Z) in sim, l2, studio, p3v3
    sim_min_i = int(np.argmin(sim["tcp_base_fk_mm"][:, 2]))
    l2_min_i = int(np.argmin(l2["fk_meas_mm"][:, 2]))
    studio_min_i = int(np.argmin(studio_fk[:1000, 2]))
    p3_min_i = int(np.argmin(p3v3_fk[:, 2]))

    target_heights = [
        ("k0_hover", None),  # exact k=0 at Q_NOM_RAD
        ("mid_z110", 110.0),
        ("mid_z80", 80.0),
        ("mid_z50", 50.0),
    ]

    factorial_results = {}
    k0_raw_preds = {}
    print("\n=== 1. SIM x REAL Camera-Swap Factorial (k=0 & Mid-Descent) ===", flush=True)
    for label, z_tgt in target_heights:
        if z_tgt is None:
            i_sim, i_l2, i_stu, i_p3 = 0, 0, 0, 0
            q_eval = Q_NOM_RAD.copy()
        else:
            i_sim = int(np.argmin(np.abs(sim["tcp_base_fk_mm"][: sim_min_i + 1, 2] - z_tgt)))
            i_l2 = int(np.argmin(np.abs(l2["fk_meas_mm"][: l2_min_i + 1, 2] - z_tgt)))
            i_stu = int(np.argmin(np.abs(studio_fk[: studio_min_i + 1, 2] - z_tgt)))
            i_p3 = int(np.argmin(np.abs(p3v3_fk[: p3_min_i + 1, 2] - z_tgt)))
            # Evaluate at the live robot's measured q at that height for exact live parity
            q_eval = l2["q_meas"][i_l2].copy()

        sim_top, sim_wri = sim["top_cam"][i_sim], sim["gripper_cam"][i_sim]
        live_top, live_wri = l2["top_ori"][i_l2], l2["wri_ori"][i_l2]
        _, stu_top, stu_wri = load_studio_frame(STUDIO_EP, i_stu)
        p3_top, p3_wri = p3v3[1][i_p3], p3v3[2][i_p3]

        cells = {}
        for cname, t_img, w_img in (
            ("top=sim,wri=sim", sim_top, sim_wri),
            ("top=sim,wri=live", sim_top, live_wri),
            ("top=live,wri=sim", live_top, sim_wri),
            ("top=live,wri=live", live_top, live_wri),
            ("top=studio,wri=studio", stu_top, stu_wri),
            ("top=sim,wri=studio", sim_top, stu_wri),
            ("top=studio,wri=sim", stu_top, sim_wri),
            ("top=p3v3,wri=p3v3", p3_top, p3_wri),
        ):
            r = predict_both(extractor, actor, q_eval, 0.0, t_img, w_img)
            cells[cname] = summarize_cell(r)
            if label == "k0_hover":
                k0_raw_preds[cname] = r

        eff_a0 = compute_2x2_effects(cells, "a_bc_0_mm")
        eff_a9 = compute_2x2_effects(cells, "a_bc_9_mm")
        eff_s3c0 = compute_2x2_effects(cells, "a_s3c_0_mm")
        eff_s3c9 = compute_2x2_effects(cells, "a_s3c_9_mm")

        factorial_results[label] = {
            "matched_indices": {
                "sim": i_sim,
                "sim_z_mm": round(float(sim["tcp_base_fk_mm"][i_sim, 2]), 2),
                "l2": i_l2,
                "l2_z_mm": round(float(l2["fk_meas_mm"][i_l2, 2]), 2),
                "studio": i_stu,
                "studio_z_mm": round(float(studio_fk[i_stu, 2]), 2),
                "p3v3": i_p3,
                "p3v3_z_mm": round(float(p3v3_fk[i_p3, 2]), 2),
            },
            "fk_q_eval_mm": [round(float(x), 2) for x in fk_tcp_mm(q_eval)],
            "cells": cells,
            "effects_a_bc_0_mm": eff_a0,
            "effects_a_bc_9_mm": eff_a9,
            "effects_a_s3c_0_mm": eff_s3c0,
            "effects_a_s3c_9_mm": eff_s3c9,
        }
        print(
            f"  [{label:8s} Z_q={fk_tcp_mm(q_eval)[2]:5.1f}mm] "
            f"a_bc[0] jump(sim)={cells['top=sim,wri=sim']['jump0_bc_mm']} vs jump(live)={cells['top=live,wri=live']['jump0_bc_mm']} | "
            f"main_eff a_bc[0]: top={eff_a0['top_cam_main_effect']}, wri={eff_a0['gripper_cam_main_effect']} | "
            f"a_bc[9] XYerr: sim={cells['top=sim,wri=sim']['xy_err9_bc_mm']:.1f}mm, "
            f"top_sim+wri_live={cells['top=sim,wri=live']['xy_err9_bc_mm']:.1f}mm, "
            f"top_live+wri_sim={cells['top=live,wri=sim']['xy_err9_bc_mm']:.1f}mm, "
            f"live={cells['top=live,wri=live']['xy_err9_bc_mm']:.1f}mm",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 2. Joint-Space Residual Reachability Analysis at k=0
    # -------------------------------------------------------------------------
    r_ss = k0_raw_preds["top=sim,wri=sim"]
    r_ll = k0_raw_preds["top=live,wri=live"]
    dq_sim_vs_live_0 = r_ss["a_bc"][0, :7] - r_ll["a_bc"][0, :7]
    dq_sim_vs_live_9 = r_ss["a_bc"][9, :7] - r_ll["a_bc"][9, :7]
    dq_q0_vs_live_0 = Q_NOM_RAD - r_ll["a_bc"][0, :7]
    # Also compare to studio-jaw-pilot-01 ground truth 10 steps ahead from start of descent
    studio_descent_start = int(np.flatnonzero(studio_fk[:, 2] < 155.0)[0])
    q_stu_0 = studio_s["state"][studio_descent_start, :7].astype(np.float64)
    q_stu_9 = studio_s["state"][min(studio_descent_start + 9, len(studio_s["state"]) - 1), :7].astype(np.float64)
    reachability = {
        "current_arm_scale_rad": float(actor.residual_scale[0].item()),
        "dq_sim_minus_live_t0_rad": [round(float(x), 4) for x in dq_sim_vs_live_0],
        "max_abs_dq_sim_minus_live_t0_rad": round(float(np.max(np.abs(dq_sim_vs_live_0))), 4),
        "dq_sim_minus_live_t9_rad": [round(float(x), 4) for x in dq_sim_vs_live_9],
        "max_abs_dq_sim_minus_live_t9_rad": round(float(np.max(np.abs(dq_sim_vs_live_9))), 4),
        "dq_q0_minus_live_t0_rad": [round(float(x), 4) for x in dq_q0_vs_live_0],
        "max_abs_dq_q0_minus_live_t0_rad": round(float(np.max(np.abs(dq_q0_vs_live_0))), 4),
        "studio_descent_start_idx": studio_descent_start,
        "studio_fk_start_mm": [round(float(x), 2) for x in fk_tcp_mm(q_stu_0)],
        "studio_fk_plus9_mm": [round(float(x), 2) for x in fk_tcp_mm(q_stu_9)],
    }
    print(
        f"\n=== 2. Joint-Space Residual Reachability at k=0 ===\n"
        f"  current arm_scale = {reachability['current_arm_scale_rad']:.3f} rad\n"
        f"  max |a_bc(sim)[0] - a_bc(live)[0]| = {reachability['max_abs_dq_sim_minus_live_t0_rad']:.4f} rad "
        f"(per-joint: {reachability['dq_sim_minus_live_t0_rad']})\n"
        f"  max |a_bc(sim)[9] - a_bc(live)[9]| = {reachability['max_abs_dq_sim_minus_live_t9_rad']:.4f} rad "
        f"(per-joint: {reachability['dq_sim_minus_live_t9_rad']})\n"
        f"  max |q_0 - a_bc(live)[0]|          = {reachability['max_abs_dq_q0_minus_live_t0_rad']:.4f} rad",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 3. Replan Cadence Attribution on l2_01_cube_nom (REPLAN=10 vs REPLAN=1 vs TE m=0.01)
    # -------------------------------------------------------------------------
    print("\n=== 3. Replan Cadence Attribution on l2_01_cube_nom (k=0..49) ===", flush=True)
    n_rep = min(50, len(l2["q_meas"]))
    all_chunks_bc = []
    all_chunks_s3c = []
    for k in range(n_rep):
        r = predict_both(extractor, actor, l2["q_meas"][k], float(l2["jaw_meas"][k]), l2["top_ori"][k], l2["wri_ori"][k])
        all_chunks_bc.append(r["a_bc"][:, :7])
        all_chunks_s3c.append(r["a_s3c"][:, :7])
    all_chunks_bc = np.stack(all_chunks_bc, axis=0)  # (N, 10, 7)
    all_chunks_s3c = np.stack(all_chunks_s3c, axis=0)

    def replay_cadence(chunks: np.ndarray, mode: str) -> np.ndarray:
        N, H, _ = chunks.shape
        cmds = np.zeros((N, 7), dtype=np.float64)
        if mode == "replan10":
            cur = None
            for k in range(N):
                if k % REPLAN == 0:
                    cur = chunks[k]
                cmds[k] = cur[k % REPLAN]
        elif mode == "replan1":
            for k in range(N):
                cmds[k] = chunks[k, 0]
        elif mode == "te_m0.01":
            m = 0.01
            for k in range(N):
                preds, ws = [], []
                for age in range(min(H, k + 1)):
                    t_src = k - age
                    preds.append(chunks[t_src, age])
                    ws.append(np.exp(-m * age))
                ws = np.asarray(ws)
                ws /= ws.sum()
                cmds[k] = np.sum(np.asarray(preds) * ws[:, None], axis=0)
        return fk_batch_mm(cmds)

    cadence_res = {}
    for pol_name, ch in (("a_bc", all_chunks_bc), ("v5_s43_stage3c", all_chunks_s3c)):
        cadence_res[pol_name] = {}
        for mode in ("replan10", "replan1", "te_m0.01"):
            fk_seq = replay_cadence(ch, mode)
            xy_errs = np.linalg.norm(fk_seq[:, :2] - CUBE_NOM_XY_MM[None, :], axis=1)
            step_jumps = np.linalg.norm(np.diff(fk_seq, axis=0), axis=1)
            cadence_res[pol_name][mode] = {
                "fk_k0_mm": [round(float(x), 2) for x in fk_seq[0]],
                "fk_k9_mm": [round(float(x), 2) for x in fk_seq[9]],
                "fk_k33_mm": [round(float(x), 2) for x in fk_seq[33]],
                "xy_err_k9_mm": round(float(xy_errs[9]), 2),
                "xy_err_k33_mm": round(float(xy_errs[33]), 2),
                "mean_xy_err_k0_33_mm": round(float(xy_errs[:34].mean()), 2),
                "max_step_jump_mm": round(float(step_jumps.max()), 2),
            }
            print(
                f"  [{pol_name:14s} {mode:9s}] k=0:{cadence_res[pol_name][mode]['fk_k0_mm']} "
                f"k=9_XYerr={cadence_res[pol_name][mode]['xy_err_k9_mm']:.1f}mm "
                f"k=33_XYerr={cadence_res[pol_name][mode]['xy_err_k33_mm']:.1f}mm "
                f"max_jump={cadence_res[pol_name][mode]['max_step_jump_mm']:.1f}mm",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # 4. Visual Servoing Camera Attribution on p1_wb3200_*
    # -------------------------------------------------------------------------
    print("\n=== 4. Visual Servoing Camera Attribution on p1_wb3200_* ===", flush=True)
    _, c_top, c_wri, c_q, _, _ = p1_data["center"]
    c_top0, c_wri0, c_q0 = c_top[0], c_wri[0], c_q[0]

    def eval_p1_mode(swap_mode: str, use_s3c: bool) -> dict:
        # Center prediction at t=9 (t10 in 1-indexed)
        r_c = predict_both(extractor, actor, c_q0, 0.0, c_top0, c_wri0)
        fk_c9 = r_c["fk_s3c"][9] if use_s3c else r_c["fk_bc"][9]
        dirs = [
            ("x_plus20", 0, +20.0),
            ("x_minus20", 0, -20.0),
            ("y_plus20", 1, +20.0),
            ("y_minus20", 1, -20.0),
        ]
        per_dir = {}
        gains = []
        agrees = 0
        for dname, axis, shift_mm in dirs:
            _, dt_imgs, dw_imgs, _, _, _ = p1_data[dname]
            t_in = dt_imgs[0] if swap_mode in ("both", "top_only") else c_top0
            w_in = dw_imgs[0] if swap_mode in ("both", "wrist_only") else c_wri0
            # Evaluate at the SAME center joint state c_q0 (pure image-conditioned visual servoing!)
            r_d = predict_both(extractor, actor, c_q0, 0.0, t_in, w_in)
            fk_d9 = r_d["fk_s3c"][9] if use_s3c else r_d["fk_bc"][9]
            delta = fk_d9 - fk_c9
            gain = float(delta[axis] / shift_mm)
            ok = bool(gain > 0.0)
            agrees += int(ok)
            gains.append(gain)
            per_dir[dname] = {
                "delta_xyz_mm": [round(float(x), 2) for x in delta],
                "directional_gain": round(gain, 4),
                "sign_agree": ok,
            }
        return {
            "sign_agreement": f"{agrees}/4",
            "mean_directional_gain": round(float(np.mean(gains)), 4),
            "per_dir": per_dir,
        }

    p1_attr = {}
    for pol_name, use_s3c in (("a_bc", False), ("v5_s43_stage3c", True)):
        p1_attr[pol_name] = {}
        for sm in ("both", "top_only", "wrist_only"):
            p1_attr[pol_name][sm] = eval_p1_mode(sm, use_s3c)
            print(
                f"  [{pol_name:14s} {sm:10s}] sign={p1_attr[pol_name][sm]['sign_agreement']} "
                f"mean_gain={p1_attr[pol_name][sm]['mean_directional_gain']:+.4f} | "
                f"x+:{p1_attr[pol_name][sm]['per_dir']['x_plus20']['directional_gain']:+.3f} "
                f"x-:{p1_attr[pol_name][sm]['per_dir']['x_minus20']['directional_gain']:+.3f} "
                f"y+:{p1_attr[pol_name][sm]['per_dir']['y_plus20']['directional_gain']:+.3f} "
                f"y-:{p1_attr[pol_name][sm]['per_dir']['y_minus20']['directional_gain']:+.3f}",
                flush=True,
            )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "l2_report_bin_crosscheck": {
            "n_ticks": len(l2["q_meas"]),
            "n_report_packets": l2["n_report_packets"],
            "max_abs_q_bin_vs_ticks_rad": round(l2["max_q_bin_vs_ticks_rad"], 6),
        },
        "camera_swap_factorial": factorial_results,
        "joint_space_reachability_k0": reachability,
        "replan_cadence_attribution_l2": cadence_res,
        "p1_wb3200_visual_servoing_attribution": p1_attr,
    }
    out_path = STAGE4B_DIR / "step1_causal_attribution.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 1 causal attribution -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
