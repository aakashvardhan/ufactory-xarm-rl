"""Stage 3c Step 5: Held-Out WB=3200 Real Falsification, Counterfactual Z-Shortcut Audit,
Sim Z-Ladder, and Coupled Real-Speed p3_cube_present_v3 Dynamics Replay (updating BOTH w_gate and state[7]).

Strictly offline. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(STAGE3C_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm, load_pass_frames_and_states
from audit_v2_common import file_record
from audit_v2_gate_b_linear_photometric import apply_linear_photometric
from audit_v2_roi_and_counterfactual import blend_bbox, find_area_matched_sham_bbox
from eval_cotrain_shadow import CAMERAS_ORDER, P1_WB3200, evaluate_mode
from stage3c_model import load_stage3c_actor


class Stage3cFlexPolicy:
    def __init__(self, ckpt_path: Path):
        self.extractor, self.actor, self.ckpt_meta = load_stage3c_actor(ckpt_path, device="cuda")
        self.state_dim = 8

    def predict(self, q_rad: np.ndarray, top_imgs, wrist_imgs, jaw_val: float, domain_flag=None, batch_size: int = 8):
        n = len(q_rad)
        states = np.column_stack([q_rad, np.full(n, jaw_val, dtype=np.float64)]).astype(np.float32)
        chunks, inf_ms = [], []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                sl = slice(start, min(start + batch_size, n))
                t_blk = np.ascontiguousarray(np.stack(top_imgs[sl]))
                w_blk = np.ascontiguousarray(np.stack(wrist_imgs[sl]))
                batch = {
                    "observation.state": torch.as_tensor(states[sl], dtype=torch.float32),
                    f"observation.images.{CAMERAS_ORDER[0]}": torch.from_numpy(t_blk).permute(0, 3, 1, 2).float() / 255.0,
                    f"observation.images.{CAMERAS_ORDER[1]}": torch.from_numpy(w_blk).permute(0, 3, 1, 2).float() / 255.0,
                }
                t0 = time.perf_counter()
                a_bc, feat = self.extractor.forward_batch(batch)
                res16, _, _ = self.actor.act(feat, deterministic=True)
                out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_val)).cpu().numpy()
                dt_ms = 1000.0 * (time.perf_counter() - t0) / len(out)
                chunks.append(out)
                inf_ms.extend([dt_ms] * len(out))
        return np.concatenate(chunks, axis=0), float(np.mean(inf_ms))


@torch.no_grad()
def eval_single_3c(extractor, actor, st8: np.ndarray, top_u8: np.ndarray, wrist_u8: np.ndarray, jaw_meas: float = 0.0, z_override_mm: float | None = None) -> dict:
    st = st8.astype(np.float32).copy()
    st[7] = float(jaw_meas)
    a_bc, feat = extractor.forward_numpy(st, top_u8, wrist_u8)
    if z_override_mm is not None:
        feat = feat.clone()
        feat[:, -1] = float(z_override_mm)
    cb1024 = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_cb_dim]
    z_t = feat[:, -1:]
    jl, lv, lz = actor.jaw_components(cb1024, z_t)
    res16, _, _ = actor.act(feat, deterministic=True)
    out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))
    return {
        "a_bc_jaw_mean": round(float(a_bc[0, :, 7].mean().item()), 5),
        "pred_jaw_mean": round(float(out[0, :, 7].mean().item()), 5),
        "jaw_logit": round(float(jl[0].item()), 4),
        "l_vis": round(float(lv[0].item()), 4),
        "l_z": round(float(lz[0].item()), 4),
        "tcp_z_mm": round(float(z_t[0, 0].item()), 3),
    }


def run_coupled_p3v3_replay(
    extractor,
    actor,
    q_arr: np.ndarray,
    top_imgs: list[np.ndarray],
    wrist_imgs: list[np.ndarray],
    elapsed_s: np.ndarray,
    tcp_z_mm: np.ndarray,
    *,
    speed_mult: float,
    mode: str,  # "slew" or "exp"
    slew_v_max: float = 0.4570,
    tau_jaw_s: float = 0.5150,
    entry_lo_mm: float = 40.507,
    entry_hi_mm: float = 45.106,
) -> dict:
    """True closed-loop coupled replay over raw p3_cube_present_v3 frames updating BOTH w_gate AND state[7]."""
    dt = 1.0 / 30.0
    n_sim_ticks = int(math.floor((float(elapsed_s[-1]) / float(speed_mult)) / dt)) + 1
    i_min_z = int(np.argmin(tcp_z_mm))
    t_rec_min_z = float(elapsed_s[i_min_z])

    j_meas = 0.0
    cmd_chunk = None
    max_j_above_hi = 0.0
    max_cmd_above_hi = 0.0
    cross_05_z = None
    cross_05_t_rec = None
    hold_total = 0
    hold_ge30 = 0
    min_hold_j = 1.0
    min_hold_cmd = 1.0

    with torch.inference_mode():
        for k in range(n_sim_ticks):
            t_sim = k * dt
            t_rec = t_sim * float(speed_mult)
            f_idx = int(np.clip(np.searchsorted(elapsed_s, t_rec, side="right") - 1, 0, len(elapsed_s) - 1))
            z_cur = float(tcp_z_mm[f_idx])

            if k % REPLAN == 0:
                # Explicitly pass updated state[7] = j_meas through extractor AND w_gate(j_meas)!
                st8 = np.append(q_arr[f_idx], j_meas).astype(np.float32)
                a_bc, feat = extractor.forward_numpy(st8, top_imgs[f_idx], wrist_imgs[f_idx])
                res16, _, _ = actor.act(feat, deterministic=True)
                cmd_chunk = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(j_meas))[0, :, 7].cpu().numpy()

            u_cmd = float(cmd_chunk[k % REPLAN])

            # Track descent metrics before bottom of descent
            if t_rec <= t_rec_min_z:
                if z_cur > entry_hi_mm:
                    max_j_above_hi = max(max_j_above_hi, j_meas)
                    max_cmd_above_hi = max(max_cmd_above_hi, u_cmd)
                if cross_05_z is None and u_cmd >= 0.05:
                    cross_05_z = z_cur
                    cross_05_t_rec = t_rec

            if z_cur < 22.0:
                hold_total += 1
                min_hold_cmd = min(min_hold_cmd, u_cmd)
                min_hold_j = min(min_hold_j, j_meas)
                if u_cmd >= 0.30:
                    hold_ge30 += 1

            # Step physical gripper dynamics at 30 Hz
            if mode == "slew":
                dj = max(-slew_v_max * dt, min(slew_v_max * dt, u_cmd - j_meas))
                j_meas = float(np.clip(j_meas + dj, 0.0, 1.0))
            else:
                alpha = 1.0 - math.exp(-dt / tau_jaw_s)
                j_meas = float(np.clip(j_meas + alpha * (u_cmd - j_meas), 0.0, 1.0))

    hold_pct = (100.0 * hold_ge30 / hold_total) if hold_total > 0 else 0.0
    pass_pre = bool(max_j_above_hi < 0.05 and max_cmd_above_hi < 0.05)
    pass_cross = bool(cross_05_z is not None and cross_05_z <= entry_hi_mm)
    pass_hold = bool(hold_total > 0 and hold_ge30 == hold_total)
    return {
        "speed_mult": speed_mult,
        "dynamics_mode": mode,
        "max_jaw_meas_above_45_106mm": round(max_j_above_hi, 5),
        "max_jaw_cmd_above_45_106mm": round(max_cmd_above_hi, 5),
        "first_close_cmd05_z_mm": None if cross_05_z is None else round(cross_05_z, 3),
        "first_close_cmd05_t_rec_s": None if cross_05_t_rec is None else round(cross_05_t_rec, 3),
        "hold_lt_22mm_ticks": hold_total,
        "hold_lt_22mm_ge_030_pct": round(hold_pct, 2),
        "hold_lt_22mm_min_cmd": round(min_hold_cmd, 4),
        "hold_lt_22mm_min_meas": round(min_hold_j, 4),
        "pass": bool(pass_pre and pass_cross and pass_hold),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=STAGE3C_DIR / "v5_s43_stage3c_actor.pt")
    ap.add_argument("--output", type=Path, default=STAGE3C_DIR / "stage3c_real_and_coupled.json")
    args = ap.parse_args()

    pol = Stage3cFlexPolicy(args.checkpoint)
    ext, act = pol.extractor, pol.actor
    print(f"Loaded Stage 3c checkpoint: {args.checkpoint.name} (z_thresh={act.z_thresh_mm.item():.2f}mm)", flush=True)

    # 1. Held-out WB=3200 Shadow Eval (P1_WB3200, P2, P3)
    all_passes = [*P1_WB3200.values(), "p2_cube_present", "p2_cube_absent", "p3_cube_present_v3", "p3_cube_absent"]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))
    shadow_res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)

    p2_abs = float(shadow_res["probe2"]["p2_cube_absent"]["jaw_0.00"]["pred_jaw_mean"])
    p2_pres = float(shadow_res["probe2"]["p2_cube_present"]["jaw_0.00"]["pred_jaw_mean"])
    p1_null = float(shadow_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"])
    p1_gain = float(shadow_res["probe1"]["mean_directional_gain_t10"])
    print(f"  [Shadow] P2_abs={p2_abs:.4f} (<0.05) | P2_pres={p2_pres:.4f} (>=0.30) | P1_null={p1_null:.4f}mm (<0.5) | P1_gain={p1_gain:+.4f}", flush=True)

    # 2. Feathered 12 px ROI Counterfactual on held-out real P2
    _, top_a, wrist_a, q_a, _, _ = pass_data["p2_cube_absent"]
    _, top_p, wrist_p, q_p, _, _ = pass_data["p2_cube_present"]
    st_a = np.append(q_a[0], 0.0).astype(np.float32)
    st_p = np.append(q_p[0], 0.0).astype(np.float32)
    emp_top, emp_wrist = top_a[0], wrist_a[0]
    pres_top, pres_wrist = top_p[0], wrist_p[0]

    # Exact empirical P2 cube ROI from Stage 3b audit: [0, 0, 335, 183]
    diff_map = np.abs(pres_wrist.astype(np.float32) - emp_wrist.astype(np.float32)).mean(axis=-1)
    ys, xs = np.nonzero(diff_map > 25.0)
    cube_emp_bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    sham_bbox = find_area_matched_sham_bbox(diff_map, cube_emp_bbox, cube_emp_bbox)

    w_insert = blend_bbox(emp_wrist[None], pres_wrist[None], cube_emp_bbox, feather_px=12)[0]
    w_remove = blend_bbox(pres_wrist[None], emp_wrist[None], cube_emp_bbox, feather_px=12)[0]
    w_sham_e = blend_bbox(emp_wrist[None], pres_wrist[None], sham_bbox, feather_px=12)[0]
    w_sham_p = blend_bbox(pres_wrist[None], emp_wrist[None], sham_bbox, feather_px=12)[0]

    r_base_e = eval_single_3c(ext, act, st_a, emp_top, emp_wrist, 0.0)
    r_base_p = eval_single_3c(ext, act, st_p, pres_top, pres_wrist, 0.0)
    r_ins = eval_single_3c(ext, act, st_a, emp_top, w_insert, 0.0)
    r_rem = eval_single_3c(ext, act, st_p, pres_top, w_remove, 0.0)
    r_sham_e = eval_single_3c(ext, act, st_a, emp_top, w_sham_e, 0.0)
    r_sham_p = eval_single_3c(ext, act, st_p, pres_top, w_sham_p, 0.0)
    sham_max_move = max(
        abs(r_sham_e["pred_jaw_mean"] - r_base_e["pred_jaw_mean"]),
        abs(r_sham_p["pred_jaw_mean"] - r_base_p["pred_jaw_mean"]),
    )
    roi_pass = bool(r_ins["pred_jaw_mean"] >= 0.30 and r_rem["pred_jaw_mean"] < 0.05 and sham_max_move < 0.02)
    print(f"  [Feathered ROI] insert={r_ins['pred_jaw_mean']:.4f} (>=0.30) | remove={r_rem['pred_jaw_mean']:.4f} (<0.05) | sham_move={sham_max_move:.5f} (<0.02) -> {'PASS' if roi_pass else 'FAIL'}", flush=True)

    # 3. Worst-Corner Sensor-Linear Photometric Stress Test (+/-20% gain x +/-400 K WB) on Real P2 & Static Sim
    static_sim = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    sim_emp_top, sim_emp_w = static_sim["empty_table_top_cam"], static_sim["empty_table_gripper_cam"]
    sim_pres_top, sim_pres_w = static_sim["cube_present_top_cam"], static_sim["cube_present_gripper_cam"]

    corners = [(g, dk) for g in (0.80, 1.00, 1.20) for dk in (-400.0, 0.0, +400.0)]
    photo_res = {}
    for dom_name, (et, ew, pt, pw, st_e, st_pr) in (
        ("real_p2", (emp_top, emp_wrist, pres_top, pres_wrist, st_a, st_p)),
        ("sim_static", (sim_emp_top, sim_emp_w, sim_pres_top, sim_pres_w, st_a, st_p)),
    ):
        emp_vals, pres_vals = [], []
        for g, dk in corners:
            re = eval_single_3c(ext, act, st_e, apply_linear_photometric(et, gain=g, wb_delta_k=dk), apply_linear_photometric(ew, gain=g, wb_delta_k=dk), 0.0)
            rp = eval_single_3c(ext, act, st_pr, apply_linear_photometric(pt, gain=g, wb_delta_k=dk), apply_linear_photometric(pw, gain=g, wb_delta_k=dk), 0.0)
            emp_vals.append(re["pred_jaw_mean"])
            pres_vals.append(rp["pred_jaw_mean"])
        photo_res[dom_name] = {
            "worst_empty_max": round(max(emp_vals), 5),
            "worst_present_min": round(min(pres_vals), 5),
            "pass": bool(max(emp_vals) < 0.05 and min(pres_vals) >= 0.30),
        }
        print(f"  [Photometric {dom_name:10s}] worst_emp={photo_res[dom_name]['worst_empty_max']:.4f} (<0.05) | worst_pres={photo_res[dom_name]['worst_present_min']:.4f} (>=0.30) -> {'PASS' if photo_res[dom_name]['pass'] else 'FAIL'}", flush=True)

    # 4. Counterfactual Z-Shortcut Falsification on Held-Out Real P2 & Static Sim
    cf_heldout = {
        "real_p2_empty_at_z20": eval_single_3c(ext, act, st_a, emp_top, emp_wrist, 0.0, z_override_mm=20.0),
        "real_p2_cube_at_z65": eval_single_3c(ext, act, st_p, pres_top, pres_wrist, 0.0, z_override_mm=65.0),
        "real_p2_cube_at_z20": eval_single_3c(ext, act, st_p, pres_top, pres_wrist, 0.0, z_override_mm=20.0),
        "sim_empty_at_z20": eval_single_3c(ext, act, st_a, sim_emp_top, sim_emp_w, 0.0, z_override_mm=20.0),
        "sim_cube_at_z65": eval_single_3c(ext, act, st_p, sim_pres_top, sim_pres_w, 0.0, z_override_mm=65.0),
        "sim_cube_at_z20": eval_single_3c(ext, act, st_p, sim_pres_top, sim_pres_w, 0.0, z_override_mm=20.0),
    }
    cf_heldout_pass = bool(
        cf_heldout["real_p2_empty_at_z20"]["pred_jaw_mean"] < 0.05
        and cf_heldout["real_p2_cube_at_z65"]["pred_jaw_mean"] < 0.05
        and cf_heldout["real_p2_cube_at_z20"]["pred_jaw_mean"] >= 0.30
        and cf_heldout["sim_empty_at_z20"]["pred_jaw_mean"] < 0.05
        and cf_heldout["sim_cube_at_z65"]["pred_jaw_mean"] < 0.05
        and cf_heldout["sim_cube_at_z20"]["pred_jaw_mean"] >= 0.30
    )
    print(f"  [Held-out CF Z-shortcut] pass={cf_heldout_pass} (P2 emp@20={cf_heldout['real_p2_empty_at_z20']['pred_jaw_mean']:.4f}, cube@65={cf_heldout['real_p2_cube_at_z65']['pred_jaw_mean']:.4f}, cube@20={cf_heldout['real_p2_cube_at_z20']['pred_jaw_mean']:.4f})", flush=True)

    # 5. Coupled Real-Speed p3_cube_present_v3 Replay (1x/5x/10x, slew 0.457/s AND tau_jaw=0.515s, updating BOTH w_gate and state[7])
    _, top_v3, wrist_v3, q_v3, _, el_v3 = pass_data["p3_cube_present_v3"]
    elapsed_v3 = np.asarray(el_v3, dtype=np.float64)
    z_v3 = fk_batch_mm(q_v3)[:, 2]

    # Save open-loop timeline (jaw_meas=0) for zero-echo verification
    tl_rows = []
    for i in range(len(q_v3)):
        r = eval_single_3c(ext, act, np.append(q_v3[i], 0.0).astype(np.float32), top_v3[i], wrist_v3[i], 0.0)
        tl_rows.append([elapsed_v3[i], z_v3[i], r["a_bc_jaw_mean"], r["jaw_logit"], r["l_vis"], r["l_z"], r["pred_jaw_mean"]])
    tl_arr = np.asarray(tl_rows, dtype=np.float64)
    tl_path = STAGE3C_DIR / "p3_cube_present_v3_timeline_stage3c.npy"
    np.save(tl_path, tl_arr, allow_pickle=False)

    coupled_runs = []
    for mode in ("slew", "exp"):
        for spd in (1.0, 5.0, 10.0):
            cr = run_coupled_p3v3_replay(ext, act, q_v3, top_v3, wrist_v3, elapsed_v3, z_v3, speed_mult=spd, mode=mode)
            coupled_runs.append(cr)
            print(
                f"  [Coupled p3v3 {mode:4s} {spd:4.1f}x] max_j_gt45={cr['max_jaw_meas_above_45_106mm']:.4f} "
                f"max_cmd_gt45={cr['max_jaw_cmd_above_45_106mm']:.4f} cross05_z={cr['first_close_cmd05_z_mm']}mm "
                f"hold_lt22={cr['hold_lt_22mm_ge_030_pct']:.1f}% -> {'PASS' if cr['pass'] else 'FAIL'}",
                flush=True,
            )
    coupled_all_pass = all(c["pass"] for c in coupled_runs)

    # 6. Quasi-Static Sim Z-Ladder (Z = 75 -> 17 mm)
    zl = np.load(STAGE3B_DIR / "sim_traces" / "zladder" / "sim_zladder_frames.npz")
    zl_rows = []
    for i in range(len(zl["state"])):
        r = eval_single_3c(ext, act, zl["state"][i], zl["top_cam"][i], zl["gripper_cam"][i], 0.0)
        r["z_base_target_mm"] = round(float(zl["z_base_target_mm"][i]), 1)
        zl_rows.append(r)

    overall_real_pass = bool(
        p2_abs < 0.05
        and p2_pres >= 0.30
        and p1_null < 0.5
        and roi_pass
        and photo_res["real_p2"]["pass"]
        and photo_res["sim_static"]["pass"]
        and cf_heldout_pass
        and coupled_all_pass
    )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": file_record(args.checkpoint),
        "overall_real_and_coupled_pass": overall_real_pass,
        "heldout_wb3200_summary": {
            "p2_cube_absent": round(p2_abs, 5),
            "p2_cube_present": round(p2_pres, 5),
            "p1_frozen_null_mm": round(p1_null, 5),
            "p1_mean_directional_gain_t10": round(p1_gain, 5),
            "p1_sign_agreement": shadow_res["probe1"]["sign_agreement"],
        },
        "feathered_roi_p2": {
            "cube_emp_bbox": cube_emp_bbox,
            "sham_bbox": sham_bbox,
            "base_empty": r_base_e,
            "base_present": r_base_p,
            "insert": r_ins,
            "remove": r_rem,
            "sham_max_move": round(sham_max_move, 6),
            "pass": roi_pass,
        },
        "photometric_stress": photo_res,
        "counterfactual_z_shortcut_heldout": {"pass": cf_heldout_pass, "cases": cf_heldout},
        "coupled_p3_cube_present_v3_replay": {
            "all_pass": coupled_all_pass,
            "timeline_npy": file_record(tl_path),
            "runs": coupled_runs,
        },
        "sim_zladder": zl_rows,
    }
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== REAL & COUPLED SUMMARY: {'ALL PASS' if overall_real_pass else 'FAIL'} -> {args.output} ===", flush=True)


if __name__ == "__main__":
    main()
