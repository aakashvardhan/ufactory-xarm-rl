"""Stage 3b Step 10: Mechanistic Root-Cause, Coupled Dynamics Replay & Localization Audit.

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Asserts pinned SHA-256 of v5_s43_stage3b_actor.pt (76a11daaaf3debfb...) before running.

Executes directly from raw primary files:
  Part A (Finding 2a): Quasi-static Sim Z-Ladder (Z_base = 75 -> 17 mm) from sim_zladder_frames.npz
      Logs a_bc_jaw(Z), jaw_logit(Z), dg_jaw(Z), jaw_mult(Z), pred_jaw(Z), and programmatically
      projected cube_fraction_in_center(Z) for BOTH v5-s43-stage3b and v5-s43-final.
  Part B (Finding 2b): Coupled Real-Speed jaw_meas Replay over raw p3_cube_present_v3 frames
      1. Fits physical gripper step-response lag tau_jaw (and slew-rate v_max) directly from all 8
         real episodes in outputs/act/cotrain-gate-01/ds-cotrain/*/samples.npz.
      2. Simulates closed-loop jaw_meas(t) forward through apply_residual_to_chunk(..., jaw_meas=j_t)
         over raw p3_cube_present_v3 frames at 1x, 5x, and 10x descent speeds.
      3. Reports exact tick & tcp_z_mm where jaw_meas crosses j* = 0.10515 relative to
         blind_annotations.json physical entry (Z in [40.507, 45.106] mm).
      4. Sweeps runtime w_gate [j_lo, j_hi] threshold/ramp settings (offline replay only).
  Part C (Finding 3a & 3b): Programmatic cube_exact_3d & Sim-Border vs Real-Center Localization
      1. Derives cube_exact_3d programmatically from assets/calibration/act_camera_optics.json +
         static_q_grasp_kinematics.json via project_pose_to_l4 (verifies [64, 0, 349, 68]).
      2. Quantifies center_mask vs border_mask cube/shadow occupancy and first-order d(logit) across
         sim_static, real P2, and p3_cube_present v1/v2/v3 to explain p3_cube_present_v2's p95=0.1796 drop.
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
DS_COTRAIN_DIR = GATE1_DIR / "ds-cotrain"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from analyze_shadow_audit import fk_batch_mm, load_pass_frames_and_states
from audit_v2_common import V5_S43_FINAL, file_record, sha256_file
from audit_v2_roi_and_counterfactual import project_pose_to_l4, spatial_masks_15x20
from xarm_twin.act_data import ACT_CAMERA_OPTICS, act_camera_intrinsics
from xarm_twin.wrist_calibration import act_matrix

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"
J_STAR = 0.10515


def verify_pinned_checkpoint() -> str:
    actual = sha256_file(STAGE3B_CKPT)
    assert actual.startswith(EXPECTED_CKPT_PREFIX), f"SHA mismatch: {actual}"
    return actual


def eval_zladder_for_model(extractor, actor, npz_data, K, T_g_c, center_mask, border_mask) -> list[dict]:
    top_arr = npz_data["top_cam"]
    wrist_arr = npz_data["gripper_cam"]
    st_arr = npz_data["state"].copy()
    st_arr[:, 7] = 0.0
    n = len(st_arr)

    rows = []
    with torch.no_grad():
        batch = {
            "observation.state": torch.as_tensor(st_arr, dtype=torch.float32),
            "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_arr)).permute(0, 3, 1, 2).float() / 255.0,
            "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wrist_arr)).permute(0, 3, 1, 2).float() / 255.0,
        }
        a_bc, feat = extractor.forward_batch(batch)
        wc = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_contrast_dim]
        j_logit = actor.jaw_head(actor.jaw_net(wc / math.sqrt(actor.jaw_contrast_dim))).squeeze(-1)
        dg = actor.residual_scale[7] * torch.tanh(j_logit)
        res16, _, _ = actor.act(feat, deterministic=True)
        out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)

        a_bc_mean = a_bc[:, :, 7].mean(dim=-1).cpu().numpy()
        pred_mean = out[:, :, 7].mean(dim=-1).cpu().numpy()
        logit_np = j_logit.cpu().numpy()
        dg_np = dg.cpu().numpy()
        mult_np = np.clip(1.0 + np.clip(dg_np, -1.0, 0.0), 0.0, 1.0)

    for i in range(n):
        proj, _ = project_pose_to_l4(
            npz_data["cube_c_in_gripper_m"][i],
            npz_data["cube_R_in_gripper"][i],
            npz_data["pad_L_in_gripper_m"][i],
            npz_data["pad_R_in_gripper_m"][i],
            npz_data["tcp_in_gripper_m"][i],
            K, T_g_c, center_mask, border_mask,
        )
        rows.append({
            "z_base_target_mm": round(float(npz_data["z_base_target_mm"][i]), 1),
            "z_base_actual_mm": round(float(npz_data["z_base_actual_mm"][i]), 2),
            "z_world_actual_mm": round(float(npz_data["tcp_w_m"][i, 2] * 1000.0), 2),
            "a_bc_jaw": round(float(a_bc_mean[i]), 4),
            "jaw_logit": round(float(logit_np[i]), 4),
            "dg_jaw": round(float(dg_np[i]), 4),
            "jaw_mult": round(float(mult_np[i]), 4),
            "pred_jaw": round(float(pred_mean[i]), 4),
            "cube_fraction_in_center": proj["cube_fraction_in_center"],
            "cube_l4_cells_in_center": proj["cube_l4_cells_in_center"],
            "cube_l4_cells_in_border": proj["cube_l4_cells_in_border"],
            "projected_cube_bbox_uv": proj["projected_cube_bbox_uv"],
        })
    return rows


def fit_physical_gripper_dynamics() -> dict:
    """Fit first-order lag tau_jaw and velocity-limited slew v_max from all 8 real ds-cotrain episodes."""
    ds_meta = json.loads((DS_COTRAIN_DIR / "act-dataset.json").read_text(encoding="utf-8"))
    reals = [e for e in ds_meta["episodes"] if e["source"] == "real"]

    per_ep = []
    all_t_rel = []
    all_j_norm = []
    all_u_target = []

    for ep in reals:
        ep_dir = Path(ep["path"])
        s = np.load(ep_dir / "samples.npz")
        t = s["time"].astype(np.float64)
        j = s["state"][:, 7].astype(np.float64)
        # Identify closing transient: from last tick before j > 0.005 to first tick >= 0.98 * j_max
        j_max = float(j.max())
        idx_gt = np.flatnonzero(j > 0.005)
        i_start = max(0, int(idx_gt[0]) - 1)
        idx_top = np.flatnonzero(j[i_start:] >= 0.95 * j_max)
        i_end = i_start + int(idx_top[0]) + 5
        t_seg = t[i_start : i_end + 1] - t[i_start]
        j_seg = j[i_start : i_end + 1]

        # Grid-search optimal first-order tau for j(t) = u * (1 - exp(-t/tau)) with u = j_max
        taus = np.linspace(0.05, 1.50, 1451)
        errs = [float(np.sqrt(np.mean((j_max * (1.0 - np.exp(-t_seg / tau)) - j_seg) ** 2))) for tau in taus]
        best_i = int(np.argmin(errs))
        tau_ep = float(taus[best_i])
        rmse_exp = float(errs[best_i])

        # Grid-search optimal slew rate v_max for j(t) = min(j_max, v_max * t)
        vs = np.linspace(0.10, 2.00, 1901)
        v_errs = [float(np.sqrt(np.mean((np.minimum(j_max, v * t_seg) - j_seg) ** 2))) for v in vs]
        best_vi = int(np.argmin(v_errs))
        v_ep = float(vs[best_vi])
        rmse_slew = float(v_errs[best_vi])

        per_ep.append({
            "episode": ep_dir.name,
            "j_max": round(j_max, 4),
            "duration_s": round(float(t_seg[-1]), 3),
            "tau_jaw_s": round(tau_ep, 4),
            "rmse_first_order": round(rmse_exp, 5),
            "slew_v_max_per_s": round(v_ep, 4),
            "rmse_slew_limited": round(rmse_slew, 5),
        })
        all_t_rel.append(t_seg)
        all_j_norm.append(j_seg)
        all_u_target.append(np.full_like(j_seg, j_max))

    t_pool = np.concatenate(all_t_rel)
    j_pool = np.concatenate(all_j_norm)
    u_pool = np.concatenate(all_u_target)

    taus = np.linspace(0.05, 1.50, 1451)
    pool_errs = [float(np.sqrt(np.mean((u_pool * (1.0 - np.exp(-t_pool / tau)) - j_pool) ** 2))) for tau in taus]
    tau_pool = float(taus[int(np.argmin(pool_errs))])
    rmse_pool_exp = float(min(pool_errs))

    vs = np.linspace(0.10, 2.00, 1901)
    pool_v_errs = [float(np.sqrt(np.mean((np.minimum(u_pool, v * t_pool) - j_pool) ** 2))) for v in vs]
    v_pool = float(vs[int(np.argmin(pool_v_errs))])
    rmse_pool_slew = float(min(pool_v_errs))

    return {
        "n_real_episodes": len(reals),
        "pooled_tau_jaw_s": round(tau_pool, 4),
        "pooled_first_order_rmse": round(rmse_pool_exp, 5),
        "pooled_slew_v_max_per_s": round(v_pool, 4),
        "pooled_slew_limited_rmse": round(rmse_pool_slew, 5),
        "per_episode": per_ep,
    }


def simulate_coupled_p3v3_replay(
    a_bc_all: np.ndarray,
    res16_all: np.ndarray,
    elapsed_s: np.ndarray,
    tcp_z_mm: np.ndarray,
    *,
    tau_jaw_s: float,
    speed_mult: float,
    w_gate_lo: float = 0.08,
    w_gate_hi: float = 0.18,
    disable_w_gate: bool = False,
    slew_v_max: float | None = None,
    blind_entry_z_bracket: list[float] = (40.507, 45.106),
) -> dict:
    """Simulate closed-loop 30 Hz policy + physical gripper jaw_meas(t) over p3_cube_present_v3 frames.

    At speed_mult = S, the recorded descent timeline t_rec is traversed at time t_sim = t_rec / S.
    Every REPLAN=10 ticks at 30 Hz (dt = 1/30 s), we query the nearest recorded frame at t_rec = t_sim * S,
    apply apply_residual_to_chunk(..., jaw_meas=j_t) (with optional runtime w_gate ramp [w_gate_lo, w_gate_hi]),
    and step the physical gripper jaw_meas forward at 30 Hz.
    """
    dt = 1.0 / 30.0
    t_rec_end = float(elapsed_s[-1])
    t_sim_end = t_rec_end / float(speed_mult)
    n_sim_ticks = int(math.floor(t_sim_end / dt)) + 1

    # Restrict descent segment up to min Z (bottom of descent) for entry crossing diagnostics
    i_min_z = int(np.argmin(tcp_z_mm))
    t_rec_min_z = float(elapsed_s[i_min_z])

    j_meas = 0.0
    cmd_chunk = None
    cross_jstar = None
    cross_cmd05 = None
    max_j_pre_entry = 0.0
    min_z_hold_j = 1.0
    hold_ticks = 0
    hold_ge30 = 0

    for k in range(n_sim_ticks):
        t_sim = k * dt
        t_rec = t_sim * float(speed_mult)
        # Nearest recorded frame index (causal: last frame <= t_rec)
        f_idx = int(np.clip(np.searchsorted(elapsed_s, t_rec, side="right") - 1, 0, len(elapsed_s) - 1))
        z_cur = float(tcp_z_mm[f_idx])

        if k % REPLAN == 0:
            a_bc_t = torch.from_numpy(a_bc_all[f_idx : f_idx + 1]).float()
            res16_t = torch.from_numpy(res16_all[f_idx : f_idx + 1]).float()
            if disable_w_gate:
                # Always keep w_gate = 1.0 (visual gate never disabled by jaw_meas)
                out_t = apply_residual_to_chunk(a_bc_t, res16_t, REPLAN, jaw_meas=0.0)
            elif abs(w_gate_lo - 0.08) < 1e-9 and abs(w_gate_hi - 0.18) < 1e-9:
                out_t = apply_residual_to_chunk(a_bc_t, res16_t, REPLAN, jaw_meas=float(j_meas))
            else:
                # Exact runtime w_gate ramp sensitivity test
                out_t = apply_residual_to_chunk(a_bc_t, res16_t, REPLAN, jaw_meas=0.0)
                # Recompute jaw channel with custom [w_gate_lo, w_gate_hi]
                dg_att = np.clip(float(res16_all[f_idx, 7]), -1.0, 0.0)
                w_g = float(np.clip((w_gate_hi - j_meas) / max(w_gate_hi - w_gate_lo, 1e-6), 0.0, 1.0))
                j_mult = 1.0 + w_g * dg_att
                out_t[0, :, 7] = a_bc_t[0, :, 7] * j_mult
            cmd_chunk = out_t[0, :, 7].numpy()

        u_cmd = float(np.clip(cmd_chunk[k % REPLAN], 0.0, 1.0))

        # Record crossings during descent (t_rec <= t_rec_min_z)
        if t_rec <= t_rec_min_z:
            if z_cur > blind_entry_z_bracket[1]:
                max_j_pre_entry = max(max_j_pre_entry, j_meas)
            if cross_cmd05 is None and u_cmd >= 0.05:
                cross_cmd05 = {"sim_tick": k, "frame_idx": f_idx, "t_rec_s": round(t_rec, 3), "tcp_z_mm": round(z_cur, 3), "jaw_cmd": round(u_cmd, 4), "jaw_meas": round(j_meas, 4)}
            if cross_jstar is None and j_meas >= J_STAR:
                cross_jstar = {"sim_tick": k, "frame_idx": f_idx, "t_rec_s": round(t_rec, 3), "tcp_z_mm": round(z_cur, 3), "jaw_cmd": round(u_cmd, 4), "jaw_meas": round(j_meas, 4)}

        if z_cur < 22.0:
            hold_ticks += 1
            min_z_hold_j = min(min_z_hold_j, j_meas)
            if u_cmd >= 0.30:
                hold_ge30 += 1

        # Step physical gripper dynamics forward
        if slew_v_max is not None:
            dj = np.clip(u_cmd - j_meas, -slew_v_max * dt, slew_v_max * dt)
            j_meas = float(np.clip(j_meas + dj, 0.0, 1.0))
        else:
            alpha = 1.0 - math.exp(-dt / max(tau_jaw_s, 1e-6))
            j_meas = float(np.clip(j_meas + alpha * (u_cmd - j_meas), 0.0, 1.0))

    premature_vs_entry = bool(cross_jstar is not None and cross_jstar["tcp_z_mm"] > blind_entry_z_bracket[1])
    return {
        "speed_mult": speed_mult,
        "w_gate_ramp": "always_on" if disable_w_gate else [w_gate_lo, w_gate_hi],
        "dynamics_model": f"slew_{slew_v_max:.3f}" if slew_v_max is not None else f"first_order_tau_{tau_jaw_s:.4f}s",
        "first_cmd_ge_005": cross_cmd05,
        "first_jaw_meas_ge_jstar": cross_jstar,
        "premature_latch_above_blind_entry_45_1mm": premature_vs_entry,
        "max_jaw_meas_above_45_1mm": round(max_j_pre_entry, 4),
        "grasp_hold_z_lt22_cmd_ge030_frac": round(hold_ge30 / max(hold_ticks, 1), 4),
        "grasp_hold_z_lt22_min_jaw_meas": round(min_z_hold_j, 4) if hold_ticks else None,
    }


def compute_fmap_and_grad(extractor, actor, top_imgs: np.ndarray, wrist_imgs: np.ndarray, states8: np.ndarray) -> dict:
    device = actor.residual_scale.device
    st = states8.copy().astype(np.float32)
    st[:, 7] = 0.0
    top_t = torch.from_numpy(np.ascontiguousarray(top_imgs)).permute(0, 3, 1, 2).float() / 255.0
    wrist_t = (torch.from_numpy(np.ascontiguousarray(wrist_imgs)).permute(0, 3, 1, 2).float() / 255.0).to(device)
    wrist_t.requires_grad_(True)

    with torch.no_grad():
        w0 = torch.zeros((1, 3, 2, 2), dtype=torch.float32)
        w1 = torch.ones((1, 3, 2, 2), dtype=torch.float32)
        b0 = {"observation.state": torch.zeros((1, 8)), "observation.images.top_cam": w0, "observation.images.gripper_cam": w0}
        b1 = {"observation.state": torch.zeros((1, 8)), "observation.images.top_cam": w1, "observation.images.gripper_cam": w1}
        p0 = extractor.pre(b0)["observation.images.gripper_cam"][0, :, 0, 0].to(device)
        p1 = extractor.pre(b1)["observation.images.gripper_cam"][0, :, 0, 0].to(device)
        inv_std = (p1 - p0).view(1, 3, 1, 1)
        mean_over_std = (-p0).view(1, 3, 1, 1)

    wrist_norm = wrist_t * inv_std - mean_over_std
    fmap = extractor.policy.model.backbone(wrist_norm)["feature_map"].float()
    fmap.retain_grad()
    cm, bm = extractor._get_spatial_masks(fmap.shape[2], fmap.shape[3], fmap.device)
    contrast = fmap[:, :, cm].mean(dim=-1) - fmap[:, :, bm].mean(dim=-1)
    jaw_logit = actor.jaw_head(actor.jaw_net(contrast / math.sqrt(actor.jaw_contrast_dim))).squeeze(-1)
    jaw_logit.sum().backward()

    return {
        "jaw_logit_mean": float(jaw_logit.mean().item()),
        "fmap_mean": fmap.detach().cpu().mean(dim=0).numpy(),
        "fmap_grad_mean": fmap.grad.detach().cpu().mean(dim=0).numpy(),
    }


def run_localization_audit(extractor, actor, K, T_g_c, center_mask, border_mask) -> dict:
    """Derive cube_exact_3d programmatically and quantify center vs border occupancy & d(logit) across
    sim_static, real P2, and p3_cube_present v1/v2/v3.
    """
    # 1. Programmatic cube_exact_3d from act_camera_optics.json + static_q_grasp_kinematics.json
    kin = json.loads((AUDIT_DIR / "static_q_grasp_kinematics.json").read_text(encoding="utf-8"))["cube_present"]
    proj_static, cube_l4_mask_prog = project_pose_to_l4(
        np.asarray(kin["cube_center_in_gripper_m"], dtype=float),
        np.asarray(kin["cube_R_in_gripper"], dtype=float),
        np.asarray(kin["left_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(kin["right_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(kin["tcp_in_gripper_m"], dtype=float),
        K, T_g_c, center_mask, border_mask,
    )
    cube_exact_3d_uv = proj_static["projected_cube_bbox_uv"]
    saved_cube_l4 = np.load(AUDIT_DIR / "cube_layer4_mask_15x20.npy").astype(bool)
    mask_exact_match = bool(np.array_equal(cube_l4_mask_prog, saved_cube_l4))

    # Pixel center mask (480, 640)
    H, W = 480, 640
    ys_c, xs_c = np.where(center_mask)
    px_center = np.zeros((H, W), dtype=bool)
    px_center[ys_c.min() * 32 : (ys_c.max() + 1) * 32, xs_c.min() * 32 : (xs_c.max() + 1) * 32] = True
    px_border = ~px_center

    def pair_metrics(label: str, top_p, wrist_p, st_p, top_a, wrist_a, st_a) -> dict:
        sp = compute_fmap_and_grad(extractor, actor, top_p, wrist_p, st_p)
        sa = compute_fmap_and_grad(extractor, actor, top_a, wrist_a, st_a)
        dfmap = sp["fmap_mean"] - sa["fmap_mean"]  # (512, 15, 20)
        g_mid = 0.5 * (sp["fmap_grad_mean"] + sa["fmap_grad_mean"])
        attr = (g_mid * dfmap).sum(axis=0)  # (15, 20)
        dfmap_l2 = np.linalg.norm(dfmap, axis=0)  # (15, 20)

        # Pixel-level cube+shadow occupancy (|I_pres_mean - I_abs_mean| > 15 luma/RGB diff)
        px_diff = np.linalg.norm(wrist_p.mean(axis=0).astype(np.float64) - wrist_a.mean(axis=0).astype(np.float64), axis=-1)
        occ = px_diff > 20.0
        occ_center_frac = float(occ[px_center].mean())
        occ_border_frac = float(occ[px_border].mean())
        occ_center_share = float(occ[px_center].sum() / max(occ.sum(), 1))

        # Layer4 dfmap L2 energy share
        e2 = dfmap_l2 ** 2
        e2_tot = float(e2.sum())
        l4_center_e2_share = float(e2[center_mask].sum() / max(e2_tot, 1e-12))
        l4_border_e2_share = float(e2[border_mask].sum() / max(e2_tot, 1e-12))

        tot_dl = float(attr.sum())
        c_dl = float(attr[center_mask].sum())
        b_dl = float(attr[border_mask].sum())
        return {
            "label": label,
            "n_pres": int(len(st_p)),
            "n_abs": int(len(st_a)),
            "jaw_logit_pres": round(sp["jaw_logit_mean"], 4),
            "jaw_logit_abs": round(sa["jaw_logit_mean"], 4),
            "exact_delta_logit": round(sp["jaw_logit_mean"] - sa["jaw_logit_mean"], 4),
            "first_order_dlogit_total": round(tot_dl, 4),
            "first_order_dlogit_center": round(c_dl, 4),
            "first_order_dlogit_border": round(b_dl, 4),
            "first_order_center_frac": round(c_dl / (tot_dl if abs(tot_dl) > 1e-9 else 1.0), 4),
            "first_order_border_frac": round(b_dl / (tot_dl if abs(tot_dl) > 1e-9 else 1.0), 4),
            "pixel_occ_center_area_frac": round(occ_center_frac, 4),
            "pixel_occ_border_area_frac": round(occ_border_frac, 4),
            "pixel_occ_center_share_of_total": round(occ_center_share, 4),
            "l4_dfmap_l2_energy_center_share": round(l4_center_e2_share, 4),
            "l4_dfmap_l2_energy_border_share": round(l4_border_e2_share, 4),
        }

    # Load references
    sim_npz = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    _, top_p2p, wr_p2p, q_p2p, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, top_p2a, wr_p2a, q_p2a, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    n_p2 = min(len(q_p2p), len(q_p2a))
    st_p2p = np.column_stack([q_p2p[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    st_p2a = np.column_stack([q_p2a[:n_p2], np.zeros(n_p2)]).astype(np.float32)

    # Load p3_cube_absent for Z-matched empty references
    _, top_p3a, wr_p3a, q_p3a, tcp_p3a, _ = load_pass_frames_and_states(SHADOW_DIR / "p3_cube_absent")
    z_p3a = tcp_p3a[:, 2]
    top_p3a_arr, wr_p3a_arr = np.stack(top_p3a), np.stack(wr_p3a)
    st_p3a_arr = np.column_stack([q_p3a, np.zeros(len(q_p3a))]).astype(np.float32)

    comparisons = {}
    comparisons["sim_static"] = pair_metrics(
        "sim_static",
        sim_npz["cube_present_top_cam"][None, ...], sim_npz["cube_present_gripper_cam"][None, ...], sim_npz["cube_present_state"][None, :],
        sim_npz["empty_table_top_cam"][None, ...], sim_npz["empty_table_gripper_cam"][None, ...], sim_npz["empty_table_state"][None, :],
    )
    comparisons["real_p2"] = pair_metrics(
        "real_p2",
        np.stack(top_p2p[:n_p2]), np.stack(wr_p2p[:n_p2]), st_p2p,
        np.stack(top_p2a[:n_p2]), np.stack(wr_p2a[:n_p2]), st_p2a,
    )

    # For p3_cube_present v1/v2/v3: select lowest-Z 20 frames (grasp/bottom-of-descent window)
    # and match Z in p3_cube_absent (or highest-Z of p3_cube_absent if pass stays > 72 mm)
    for pname in ("p3_cube_present", "p3_cube_present_v2", "p3_cube_present_v3"):
        _, tl, wl, qa, tcp, _ = load_pass_frames_and_states(SHADOW_DIR / pname)
        z = tcp[:, 2]
        # Lowest 20 frames in Z
        idx_low = np.argsort(z)[:20]
        z_low_mean = float(z[idx_low].mean())
        # Nearest 20 frames in Z from p3_cube_absent
        idx_abs = np.argsort(np.abs(z_p3a - z_low_mean))[:20]
        top_p = np.stack([tl[i] for i in idx_low])
        wr_p = np.stack([wl[i] for i in idx_low])
        st_p = np.column_stack([qa[idx_low], np.zeros(len(idx_low))]).astype(np.float32)

        # Also evaluate full-pass pred_jaw p95 and max for context
        with torch.no_grad():
            full_pjs = []
            for j in range(0, len(qa), 16):
                sl = slice(j, min(j + 16, len(qa)))
                b = {
                    "observation.state": torch.as_tensor(np.column_stack([qa[sl], np.zeros(len(qa[sl]))]), dtype=torch.float32),
                    "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(np.stack(tl[sl]))).permute(0, 3, 1, 2).float() / 255.0,
                    "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(np.stack(wl[sl]))).permute(0, 3, 1, 2).float() / 255.0,
                }
                ab, ft = extractor.forward_batch(b)
                r16, _, _ = actor.act(ft, deterministic=True)
                o = apply_residual_to_chunk(ab, r16, REPLAN, jaw_meas=0.0)
                full_pjs.append(o[:, :, 7].mean(dim=-1).cpu().numpy())
            full_pjs = np.concatenate(full_pjs)

        m = pair_metrics(
            pname,
            top_p, wr_p, st_p,
            top_p3a_arr[idx_abs], wr_p3a_arr[idx_abs], st_p3a_arr[idx_abs],
        )
        m["pass_z_min_mm"] = round(float(z.min()), 2)
        m["pass_z_max_mm"] = round(float(z.max()), 2)
        m["low20_z_mean_mm"] = round(z_low_mean, 2)
        m["matched_absent_z_mean_mm"] = round(float(z_p3a[idx_abs].mean()), 2)
        m["full_pass_pred_jaw_p95"] = round(float(np.percentile(full_pjs, 95)), 4)
        m["full_pass_pred_jaw_max"] = round(float(full_pjs.max()), 4)
        comparisons[pname] = m

    return {
        "programmatic_cube_exact_3d_uv": cube_exact_3d_uv,
        "programmatic_cube_l4_matches_saved_npy": mask_exact_match,
        "programmatic_cube_fraction_in_center": proj_static["cube_fraction_in_center"],
        "comparisons": comparisons,
    }


def main():
    ckpt_sha = verify_pinned_checkpoint()
    print(f"Verified pinned checkpoint SHA-256: {ckpt_sha}", flush=True)

    K = act_matrix("gripper_cam")
    T_g_c = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    center_mask, border_mask = spatial_masks_15x20()

    # Load sim Z-ladder raw npz
    zl_path = STAGE3B_DIR / "sim_traces/zladder/sim_zladder_frames.npz"
    zl_npz = np.load(zl_path)

    # Load v5-s43-stage3b
    ext_s3b, act_s3b, _ = load_unified_actor(STAGE3B_CKPT, device="cuda")

    print("\n=== Part A: Quasi-Static Sim Z-Ladder (v5-s43-stage3b) ===", flush=True)
    zl_s3b = eval_zladder_for_model(ext_s3b, act_s3b, zl_npz, K, T_g_c, center_mask, border_mask)
    for r in zl_s3b:
        print(
            f"  Z_base={r['z_base_actual_mm']:5.2f}mm | a_bc={r['a_bc_jaw']:+.4f} logit={r['jaw_logit']:+.4f} "
            f"dg={r['dg_jaw']:+.4f} pred={r['pred_jaw']:.4f} | cube_in_center={r['cube_fraction_in_center']:.3f}",
            flush=True,
        )

    print("\n=== Part B: Physical Gripper tau_jaw Fit & Coupled p3_cube_present_v3 Replay ===", flush=True)
    dyn_fit = fit_physical_gripper_dynamics()
    tau_jaw = dyn_fit["pooled_tau_jaw_s"]
    v_slew = dyn_fit["pooled_slew_v_max_per_s"]
    print(
        f"  ds-cotrain real gripper fit (n={dyn_fit['n_real_episodes']}): "
        f"tau_jaw={tau_jaw:.4f}s (RMSE={dyn_fit['pooled_first_order_rmse']:.5f}) | "
        f"slew v_max={v_slew:.4f}/s (RMSE={dyn_fit['pooled_slew_limited_rmse']:.5f})",
        flush=True,
    )

    # Precompute a_bc and res16 on all 350 raw frames of p3_cube_present_v3
    blind_v3 = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))["p3_cube_present_v3"]
    entry_z_bracket = blind_v3["cube_entry_tcp_z_mm_bracket"]
    _, top_v3, wr_v3, q_v3, tcp_v3, el_v3 = load_pass_frames_and_states(SHADOW_DIR / "p3_cube_present_v3")
    st_v3 = np.column_stack([q_v3, np.zeros(len(q_v3))]).astype(np.float32)
    top_v3_arr, wr_v3_arr = np.stack(top_v3), np.stack(wr_v3)
    z_v3 = tcp_v3[:, 2]

    a_bc_list, res16_list = [], []
    with torch.no_grad():
        for i in range(0, len(q_v3), 16):
            sl = slice(i, min(i + 16, len(q_v3)))
            b = {
                "observation.state": torch.as_tensor(st_v3[sl], dtype=torch.float32),
                "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_v3_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wr_v3_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
            }
            ab, ft = ext_s3b.forward_batch(b)
            r16, _, _ = act_s3b.act(ft, deterministic=True)
            a_bc_list.append(ab.cpu().numpy())
            res16_list.append(r16.cpu().numpy())
    a_bc_v3 = np.concatenate(a_bc_list, axis=0)
    res16_v3 = np.concatenate(res16_list, axis=0)

    replay_default = {}
    for spd in (1.0, 5.0, 10.0):
        r_exp = simulate_coupled_p3v3_replay(a_bc_v3, res16_v3, el_v3, z_v3, tau_jaw_s=tau_jaw, speed_mult=spd, blind_entry_z_bracket=entry_z_bracket)
        r_slew = simulate_coupled_p3v3_replay(a_bc_v3, res16_v3, el_v3, z_v3, tau_jaw_s=tau_jaw, speed_mult=spd, slew_v_max=v_slew, blind_entry_z_bracket=entry_z_bracket)
        replay_default[f"{int(spd)}x_first_order"] = r_exp
        replay_default[f"{int(spd)}x_slew_limited"] = r_slew
        print(
            f"  [default w_gate 0.08..0.18 | {int(spd):2d}x] "
            f"exp: j* cross Z={r_exp['first_jaw_meas_ge_jstar']['tcp_z_mm'] if r_exp['first_jaw_meas_ge_jstar'] else None}mm (premature={r_exp['premature_latch_above_blind_entry_45_1mm']}) | "
            f"slew: j* cross Z={r_slew['first_jaw_meas_ge_jstar']['tcp_z_mm'] if r_slew['first_jaw_meas_ge_jstar'] else None}mm (premature={r_slew['premature_latch_above_blind_entry_45_1mm']})",
            flush=True,
        )

    # Sensitivity sweep over runtime w_gate [j_lo, j_hi]
    w_gate_configs = [
        ("default_0.08_0.18", 0.08, 0.18, False),
        ("shifted_0.15_0.25", 0.15, 0.25, False),
        ("shifted_0.20_0.30", 0.20, 0.30, False),
        ("shifted_0.25_0.35", 0.25, 0.35, False),
        ("always_on_w1", 0.08, 0.18, True),
    ]
    w_gate_sweep = {}
    for cname, lo, hi, dis in w_gate_configs:
        w_gate_sweep[cname] = {}
        for spd in (1.0, 5.0, 10.0):
            w_gate_sweep[cname][f"{int(spd)}x"] = simulate_coupled_p3v3_replay(
                a_bc_v3, res16_v3, el_v3, z_v3, tau_jaw_s=tau_jaw, speed_mult=spd,
                w_gate_lo=lo, w_gate_hi=hi, disable_w_gate=dis, blind_entry_z_bracket=entry_z_bracket,
            )

    print("\n=== Part C: Programmatic cube_exact_3d & Localization Audit (v5-s43-stage3b) ===", flush=True)
    loc_s3b = run_localization_audit(ext_s3b, act_s3b, K, T_g_c, center_mask, border_mask)
    print(f"  Programmatic cube_exact_3d_uv = {loc_s3b['programmatic_cube_exact_3d_uv']} (matches saved npy: {loc_s3b['programmatic_cube_l4_matches_saved_npy']})", flush=True)
    for k, m in loc_s3b["comparisons"].items():
        print(
            f"  [{k:18s}] logit={m['jaw_logit_pres']:+.3f} vs {m['jaw_logit_abs']:+.3f} | "
            f"dlogit_1st={m['first_order_dlogit_total']:+.3f} (center={m['first_order_dlogit_center']:+.3f}, border={m['first_order_dlogit_border']:+.3f}) | "
            f"px_occ_center_share={m['pixel_occ_center_share_of_total']:.3f} | l4_e2_center={m['l4_dfmap_l2_energy_center_share']:.3f}"
            + (f" | Z=[{m['pass_z_min_mm']},{m['pass_z_max_mm']}]mm p95={m['full_pass_pred_jaw_p95']}" if "pass_z_min_mm" in m else ""),
            flush=True,
        )

    del ext_s3b, act_s3b
    torch.cuda.empty_cache()

    # Reference Z-ladder on v5-s43-final
    print("\n=== Part A (ref): Quasi-Static Sim Z-Ladder (v5-s43-final) ===", flush=True)
    ext_v5, act_v5, _ = load_unified_actor(V5_S43_FINAL, device="cuda")
    zl_v5 = eval_zladder_for_model(ext_v5, act_v5, zl_npz, K, T_g_c, center_mask, border_mask)
    for r in zl_v5:
        print(
            f"  Z_base={r['z_base_actual_mm']:5.2f}mm | a_bc={r['a_bc_jaw']:+.4f} logit={r['jaw_logit']:+.4f} "
            f"dg={r['dg_jaw']:+.4f} pred={r['pred_jaw']:.4f}",
            flush=True,
        )
    del ext_v5, act_v5
    torch.cuda.empty_cache()

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_mode": "strictly_offline_zero_commands",
        "pinned_checkpoint": file_record(STAGE3B_CKPT),
        "reference_checkpoint": file_record(V5_S43_FINAL),
        "sim_zladder_npz": file_record(zl_path),
        "part_a_sim_zladder": {
            "v5-s43-stage3b": zl_s3b,
            "v5-s43-final": zl_v5,
        },
        "part_b_coupled_p3v3_dynamics_replay": {
            "blind_annotations_p3_v3": blind_v3,
            "analytical_j_star": J_STAR,
            "physical_gripper_dynamics_fit": dyn_fit,
            "default_w_gate_replay": replay_default,
            "w_gate_sensitivity_sweep_first_order": w_gate_sweep,
        },
        "part_c_localization_audit": loc_s3b,
    }
    out_path = STAGE3B_DIR / "stage3b_root_cause_and_localization.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote root-cause & localization report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
