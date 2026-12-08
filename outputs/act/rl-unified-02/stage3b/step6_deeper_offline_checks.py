"""Stage 3b Step 6: Deeper Offline Falsification Checks (Items 1, 2, 3).

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Asserts pinned SHA-256 of v5_s43_stage3b_actor.pt (76a11daaaf3debfb...) before running.

Checks executed directly from raw primary files:
  1. Orientation parity persistence -> updates stage3b_parity_audit.json with explicit
     orient_usb_rgb orientation parity (top/bottom strip luminance + layer4 cosine similarity
     between p3_cube_absent low-Z, ds-cotrain real, and held-out p2_cube_absent, both raw
     and orient_usb_rgb-corrected).
  2. Layer4 spatial saliency & P2 mechanistic localization:
     - ||d(logit)/d(fmap[c,h,w])||_2 on held-out p2_cube_present, p2_cube_absent, and static sim frames
     - Input pixel-space ||d(logit)/d(img[c,y,x])||_2 and first-order layer4 attribution
       sum_c (d(logit)/d(fmap[c,h,w])) * (fmap_pres - fmap_abs)
     - Cross-check against cube_layer4_mask_15x20.npy, center_mask_15x20.npy, empirical P2
       cube+shadow bbox [0, 0, 335, 183], and exact 3D bbox [0, 0, 349, 68]
     - Center-mask-only swaps on held-out P2 (present <-> absent): pixel bbox [160, 96, 480, 384]
       (hard & 12px feathered), center_mask excluding cube_emp, and direct layer4 center/border swaps.
  3. Full descent-timeline alignment on held-out p3_cube_present_v3:
     - Every tick scored against blind_annotations.json physical cube entry (t=35.016 s, Z in [40.507, 45.106] mm)
     - Pre-entry FP rate (Z > 50 mm, pred_jaw >= 0.05)
     - First sustained close latency (>= 0.05 for 3 consecutive ticks)
     - Grasp-hold continuity (Z < 22 mm)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
DS_COTRAIN_DIR = GATE1_DIR / "ds-cotrain"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from analyze_shadow_audit import fk_batch_mm, load_pass_frames_and_states
from audit_v2_common import V5_S43_FINAL, file_record, sha256_file
from audit_v2_roi_and_counterfactual import (
    blend_bbox,
    eval_frames_detailed,
    eval_jaw_from_contrast,
    project_pose_to_l4,
    strip_private,
)
from xarm_twin.act_data import ACT_CAMERA_OPTICS, act_camera_intrinsics, orient_usb_rgb
from xarm_twin.wrist_calibration import act_matrix

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
EXPECTED_CKPT_PREFIX = "76a11daaaf3debfb"


def verify_pinned_checkpoint() -> str:
    actual = sha256_file(STAGE3B_CKPT)
    assert actual.startswith(EXPECTED_CKPT_PREFIX), (
        f"Checkpoint SHA-256 mismatch: expected prefix {EXPECTED_CKPT_PREFIX}, got {actual}"
    )
    manifest = json.loads((STAGE3B_DIR / "stage3b_sha256_manifest.json").read_text(encoding="utf-8"))
    assert manifest["outputs"]["v5_s43_stage3b_actor.pt"]["sha256"] == actual
    return actual


def strip_luminance(imgs: np.ndarray, frac: float = 0.20) -> dict:
    """Top and bottom strip luminance (mean RGB luma) for orientation verification."""
    # imgs: (N, H, W, 3) uint8
    h = imgs.shape[1]
    band = max(1, int(round(h * frac)))
    luma = 0.299 * imgs[..., 0].astype(np.float64) + 0.587 * imgs[..., 1].astype(np.float64) + 0.114 * imgs[..., 2].astype(np.float64)
    top_mean = float(luma[:, :band, :].mean())
    bot_mean = float(luma[:, h - band :, :].mean())
    return {
        "n_frames": int(imgs.shape[0]),
        "band_px": int(band),
        "top_strip_luma": round(top_mean, 3),
        "bottom_strip_luma": round(bot_mean, 3),
        "top_minus_bottom_luma": round(top_mean - bot_mean, 3),
        "top_over_bottom_ratio": round(top_mean / max(bot_mean, 1e-6), 4),
    }


@torch.no_grad()
def extract_l4_pooled(extractor, imgs_u8: np.ndarray, center_mask_t: torch.Tensor, border_mask_t: torch.Tensor):
    """Extract mean layer4 feature map, center-pooled (512,), border-pooled (512,), and flattened (300*512,) vector."""
    n = len(imgs_u8)
    fmaps = []
    for i in range(0, n, 16):
        chunk = imgs_u8[i : i + 16]
        t = torch.from_numpy(np.ascontiguousarray(chunk)).permute(0, 3, 1, 2).float() / 255.0
        batch = {
            "observation.state": torch.zeros((len(chunk), 8), dtype=torch.float32),
            "observation.images.top_cam": t,
            "observation.images.gripper_cam": t,
        }
        pp = extractor.pre(batch)
        fmap = extractor.policy.model.backbone(pp["observation.images.gripper_cam"])["feature_map"].float()
        fmaps.append(fmap.cpu())
    fmap_all = torch.cat(fmaps, dim=0)  # (N, 512, 15, 20)
    fmap_mean = fmap_all.mean(dim=0)  # (512, 15, 20)
    cm = center_mask_t.cpu()
    bm = border_mask_t.cpu()
    c_vec = fmap_mean[:, cm].mean(dim=-1)
    b_vec = fmap_mean[:, bm].mean(dim=-1)
    flat_vec = fmap_mean.reshape(-1)
    return c_vec, b_vec, flat_vec


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()), 6)


def run_item1_orientation_parity(extractor) -> dict:
    print("\n=== Item 1: Orientation Parity Persistence ===", flush=True)
    cm_np = np.load(AUDIT_DIR / "center_mask_15x20.npy")
    cm_t = torch.from_numpy(cm_np.astype(bool))
    bm_t = ~cm_t

    # 1a. p3_cube_absent low-Z (Z < 22 mm) — RAW vs orient_usb_rgb
    p3a_meta = json.loads((SHADOW_DIR / "p3_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    p3a_q = np.array([s["joints_rad"] for s in p3a_meta["steps"]], dtype=np.float64)
    p3a_z = fk_batch_mm(p3a_q)[:, 2]
    low_z_idx = np.flatnonzero(p3a_z < 22.0)
    p3a_frames_dir = SHADOW_DIR / "p3_cube_absent/frames"
    p3a_raw = np.stack([np.load(p3a_frames_dir / f"{i:04d}_wrist_raw.npy") for i in low_z_idx])
    p3a_ori = np.stack([orient_usb_rgb("gripper_cam", img) for img in p3a_raw])

    # 1b. Held-out p2_cube_absent — RAW vs orient_usb_rgb
    p2a_frames_dir = SHADOW_DIR / "p2_cube_absent/frames"
    p2a_files = sorted(p2a_frames_dir.glob("*_wrist_raw.npy"))
    p2a_raw = np.stack([np.load(f) for f in p2a_files])
    p2a_ori = np.stack([orient_usb_rgb("gripper_cam", img) for img in p2a_raw])

    # 1c. ds-cotrain real episodes (already ACT-oriented on disk) — low-Z / grasp frames
    ds_meta = json.loads((DS_COTRAIN_DIR / "act-dataset.json").read_text(encoding="utf-8"))
    ds_real_imgs = []
    for ep in ds_meta["episodes"]:
        if ep["source"] != "real":
            continue
        ep_dir = Path(ep["path"])
        samples = np.load(ep_dir / "samples.npz")
        q_ep = samples["state"][:, :7]
        z_ep = fk_batch_mm(q_ep)[:, 2]
        # Sample frames near grasp height (Z < 30 mm) or evenly if none
        idx_low = np.flatnonzero(z_ep < 30.0)
        if len(idx_low) == 0:
            idx_low = np.linspace(0, len(z_ep) - 1, 10, dtype=int)
        else:
            idx_low = idx_low[np.linspace(0, len(idx_low) - 1, min(15, len(idx_low)), dtype=int)]
        w_dir = ep_dir / "gripper_cam"
        for i in idx_low:
            ds_real_imgs.append(np.load(w_dir / f"{int(i):06d}.npy"))
    ds_real_arr = np.stack(ds_real_imgs)

    # Top/bottom strip luminance
    luma_stats = {
        "p3_cube_absent_lowZ_raw_unoriented": strip_luminance(p3a_raw),
        "p3_cube_absent_lowZ_oriented": strip_luminance(p3a_ori),
        "p2_cube_absent_raw_unoriented": strip_luminance(p2a_raw),
        "p2_cube_absent_oriented": strip_luminance(p2a_ori),
        "ds_cotrain_real_lowZ_act_oriented": strip_luminance(ds_real_arr),
    }

    # Layer4 cosine similarity
    c_p3_raw, b_p3_raw, f_p3_raw = extract_l4_pooled(extractor, p3a_raw, cm_t, bm_t)
    c_p3_ori, b_p3_ori, f_p3_ori = extract_l4_pooled(extractor, p3a_ori, cm_t, bm_t)
    c_p2_ori, b_p2_ori, f_p2_ori = extract_l4_pooled(extractor, p2a_ori, cm_t, bm_t)
    c_ds, b_ds, f_ds = extract_l4_pooled(extractor, ds_real_arr, cm_t, bm_t)

    l4_cos = {
        "p3_lowZ_oriented_vs_p2_absent_oriented": {
            "center_cos": cos_sim(c_p3_ori, c_p2_ori),
            "border_cos": cos_sim(b_p3_ori, b_p2_ori),
            "spatial_flat_cos": cos_sim(f_p3_ori, f_p2_ori),
        },
        "p3_lowZ_raw_unoriented_vs_p2_absent_oriented": {
            "center_cos": cos_sim(c_p3_raw, c_p2_ori),
            "border_cos": cos_sim(b_p3_raw, b_p2_ori),
            "spatial_flat_cos": cos_sim(f_p3_raw, f_p2_ori),
        },
        "p3_lowZ_oriented_vs_ds_cotrain_real": {
            "center_cos": cos_sim(c_p3_ori, c_ds),
            "border_cos": cos_sim(b_p3_ori, b_ds),
            "spatial_flat_cos": cos_sim(f_p3_ori, f_ds),
        },
        "p3_lowZ_raw_unoriented_vs_ds_cotrain_real": {
            "center_cos": cos_sim(c_p3_raw, c_ds),
            "border_cos": cos_sim(b_p3_raw, b_ds),
            "spatial_flat_cos": cos_sim(f_p3_raw, f_ds),
        },
        "p2_absent_oriented_vs_ds_cotrain_real": {
            "center_cos": cos_sim(c_p2_ori, c_ds),
            "border_cos": cos_sim(b_p2_ori, b_ds),
            "spatial_flat_cos": cos_sim(f_p2_ori, f_ds),
        },
    }

    ori_pass = bool(
        l4_cos["p3_lowZ_oriented_vs_p2_absent_oriented"]["center_cos"] > 0.99
        and l4_cos["p3_lowZ_oriented_vs_p2_absent_oriented"]["spatial_flat_cos"]
        > l4_cos["p3_lowZ_raw_unoriented_vs_p2_absent_oriented"]["spatial_flat_cos"] + 0.20
        and l4_cos["p3_lowZ_oriented_vs_ds_cotrain_real"]["spatial_flat_cos"]
        > l4_cos["p3_lowZ_raw_unoriented_vs_ds_cotrain_real"]["spatial_flat_cos"] + 0.10
    )

    result = {
        "method": "orient_usb_rgb('gripper_cam', img) 180deg rotation parity vs ACT-oriented ds-cotrain and held-out p2_cube_absent",
        "p3_cube_absent_lowZ_threshold_mm": 22.0,
        "p3_cube_absent_lowZ_n_frames": int(len(low_z_idx)),
        "p3_cube_absent_lowZ_z_range_mm": [round(float(p3a_z[low_z_idx].min()), 2), round(float(p3a_z[low_z_idx].max()), 2)],
        "top_bottom_strip_luminance": luma_stats,
        "layer4_cosine_similarity": l4_cos,
        "orientation_parity_pass": ori_pass,
    }

    # Persist into stage3b_parity_audit.json
    parity_path = STAGE3B_DIR / "stage3b_parity_audit.json"
    parity_doc = json.loads(parity_path.read_text(encoding="utf-8"))
    parity_doc["orientation_parity"] = result
    parity_path.write_text(json.dumps(parity_doc, indent=2) + "\n", encoding="utf-8")

    print(f"  p3_lowZ oriented vs p2_absent oriented: center={l4_cos['p3_lowZ_oriented_vs_p2_absent_oriented']['center_cos']}, border={l4_cos['p3_lowZ_oriented_vs_p2_absent_oriented']['border_cos']}, flat={l4_cos['p3_lowZ_oriented_vs_p2_absent_oriented']['spatial_flat_cos']}")
    print(f"  p3_lowZ RAW      vs p2_absent oriented: center={l4_cos['p3_lowZ_raw_unoriented_vs_p2_absent_oriented']['center_cos']}, border={l4_cos['p3_lowZ_raw_unoriented_vs_p2_absent_oriented']['border_cos']}, flat={l4_cos['p3_lowZ_raw_unoriented_vs_p2_absent_oriented']['spatial_flat_cos']}")
    print(f"  p3_lowZ oriented vs ds_cotrain real:    flat={l4_cos['p3_lowZ_oriented_vs_ds_cotrain_real']['spatial_flat_cos']} (vs RAW {l4_cos['p3_lowZ_raw_unoriented_vs_ds_cotrain_real']['spatial_flat_cos']})")
    print(f"  orientation_parity_pass = {ori_pass} -> persisted to {parity_path}", flush=True)
    return result


def bbox_to_l4_mask(bbox_uv: list[int], h: int = 15, w: int = 20, stride: int = 32) -> np.ndarray:
    x0, y0, x1, y1 = bbox_uv
    m = np.zeros((h, w), dtype=bool)
    c0 = max(0, x0 // stride)
    c1 = min(w, (x1 + stride - 1) // stride)
    r0 = max(0, y0 // stride)
    r1 = min(h, (y1 + stride - 1) // stride)
    m[r0:r1, c0:c1] = True
    return m


def compute_saliency_and_attribution(extractor, actor, top_imgs: np.ndarray, wrist_imgs: np.ndarray, states8: np.ndarray):
    """Compute:
      1. ||d(logit)/d(fmap[c,h,w])||_2 on the (15, 20) layer4 feature map (averaged across batch)
      2. ||d(logit)/d(img[c,y,x])||_2 on the (480, 640) input wrist RGB image (averaged across batch)
      3. Mean layer4 fmap (512, 15, 20) and mean d(logit)/d(fmap) (512, 15, 20) for first-order attribution.
    """
    device = actor.residual_scale.device
    st = states8.copy().astype(np.float32)
    st[:, 7] = 0.0
    top_t = torch.from_numpy(np.ascontiguousarray(top_imgs)).permute(0, 3, 1, 2).float() / 255.0
    wrist_t = (torch.from_numpy(np.ascontiguousarray(wrist_imgs)).permute(0, 3, 1, 2).float() / 255.0).to(device)
    wrist_t.requires_grad_(True)

    # Manual ImageNet/preprocessor normalization on wrist_t so autograd flows to wrist_t
    batch_for_pre = {
        "observation.state": torch.as_tensor(st, dtype=torch.float32),
        "observation.images.top_cam": top_t,
        "observation.images.gripper_cam": wrist_t.detach().cpu(),
    }
    pp_ref = extractor.pre(batch_for_pre)
    # Extract mean & std from preprocessor step 3
    norm_step = extractor.pre.steps[3]
    stats = norm_step.stats if hasattr(norm_step, "stats") else None
    # Directly apply extractor.pre on a batch whose gripper_cam requires grad by moving mean/std
    # Safer: inspect pp_ref vs wrist_t to get exact affine (mean, std) per channel
    with torch.no_grad():
        # For constant channel affine: pp = (x - mean) / std
        w0 = torch.zeros((1, 3, 2, 2), dtype=torch.float32)
        w1 = torch.ones((1, 3, 2, 2), dtype=torch.float32)
        b0 = {"observation.state": torch.zeros((1, 8)), "observation.images.top_cam": w0, "observation.images.gripper_cam": w0}
        b1 = {"observation.state": torch.zeros((1, 8)), "observation.images.top_cam": w1, "observation.images.gripper_cam": w1}
        p0 = extractor.pre(b0)["observation.images.gripper_cam"][0, :, 0, 0].to(device)
        p1 = extractor.pre(b1)["observation.images.gripper_cam"][0, :, 0, 0].to(device)
        inv_std = (p1 - p0).view(1, 3, 1, 1)
        mean_over_std = (-p0).view(1, 3, 1, 1)

    wrist_norm = wrist_t * inv_std - mean_over_std
    # Verify exact parity with extractor.pre
    with torch.no_grad():
        max_pp_err = float((wrist_norm - pp_ref["observation.images.gripper_cam"].to(device)).abs().max().item())
        assert max_pp_err < 1e-5, f"Preprocessor affine parity err={max_pp_err}"

    fmap = extractor.policy.model.backbone(wrist_norm)["feature_map"].float()  # (N, 512, 15, 20)
    fmap.retain_grad()
    cm, bm = extractor._get_spatial_masks(fmap.shape[2], fmap.shape[3], fmap.device)
    w_center = fmap[:, :, cm].mean(dim=-1)
    w_border = fmap[:, :, bm].mean(dim=-1)
    contrast = w_center - w_border
    jaw_in = contrast / math.sqrt(actor.jaw_contrast_dim)
    jaw_logit = actor.jaw_head(actor.jaw_net(jaw_in)).squeeze(-1)  # (N,)

    # Backprop sum(jaw_logit) so each sample gets its own exact gradient d(logit_i)/d(fmap_i) and d(logit_i)/d(img_i)
    jaw_logit.sum().backward()

    fmap_grad = fmap.grad.detach().cpu()  # (N, 512, 15, 20)
    img_grad = wrist_t.grad.detach().cpu()  # (N, 3, 480, 640)

    l4_sal_l2 = torch.linalg.vector_norm(fmap_grad, dim=1).mean(dim=0).numpy()  # (15, 20)
    img_sal_l2 = torch.linalg.vector_norm(img_grad, dim=1).mean(dim=0).numpy()  # (480, 640)

    return {
        "jaw_logit_mean": round(float(jaw_logit.mean().item()), 4),
        "l4_sal_l2": l4_sal_l2,
        "img_sal_l2": img_sal_l2,
        "fmap_mean": fmap.detach().cpu().mean(dim=0).numpy(),
        "fmap_grad_mean": fmap_grad.mean(dim=0).numpy(),
    }


def region_energy_summary(sal_map: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    e2 = sal_map.astype(np.float64) ** 2
    tot_e2 = float(e2.sum())
    tot_l1 = float(sal_map.sum())
    out = {"total_l2_energy": round(tot_e2, 6), "total_l1": round(tot_l1, 6), "regions": {}}
    for name, m in masks.items():
        n_cells = int(m.sum())
        e_in = float(e2[m].sum())
        l1_in = float(sal_map[m].sum())
        out["regions"][name] = {
            "n_cells": n_cells,
            "frac_area": round(n_cells / float(m.size), 4),
            "frac_l2_energy": round(e_in / max(tot_e2, 1e-12), 4),
            "frac_l1": round(l1_in / max(tot_l1, 1e-12), 4),
            "mean_sal": round(float(sal_map[m].mean()) if n_cells > 0 else 0.0, 6),
        }
    return out


def run_item2_saliency_and_p2_localization(extractor, actor, name: str) -> dict:
    print(f"\n=== Item 2: Layer4 Spatial Saliency & P2 Mechanistic Localization ({name}) ===", flush=True)
    center_mask = np.load(AUDIT_DIR / "center_mask_15x20.npy").astype(bool)
    border_mask = ~center_mask
    cube_l4_mask = np.load(AUDIT_DIR / "cube_layer4_mask_15x20.npy").astype(bool)

    # Derive cube_exact_3d programmatically from act_camera_optics.json + static_q_grasp_kinematics.json
    kin_pres = json.loads((AUDIT_DIR / "static_q_grasp_kinematics.json").read_text(encoding="utf-8"))["cube_present"]
    K_grip = act_matrix("gripper_cam")
    T_g_c = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    proj_exact, exact_l4_mask = project_pose_to_l4(
        np.asarray(kin_pres["cube_center_in_gripper_m"], dtype=float),
        np.asarray(kin_pres["cube_R_in_gripper"], dtype=float),
        np.asarray(kin_pres["left_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(kin_pres["right_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(kin_pres["tcp_in_gripper_m"], dtype=float),
        K_grip, T_g_c, center_mask, border_mask,
    )
    bbox_exact = proj_exact["projected_cube_bbox_uv"]
    bbox_emp = [0, 0, 335, 183]
    # Center mask in pixel coordinates: rows 3..11 -> y in [96, 384], cols 5..14 -> x in [160, 480]
    ys_c, xs_c = np.where(center_mask)
    bbox_center_px = [int(xs_c.min() * 32), int(ys_c.min() * 32), int((xs_c.max() + 1) * 32), int((ys_c.max() + 1) * 32)]

    emp_l4_mask = bbox_to_l4_mask(bbox_emp)

    l4_masks = {
        "center_mask_15x20": center_mask,
        "border_mask_15x20": border_mask,
        "cube_layer4_mask_15x20": cube_l4_mask,
        "cube_exact_bbox_l4": exact_l4_mask,
        "cube_emp_bbox_l4": emp_l4_mask,
        "cube_emp_in_center_l4": emp_l4_mask & center_mask,
        "cube_emp_in_border_l4": emp_l4_mask & border_mask,
        "cube_exact_in_center_l4": exact_l4_mask & center_mask,
    }

    H, W = 480, 640
    def px_mask_from_bbox(b):
        m = np.zeros((H, W), dtype=bool)
        m[b[1]:b[3], b[0]:b[2]] = True
        return m

    m_exact_px = px_mask_from_bbox(bbox_exact)
    m_emp_px = px_mask_from_bbox(bbox_emp)
    m_center_px = px_mask_from_bbox(bbox_center_px)
    px_masks = {
        "cube_exact_3d_px": m_exact_px,
        "cube_emp_bbox_px": m_emp_px,
        "cube_emp_minus_exact_px": m_emp_px & (~m_exact_px),
        "center_mask_px": m_center_px,
        "center_mask_excl_emp_px": m_center_px & (~m_emp_px),
        "center_mask_overlap_emp_px": m_center_px & m_emp_px,
    }

    # Load held-out P2 and static sim frames
    _, top_pres_l, wrist_pres_l, q_pres, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, top_abs_l, wrist_abs_l, q_abs, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    n_p2 = min(len(q_pres), len(q_abs))
    st_pres = np.column_stack([q_pres[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    st_abs = np.column_stack([q_abs[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    top_pres, top_abs = np.stack(top_pres_l[:n_p2]), np.stack(top_abs_l[:n_p2])
    wrist_pres, wrist_abs = np.stack(wrist_pres_l[:n_p2]), np.stack(wrist_abs_l[:n_p2])

    sim_npz = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")

    # Compute gradients on all 4 conditions
    sal_p2_pres = compute_saliency_and_attribution(extractor, actor, top_pres, wrist_pres, st_pres)
    sal_p2_abs = compute_saliency_and_attribution(extractor, actor, top_abs, wrist_abs, st_abs)
    sal_sim_pres = compute_saliency_and_attribution(
        extractor, actor,
        sim_npz["cube_present_top_cam"][None, ...],
        sim_npz["cube_present_gripper_cam"][None, ...],
        sim_npz["cube_present_state"][None, :],
    )
    sal_sim_emp = compute_saliency_and_attribution(
        extractor, actor,
        sim_npz["empty_table_top_cam"][None, ...],
        sim_npz["empty_table_gripper_cam"][None, ...],
        sim_npz["empty_table_state"][None, :],
    )

    # First-order layer4 attribution: d(logit)/d(fmap) * (fmap_pres - fmap_abs)
    # Use path-averaged gradient (0.5 * (g_pres + g_abs)) for trapezoid attribution of (logit_pres - logit_abs)
    dfmap_p2 = sal_p2_pres["fmap_mean"] - sal_p2_abs["fmap_mean"]  # (512, 15, 20)
    g_mid_p2 = 0.5 * (sal_p2_pres["fmap_grad_mean"] + sal_p2_abs["fmap_grad_mean"])
    attr_p2_15x20 = (g_mid_p2 * dfmap_p2).sum(axis=0)  # (15, 20)
    dfmap_p2_l2 = np.linalg.norm(dfmap_p2, axis=0)  # (15, 20)

    dfmap_sim = sal_sim_pres["fmap_mean"] - sal_sim_emp["fmap_mean"]
    g_mid_sim = 0.5 * (sal_sim_pres["fmap_grad_mean"] + sal_sim_emp["fmap_grad_mean"])
    attr_sim_15x20 = (g_mid_sim * dfmap_sim).sum(axis=0)

    def attr_breakdown(attr_map):
        tot = float(attr_map.sum())
        return {
            "total_first_order_dlogit": round(tot, 4),
            "by_region": {
                k: {
                    "sum_dlogit": round(float(attr_map[m].sum()), 4),
                    "frac_of_total": round(float(attr_map[m].sum()) / (tot if abs(tot) > 1e-9 else 1.0), 4),
                }
                for k, m in l4_masks.items()
            },
        }

    # Center-mask-only swaps on held-out P2 (present <-> absent)
    real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
    real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

    def swap_pixel_mask(dst_imgs, src_imgs, mask_bool):
        out = dst_imgs.copy()
        out[:, mask_bool, :] = src_imgs[:, mask_bool, :]
        return out

    # (a) Full center_mask pixel bbox [160, 96, 480, 384] hard & 12px feathered
    cm_px_hard_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bbox_center_px, 0))
    cm_px_hard_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bbox_center_px, 0))
    cm_px_feath_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bbox_center_px, 12))
    cm_px_feath_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bbox_center_px, 12))

    # (b) Pure center_mask EXCLUDING empirical cube+shadow bbox [0, 0, 335, 183]
    pure_cm_mask = m_center_px & (~m_emp_px)
    pure_cm_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, swap_pixel_mask(wrist_abs, wrist_pres, pure_cm_mask))
    pure_cm_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, swap_pixel_mask(wrist_pres, wrist_abs, pure_cm_mask))

    # (c) Direct layer4 feature-space center_mask-only vs border_mask-only swaps
    wc_p, wb_p = real_pres["_w_center"], real_pres["_w_border"]
    wc_a, wb_a = real_abs["_w_center"], real_abs["_w_border"]
    a_bc_a = real_abs["a_bc_jaw_mean"]
    a_bc_p = real_pres["a_bc_jaw_mean"]
    l4_center_only_ins = eval_jaw_from_contrast(actor, wc_p - wb_a, a_bc_a)
    l4_center_only_rem = eval_jaw_from_contrast(actor, wc_a - wb_p, a_bc_p)
    l4_border_only_ins = eval_jaw_from_contrast(actor, wc_a - wb_p, a_bc_a)
    l4_border_only_rem = eval_jaw_from_contrast(actor, wc_p - wb_a, a_bc_p)

    # Also compute layer4 fmap L2 diff in exact vs emp vs center regions
    dfmap_energy = region_energy_summary(dfmap_p2_l2, l4_masks)

    cm_px_feath_max_move = max(
        abs(cm_px_feath_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]),
        abs(cm_px_feath_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]),
    )
    cm_px_hard_max_move = max(
        abs(cm_px_hard_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]),
        abs(cm_px_hard_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]),
    )
    pure_cm_max_move = max(
        abs(pure_cm_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]),
        abs(pure_cm_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]),
    )
    l4_center_max_move = max(
        abs(l4_center_only_ins["pred_jaw_est"] - real_abs["pred_jaw_mean"]),
        abs(l4_center_only_rem["pred_jaw_est"] - real_pres["pred_jaw_mean"]),
    )

    out = {
        "bboxes_uv": {
            "cube_exact_3d": bbox_exact,
            "cube_emp_p2": bbox_emp,
            "center_mask_px": bbox_center_px,
        },
        "l4_saliency_grad_norm": {
            "p2_cube_present": region_energy_summary(sal_p2_pres["l4_sal_l2"], l4_masks),
            "p2_cube_absent": region_energy_summary(sal_p2_abs["l4_sal_l2"], l4_masks),
            "sim_cube_present": region_energy_summary(sal_sim_pres["l4_sal_l2"], l4_masks),
            "sim_empty_table": region_energy_summary(sal_sim_emp["l4_sal_l2"], l4_masks),
        },
        "input_pixel_saliency_grad_norm": {
            "p2_cube_present": region_energy_summary(sal_p2_pres["img_sal_l2"], px_masks),
            "p2_cube_absent": region_energy_summary(sal_p2_abs["img_sal_l2"], px_masks),
            "sim_cube_present": region_energy_summary(sal_sim_pres["img_sal_l2"], px_masks),
            "sim_empty_table": region_energy_summary(sal_sim_emp["img_sal_l2"], px_masks),
        },
        "p2_fmap_delta_l2_by_region": dfmap_energy,
        "first_order_l4_logit_attribution": {
            "p2_pres_minus_abs": attr_breakdown(attr_p2_15x20),
            "sim_pres_minus_emp": attr_breakdown(attr_sim_15x20),
        },
        "center_mask_swaps_p2": {
            "baseline_p2_absent_pred_jaw": real_abs["pred_jaw_mean"],
            "baseline_p2_present_pred_jaw": real_pres["pred_jaw_mean"],
            "pixel_center_bbox_hard": {
                "absent_with_present_center": strip_private(cm_px_hard_ins),
                "present_with_absent_center": strip_private(cm_px_hard_rem),
                "max_abs_pred_jaw_move": round(cm_px_hard_max_move, 5),
                "pass_lt_002": bool(cm_px_hard_max_move < 0.02),
            },
            "pixel_center_bbox_feathered_12px": {
                "absent_with_present_center": strip_private(cm_px_feath_ins),
                "present_with_absent_center": strip_private(cm_px_feath_rem),
                "max_abs_pred_jaw_move": round(cm_px_feath_max_move, 5),
                "pass_lt_002": bool(cm_px_feath_max_move < 0.02),
            },
            "pixel_center_excl_cube_emp": {
                "absent_with_present_pure_center": strip_private(pure_cm_ins),
                "present_with_absent_pure_center": strip_private(pure_cm_rem),
                "max_abs_pred_jaw_move": round(pure_cm_max_move, 5),
                "pass_lt_002": bool(pure_cm_max_move < 0.02),
            },
            "layer4_feature_center_only_swap": {
                "pres_center_with_abs_border": l4_center_only_ins,
                "abs_center_with_pres_border": l4_center_only_rem,
                "max_abs_pred_jaw_move": round(l4_center_max_move, 5),
                "pass_lt_002": bool(l4_center_max_move < 0.02),
            },
            "layer4_feature_border_only_swap": {
                "abs_center_with_pres_border_on_abs_abc": l4_border_only_ins,
                "pres_center_with_abs_border_on_pres_abc": l4_border_only_rem,
            },
        },
    }

    p2_attr = out["first_order_l4_logit_attribution"]["p2_pres_minus_abs"]["by_region"]
    print(f"  P2 first-order dlogit total={out['first_order_l4_logit_attribution']['p2_pres_minus_abs']['total_first_order_dlogit']:+.3f} | "
          f"border={p2_attr['border_mask_15x20']['sum_dlogit']:+.3f} ({100*p2_attr['border_mask_15x20']['frac_of_total']:.1f}%), "
          f"center={p2_attr['center_mask_15x20']['sum_dlogit']:+.3f} ({100*p2_attr['center_mask_15x20']['frac_of_total']:.1f}%), "
          f"cube_emp_l4={p2_attr['cube_emp_bbox_l4']['sum_dlogit']:+.3f}, cube_exact_l4={p2_attr['cube_exact_bbox_l4']['sum_dlogit']:+.3f}")
    print(f"  P2 input pixel saliency frac_l2_energy (p2_pres): "
          f"cube_exact={out['input_pixel_saliency_grad_norm']['p2_cube_present']['regions']['cube_exact_3d_px']['frac_l2_energy']:.4f}, "
          f"cube_emp={out['input_pixel_saliency_grad_norm']['p2_cube_present']['regions']['cube_emp_bbox_px']['frac_l2_energy']:.4f}, "
          f"emp_minus_exact={out['input_pixel_saliency_grad_norm']['p2_cube_present']['regions']['cube_emp_minus_exact_px']['frac_l2_energy']:.4f}, "
          f"center_excl_emp={out['input_pixel_saliency_grad_norm']['p2_cube_present']['regions']['center_mask_excl_emp_px']['frac_l2_energy']:.4f}")
    print(f"  Center-mask swaps max_move: px_hard={cm_px_hard_max_move:.5f}, px_feath12={cm_px_feath_max_move:.5f}, "
          f"pure_center_excl_emp={pure_cm_max_move:.5f}, l4_center_only={l4_center_max_move:.5f}", flush=True)
    return out


def score_descent_timeline(extractor, actor, pass_name: str, blind_entry_s: float | None = None, blind_z_bracket: list[float] | None = None) -> tuple[dict, np.ndarray]:
    meta, top_l, wrist_l, q_arr, tcp_xyz_mm, elapsed_s = load_pass_frames_and_states(SHADOW_DIR / pass_name)
    n = len(q_arr)
    st = np.column_stack([q_arr, np.zeros(n)]).astype(np.float32)
    top_arr = np.stack(top_l)
    wrist_arr = np.stack(wrist_l)

    pred_jaws = np.zeros(n, dtype=np.float64)
    a_bc_jaws = np.zeros(n, dtype=np.float64)
    logits = np.zeros(n, dtype=np.float64)
    dg_jaws = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for i in range(0, n, 16):
            sl = slice(i, min(i + 16, n))
            batch = {
                "observation.state": torch.as_tensor(st[sl], dtype=torch.float32),
                "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wrist_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
            }
            a_bc, feat = extractor.forward_batch(batch)
            wc = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_contrast_dim]
            j_logit = actor.jaw_head(actor.jaw_net(wc / math.sqrt(actor.jaw_contrast_dim))).squeeze(-1)
            dg = actor.residual_scale[7] * torch.tanh(j_logit)
            res16, _, _ = actor.act(feat, deterministic=True)
            out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)
            pred_jaws[sl] = out[:, :, 7].mean(dim=-1).cpu().numpy()
            a_bc_jaws[sl] = a_bc[:, :, 7].mean(dim=-1).cpu().numpy()
            logits[sl] = j_logit.cpu().numpy()
            dg_jaws[sl] = dg.cpu().numpy()

    tcp_z = tcp_xyz_mm[:, 2] if tcp_xyz_mm.ndim == 2 else tcp_xyz_mm
    # Descent segment: from tick 0 up to the end of bottom dwell (before lift back above 22 mm or simply split by min Z)
    min_z_idx = int(np.argmin(tcp_z))
    # Identify descent pre-entry ticks: ticks BEFORE min_z_idx where Z > 50 mm
    descent_mask = np.arange(n) <= min_z_idx
    pre_entry_descent = descent_mask & (tcp_z > 50.0)
    all_z_gt50 = tcp_z > 50.0

    # First sustained close (>= 0.05 for 3 consecutive ticks)
    above05 = pred_jaws >= 0.05
    first_sust_idx = None
    for i in range(n - 2):
        if above05[i] and above05[i + 1] and above05[i + 2]:
            first_sust_idx = int(i)
            break

    # First sustained >= 0.30 for 3 consecutive ticks
    above30 = pred_jaws >= 0.30
    first_sust30_idx = None
    for i in range(n - 2):
        if above30[i] and above30[i + 1] and above30[i + 2]:
            first_sust30_idx = int(i)
            break

    hold_mask = tcp_z < 22.0
    hold_jaws = pred_jaws[hold_mask]

    summary = {
        "pass_name": pass_name,
        "n_ticks": int(n),
        "min_tcp_z_mm": round(float(tcp_z.min()), 3),
        "min_tcp_z_tick": int(min_z_idx),
        "max_pred_jaw": round(float(pred_jaws.max()), 4),
        "pre_entry_descent_z_gt50mm": {
            "n_ticks": int(pre_entry_descent.sum()),
            "n_fp_ge_005": int((pred_jaws[pre_entry_descent] >= 0.05).sum()),
            "fp_rate": round(float((pred_jaws[pre_entry_descent] >= 0.05).mean()) if pre_entry_descent.any() else 0.0, 6),
            "max_pred_jaw": round(float(pred_jaws[pre_entry_descent].max()) if pre_entry_descent.any() else 0.0, 4),
        },
        "all_ticks_z_gt50mm": {
            "n_ticks": int(all_z_gt50.sum()),
            "n_fp_ge_005": int((pred_jaws[all_z_gt50] >= 0.05).sum()),
            "fp_rate": round(float((pred_jaws[all_z_gt50] >= 0.05).mean()) if all_z_gt50.any() else 0.0, 6),
            "max_pred_jaw": round(float(pred_jaws[all_z_gt50].max()) if all_z_gt50.any() else 0.0, 4),
        },
        "first_sustained_close_ge_005_3ticks": {
            "tick": first_sust_idx,
            "elapsed_s": round(float(elapsed_s[first_sust_idx]), 3) if first_sust_idx is not None else None,
            "tcp_z_mm": round(float(tcp_z[first_sust_idx]), 3) if first_sust_idx is not None else None,
            "pred_jaw": round(float(pred_jaws[first_sust_idx]), 4) if first_sust_idx is not None else None,
            "latency_vs_blind_entry_s": round(float(elapsed_s[first_sust_idx] - blind_entry_s), 3) if (first_sust_idx is not None and blind_entry_s is not None) else None,
            "blind_entry_s": blind_entry_s,
            "blind_entry_z_bracket_mm": blind_z_bracket,
            "strictly_after_blind_entry": bool(elapsed_s[first_sust_idx] >= blind_entry_s) if (first_sust_idx is not None and blind_entry_s is not None) else None,
        },
        "first_sustained_close_ge_030_3ticks": {
            "tick": first_sust30_idx,
            "elapsed_s": round(float(elapsed_s[first_sust30_idx]), 3) if first_sust30_idx is not None else None,
            "tcp_z_mm": round(float(tcp_z[first_sust30_idx]), 3) if first_sust30_idx is not None else None,
            "latency_vs_blind_entry_s": round(float(elapsed_s[first_sust30_idx] - blind_entry_s), 3) if (first_sust30_idx is not None and blind_entry_s is not None) else None,
        },
        "grasp_hold_z_lt22mm": {
            "n_ticks": int(hold_mask.sum()),
            "frac_ge_005": round(float((hold_jaws >= 0.05).mean()) if len(hold_jaws) else 0.0, 4),
            "frac_ge_030": round(float((hold_jaws >= 0.30).mean()) if len(hold_jaws) else 0.0, 4),
            "min_pred_jaw": round(float(hold_jaws.min()) if len(hold_jaws) else 0.0, 4),
            "median_pred_jaw": round(float(np.median(hold_jaws)) if len(hold_jaws) else 0.0, 4),
            "max_pred_jaw": round(float(hold_jaws.max()) if len(hold_jaws) else 0.0, 4),
        },
    }
    # Timeline array columns: [tick, elapsed_s, tcp_z_mm, pred_jaw, a_bc_jaw, jaw_logit, dg_jaw]
    timeline_arr = np.column_stack([np.arange(n, dtype=np.float64), elapsed_s, tcp_z, pred_jaws, a_bc_jaws, logits, dg_jaws])
    return summary, timeline_arr


def main():
    ckpt_sha = verify_pinned_checkpoint()
    print(f"Verified pinned checkpoint SHA-256: {ckpt_sha}", flush=True)

    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))
    v3_ann = blind_ann["p3_cube_present_v3"]
    entry_s = float(v3_ann["cube_entry_elapsed_s"])
    entry_z_bracket = v3_ann["cube_entry_tcp_z_mm_bracket"]

    # Load v5-s43-stage3b
    ext_s3b, act_s3b, _ = load_unified_actor(STAGE3B_CKPT, device="cuda")
    item1 = run_item1_orientation_parity(ext_s3b)
    item2_s3b = run_item2_saliency_and_p2_localization(ext_s3b, act_s3b, "v5-s43-stage3b")

    print("\n=== Item 3: Full Descent-Timeline Alignment (p3_cube_present_v3) ===", flush=True)
    tl_s3b_v3, arr_s3b_v3 = score_descent_timeline(ext_s3b, act_s3b, "p3_cube_present_v3", entry_s, entry_z_bracket)
    tl_s3b_v3_path = STAGE3B_DIR / "p3_cube_present_v3_timeline_stage3b.npy"
    np.save(tl_s3b_v3_path, arr_s3b_v3, allow_pickle=False)
    print(f"  [stage3b p3_v3] pre_entry_descent FP={tl_s3b_v3['pre_entry_descent_z_gt50mm']['n_fp_ge_005']}/{tl_s3b_v3['pre_entry_descent_z_gt50mm']['n_ticks']} "
          f"(all Z>50 FP={tl_s3b_v3['all_ticks_z_gt50mm']['n_fp_ge_005']}/{tl_s3b_v3['all_ticks_z_gt50mm']['n_ticks']}), "
          f"first_sust05: t={tl_s3b_v3['first_sustained_close_ge_005_3ticks']['elapsed_s']}s (lat={tl_s3b_v3['first_sustained_close_ge_005_3ticks']['latency_vs_blind_entry_s']:+.3f}s, Z={tl_s3b_v3['first_sustained_close_ge_005_3ticks']['tcp_z_mm']}mm), "
          f"hold(Z<22mm): ge005={tl_s3b_v3['grasp_hold_z_lt22mm']['frac_ge_005']}, ge030={tl_s3b_v3['grasp_hold_z_lt22mm']['frac_ge_030']}, min={tl_s3b_v3['grasp_hold_z_lt22mm']['min_pred_jaw']}", flush=True)

    del ext_s3b, act_s3b
    torch.cuda.empty_cache()

    # Reference comparison on v5-s43-final
    ext_v5, act_v5, _ = load_unified_actor(V5_S43_FINAL, device="cuda")
    item2_v5 = run_item2_saliency_and_p2_localization(ext_v5, act_v5, "v5-s43-final")
    tl_v5_v3, arr_v5_v3 = score_descent_timeline(ext_v5, act_v5, "p3_cube_present_v3", entry_s, entry_z_bracket)
    tl_v5_v3_path = STAGE3B_DIR / "p3_cube_present_v3_timeline_v5final.npy"
    np.save(tl_v5_v3_path, arr_v5_v3, allow_pickle=False)
    print(f"  [v5final p3_v3] pre_entry_descent FP={tl_v5_v3['pre_entry_descent_z_gt50mm']['n_fp_ge_005']}/{tl_v5_v3['pre_entry_descent_z_gt50mm']['n_ticks']} "
          f"(all Z>50 FP={tl_v5_v3['all_ticks_z_gt50mm']['n_fp_ge_005']}/{tl_v5_v3['all_ticks_z_gt50mm']['n_ticks']}), "
          f"first_sust05: t={tl_v5_v3['first_sustained_close_ge_005_3ticks']['elapsed_s']}s (lat={tl_v5_v3['first_sustained_close_ge_005_3ticks']['latency_vs_blind_entry_s']:+.3f}s, Z={tl_v5_v3['first_sustained_close_ge_005_3ticks']['tcp_z_mm']}mm), "
          f"hold(Z<22mm): ge005={tl_v5_v3['grasp_hold_z_lt22mm']['frac_ge_005']}, ge030={tl_v5_v3['grasp_hold_z_lt22mm']['frac_ge_030']}, min={tl_v5_v3['grasp_hold_z_lt22mm']['min_pred_jaw']}", flush=True)

    del ext_v5, act_v5
    torch.cuda.empty_cache()

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_mode": "strictly_offline_zero_commands",
        "pinned_checkpoint": file_record(STAGE3B_CKPT),
        "item1_orientation_parity": item1,
        "item2_saliency_and_p2_localization": {
            "v5-s43-stage3b": item2_s3b,
            "v5-s43-final": item2_v5,
        },
        "item3_p3_cube_present_v3_timeline": {
            "blind_annotations": v3_ann,
            "v5-s43-stage3b": tl_s3b_v3,
            "v5-s43-final": tl_v5_v3,
            "timeline_npy_files": {
                "v5-s43-stage3b": file_record(tl_s3b_v3_path),
                "v5-s43-final": file_record(tl_v5_v3_path),
            },
        },
    }
    out_path = STAGE3B_DIR / "stage3b_deeper_offline_checks.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote deeper offline checks -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
