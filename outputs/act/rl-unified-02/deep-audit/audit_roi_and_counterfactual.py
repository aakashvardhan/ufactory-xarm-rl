"""Audit 2: Calibrated layer4 (15, 20) 3D ROI projection & real WB=3200 counterfactual cube-ROI swap.

Part 2a:
  - Projects calibrated 3D cube corners (CUBE_EDGE = 58 mm), dense cube volume, and gripper finger-pad centers
    through act_camera_intrinsics("gripper_cam") and color_to_gripper_opencv onto the 640x480 image and
    ResNet-18 layer4 (15, 20) grid.
  - Quantifies exact center_mask (rows 3..11, cols 5..14) vs border_mask coverage for cube & finger pads.
  - Independently cross-checks the projected cube bbox against raw RGB diff maps on both sim and real P2 frames.

Part 2b:
  - Runs counterfactual cube-ROI swap on untouched real WB=3200 Probe 2 frames
    (p2_cube_present <-> p2_cube_absent, swapping ONLY the projected cube bbox on gripper_cam)
    through v5-s43-final and v4-s42-final.
  - Isolates why real P2_absent sits at ~0.3725 vs sim ~0.0005 via raw jaw_head pre-tanh logits
    and a 2x2 layer4 feature factorization (real vs sim center x real vs sim border).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from xarm_twin import lab
from xarm_twin.act_data import ACT_CAMERA_OPTICS, IMAGE_SHAPE, act_camera_intrinsics
from xarm_twin.wrist_calibration import act_matrix, project
from analyze_shadow_audit import load_pass_frames_and_states
from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor


def spatial_masks_15x20():
    h, w = 15, 20
    cm = np.zeros((h, w), dtype=bool)
    cm[h // 4 : (3 * h) // 4 + 1, w // 4 : (3 * w) // 4] = True
    return cm, ~cm


def compute_3d_roi_projection(kin: dict, sim_bundle: dict, p2_pres_wrist: np.ndarray, p2_abs_wrist: np.ndarray):
    K = act_matrix("gripper_cam")
    fx, fy, cx, cy = act_camera_intrinsics("gripper_cam")
    T_g_c = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    H, W, _ = IMAGE_SHAPE

    cp = kin["cube_present"]
    cube_c = np.asarray(cp["cube_center_in_gripper_m"], dtype=float)
    cube_R = np.asarray(cp["cube_R_in_gripper"], dtype=float)
    pad_L = np.asarray(cp["left_finger_pad_in_gripper_m"], dtype=float)
    pad_R = np.asarray(cp["right_finger_pad_in_gripper_m"], dtype=float)
    tcp_g = np.asarray(cp["tcp_in_gripper_m"], dtype=float)

    half = lab.CUBE_EDGE / 2.0
    local_corners = np.array(
        [[sx * half, sy * half, sz * half] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    corners_g = cube_c[None, :] + (local_corners @ cube_R.T)
    corners_uv = project(K, T_g_c, corners_g)

    # Dense 15x15x15 grid inside cube for exact 2D silhouette & layer4 coverage
    lin = np.linspace(-half, half, 15)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts_g = cube_c[None, :] + (pts_local @ cube_R.T)
    pts_uv = project(K, T_g_c, pts_g)

    pads_uv = project(K, T_g_c, np.vstack([pad_L, pad_R, tcp_g]))

    center_mask, border_mask = spatial_masks_15x20()

    def uv_to_l4(uv):
        col = int(np.clip(math.floor(uv[0] / 32.0), 0, 19))
        row = int(np.clip(math.floor(uv[1] / 32.0), 0, 14))
        in_bounds = bool((0.0 <= uv[0] < W) and (0.0 <= uv[1] < H))
        in_center = bool(center_mask[row, col]) if in_bounds else False
        return {"u": round(float(uv[0]), 2), "v": round(float(uv[1]), 2), "row": row, "col": col, "in_bounds": in_bounds, "in_center": in_center}

    corner_info = [uv_to_l4(uv) for uv in corners_uv]
    pad_L_info = uv_to_l4(pads_uv[0])
    pad_R_info = uv_to_l4(pads_uv[1])
    tcp_info = uv_to_l4(pads_uv[2])

    # Layer4 cell occupancy map from dense cube projection
    valid = (pts_uv[:, 0] >= 0) & (pts_uv[:, 0] < W) & (pts_uv[:, 1] >= 0) & (pts_uv[:, 1] < H)
    pts_valid = pts_uv[valid]
    cols = np.clip(np.floor(pts_valid[:, 0] / 32.0).astype(int), 0, 19)
    rows = np.clip(np.floor(pts_valid[:, 1] / 32.0).astype(int), 0, 14)
    cube_l4_mask = np.zeros((15, 20), dtype=bool)
    cube_l4_mask[rows, cols] = True

    n_cube_cells = int(cube_l4_mask.sum())
    n_cube_in_center = int((cube_l4_mask & center_mask).sum())
    n_cube_in_border = int((cube_l4_mask & border_mask).sum())
    n_center_total = int(center_mask.sum())
    n_border_total = int(border_mask.sum())

    # Projected cube pixel bounding box
    u_min = max(0, int(math.floor(corners_uv[:, 0].min())))
    u_max = min(W, int(math.ceil(corners_uv[:, 0].max())))
    v_min = max(0, int(math.floor(corners_uv[:, 1].min())))
    v_max = min(H, int(math.ceil(corners_uv[:, 1].max())))
    bbox_exact = [u_min, v_min, u_max, v_max]
    pad_px = 16
    bbox_pad16 = [max(0, u_min - pad_px), max(0, v_min - pad_px), min(W, u_max + pad_px), min(H, v_max + pad_px)]

    # Independent cross-check: pixel diff energy inside projected bbox vs outside on sim & real P2
    def diff_energy_check(img_a, img_b, bbox):
        diff = np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)).mean(axis=-1)
        x0, y0, x1, y1 = bbox
        roi_mask = np.zeros((H, W), dtype=bool)
        roi_mask[y0:y1, x0:x1] = True
        in_mean = float(diff[roi_mask].mean())
        out_mean = float(diff[~roi_mask].mean())
        frac_energy = float(diff[roi_mask].sum() / max(float(diff.sum()), 1e-6))
        return {
            "roi_mean_l1": round(in_mean, 3),
            "outside_mean_l1": round(out_mean, 3),
            "roi_vs_outside_ratio": round(in_mean / max(out_mean, 1e-6), 3),
            "frac_total_diff_energy_in_roi": round(frac_energy, 4),
        }

    sim_diff_exact = diff_energy_check(sim_bundle["cube_present_gripper_cam"], sim_bundle["empty_table_gripper_cam"], bbox_exact)
    real_diff_exact = diff_energy_check(p2_pres_wrist.mean(axis=0), p2_abs_wrist.mean(axis=0), bbox_exact)
    real_diff_pad16 = diff_energy_check(p2_pres_wrist.mean(axis=0), p2_abs_wrist.mean(axis=0), bbox_pad16)

    np.save(AUDIT_DIR / "cube_layer4_mask_15x20.npy", cube_l4_mask, allow_pickle=False)
    np.save(AUDIT_DIR / "center_mask_15x20.npy", center_mask, allow_pickle=False)

    return {
        "intrinsics_gripper_cam": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "cube_edge_m": lab.CUBE_EDGE,
        "layer4_grid_shape": [15, 20],
        "center_mask_bounds": {"row_start": 3, "row_end_excl": 12, "col_start": 5, "col_end_excl": 15, "n_cells": n_center_total},
        "border_mask_n_cells": n_border_total,
        "cube_corners_projected": corner_info,
        "cube_corners_in_center_count": sum(1 for c in corner_info if c["in_center"]),
        "cube_l4_cells_total": n_cube_cells,
        "cube_l4_cells_in_center": n_cube_in_center,
        "cube_l4_cells_in_border": n_cube_in_border,
        "cube_fraction_in_center": round(n_cube_in_center / max(n_cube_cells, 1), 4),
        "center_fill_fraction_by_cube": round(n_cube_in_center / n_center_total, 4),
        "border_spill_fraction_by_cube": round(n_cube_in_border / n_border_total, 4),
        "left_finger_pad_projected": pad_L_info,
        "right_finger_pad_projected": pad_R_info,
        "tcp_projected": tcp_info,
        "projected_cube_bbox_exact_uv": bbox_exact,
        "projected_cube_bbox_pad16_uv": bbox_pad16,
        "rgb_diff_crosscheck": {
            "sim_exact_bbox": sim_diff_exact,
            "real_p2_exact_bbox": real_diff_exact,
            "real_p2_pad16_bbox": real_diff_pad16,
        },
    }, bbox_exact, bbox_pad16


@torch.no_grad()
def eval_frames_detailed(extractor, actor, states8: np.ndarray, top_imgs: np.ndarray, wrist_imgs: np.ndarray, jaw_val: float = 0.0):
    n = len(states8)
    st = states8.copy().astype(np.float32)
    st[:, 7] = jaw_val
    batch = {
        "observation.state": torch.as_tensor(st, dtype=torch.float32),
        "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_imgs)).permute(0, 3, 1, 2).float() / 255.0,
        "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wrist_imgs)).permute(0, 3, 1, 2).float() / 255.0,
    }
    a_bc, feat = extractor.forward_batch(batch)
    wrist_contrast = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_contrast_dim]
    jaw_in = wrist_contrast / math.sqrt(actor.jaw_contrast_dim)
    jaw_hidden = actor.jaw_net(jaw_in)
    jaw_logit = actor.jaw_head(jaw_hidden).squeeze(-1)  # pre-tanh
    dg_jaw = actor.residual_scale[7] * torch.tanh(jaw_logit)
    res16, _, _ = actor.act(feat, deterministic=True)
    out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_val))

    # Also extract raw wrist_center and wrist_border separately from layer4
    pp = extractor.pre(batch)
    wrist_fmap = extractor.policy.model.backbone(pp["observation.images.gripper_cam"])["feature_map"].float()
    cm, bm = extractor._get_spatial_masks(wrist_fmap.shape[2], wrist_fmap.shape[3], wrist_fmap.device)
    w_center = wrist_fmap[:, :, cm].mean(dim=-1)
    w_border = wrist_fmap[:, :, bm].mean(dim=-1)

    a_bc_jaw = a_bc[:, :, 7].mean(dim=-1).cpu().numpy()
    pred_jaw = out[:, :, 7].mean(dim=-1).cpu().numpy()
    dg_np = dg_jaw.cpu().numpy()
    logit_np = jaw_logit.cpu().numpy()
    mult_np = 1.0 + np.clip(dg_np, -1.0, 0.0)
    return {
        "n": int(n),
        "a_bc_jaw_mean": round(float(a_bc_jaw.mean()), 4),
        "jaw_logit_mean": round(float(logit_np.mean()), 4),
        "jaw_logit_std": round(float(logit_np.std()), 4),
        "dg_jaw_mean": round(float(dg_np.mean()), 4),
        "dg_jaw_std": round(float(dg_np.std()), 4),
        "jaw_mult_mean": round(float(mult_np.mean()), 4),
        "pred_jaw_mean": round(float(pred_jaw.mean()), 4),
        "pred_jaw_std": round(float(pred_jaw.std()), 4),
        "wrist_contrast_l2_mean": round(float(wrist_contrast.norm(dim=-1).mean().item()), 4),
        "_w_center": w_center.cpu().numpy(),
        "_w_border": w_border.cpu().numpy(),
        "_w_contrast": wrist_contrast.cpu().numpy(),
    }


@torch.no_grad()
def eval_jaw_from_contrast(actor, w_contrast_np: np.ndarray, a_bc_jaw_scalar: float):
    wc = torch.as_tensor(w_contrast_np, dtype=torch.float32, device=actor.residual_scale.device)
    jaw_in = wc / math.sqrt(actor.jaw_contrast_dim)
    jaw_logit = actor.jaw_head(actor.jaw_net(jaw_in)).squeeze(-1)
    dg = (actor.residual_scale[7] * torch.tanh(jaw_logit)).cpu().numpy()
    mult = 1.0 + np.clip(dg, -1.0, 0.0)
    return {
        "jaw_logit_mean": round(float(jaw_logit.mean().item()), 4),
        "dg_jaw_mean": round(float(dg.mean()), 4),
        "jaw_mult_mean": round(float(mult.mean()), 4),
        "pred_jaw_est": round(float(a_bc_jaw_scalar * mult.mean()), 4),
    }


def paste_bbox(dst_imgs: np.ndarray, src_imgs: np.ndarray, bbox: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    out = dst_imgs.copy()
    out[:, y0:y1, x0:x1, :] = src_imgs[:, y0:y1, x0:x1, :]
    return out


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinematics", type=Path, default=AUDIT_DIR / "static_q_grasp_kinematics.json")
    ap.add_argument("--sim-frames", type=Path, default=AUDIT_DIR / "static_q_grasp_frames.npz")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "roi_projection_and_counterfactual.json")
    args = ap.parse_args()

    kin = json.loads(args.kinematics.read_text(encoding="utf-8"))
    sim_npz = np.load(args.sim_frames)
    sim_bundle = {k: sim_npz[k] for k in sim_npz.files}

    _, top_pres_list, wrist_pres_list, q_pres, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, top_abs_list, wrist_abs_list, q_abs, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    n = min(len(q_pres), len(q_abs))

    st_pres = np.column_stack([q_pres[:n], np.zeros(n)]).astype(np.float32)
    st_abs = np.column_stack([q_abs[:n], np.zeros(n)]).astype(np.float32)
    top_pres = np.stack(top_pres_list[:n])
    top_abs = np.stack(top_abs_list[:n])
    wrist_pres = np.stack(wrist_pres_list[:n])
    wrist_abs = np.stack(wrist_abs_list[:n])

    roi_proj, bbox_exact, bbox_pad16 = compute_3d_roi_projection(kin, sim_bundle, wrist_pres, wrist_abs)
    print("=== Part 2a: Calibrated 3D ROI Projection onto layer4 (15, 20) ===", flush=True)
    print(json.dumps({
        "cube_corners_in_center": f"{roi_proj['cube_corners_in_center_count']}/8",
        "cube_l4_cells": f"{roi_proj['cube_l4_cells_in_center']}/{roi_proj['cube_l4_cells_total']} in center ({roi_proj['cube_fraction_in_center']*100:.1f}%)",
        "left_finger_pad": roi_proj["left_finger_pad_projected"],
        "right_finger_pad": roi_proj["right_finger_pad_projected"],
        "bbox_exact_uv": bbox_exact,
        "rgb_diff_crosscheck": roi_proj["rgb_diff_crosscheck"],
    }, indent=2), flush=True)

    checkpoints = {
        "v5-s43-final": UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt",
        "v4-s42-final": UNIFIED_DIR / "runs/unified-v4-s42/final_actor.pt",
    }

    cf_results = {}
    for name, ckpt in checkpoints.items():
        print(f"\n=== Part 2b: Counterfactual Cube-ROI Swap ({name}) ===", flush=True)
        extractor, actor, _ = load_unified_actor(ckpt, device="cuda")

        # Sim baselines
        sim_pres = eval_frames_detailed(
            extractor, actor,
            sim_bundle["cube_present_state"][None, :],
            sim_bundle["cube_present_top_cam"][None, ...],
            sim_bundle["cube_present_gripper_cam"][None, ...],
        )
        sim_emp = eval_frames_detailed(
            extractor, actor,
            sim_bundle["empty_table_state"][None, :],
            sim_bundle["empty_table_top_cam"][None, ...],
            sim_bundle["empty_table_gripper_cam"][None, ...],
        )

        # Untouched real P2
        real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
        real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

        # Counterfactual ROI swaps (exact projected cube bbox)
        abs_with_pres_exact = eval_frames_detailed(
            extractor, actor, st_abs, top_abs, paste_bbox(wrist_abs, wrist_pres, bbox_exact)
        )
        pres_with_abs_exact = eval_frames_detailed(
            extractor, actor, st_pres, top_pres, paste_bbox(wrist_pres, wrist_abs, bbox_exact)
        )

        # Counterfactual ROI swaps (+16px padded cube bbox sensitivity)
        abs_with_pres_pad16 = eval_frames_detailed(
            extractor, actor, st_abs, top_abs, paste_bbox(wrist_abs, wrist_pres, bbox_pad16)
        )
        pres_with_abs_pad16 = eval_frames_detailed(
            extractor, actor, st_pres, top_pres, paste_bbox(wrist_pres, wrist_abs, bbox_pad16)
        )

        # Empirical real P2 cube+shadow bbox (from |mean(p2_pres) - mean(p2_abs)| > 25)
        real_diff_map = np.abs(wrist_pres.mean(axis=0) - wrist_abs.mean(axis=0)).mean(axis=-1)
        ys_r, xs_r = np.where(real_diff_map > 25.0)
        bbox_real_emp = [int(xs_r.min()), int(ys_r.min()), int(xs_r.max()) + 1, int(ys_r.max()) + 1]
        abs_with_pres_emp = eval_frames_detailed(
            extractor, actor, st_abs, top_abs, paste_bbox(wrist_abs, wrist_pres, bbox_real_emp)
        )
        pres_with_abs_emp = eval_frames_detailed(
            extractor, actor, st_pres, top_pres, paste_bbox(wrist_pres, wrist_abs, bbox_real_emp)
        )

        # 2x2 Layer4 Center-vs-Border domain-gap factorization on P2_absent vs sim_empty_table
        a_bc_ref = real_abs["a_bc_jaw_mean"]
        rc = real_abs["_w_center"]       # (N, 512)
        rb = real_abs["_w_border"]       # (N, 512)
        sc = np.repeat(sim_emp["_w_center"], n, axis=0)
        sb = np.repeat(sim_emp["_w_border"], n, axis=0)

        factorization = {
            "real_center__real_border": eval_jaw_from_contrast(actor, rc - rb, a_bc_ref),
            "sim_center__real_border": eval_jaw_from_contrast(actor, sc - rb, a_bc_ref),
            "real_center__sim_border": eval_jaw_from_contrast(actor, rc - sb, a_bc_ref),
            "sim_center__sim_border": eval_jaw_from_contrast(actor, sc - sb, a_bc_ref),
        }

        # Cosine similarities of wrist_contrast
        def cos_sim(a, b):
            a_m, b_m = a.mean(axis=0), b.mean(axis=0)
            return round(float(np.dot(a_m, b_m) / (np.linalg.norm(a_m) * np.linalg.norm(b_m) + 1e-8)), 4)

        cosines = {
            "real_abs_vs_sim_emp": cos_sim(real_abs["_w_contrast"], sim_emp["_w_contrast"]),
            "real_abs_vs_sim_pres": cos_sim(real_abs["_w_contrast"], sim_pres["_w_contrast"]),
            "real_pres_vs_sim_pres": cos_sim(real_pres["_w_contrast"], sim_pres["_w_contrast"]),
            "real_pres_vs_sim_emp": cos_sim(real_pres["_w_contrast"], sim_emp["_w_contrast"]),
        }

        delta_insert_cube_exact = round(abs_with_pres_exact["dg_jaw_mean"] - real_abs["dg_jaw_mean"], 4)
        delta_remove_cube_exact = round(pres_with_abs_exact["dg_jaw_mean"] - real_pres["dg_jaw_mean"], 4)
        delta_insert_cube_pad16 = round(abs_with_pres_pad16["dg_jaw_mean"] - real_abs["dg_jaw_mean"], 4)
        delta_remove_cube_pad16 = round(pres_with_abs_pad16["dg_jaw_mean"] - real_pres["dg_jaw_mean"], 4)
        delta_insert_cube_emp = round(abs_with_pres_emp["dg_jaw_mean"] - real_abs["dg_jaw_mean"], 4)
        delta_remove_cube_emp = round(pres_with_abs_emp["dg_jaw_mean"] - real_pres["dg_jaw_mean"], 4)

        cf_results[name] = {
            "sim_cube_present": strip_private(sim_pres),
            "sim_empty_table": strip_private(sim_emp),
            "real_p2_present": strip_private(real_pres),
            "real_p2_absent": strip_private(real_abs),
            "swap_exact_bbox": {
                "absent_with_present_cube_roi": strip_private(abs_with_pres_exact),
                "present_with_absent_cube_roi": strip_private(pres_with_abs_exact),
                "delta_dg_insert_cube": delta_insert_cube_exact,
                "delta_dg_remove_cube": delta_remove_cube_exact,
                "causal_flip_expected_direction": bool(delta_insert_cube_exact > 0 and delta_remove_cube_exact < 0),
            },
            "swap_pad16_bbox": {
                "absent_with_present_cube_roi": strip_private(abs_with_pres_pad16),
                "present_with_absent_cube_roi": strip_private(pres_with_abs_pad16),
                "delta_dg_insert_cube": delta_insert_cube_pad16,
                "delta_dg_remove_cube": delta_remove_cube_pad16,
                "causal_flip_expected_direction": bool(delta_insert_cube_pad16 > 0 and delta_remove_cube_pad16 < 0),
            },
            "swap_empirical_real_cube_shadow_bbox": {
                "bbox_uv": bbox_real_emp,
                "absent_with_present_cube_roi": strip_private(abs_with_pres_emp),
                "present_with_absent_cube_roi": strip_private(pres_with_abs_emp),
                "delta_dg_insert_cube": delta_insert_cube_emp,
                "delta_dg_remove_cube": delta_remove_cube_emp,
                "causal_flip_expected_direction": bool(delta_insert_cube_emp > 0 and delta_remove_cube_emp < 0),
            },
            "layer4_center_vs_border_factorization_on_p2_absent": factorization,
            "wrist_contrast_cosines": cosines,
        }
        print(
            f"  [{name}] sim_emp={sim_emp['pred_jaw_mean']:.4f} (dg={sim_emp['dg_jaw_mean']:+.4f}, logit={sim_emp['jaw_logit_mean']:+.3f}) | "
            f"real_pres={real_pres['pred_jaw_mean']:.4f} (dg={real_pres['dg_jaw_mean']:+.4f}) | "
            f"real_abs={real_abs['pred_jaw_mean']:.4f} (dg={real_abs['dg_jaw_mean']:+.4f}, logit={real_abs['jaw_logit_mean']:+.3f})\n"
            f"    exact swap: abs+cube -> dg={abs_with_pres_exact['dg_jaw_mean']:+.4f} (d={delta_insert_cube_exact:+.4f}, jaw={abs_with_pres_exact['pred_jaw_mean']:.4f}), "
            f"pres-cube -> dg={pres_with_abs_exact['dg_jaw_mean']:+.4f} (d={delta_remove_cube_exact:+.4f}, jaw={pres_with_abs_exact['pred_jaw_mean']:.4f})\n"
            f"    2x2 factor: real_c/real_b={factorization['real_center__real_border']['dg_jaw_mean']:+.4f}, "
            f"sim_c/real_b={factorization['sim_center__real_border']['dg_jaw_mean']:+.4f}, "
            f"real_c/sim_b={factorization['real_center__sim_border']['dg_jaw_mean']:+.4f}, "
            f"sim_c/sim_b={factorization['sim_center__sim_border']['dg_jaw_mean']:+.4f}",
            flush=True,
        )
        del extractor, actor
        torch.cuda.empty_cache()

    out = {"roi_projection_3d": roi_proj, "counterfactual_wb3200": cf_results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote ROI & counterfactual audit -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
