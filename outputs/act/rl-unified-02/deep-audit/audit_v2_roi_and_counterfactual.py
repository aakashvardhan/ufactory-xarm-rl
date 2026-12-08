"""Audit 2 (v2): Calibrated layer4 (15, 20) 3D ROI projection (static + closed-loop approach)
and untouched WB=3200 Probe 2 counterfactual swaps (hard-edge, feathered, sham-background negative
control) plus 2x2 layer4 factorization on pre-tanh jaw_head logits.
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
sys.path.insert(0, str(AUDIT_DIR))

from xarm_twin import lab
from xarm_twin.act_data import ACT_CAMERA_OPTICS, IMAGE_SHAPE, act_camera_intrinsics
from xarm_twin.wrist_calibration import act_matrix, project
from analyze_shadow_audit import load_pass_frames_and_states
from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from audit_v2_common import V4_S42_FINAL, V5_S43_FINAL, build_sha256_manifest


def spatial_masks_15x20():
    h, w = 15, 20
    cm = np.zeros((h, w), dtype=bool)
    cm[h // 4 : (3 * h) // 4 + 1, w // 4 : (3 * w) // 4] = True
    return cm, ~cm


def project_pose_to_l4(cube_c, cube_R, pad_L, pad_R, tcp_g, K, T_g_c, center_mask, border_mask):
    H, W, _ = IMAGE_SHAPE
    half = lab.CUBE_EDGE / 2.0
    local_corners = np.array(
        [[sx * half, sy * half, sz * half] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    corners_g = cube_c[None, :] + (local_corners @ cube_R.T)
    corners_uv = project(K, T_g_c, corners_g)

    lin = np.linspace(-half, half, 15)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    pts_local = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts_g = cube_c[None, :] + (pts_local @ cube_R.T)
    pts_uv = project(K, T_g_c, pts_g)

    pads_uv = project(K, T_g_c, np.vstack([pad_L, pad_R, tcp_g]))

    def uv_to_l4(uv):
        col = int(np.clip(math.floor(uv[0] / 32.0), 0, 19))
        row = int(np.clip(math.floor(uv[1] / 32.0), 0, 14))
        in_bounds = bool((0.0 <= uv[0] < W) and (0.0 <= uv[1] < H))
        in_center = bool(center_mask[row, col]) if in_bounds else False
        return {
            "u": round(float(uv[0]), 2),
            "v": round(float(uv[1]), 2),
            "row": row,
            "col": col,
            "in_bounds": in_bounds,
            "in_center": in_center,
        }

    corner_info = [uv_to_l4(uv) for uv in corners_uv]
    valid = (pts_uv[:, 0] >= 0) & (pts_uv[:, 0] < W) & (pts_uv[:, 1] >= 0) & (pts_uv[:, 1] < H)
    pts_valid = pts_uv[valid]
    cube_l4_mask = np.zeros((15, 20), dtype=bool)
    if len(pts_valid) > 0:
        cols = np.clip(np.floor(pts_valid[:, 0] / 32.0).astype(int), 0, 19)
        rows = np.clip(np.floor(pts_valid[:, 1] / 32.0).astype(int), 0, 14)
        cube_l4_mask[rows, cols] = True

    n_cube_cells = int(cube_l4_mask.sum())
    n_cube_in_center = int((cube_l4_mask & center_mask).sum())
    n_cube_in_border = int((cube_l4_mask & border_mask).sum())

    if len(pts_valid) > 0:
        u_min = max(0, int(math.floor(pts_valid[:, 0].min())))
        u_max = min(W, int(math.ceil(pts_valid[:, 0].max())))
        v_min = max(0, int(math.floor(pts_valid[:, 1].min())))
        v_max = min(H, int(math.ceil(pts_valid[:, 1].max())))
    else:
        u_min, v_min, u_max, v_max = 0, 0, 0, 0

    return {
        "cube_corners_projected": corner_info,
        "cube_corners_in_bounds_count": sum(1 for c in corner_info if c["in_bounds"]),
        "cube_corners_in_center_count": sum(1 for c in corner_info if c["in_center"]),
        "cube_l4_cells_total": n_cube_cells,
        "cube_l4_cells_in_center": n_cube_in_center,
        "cube_l4_cells_in_border": n_cube_in_border,
        "cube_fraction_in_center": round(n_cube_in_center / max(n_cube_cells, 1), 4),
        "left_finger_pad_projected": uv_to_l4(pads_uv[0]),
        "right_finger_pad_projected": uv_to_l4(pads_uv[1]),
        "tcp_projected": uv_to_l4(pads_uv[2]),
        "projected_cube_bbox_uv": [u_min, v_min, u_max, v_max],
    }, cube_l4_mask


def make_feathered_mask(H: int, W: int, bbox: list[int], feather_px: int = 12) -> np.ndarray:
    """Cosine-feathered alpha mask in [0, 1] matching bbox with smooth boundary ramp (no hard seam)."""
    x0, y0, x1, y1 = bbox
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[y0:y1, x0:x1] = 1.0
    if feather_px <= 0:
        return alpha
    # Ramp inside each interior edge that does not touch the image border
    f = int(feather_px)
    yy = np.arange(y0, y1)
    xx = np.arange(x0, x1)
    wy = np.ones(len(yy), dtype=np.float32)
    wx = np.ones(len(xx), dtype=np.float32)
    if y0 > 0:
        d = np.clip((yy - y0) / float(f), 0.0, 1.0)
        wy = np.minimum(wy, 0.5 - 0.5 * np.cos(np.pi * d))
    if y1 < H:
        d = np.clip((y1 - 1 - yy) / float(f), 0.0, 1.0)
        wy = np.minimum(wy, 0.5 - 0.5 * np.cos(np.pi * d))
    if x0 > 0:
        d = np.clip((xx - x0) / float(f), 0.0, 1.0)
        wx = np.minimum(wx, 0.5 - 0.5 * np.cos(np.pi * d))
    if x1 < W:
        d = np.clip((x1 - 1 - xx) / float(f), 0.0, 1.0)
        wx = np.minimum(wx, 0.5 - 0.5 * np.cos(np.pi * d))
    alpha[y0:y1, x0:x1] = wy[:, None] * wx[None, :]
    return alpha


def blend_bbox(dst_imgs: np.ndarray, src_imgs: np.ndarray, bbox: list[int], feather_px: int = 0) -> np.ndarray:
    H, W = dst_imgs.shape[1], dst_imgs.shape[2]
    if feather_px <= 0:
        x0, y0, x1, y1 = bbox
        out = dst_imgs.copy()
        out[:, y0:y1, x0:x1, :] = src_imgs[:, y0:y1, x0:x1, :]
        return out
    alpha = make_feathered_mask(H, W, bbox, feather_px=feather_px)[None, :, :, None]
    blended = (1.0 - alpha) * dst_imgs.astype(np.float32) + alpha * src_imgs.astype(np.float32)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def find_area_matched_sham_bbox(real_diff_map: np.ndarray, target_bbox: list[int], exclude_bbox: list[int]) -> list[int]:
    """Find a rectangle of the exact same (w, h) outside exclude_bbox with minimal |p2_pres - p2_abs| energy."""
    H, W = real_diff_map.shape
    tw = target_bbox[2] - target_bbox[0]
    th = target_bbox[3] - target_bbox[1]
    ex0, ey0, ex1, ey1 = exclude_bbox

    # Place in bottom-right region disjoint from exclude_bbox, scanning on an 8px grid for minimum diff energy
    best_score = float("inf")
    best_bbox = None
    for y0 in range(ey1 + 16, H - th + 1, 8):
        for x0 in range(0, W - tw + 1, 8):
            x1, y1 = x0 + tw, y0 + th
            score = float(real_diff_map[y0:y1, x0:x1].mean())
            if score < best_score:
                best_score = score
                best_bbox = [int(x0), int(y0), int(x1), int(y1)]
    if best_bbox is None:
        # Fallback: bottom-right corner
        best_bbox = [W - tw, H - th, W, H]
    return best_bbox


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
        "jaw_logit_std": round(float(jaw_logit.std().item()), 4),
        "dg_jaw_mean": round(float(dg.mean()), 4),
        "jaw_mult_mean": round(float(mult.mean()), 4),
        "pred_jaw_est": round(float(a_bc_jaw_scalar * mult.mean()), 4),
    }


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def diff_energy_check(img_a: np.ndarray, img_b: np.ndarray, bbox: list[int]) -> dict:
    H, W = img_a.shape[:2]
    diff = np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)).mean(axis=-1)
    x0, y0, x1, y1 = bbox
    roi_mask = np.zeros((H, W), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True
    in_mean = float(diff[roi_mask].mean()) if roi_mask.any() else 0.0
    out_mean = float(diff[~roi_mask].mean()) if (~roi_mask).any() else 0.0
    frac_energy = float(diff[roi_mask].sum() / max(float(diff.sum()), 1e-6))
    return {
        "roi_mean_l1": round(in_mean, 3),
        "outside_mean_l1": round(out_mean, 3),
        "roi_vs_outside_ratio": round(in_mean / max(out_mean, 1e-6), 3),
        "frac_total_diff_energy_in_roi": round(frac_energy, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kinematics", type=Path, default=AUDIT_DIR / "static_q_grasp_kinematics.json")
    ap.add_argument("--sim-frames", type=Path, default=AUDIT_DIR / "static_q_grasp_frames.npz")
    ap.add_argument("--approach-kinematics", type=Path, default=AUDIT_DIR / "v2_approach_pose00_kinematics.json")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "v2_roi_projection_and_counterfactual.json")
    args = ap.parse_args()

    K = act_matrix("gripper_cam")
    fx, fy, cx, cy = act_camera_intrinsics("gripper_cam")
    T_g_c = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    center_mask, border_mask = spatial_masks_15x20()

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

    # 1a. Static q_grasp_rad 3D ROI projection
    cp = kin["cube_present"]
    static_proj, static_cube_mask = project_pose_to_l4(
        np.asarray(cp["cube_center_in_gripper_m"], dtype=float),
        np.asarray(cp["cube_R_in_gripper"], dtype=float),
        np.asarray(cp["left_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(cp["right_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(cp["tcp_in_gripper_m"], dtype=float),
        K, T_g_c, center_mask, border_mask,
    )
    bbox_exact = static_proj["projected_cube_bbox_uv"]
    H, W, _ = IMAGE_SHAPE
    bbox_pad16 = [max(0, bbox_exact[0] - 16), max(0, bbox_exact[1] - 16), min(W, bbox_exact[2] + 16), min(H, bbox_exact[3] + 16)]

    # Empirical sim & real diff maps
    sim_diff_map = np.abs(
        sim_bundle["cube_present_gripper_cam"].astype(np.float32)
        - sim_bundle["empty_table_gripper_cam"].astype(np.float32)
    ).mean(axis=-1)
    ys_s, xs_s = np.where(sim_diff_map > 20.0)
    bbox_sim_emp = [int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1]

    real_diff_map = np.abs(wrist_pres.mean(axis=0) - wrist_abs.mean(axis=0)).mean(axis=-1)
    ys_r, xs_r = np.where(real_diff_map > 25.0)
    bbox_real_emp = [int(xs_r.min()), int(ys_r.min()), int(xs_r.max()) + 1, int(ys_r.max()) + 1]

    # Area-matched sham-background bboxes (exact same w, h as bbox_exact and bbox_real_emp, disjoint from cube+shadow)
    sham_bbox_exact = find_area_matched_sham_bbox(real_diff_map, bbox_exact, bbox_real_emp)
    sham_bbox_emp = find_area_matched_sham_bbox(real_diff_map, bbox_real_emp, bbox_real_emp)

    static_proj["intrinsics_gripper_cam"] = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    static_proj["cube_edge_m"] = lab.CUBE_EDGE
    static_proj["projected_cube_bbox_pad16_uv"] = bbox_pad16
    static_proj["empirical_sim_diff_bbox_uv"] = bbox_sim_emp
    static_proj["empirical_real_p2_diff_bbox_uv"] = bbox_real_emp
    static_proj["sham_bbox_exact_uv"] = sham_bbox_exact
    static_proj["sham_bbox_emp_uv"] = sham_bbox_emp
    static_proj["rgb_diff_crosscheck"] = {
        "sim_exact_bbox": diff_energy_check(sim_bundle["cube_present_gripper_cam"], sim_bundle["empty_table_gripper_cam"], bbox_exact),
        "real_p2_exact_bbox": diff_energy_check(wrist_pres.mean(axis=0), wrist_abs.mean(axis=0), bbox_exact),
        "real_p2_emp_bbox": diff_energy_check(wrist_pres.mean(axis=0), wrist_abs.mean(axis=0), bbox_real_emp),
        "real_p2_sham_exact_bbox": diff_energy_check(wrist_pres.mean(axis=0), wrist_abs.mean(axis=0), sham_bbox_exact),
        "real_p2_sham_emp_bbox": diff_energy_check(wrist_pres.mean(axis=0), wrist_abs.mean(axis=0), sham_bbox_emp),
    }

    # 1b. Closed-loop approach trajectory 3D ROI projection (t = 0..close_cmd)
    approach_summary = None
    if args.approach_kinematics.exists():
        app_data = json.loads(args.approach_kinematics.read_text(encoding="utf-8"))
        close_t = app_data["first_close_cmd_tick"]
        app_rows = []
        for tk in app_data["ticks"]:
            if close_t is not None and tk["tick"] > close_t:
                break
            pr, _ = project_pose_to_l4(
                np.asarray(tk["cube_center_in_gripper_m"], dtype=float),
                np.asarray(tk["cube_R_in_gripper"], dtype=float),
                np.asarray(tk["left_finger_pad_in_gripper_m"], dtype=float),
                np.asarray(tk["right_finger_pad_in_gripper_m"], dtype=float),
                np.asarray(tk["tcp_in_gripper_m"], dtype=float),
                K, T_g_c, center_mask, border_mask,
            )
            app_rows.append({
                "tick": tk["tick"],
                "tcp_z_mm": tk["tcp_z_mm"],
                "jaw_cmd": tk["jaw_cmd"],
                "cube_l4_cells_total": pr["cube_l4_cells_total"],
                "cube_l4_cells_in_center": pr["cube_l4_cells_in_center"],
                "cube_l4_cells_in_border": pr["cube_l4_cells_in_border"],
                "cube_fraction_in_center": pr["cube_fraction_in_center"],
                "projected_cube_bbox_uv": pr["projected_cube_bbox_uv"],
                "left_pad_in_bounds": pr["left_finger_pad_projected"]["in_bounds"],
                "right_pad_in_bounds": pr["right_finger_pad_projected"]["in_bounds"],
            })
        max_center_frac = max((r["cube_fraction_in_center"] for r in app_rows), default=0.0)
        at_close = app_rows[-1] if app_rows else None
        approach_summary = {
            "first_close_cmd_tick": close_t,
            "n_approach_ticks": len(app_rows),
            "max_cube_fraction_in_center_along_approach": max_center_frac,
            "at_tick0": app_rows[0] if app_rows else None,
            "at_close_cmd": at_close,
            "per_tick": app_rows,
        }
        print(
            f"[Approach ROI t=0..{close_t}] tick0 cube_frac_center={app_rows[0]['cube_fraction_in_center']:.3f} "
            f"(cells {app_rows[0]['cube_l4_cells_in_center']}/{app_rows[0]['cube_l4_cells_total']}), "
            f"max_along_approach={max_center_frac:.3f}, "
            f"at_close_cmd={at_close['cube_fraction_in_center']:.3f} "
            f"(cells {at_close['cube_l4_cells_in_center']}/{at_close['cube_l4_cells_total']})",
            flush=True,
        )

    # 2. Counterfactual swaps (hard-edge, feathered, sham-background) + 2x2 pre-tanh logit factorization
    checkpoints = {
        "v5-s43-final": V5_S43_FINAL,
        "v4-s42-final": V4_S42_FINAL,
    }
    cf_results = {}
    for name, ckpt in checkpoints.items():
        print(f"\n=== Audit 2 v2 Counterfactual & Pre-Tanh 2x2 Factorization ({name}) ===", flush=True)
        extractor, actor, _ = load_unified_actor(ckpt, device="cuda")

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
        real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
        real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

        def run_swap_pair(bbox, feather_px: int):
            ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bbox, feather_px))
            rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bbox, feather_px))
            d_ins = round(ins["dg_jaw_mean"] - real_abs["dg_jaw_mean"], 4)
            d_rem = round(rem["dg_jaw_mean"] - real_pres["dg_jaw_mean"], 4)
            dl_ins = round(ins["jaw_logit_mean"] - real_abs["jaw_logit_mean"], 4)
            dl_rem = round(rem["jaw_logit_mean"] - real_pres["jaw_logit_mean"], 4)
            return {
                "bbox_uv": bbox,
                "feather_px": feather_px,
                "absent_with_present_roi": strip_private(ins),
                "present_with_absent_roi": strip_private(rem),
                "delta_dg_insert": d_ins,
                "delta_dg_remove": d_rem,
                "delta_logit_insert": dl_ins,
                "delta_logit_remove": dl_rem,
                "causal_flip_expected_direction": bool(d_ins > 0 and d_rem < 0),
            }

        swaps = {
            "cube_exact_hard": run_swap_pair(bbox_exact, 0),
            "cube_exact_feathered_12px": run_swap_pair(bbox_exact, 12),
            "cube_emp_hard": run_swap_pair(bbox_real_emp, 0),
            "cube_emp_feathered_12px": run_swap_pair(bbox_real_emp, 12),
            "sham_bg_exact_area_hard": run_swap_pair(sham_bbox_exact, 0),
            "sham_bg_exact_area_feathered_12px": run_swap_pair(sham_bbox_exact, 12),
            "sham_bg_emp_area_hard": run_swap_pair(sham_bbox_emp, 0),
            "sham_bg_emp_area_feathered_12px": run_swap_pair(sham_bbox_emp, 12),
        }

        # 2x2 Layer4 Center x Border factorization on pre-tanh jaw_head logits
        a_bc_ref = real_abs["a_bc_jaw_mean"]
        rc, rb = real_abs["_w_center"], real_abs["_w_border"]
        sc = np.repeat(sim_emp["_w_center"], n, axis=0)
        sb = np.repeat(sim_emp["_w_border"], n, axis=0)

        fac = {
            "real_center__real_border": eval_jaw_from_contrast(actor, rc - rb, a_bc_ref),
            "sim_center__real_border": eval_jaw_from_contrast(actor, sc - rb, a_bc_ref),
            "real_center__sim_border": eval_jaw_from_contrast(actor, rc - sb, a_bc_ref),
            "sim_center__sim_border": eval_jaw_from_contrast(actor, sc - sb, a_bc_ref),
        }
        # Main effects & interaction in pre-tanh logit space (real -> sim)
        L_rr = fac["real_center__real_border"]["jaw_logit_mean"]
        L_sr = fac["sim_center__real_border"]["jaw_logit_mean"]
        L_rs = fac["real_center__sim_border"]["jaw_logit_mean"]
        L_ss = fac["sim_center__sim_border"]["jaw_logit_mean"]
        fac["pre_tanh_logit_decomposition"] = {
            "total_gap_sim_minus_real": round(L_ss - L_rr, 4),
            "center_effect_at_real_border": round(L_sr - L_rr, 4),
            "border_effect_at_real_center": round(L_rs - L_rr, 4),
            "center_main_effect": round(0.5 * ((L_sr - L_rr) + (L_ss - L_rs)), 4),
            "border_main_effect": round(0.5 * ((L_rs - L_rr) + (L_ss - L_sr)), 4),
            "interaction_term": round((L_ss - L_sr) - (L_rs - L_rr), 4),
            "center_share_of_total_gap_pct": round(100.0 * (0.5 * ((L_sr - L_rr) + (L_ss - L_rs))) / (L_ss - L_rr), 2) if abs(L_ss - L_rr) > 1e-6 else None,
        }

        cf_results[name] = {
            "sim_cube_present": strip_private(sim_pres),
            "sim_empty_table": strip_private(sim_emp),
            "real_p2_present": strip_private(real_pres),
            "real_p2_absent": strip_private(real_abs),
            "swaps": swaps,
            "layer4_2x2_factorization": fac,
        }

        print(
            f"  [{name}] real_pres logit={real_pres['jaw_logit_mean']:+.3f} (dg={real_pres['dg_jaw_mean']:+.4f}) | "
            f"real_abs logit={real_abs['jaw_logit_mean']:+.3f} (dg={real_abs['dg_jaw_mean']:+.4f})\n"
            f"    cube_emp hard:  ins={swaps['cube_emp_hard']['delta_dg_insert']:+.4f}, rem={swaps['cube_emp_hard']['delta_dg_remove']:+.4f}\n"
            f"    cube_emp feath: ins={swaps['cube_emp_feathered_12px']['delta_dg_insert']:+.4f}, rem={swaps['cube_emp_feathered_12px']['delta_dg_remove']:+.4f}\n"
            f"    sham_emp hard:  ins={swaps['sham_bg_emp_area_hard']['delta_dg_insert']:+.4f}, rem={swaps['sham_bg_emp_area_hard']['delta_dg_remove']:+.4f}\n"
            f"    sham_emp feath: ins={swaps['sham_bg_emp_area_feathered_12px']['delta_dg_insert']:+.4f}, rem={swaps['sham_bg_emp_area_feathered_12px']['delta_dg_remove']:+.4f}\n"
            f"    2x2 logits: rr={L_rr:+.3f}, sr={L_sr:+.3f}, rs={L_rs:+.3f}, ss={L_ss:+.3f} "
            f"(center_main={fac['pre_tanh_logit_decomposition']['center_main_effect']:+.3f}, "
            f"border_main={fac['pre_tanh_logit_decomposition']['border_main_effect']:+.3f})",
            flush=True,
        )
        del extractor, actor
        torch.cuda.empty_cache()

    out = {
        "sha256_manifest": build_sha256_manifest(),
        "static_q_grasp_roi_projection_3d": static_proj,
        "closed_loop_approach_roi_projection_3d": approach_summary,
        "counterfactual_wb3200": cf_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote Audit 2 v2 report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
