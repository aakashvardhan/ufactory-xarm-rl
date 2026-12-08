"""Stage 3b Step 5: Hardened Zero-Echo Independent Second Verification Script (Check 6).

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Does NOT import step1-step4 or step6-step10. Independently recomputes EVERY metric from raw primary
files on disk (zero JSON-echo checks):
  1. SHA-256 manifest integrity (all primary inputs & outputs, including stage3b_train_summary.json
     and all Step 6-10 outputs).
  2. Strict train/eval file disjointness (0 overlap between stage3b_train_files.json and held-out probes).
  3. Exact 0.0 frozen-weight diff between v5-s43-final and v5_s43_stage3b_actor.pt on arm_net, arm_head,
     log_std, buffers, and r18pt-30k base checkpoint.
  4. Independent recomputation of real-bench Checks 1-4 directly from raw .npy files.
  5. Zero-echo recomputation of:
       - orientation_parity (top/bottom strip luma + layer4 center/border/flat cosine from raw .npy)
       - programmatic cube_exact_3d from act_camera_optics.json + static_q_grasp_kinematics.json
       - pure_center_excl_emp pixel swap (< 0.02) on raw P2 frames
       - full 350-tick p3_cube_present_v3 inference directly from raw frames
       - sim Z-ladder spot-check from raw sim_zladder_frames.npz
  6. Independent recomputation of sim Check 5 & Deeper Checks directly from raw .npy traces:
       - fixed cl100 empty-table traces (shape == (100, 4), min_tcp_z_mm < 35 mm, max_jaw_cmd/meas,
         plus cube-present positive control >= 0.30) — explicitly flagging whether cl100 < 0.05 passes
       - 30-pose Gate (a) via independent_scorer.py (geom_flag_mismatch_ticks == 0)
       - 120 Hz substep Def A & Def B impulse + true bilateral clamping
       - 60-tick PhysX bifurcation bracket
       - interleaved paired Gate (a) (30 poses x 2 models)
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
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
DS_COTRAIN_DIR = GATE1_DIR / "ds-cotrain"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, load_pass_frames_and_states
from eval_cotrain_shadow import P1_WB3200, evaluate_mode
from eval_unified_shadow import UnifiedRLFlexPolicy
from independent_scorer import score_raw_trace
from audit_v2_roi_and_counterfactual import (
    blend_bbox,
    eval_frames_detailed,
    eval_jaw_from_contrast,
    project_pose_to_l4,
    spatial_masks_15x20,
)
from audit_v2_gate_b_linear_photometric import apply_linear_photometric, eval_single
from xarm_twin.act_data import ACT_CAMERA_OPTICS, orient_usb_rgb
from xarm_twin.wrist_calibration import act_matrix

DT_SUB = 1.0 / 120.0
HELD_OUT_PROBES = [
    "p2_cube_absent",
    "p2_cube_present",
    "p1_wb3200_center_01",
    "p1_wb3200_x_minus20",
    "p1_wb3200_x_plus20",
    "p1_wb3200_y_minus20",
    "p1_wb3200_y_plus20",
    "p3_cube_present",
    "p3_cube_present_v2",
    "p3_cube_present_v3",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_entries(manifest: dict) -> tuple[int, list[str]]:
    checked = 0
    mismatches = []

    def walk(obj, prefix=""):
        nonlocal checked
        if isinstance(obj, dict):
            if "path" in obj and "sha256" in obj and obj.get("exists"):
                p = ROOT / obj["path"]
                checked += 1
                if not p.exists():
                    mismatches.append(f"MISSING: {obj['path']}")
                else:
                    actual = sha256_file(p)
                    if actual != obj["sha256"]:
                        mismatches.append(f"SHA_MISMATCH: {obj['path']} expected={obj['sha256'][:12]} actual={actual[:12]}")
            else:
                for k, v in obj.items():
                    walk(v, f"{prefix}.{k}")

    walk(manifest)
    return checked, mismatches


def strip_luma(imgs: np.ndarray, frac: float = 0.20) -> tuple[float, float]:
    h = imgs.shape[1]
    band = max(1, int(round(h * frac)))
    luma = 0.299 * imgs[..., 0].astype(np.float64) + 0.587 * imgs[..., 1].astype(np.float64) + 0.114 * imgs[..., 2].astype(np.float64)
    return round(float(luma[:, :band, :].mean()), 3), round(float(luma[:, h - band :, :].mean()), 3)


@torch.no_grad()
def l4_pooled_vecs(extractor, imgs_u8: np.ndarray, cm_t: torch.Tensor, bm_t: torch.Tensor):
    fmaps = []
    for i in range(0, len(imgs_u8), 16):
        chunk = imgs_u8[i : i + 16]
        t = torch.from_numpy(np.ascontiguousarray(chunk)).permute(0, 3, 1, 2).float() / 255.0
        b = {
            "observation.state": torch.zeros((len(chunk), 8), dtype=torch.float32),
            "observation.images.top_cam": t,
            "observation.images.gripper_cam": t,
        }
        pp = extractor.pre(b)
        fmaps.append(extractor.policy.model.backbone(pp["observation.images.gripper_cam"])["feature_map"].float().cpu())
    fm = torch.cat(fmaps, dim=0).mean(dim=0)
    return fm[:, cm_t].mean(dim=-1), fm[:, bm_t].mean(dim=-1), fm.reshape(-1)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return round(float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()), 6)


def main():
    print("=== Stage 3b Zero-Echo Independent Second Verification (from Raw Files) ===", flush=True)

    # 1. SHA-256 manifest verification
    manifest = json.loads((STAGE3B_DIR / "stage3b_sha256_manifest.json").read_text(encoding="utf-8"))
    assert "stage3b_train_summary.json" in manifest.get("outputs", {}), "stage3b_train_summary.json missing from manifest!"
    n_sha_checked, sha_mismatches = verify_manifest_entries(manifest)
    assert len(sha_mismatches) == 0, f"Manifest SHA-256 failures: {sha_mismatches}"
    print(f"[1/6] SHA-256 manifest: {n_sha_checked}/{n_sha_checked} files verified exact match.", flush=True)

    # 2. Train/eval file disjointness
    train_files_doc = json.loads((STAGE3B_DIR / "stage3b_train_files.json").read_text(encoding="utf-8"))
    train_set = {f.replace("\\", "/") for f in train_files_doc["files"]}
    eval_set = set()
    for pname in HELD_OUT_PROBES:
        for fp in (SHADOW_DIR / pname).rglob("*"):
            if fp.is_file():
                eval_set.add(str(fp.relative_to(ROOT)).replace("\\", "/"))
    overlap = sorted(train_set & eval_set)
    forbidden_hits = [
        f for f in train_set
        if any(tok in f for tok in ("p2_cube_absent", "p2_cube_present", "p1_wb3200_", "p3_cube_present"))
    ]
    assert len(overlap) == 0, f"TRAIN/EVAL OVERLAP DETECTED: {overlap[:5]}"
    assert len(forbidden_hits) == 0, f"FORBIDDEN EVAL TOKEN IN TRAIN FILES: {forbidden_hits[:5]}"
    print(
        f"[2/6] Train/eval disjointness: PASS (n_train={len(train_set)}, n_eval={len(eval_set)}, overlap=0, forbidden_hits=0).",
        flush=True,
    )

    # 3. 0.0 frozen-weight diff verification
    base_pt = UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt"
    s3b_pt = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
    assert sha256_file(s3b_pt).startswith("76a11daaaf3debfb"), "Pinned checkpoint SHA mismatch!"
    c_base = torch.load(str(base_pt), map_location="cpu", weights_only=False)
    c_s3b = torch.load(str(s3b_pt), map_location="cpu", weights_only=False)
    assert c_base["base_checkpoint"] == c_s3b["base_checkpoint"], "base_checkpoint path mismatch!"

    frozen_diffs = {}
    changed_diffs = {}
    for k, v0 in c_base["actor_state_dict"].items():
        v1 = c_s3b["actor_state_dict"][k]
        d = float((v0.float() - v1.float()).abs().max().item())
        if k.startswith("jaw_head.") or k.startswith("jaw_net."):
            changed_diffs[k] = round(d, 6)
        else:
            frozen_diffs[k] = d
            assert d == 0.0, f"FROZEN PARAM CHANGED: {k} diff={d}"
    max_frozen_diff = max(frozen_diffs.values())
    assert max_frozen_diff == 0.0
    print(
        f"[3/6] Frozen-weight diff: PASS (arm_net + arm_head + log_std + buffers max_abs_diff = {max_frozen_diff}).",
        flush=True,
    )

    # 4. Independent recomputation of real-bench Checks 1-4 from raw .npy files
    real_rep = json.loads((STAGE3B_DIR / "stage3b_real_falsification.json").read_text(encoding="utf-8"))
    s3b_rep = real_rep["models"]["v5-s43-stage3b"]
    bboxes = real_rep["bboxes_uv"]

    pol = UnifiedRLFlexPolicy(s3b_pt)
    extractor, actor = pol.extractor, pol.actor

    sim_npz = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    _, top_pres_l, wrist_pres_l, q_pres, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, top_abs_l, wrist_abs_l, q_abs, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    n_p2 = min(len(q_pres), len(q_abs))
    st_pres = np.column_stack([q_pres[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    st_abs = np.column_stack([q_abs[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    top_pres, top_abs = np.stack(top_pres_l[:n_p2]), np.stack(top_abs_l[:n_p2])
    wrist_pres, wrist_abs = np.stack(wrist_pres_l[:n_p2]), np.stack(wrist_abs_l[:n_p2])

    sim_emp = eval_frames_detailed(
        extractor, actor,
        sim_npz["empty_table_state"][None, :],
        sim_npz["empty_table_top_cam"][None, ...],
        sim_npz["empty_table_gripper_cam"][None, ...],
    )
    real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
    real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

    # 2x2 logits
    rc, rb = real_abs["_w_center"], real_abs["_w_border"]
    sc = np.repeat(sim_emp["_w_center"], n_p2, axis=0)
    sb = np.repeat(sim_emp["_w_border"], n_p2, axis=0)
    a_bc_ref = real_abs["a_bc_jaw_mean"]
    L_rr = eval_jaw_from_contrast(actor, rc - rb, a_bc_ref)["jaw_logit_mean"]
    L_sr = eval_jaw_from_contrast(actor, sc - rb, a_bc_ref)["jaw_logit_mean"]
    L_rs = eval_jaw_from_contrast(actor, rc - sb, a_bc_ref)["jaw_logit_mean"]
    L_ss = eval_jaw_from_contrast(actor, sc - sb, a_bc_ref)["jaw_logit_mean"]
    c_main = round(0.5 * ((L_sr - L_rr) + (L_ss - L_rs)), 4)

    # Feathered swaps
    ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bboxes["cube_real_p2_emp"], 12))
    rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bboxes["cube_real_p2_emp"], 12))
    sham_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bboxes["sham_bg_emp_area"], 12))
    sham_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bboxes["sham_bg_emp_area"], 12))
    sham_move = max(abs(sham_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]), abs(sham_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]))

    # P3 present* & P1 WB=3200
    all_passes = [*P1_WB3200.values(), "p2_cube_present", "p2_cube_absent", "p3_cube_present_v3", "p3_cube_absent"]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))
    sh_res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)

    p3_maxes = {}
    for p3n in ("p3_cube_present", "p3_cube_present_v2", "p3_cube_present_v3"):
        _, tl, wl, qa, _, _ = load_pass_frames_and_states(SHADOW_DIR / p3n)
        ch, _ = pol.predict(qa, tl, wl, jaw_val=0.0, domain_flag=None, batch_size=16)
        p3_maxes[p3n] = round(float(ch[:, :, 7].mean(axis=-1).max()), 4)

    # Photometric worst corners on sim & real P2 mid frame
    mid = n_p2 // 2
    corners = [(g, d) for g in (0.80, 1.20) for d in (-400.0, +400.0)]
    sim_emp_corner_max = max(
        eval_single(
            extractor, actor, sim_npz["empty_table_state"],
            apply_linear_photometric(sim_npz["empty_table_top_cam"], gain=g, wb_delta_k=d),
            apply_linear_photometric(sim_npz["empty_table_gripper_cam"], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )
    real_emp_corner_max = max(
        eval_single(
            extractor, actor, st_abs[mid],
            apply_linear_photometric(top_abs[mid], gain=g, wb_delta_k=d),
            apply_linear_photometric(wrist_abs[mid], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )
    real_pres_corner_min = min(
        eval_single(
            extractor, actor, st_pres[mid],
            apply_linear_photometric(top_pres[mid], gain=g, wb_delta_k=d),
            apply_linear_photometric(wrist_pres[mid], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )

    assert abs(real_abs["pred_jaw_mean"] - s3b_rep["check2_heldout_wb3200"]["p2_cube_absent"]["pred_jaw_mean"]) < 1e-4
    assert abs(real_pres["pred_jaw_mean"] - s3b_rep["check2_heldout_wb3200"]["p2_cube_present"]["pred_jaw_mean"]) < 1e-4
    assert abs(c_main - s3b_rep["check1_2x2_logit_factorization"]["pre_tanh_logit_decomposition"]["center_main_effect"]) < 1e-3
    assert real_abs["pred_jaw_mean"] < 0.05
    assert real_pres["pred_jaw_mean"] >= 0.30
    assert all(v >= 0.30 for v in p3_maxes.values())
    assert sh_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"] < 0.5
    assert ins["pred_jaw_mean"] >= 0.30 and rem["pred_jaw_mean"] < 0.05
    assert sham_move < 0.02
    assert sim_emp_corner_max < 0.05 and real_emp_corner_max < 0.05 and real_pres_corner_min >= 0.30
    print(
        f"[4/6] Real WB=3200 & photometric independent recomputation: ALL PASS "
        f"(P2_abs={real_abs['pred_jaw_mean']:.4f}, P2_pres={real_pres['pred_jaw_mean']:.4f}, "
        f"2x2_center_main={c_main:+.4f}, sham_move={sham_move:.5f}).",
        flush=True,
    )

    # 5. ZERO-ECHO recomputation of orientation_parity, programmatic cube_exact_3d, pure_center_excl_emp swap,
    #    full 350-tick p3_cube_present_v3 inference, and sim Z-ladder spot-check
    center_mask, border_mask = spatial_masks_15x20()
    cm_t = torch.from_numpy(center_mask)
    bm_t = torch.from_numpy(border_mask)

    # 5a. Zero-echo orientation_parity (strip luma + layer4 cosine)
    p3a_meta = json.loads((SHADOW_DIR / "p3_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    p3a_q = np.array([s["joints_rad"] for s in p3a_meta["steps"]], dtype=np.float64)
    p3a_low = np.flatnonzero(fk_batch_mm(p3a_q)[:, 2] < 22.0)
    p3a_raw = np.stack([np.load(SHADOW_DIR / "p3_cube_absent/frames" / f"{i:04d}_wrist_raw.npy") for i in p3a_low])
    p3a_ori = np.stack([orient_usb_rgb("gripper_cam", img) for img in p3a_raw])
    p2a_raw = np.stack([np.load(f) for f in sorted((SHADOW_DIR / "p2_cube_absent/frames").glob("*_wrist_raw.npy"))])
    p2a_ori = np.stack([orient_usb_rgb("gripper_cam", img) for img in p2a_raw])

    p3_raw_luma = strip_luma(p3a_raw)
    p3_ori_luma = strip_luma(p3a_ori)
    p2_ori_luma = strip_luma(p2a_ori)
    c_p3r, b_p3r, f_p3r = l4_pooled_vecs(extractor, p3a_raw, cm_t, bm_t)
    c_p3o, b_p3o, f_p3o = l4_pooled_vecs(extractor, p3a_ori, cm_t, bm_t)
    c_p2o, b_p2o, f_p2o = l4_pooled_vecs(extractor, p2a_ori, cm_t, bm_t)
    ori_center_cos = cos_sim(c_p3o, c_p2o)
    ori_border_cos = cos_sim(b_p3o, b_p2o)
    ori_flat_cos = cos_sim(f_p3o, f_p2o)
    raw_flat_cos = cos_sim(f_p3r, f_p2o)

    parity_doc = json.loads((STAGE3B_DIR / "stage3b_parity_audit.json").read_text(encoding="utf-8"))
    rep_ori = parity_doc["orientation_parity"]["layer4_cosine_similarity"]["p3_lowZ_oriented_vs_p2_absent_oriented"]
    assert abs(ori_center_cos - rep_ori["center_cos"]) < 1e-4
    assert abs(ori_border_cos - rep_ori["border_cos"]) < 1e-4
    assert abs(ori_flat_cos - rep_ori["spatial_flat_cos"]) < 1e-4
    assert ori_center_cos > 0.99 and ori_flat_cos > raw_flat_cos + 0.20

    # 5b. Zero-echo programmatic cube_exact_3d from act_camera_optics.json + static_q_grasp_kinematics.json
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
    prog_bbox_exact = proj_exact["projected_cube_bbox_uv"]
    assert prog_bbox_exact == [64, 0, 349, 68], f"Unexpected programmatic cube_exact_3d: {prog_bbox_exact}"
    assert np.array_equal(exact_l4_mask, np.load(AUDIT_DIR / "cube_layer4_mask_15x20.npy").astype(bool))
    deeper_doc = json.loads((STAGE3B_DIR / "stage3b_deeper_offline_checks.json").read_text(encoding="utf-8"))
    assert deeper_doc["item2_saliency_and_p2_localization"]["v5-s43-stage3b"]["bboxes_uv"]["cube_exact_3d"] == prog_bbox_exact

    # 5c. Zero-echo pure_center_excl_emp pixel swap on raw P2 frames
    H, W = 480, 640
    ys_c, xs_c = np.where(center_mask)
    m_center_px = np.zeros((H, W), dtype=bool)
    m_center_px[ys_c.min() * 32 : (ys_c.max() + 1) * 32, xs_c.min() * 32 : (xs_c.max() + 1) * 32] = True
    m_emp_px = np.zeros((H, W), dtype=bool)
    bx0, by0, bx1, by1 = [0, 0, 335, 183]
    m_emp_px[by0:by1, bx0:bx1] = True
    pure_cm_mask = m_center_px & (~m_emp_px)
    w_abs_pure = wrist_abs.copy()
    w_abs_pure[:, pure_cm_mask, :] = wrist_pres[:, pure_cm_mask, :]
    w_pres_pure = wrist_pres.copy()
    w_pres_pure[:, pure_cm_mask, :] = wrist_abs[:, pure_cm_mask, :]
    pure_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, w_abs_pure)
    pure_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, w_pres_pure)
    pure_cm_move = round(max(
        abs(pure_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]),
        abs(pure_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]),
    ), 5)
    rep_pure_move = deeper_doc["item2_saliency_and_p2_localization"]["v5-s43-stage3b"]["center_mask_swaps_p2"]["pixel_center_excl_cube_emp"]["max_abs_pred_jaw_move"]
    assert abs(pure_cm_move - rep_pure_move) < 1e-4, f"pure_cm_move mismatch: {pure_cm_move} vs {rep_pure_move}"
    assert pure_cm_move < 0.02

    # 5d. Zero-echo full 350-tick p3_cube_present_v3 inference directly from raw frames
    _, top_v3, wr_v3, q_v3, tcp_v3, el_v3 = load_pass_frames_and_states(SHADOW_DIR / "p3_cube_present_v3")
    assert len(q_v3) == 350
    st_v3 = np.column_stack([q_v3, np.zeros(len(q_v3))]).astype(np.float32)
    top_v3_arr, wr_v3_arr = np.stack(top_v3), np.stack(wr_v3)
    pred_v3 = np.zeros(len(q_v3), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(q_v3), 16):
            sl = slice(i, min(i + 16, len(q_v3)))
            b = {
                "observation.state": torch.as_tensor(st_v3[sl], dtype=torch.float32),
                "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_v3_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wr_v3_arr[sl])).permute(0, 3, 1, 2).float() / 255.0,
            }
            ab, ft = extractor.forward_batch(b)
            r16, _, _ = actor.act(ft, deterministic=True)
            o = apply_residual_to_chunk(ab, r16, REPLAN, jaw_meas=0.0)
            pred_v3[sl] = o[:, :, 7].mean(dim=-1).cpu().numpy()

    tl_saved = np.load(STAGE3B_DIR / "p3_cube_present_v3_timeline_stage3b.npy")
    v3_infer_err = float(np.abs(pred_v3 - tl_saved[:, 3]).max())
    assert v3_infer_err < 1e-4, f"p3_v3 inference mismatch vs saved timeline: {v3_infer_err}"

    blind_v3 = blind_ann["p3_cube_present_v3"]
    entry_s = float(blind_v3["cube_entry_elapsed_s"])
    tcp_z_v3 = tcp_v3[:, 2]
    min_z_idx = int(np.argmin(tcp_z_v3))
    pre_mask = (np.arange(len(q_v3)) <= min_z_idx) & (tcp_z_v3 > 50.0)
    pre_fp = int((pred_v3[pre_mask] >= 0.05).sum())
    pre_n = int(pre_mask.sum())
    above05 = pred_v3 >= 0.05
    sust_idx = next((i for i in range(len(q_v3) - 2) if above05[i] and above05[i + 1] and above05[i + 2]), None)
    sust_lat_s = round(float(el_v3[sust_idx] - entry_s), 3) if sust_idx is not None else None
    hold_ge30 = round(float((pred_v3[tcp_z_v3 < 22.0] >= 0.30).mean()), 4)
    rep_v3 = deeper_doc["item3_p3_cube_present_v3_timeline"]["v5-s43-stage3b"]
    assert pre_fp == rep_v3["pre_entry_descent_z_gt50mm"]["n_fp_ge_005"]
    assert sust_idx == rep_v3["first_sustained_close_ge_005_3ticks"]["tick"]
    assert abs(hold_ge30 - rep_v3["grasp_hold_z_lt22mm"]["frac_ge_030"]) < 1e-4

    # 5e. Zero-echo sim Z-ladder spot-check from raw sim_zladder_frames.npz
    rc_doc = json.loads((STAGE3B_DIR / "stage3b_root_cause_and_localization.json").read_text(encoding="utf-8"))
    zl_npz = np.load(STAGE3B_DIR / "sim_traces/zladder/sim_zladder_frames.npz")
    with torch.no_grad():
        st_z = zl_npz["state"].copy()
        st_z[:, 7] = 0.0
        bz = {
            "observation.state": torch.as_tensor(st_z, dtype=torch.float32),
            "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(zl_npz["top_cam"])).permute(0, 3, 1, 2).float() / 255.0,
            "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(zl_npz["gripper_cam"])).permute(0, 3, 1, 2).float() / 255.0,
        }
        ab_z, ft_z = extractor.forward_batch(bz)
        r16_z, _, _ = actor.act(ft_z, deterministic=True)
        out_z = apply_residual_to_chunk(ab_z, r16_z, REPLAN, jaw_meas=0.0)
        pred_z = out_z[:, :, 7].mean(dim=-1).cpu().numpy()
    rep_zl = rc_doc["part_a_sim_zladder"]["v5-s43-stage3b"]
    zl_max_err = max(abs(float(pred_z[i]) - rep_zl[i]["pred_jaw"]) for i in range(len(pred_z)))
    assert zl_max_err < 1e-3, f"Z-ladder pred_jaw mismatch: {zl_max_err}"

    print(
        f"[5/6] Zero-echo deeper checks: ALL RECOMPUTED & MATCHED "
        f"(ori_flat_cos={ori_flat_cos}, cube_exact_3d={prog_bbox_exact}, pure_cm_move={pure_cm_move:.5f}, "
        f"p3_v3_err={v3_infer_err:.2e}, zladder_err={zl_max_err:.2e}).",
        flush=True,
    )
    del pol
    torch.cuda.empty_cache()

    # 6. Independent recomputation of sim traces: fixed cl100, 30-pose Gate (a), 120 Hz impulse, bifurcation, paired Gate (a)
    sim_rep = json.loads((STAGE3B_DIR / "stage3b_sim_nonregression.json").read_text(encoding="utf-8"))
    cl100_doc = json.loads((STAGE3B_DIR / "stage3b_cl100_fixed.json").read_text(encoding="utf-8"))

    cl_tr = np.load(STAGE3B_DIR / "sim_traces/gate_b/empty_table_100tick_cl.npy")
    cl_v5 = np.load(STAGE3B_DIR / "sim_traces/gate_b/empty_table_100tick_cl_v5final.npy")
    cl_pos = np.load(STAGE3B_DIR / "sim_traces/gate_b/cube_present_100tick_cl_posctrl.npy")
    assert cl_tr.shape == (100, 4), f"cl100 stage3b shape != (100,4): {cl_tr.shape}"
    assert cl_v5.shape == (100, 4), f"cl100 v5final shape != (100,4): {cl_v5.shape}"
    assert cl_pos.shape == (100, 4), f"cl100 posctrl shape != (100,4): {cl_pos.shape}"

    cl_max_cmd = float(cl_tr[:, 1].max())
    cl_max_meas = float(cl_tr[:, 2].max())
    cl_min_z = float(cl_tr[:, 3].min())
    v5_max_cmd = float(cl_v5[:, 1].max())
    v5_max_meas = float(cl_v5[:, 2].max())
    v5_min_z = float(cl_v5[:, 3].min())
    pos_max_cmd = float(cl_pos[:, 1].max())
    pos_max_meas = float(cl_pos[:, 2].max())
    pos_min_z = float(cl_pos[:, 3].min())

    assert cl_min_z < 35.0 and v5_min_z < 35.0 and pos_min_z < 35.0
    assert pos_max_cmd >= 0.30 and pos_max_meas >= 0.30
    assert abs(cl_max_cmd - cl100_doc["cl100_empty_v5_s43_stage3b"]["max_jaw_cmd"]) < 1e-3
    assert abs(cl_max_meas - cl100_doc["cl100_empty_v5_s43_stage3b"]["max_jaw_meas"]) < 1e-3
    assert abs(cl_max_cmd - sim_rep["strengthened_gate_b"]["closed_loop_100tick_empty"]["max_jaw_cmd"]) < 1e-3
    cl100_empty_passed = bool(cl_tr.shape[0] == 100 and cl_min_z < 35.0 and cl_max_cmd < 0.05 and cl_max_meas < 0.05)
    assert cl100_empty_passed == bool(cl100_doc["cl100_empty_v5_s43_stage3b"]["pass_empty_lt_005"])
    assert cl100_empty_passed == bool(sim_rep["strengthened_gate_b"]["closed_loop_100tick_empty"]["pass_max_lt_005"])

    # 30-pose Gate (a) & Def A impulse
    h_pass, f_pass, geom_mm = 0, 0, 0
    imp_dom_list = []
    n_bilat = 0
    max_sub_parity_err = 0.0
    for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
        for idx in range(n_poses):
            tr_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}.npy"
            sub_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}_substep_forces.npy"
            assert tr_p.exists() and sub_p.exists()
            sc = score_raw_trace(tr_p)
            geom_mm += int(sc["geom_flag_mismatch_ticks"])
            both_before_lift = (
                sc.get("first_both_fingers_force_tick") is not None
                and sc.get("first_lift_20mm_tick") is not None
                and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
            )
            passed = bool(sc["close_follows_entry"] and both_before_lift and sc["settled_1s_in_bowl"] and sc["geom_flag_mismatch_ticks"] == 0)
            if split == "10heldout":
                h_pass += int(passed)
            else:
                f_pass += int(passed)

            tr = np.load(tr_p)
            sub_f = np.load(sub_p)
            sub_norms = np.linalg.norm(sub_f, axis=-1)
            max_sub_parity_err = max(
                max_sub_parity_err,
                float(np.abs(tr[:, 3] - sub_norms[:, 0, :].max(axis=-1)).max()),
                float(np.abs(tr[:, 4] - sub_norms[:, 1, :].max(axis=-1)).max()),
            )
            f_max = np.maximum(tr[:, 3], tr[:, 4])
            spike_ticks = np.flatnonzero(f_max > 30.0)
            if len(spike_ticks) > 0:
                t_pk = int(spike_ticks[np.argmax(f_max[spike_ticks])])
                dom_idx = 1 if tr[t_pk, 4] >= tr[t_pk, 3] else 0
                imp_dom_list.append(float(sub_norms[spike_ticks, dom_idx, :].sum() * DT_SUB))
                if any(tr[t, 3] >= 5.0 and tr[t, 4] >= 5.0 for t in spike_ticks):
                    n_bilat += 1

    assert geom_mm == 0 and max_sub_parity_err < 1e-4
    assert h_pass == sim_rep["gate_a_summary"]["heldout_10_pass"]
    assert f_pass == sim_rep["gate_a_summary"]["fresh_20_pass"]
    med_imp = round(float(np.median(imp_dom_list)), 4) if imp_dom_list else 0.0
    max_imp = round(float(np.max(imp_dom_list)), 4) if imp_dom_list else 0.0
    assert abs(med_imp - sim_rep["def_a_gt30N_impulse"]["def_a_impulse_dom_median_Ns"]) < 1e-3

    # Closed-loop PhysX bifurcation bracket from raw 60-tick traces
    bif_doc = json.loads((STAGE3B_DIR / "stage3b_closedloop_bifurcation.json").read_text(encoding="utf-8"))
    bif_unlatched, bif_latched = [], []
    for row in bif_doc["rollouts"]:
        btr = np.load(ROOT / row["trace_path"])
        assert btr.shape == (60, 2)
        latched = bool(float(btr[-1, 0]) > 0.20 or float(btr[-1, 1]) > 0.25)
        assert latched == bool(row["self_latched"])
        (bif_latched if latched else bif_unlatched).append(float(row["j_pert"]))
    assert max(bif_unlatched) <= 0.10515 <= min(bif_latched)

    # Interleaved paired Gate (a) & 120 Hz contact forensics
    paired_doc = json.loads((STAGE3B_DIR / "stage3b_interleaved_paired_gate_a.json").read_text(encoding="utf-8"))
    paired_recomp = {}
    for mname in ("v5-s43-stage3b", "v5-s43-final"):
        m_pass_vec, m_def_a_vals, m_def_b_vals = [], [], []
        m_geom_mm, m_true_bilat_clamp = 0, 0
        m_max_par_err = 0.0
        for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
            for idx in range(n_poses):
                tr_p = STAGE3B_DIR / "sim_traces_paired" / mname / split / f"pose-{idx:02d}.npy"
                sub_p = STAGE3B_DIR / "sim_traces_paired" / mname / split / f"pose-{idx:02d}_substep_forces.npy"
                sc = score_raw_trace(tr_p)
                m_geom_mm += int(sc["geom_flag_mismatch_ticks"])
                both_bl = (
                    sc.get("first_both_fingers_force_tick") is not None
                    and sc.get("first_lift_20mm_tick") is not None
                    and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
                )
                m_pass_vec.append(bool(sc["close_follows_entry"] and both_bl and sc["settled_1s_in_bowl"] and sc["geom_flag_mismatch_ticks"] == 0))
                tr = np.load(tr_p)
                sub_f = np.load(sub_p)
                sub_norms = np.linalg.norm(sub_f, axis=-1)
                m_max_par_err = max(
                    m_max_par_err,
                    float(np.abs(tr[:, 3] - sub_norms[:, 0, :].max(axis=-1)).max()),
                    float(np.abs(tr[:, 4] - sub_norms[:, 1, :].max(axis=-1)).max()),
                )
                fL_s = sub_norms[:, 0, :].max(axis=-1)
                fR_s = sub_norms[:, 1, :].max(axis=-1)
                f_m = np.maximum(fL_s, fR_s)
                sp_t = np.flatnonzero(f_m > 30.0)
                if len(sp_t) > 0:
                    t_pk = int(sp_t[np.argmax(f_m[sp_t])])
                    dom_i = 1 if fR_s[t_pk] >= fL_s[t_pk] else 0
                    m_def_a_vals.append(float(sub_norms[sp_t, dom_i, :].sum() * DT_SUB))
                    dom_gt30 = sub_norms[:, dom_i, :] > 30.0
                    m_def_b_vals.append(float(sub_norms[:, dom_i, :][dom_gt30].sum() * DT_SUB))
                    clamp_hit = False
                    for t in sp_t:
                        for k in range(4):
                            nL, nR = float(sub_norms[t, 0, k]), float(sub_norms[t, 1, k])
                            if nL >= 5.0 and nR >= 5.0:
                                vL, vR = sub_f[t, 0, k], sub_f[t, 1, k]
                                fzL, fzR = abs(float(vL[2])) / nL, abs(float(vR[2])) / nR
                                cos3d = float(np.dot(vL, vR) / (nL * nR))
                                if fzL < 0.85 and fzR < 0.85 and cos3d < -0.3:
                                    clamp_hit = True
                    m_true_bilat_clamp += int(clamp_hit)
        assert m_geom_mm == 0 and m_max_par_err < 1e-4
        rep_m = paired_doc["models"][mname]
        assert sum(m_pass_vec) == rep_m["combined_30"]["strict_gate_a_pass"]
        assert len(m_def_a_vals) == rep_m["contact_forensics_120hz"]["n_gt30N_spike_trials"]
        assert m_true_bilat_clamp == rep_m["contact_forensics_120hz"]["n_true_bilateral_jaw_clamping"]
        assert abs(round(float(np.median(m_def_a_vals)), 4) - rep_m["contact_forensics_120hz"]["def_a_impulse_dom_median_Ns"]) < 1e-3
        assert abs(round(float(np.median(m_def_b_vals)), 4) - rep_m["contact_forensics_120hz"]["def_b_impulse_dom_median_Ns"]) < 1e-3
        paired_recomp[mname] = {
            "pass_30": int(sum(m_pass_vec)),
            "geom_mismatch": int(m_geom_mm),
            "gt30N_spikes": int(len(m_def_a_vals)),
            "true_bilateral_clamping": int(m_true_bilat_clamp),
            "def_a_med_Ns": round(float(np.median(m_def_a_vals)), 4) if m_def_a_vals else 0.0,
            "def_b_med_Ns": round(float(np.median(m_def_b_vals)), 4) if m_def_b_vals else 0.0,
            "max_parity_err_N": round(m_max_par_err, 6),
        }

    print(
        f"[6/6] Sim traces independent recomputation: INTEGRITY VERIFIED "
        f"(cl100_shape={cl_tr.shape}, cl100_min_z={cl_min_z:.2f}mm, cl100_max_cmd={cl_max_cmd:.4f}, "
        f"cl100_max_meas={cl_max_meas:.4f}, cl100_empty_PASS={cl100_empty_passed}, "
        f"posctrl_max_cmd={pos_max_cmd:.4f}, Gate_a={h_pass+f_pass}/30, "
        f"paired={paired_recomp['v5-s43-stage3b']['pass_30']}/30 vs {paired_recomp['v5-s43-final']['pass_30']}/30).",
        flush=True,
    )

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "zero_echo_raw_recomputation": True,
        "verification_integrity_passed": True,
        "gate_b_cl100_empty_passed": cl100_empty_passed,
        "all_deployment_gates_passed": bool(cl100_empty_passed),
        "sha256_manifest_files_verified": int(n_sha_checked),
        "train_eval_disjointness": {
            "n_train_files": len(train_set),
            "n_eval_files": len(eval_set),
            "overlap_count": 0,
            "forbidden_hits": 0,
        },
        "frozen_weights_max_abs_diff": float(max_frozen_diff),
        "changed_jaw_weights_max_abs_diff": changed_diffs,
        "recomputed_real_metrics": {
            "2x2_logits": {"rr": L_rr, "sr": L_sr, "rs": L_rs, "ss": L_ss, "center_main": c_main},
            "p2_cube_absent": real_abs["pred_jaw_mean"],
            "p2_cube_present": real_pres["pred_jaw_mean"],
            "p3_cube_present_max": p3_maxes,
            "p1_gain_t10": sh_res["probe1"]["mean_directional_gain_t10"],
            "p1_sign_agreement": sh_res["probe1"]["sign_agreement"],
            "p1_frozen_null_mm": sh_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"],
            "feathered_cube_insert_pred_jaw": ins["pred_jaw_mean"],
            "feathered_cube_remove_pred_jaw": rem["pred_jaw_mean"],
            "feathered_sham_max_move": round(sham_move, 5),
            "sim_photo_corners_empty_max": round(sim_emp_corner_max, 4),
            "real_photo_corners_empty_max": round(real_emp_corner_max, 4),
            "real_photo_corners_pres_min": round(real_pres_corner_min, 4),
        },
        "recomputed_zero_echo_deeper": {
            "orientation_parity": {
                "p3_raw_top_bot_luma": list(p3_raw_luma),
                "p3_ori_top_bot_luma": list(p3_ori_luma),
                "p2_ori_top_bot_luma": list(p2_ori_luma),
                "p3_ori_vs_p2_ori_center_cos": ori_center_cos,
                "p3_ori_vs_p2_ori_border_cos": ori_border_cos,
                "p3_ori_vs_p2_ori_spatial_flat_cos": ori_flat_cos,
                "p3_raw_vs_p2_ori_spatial_flat_cos": raw_flat_cos,
            },
            "programmatic_cube_exact_3d_uv": prog_bbox_exact,
            "p2_pure_center_excl_emp_max_move": pure_cm_move,
            "p3_cube_present_v3_timeline": {
                "n_ticks": len(q_v3),
                "max_abs_err_vs_saved_npy": round(v3_infer_err, 6),
                "pre_entry_descent_fp": pre_fp,
                "pre_entry_descent_n": pre_n,
                "first_sustained_close_tick": sust_idx,
                "first_sustained_close_latency_s": sust_lat_s,
                "grasp_hold_z_lt22_ge030": hold_ge30,
            },
            "sim_zladder_max_pred_jaw_err": round(zl_max_err, 6),
            "closedloop_bifurcation_bracket": [max(bif_unlatched), min(bif_latched)],
        },
        "recomputed_sim_metrics": {
            "cl100_empty_v5_s43_stage3b": {
                "shape": list(cl_tr.shape),
                "min_tcp_z_mm": round(cl_min_z, 2),
                "max_jaw_cmd": round(cl_max_cmd, 4),
                "max_jaw_meas": round(cl_max_meas, 4),
                "pass_empty_lt_005": cl100_empty_passed,
            },
            "cl100_empty_v5_s43_final": {
                "shape": list(cl_v5.shape),
                "min_tcp_z_mm": round(v5_min_z, 2),
                "max_jaw_cmd": round(v5_max_cmd, 4),
                "max_jaw_meas": round(v5_max_meas, 4),
                "pass_empty_lt_005": bool(v5_max_cmd < 0.05 and v5_max_meas < 0.05),
            },
            "cl100_posctrl_v5_s43_stage3b": {
                "shape": list(cl_pos.shape),
                "min_tcp_z_mm": round(pos_min_z, 2),
                "max_jaw_cmd": round(pos_max_cmd, 4),
                "max_jaw_meas": round(pos_max_meas, 4),
                "pass_ge_030": bool(pos_max_cmd >= 0.30 and pos_max_meas >= 0.30),
            },
            "gate_a_heldout_10": int(h_pass),
            "gate_a_fresh_20": int(f_pass),
            "gate_a_combined_30": int(h_pass + f_pass),
            "geom_flag_mismatch_ticks": int(geom_mm),
            "gt30N_spike_trials": int(len(imp_dom_list)),
            "gt30N_bilateral_ge5N": int(n_bilat),
            "def_a_impulse_dom_median_Ns": med_imp,
            "def_a_impulse_dom_max_Ns": max_imp,
            "trace_vs_substep_max_err_N": round(max_sub_parity_err, 6),
            "interleaved_paired_gate_a": paired_recomp,
        },
    }
    out_path = STAGE3B_DIR / "stage3b_independent_verification.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nZERO-ECHO INDEPENDENT VERIFICATION COMPLETED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
