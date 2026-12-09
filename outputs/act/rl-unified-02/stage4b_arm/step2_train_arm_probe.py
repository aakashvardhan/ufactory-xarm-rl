"""Stage 4b Step 2 — Minimal-Scope Frozen-Backbone Arm Adaptation Probe.

Adapts ONLY the Stage3cResidualActor arm branch (arm_net, arm_head, bounded arm_scale=0.25 rad)
on the frozen r18pt-30k (8f57ba37379fe85d...) backbone while preserving EXACT 0.0 diff on:
  - r18pt-30k ACT backbone weights
  - Stage 3c verified jaw gate (jaw_vis_net, jaw_vis_head, z_thresh_mm, log_z_slope, jaw residual_scale)

Training data (strictly 0 file overlap with p1_wb3200_*, p2_*, p3_*, stage4_live/*):
  - 8 existing train-only real episodes (studio-jaw-pilot-01/episode + qualification-e2e-01/episode-02..08),
    temporally aligned to sim descent cadence (stride=22) + sensor-linear +/-20% x +/-400 K photometric augs.
  - 63 ds-sim-trimmed sim episodes (distilling v5-s43-stage3c's proven sim arm residual) + photometric augs.

Reports 4-fold trajectory-grouped CV metrics and trains the full probe checkpoint.
Strictly offline: zero hardware commands; never modifies stage3b/, stage3c/, or stage4_live/.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE4B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE4B_DIR.parent
STAGE3C_DIR = UNIFIED_DIR / "stage3c"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

for p in (ROOT, UNIFIED_DIR, STAGE3C_DIR, AUDIT_DIR, SHADOW_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act_rl_unified import ARM_FEAT_DIM, ARM_IDXS, REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm
from audit_v2_gate_b_linear_photometric import bradford_wb_matrix_linrgb
from stage3c_model import (
    Stage3cExtractor,
    Stage3cResidualActor,
    load_stage3c_actor,
    save_stage3c_checkpoint,
)

PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
DS_COTRAIN_JSON = ROOT / "outputs/act/cotrain-gate-01/ds-cotrain/act-dataset.json"
DS_SIM_TRIMMED_JSON = ROOT / "outputs/act/cotrain-gate-02/ds-sim-trimmed/act-dataset.json"

FORBIDDEN_EVAL_TOKENS = (
    "p1_wb3200_",
    "p2_cube_absent",
    "p2_cube_present",
    "p3_cube_present",
    "p3_cube_absent",
    "stage4_live",
    "episode-09",
    "episode-10",
)

REAL_PHOTO_AUGS = [
    (1.00, 0.0),
    (0.80, -400.0),
    (0.80, +400.0),
    (1.20, -400.0),
    (1.20, +400.0),
]

SIM_PHOTO_AUGS = [
    (1.00, 0.0),
    (0.80, -400.0),
    (1.20, +400.0),
]

REAL_STRIDE = 22
ARM_SCALE_RAD = 0.25


def assert_not_eval_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    for tok in FORBIDDEN_EVAL_TOKENS:
        if tok in s:
            raise RuntimeError(f"DATA LEAKAGE BLOCKED: attempted to load eval path {s}")
    return str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else s


def apply_linear_photometric_gpu(t_chw: torch.Tensor, gain: float, wb_delta_k: float, base_k: float = 3200.0) -> torch.Tensor:
    if abs(gain - 1.0) < 1e-9 and abs(wb_delta_k) < 1e-9:
        return t_chw
    lin = torch.where(t_chw <= 0.04045, t_chw / 12.92, ((t_chw + 0.055) / 1.055).pow(2.4))
    M = torch.as_tensor(bradford_wb_matrix_linrgb(base_k, base_k + wb_delta_k), dtype=t_chw.dtype, device=t_chw.device) * float(gain)
    lin = torch.einsum("ij,bjhw->bihw", M, lin).clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.pow(1.0 / 2.4) - 0.055)
    return torch.round(srgb.clamp(0.0, 1.0) * 255.0) / 255.0


@torch.no_grad()
def extract_batch_with_augs(
    extractor: Stage3cExtractor,
    ref_actor: Stage3cResidualActor,
    states8: np.ndarray,
    top_u8: np.ndarray,
    wri_u8: np.ndarray,
    augs: list[tuple[float, float]],
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (arm_feat[N*A, 3672], a_bc_arm[N*A, 10, 7], ref_res14[N*A, 14]) for all augs."""
    device = extractor.device_str
    n = len(states8)
    feats_out, abc_out, ref_out = [], [], []
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        st_t = torch.as_tensor(states8[sl], dtype=torch.float32, device=device)
        t_base = torch.from_numpy(np.ascontiguousarray(top_u8[sl])).to(device=device).permute(0, 3, 1, 2).float() / 255.0
        w_base = torch.from_numpy(np.ascontiguousarray(wri_u8[sl])).to(device=device).permute(0, 3, 1, 2).float() / 255.0
        for g, dk in augs:
            t_img = apply_linear_photometric_gpu(t_base, g, dk)
            w_img = apply_linear_photometric_gpu(w_base, g, dk)
            batch = {
                "observation.state": st_t,
                "observation.images.top_cam": t_img,
                "observation.images.gripper_cam": w_img,
            }
            a_bc, feat3c = extractor.forward_batch(batch)
            res16, _, _ = ref_actor.act(feat3c, deterministic=True)
            feats_out.append(feat3c[:, :ARM_FEAT_DIM].cpu().numpy().astype(np.float32))
            abc_out.append(a_bc[:, :, :7].cpu().numpy().astype(np.float32))
            ref_out.append(res16[:, ARM_IDXS].cpu().numpy().astype(np.float32))
    return (
        np.concatenate(feats_out, axis=0),
        np.concatenate(abc_out, axis=0),
        np.concatenate(ref_out, axis=0),
    )


def build_feature_cache(extractor: Stage3cExtractor, ref_actor: Stage3cResidualActor) -> tuple[dict, list[str]]:
    """Build strictly disjoint real + sim feature dataset from raw primary files."""
    used_files: set[str] = set()

    ds_co = json.loads(DS_COTRAIN_JSON.read_text(encoding="utf-8"))
    used_files.add(assert_not_eval_path(DS_COTRAIN_JSON))
    real_eps = [e for e in ds_co["episodes"] if e["source"] == "real"]

    ds_sim = json.loads(DS_SIM_TRIMMED_JSON.read_text(encoding="utf-8"))
    used_files.add(assert_not_eval_path(DS_SIM_TRIMMED_JSON))
    sim_eps = ds_sim["episodes"]

    all_X, all_abc0, all_abc9, all_tgt0, all_tgt9, all_is_real, all_ep_id, all_q0 = [], [], [], [], [], [], [], []

    print(f"Extracting 8 train-only real episodes (stride={REAL_STRIDE}, {len(REAL_PHOTO_AUGS)} photo augs)...", flush=True)
    for ep_idx, e in enumerate(real_eps):
        ep_dir = Path(e["path"])
        sp = ep_dir / "samples.npz"
        used_files.add(assert_not_eval_path(sp))
        s = np.load(sp, allow_pickle=False)
        st = s["state"].astype(np.float32)
        fk = fk_batch_mm(st[:, :7].astype(np.float64))
        z = fk[:, 2]
        jaw = st[:, 7]

        i_desc = int(np.flatnonzero(z < 155.0)[0])
        i_close = int(np.flatnonzero(jaw > 0.2)[0])
        i_open = int(i_close + np.flatnonzero(jaw[i_close:] < 0.1)[0])
        start_i = max(0, i_desc - 20)
        end_i = min(len(st) - 1, i_open + 100)

        # Sample hover + active descent/grasp/lift/place at REAL_STRIDE
        # Include 5 extra hover frames before descent so hover anti-aliasing is well-covered
        hover_idxs = [max(0, i_desc - k) for k in (60, 40, 20, 10, 0)]
        active_idxs = list(range(start_i, end_i - REAL_STRIDE, REAL_STRIDE))
        idxs = sorted(set(hover_idxs + active_idxs))

        states8 = st[idxs].copy()
        # Target t=0 is q[t + REAL_STRIDE] (smooth 1st step), t=9 is q[min(end_i, t + 10*REAL_STRIDE)]
        # For static hover frames before i_desc, target starts descending from i_desc
        tgt0_list, tgt9_list = [], []
        for idx in idxs:
            base_t = max(idx, i_desc) if idx < i_desc else idx
            t0 = min(end_i, base_t + REAL_STRIDE)
            t9 = min(end_i, base_t + 10 * REAL_STRIDE)
            tgt0_list.append(st[t0, :7])
            tgt9_list.append(st[t9, :7])
        tgt0 = np.asarray(tgt0_list, dtype=np.float32)
        tgt9 = np.asarray(tgt9_list, dtype=np.float32)

        tops, wris = [], []
        for idx in idxs:
            tp = ep_dir / "top_cam" / f"{idx:06d}.npy"
            wp = ep_dir / "gripper_cam" / f"{idx:06d}.npy"
            used_files.add(assert_not_eval_path(tp))
            used_files.add(assert_not_eval_path(wp))
            tops.append(np.load(tp, allow_pickle=False))
            wris.append(np.load(wp, allow_pickle=False))
        top_u8 = np.stack(tops, axis=0)
        wri_u8 = np.stack(wris, axis=0)

        X, abc, _ = extract_batch_with_augs(extractor, ref_actor, states8, top_u8, wri_u8, REAL_PHOTO_AUGS)
        n_aug = len(REAL_PHOTO_AUGS)
        # extract_batch_with_augs interleaves per batch; repeat matches exact order?
        # Wait: let's make sure ordering is exact! In extract_batch_with_augs, for each batch sl, it loops augs.
        # So we replicate tgt0/tgt9/q0 with the exact same chunked loop!
        rep_tgt0, rep_tgt9, rep_q0 = [], [], []
        bs = 24
        for start in range(0, len(idxs), bs):
            sl = slice(start, min(start + bs, len(idxs)))
            for _ in range(n_aug):
                rep_tgt0.append(tgt0[sl])
                rep_tgt9.append(tgt9[sl])
                rep_q0.append(states8[sl, :7])
        rep_tgt0 = np.concatenate(rep_tgt0, axis=0)
        rep_tgt9 = np.concatenate(rep_tgt9, axis=0)
        rep_q0 = np.concatenate(rep_q0, axis=0)

        all_X.append(X)
        all_abc0.append(abc[:, 0, :])
        all_abc9.append(abc[:, 9, :])
        all_tgt0.append(rep_tgt0)
        all_tgt9.append(rep_tgt9)
        all_q0.append(rep_q0)
        all_is_real.append(np.ones(len(X), dtype=np.bool_))
        all_ep_id.append(np.full(len(X), ep_idx, dtype=np.int32))
        print(f"  real ep {ep_idx}: {ep_dir.parent.name}/{ep_dir.name} -> {len(idxs)} base frames x {n_aug} = {len(X)}", flush=True)

    print(f"Extracting 63 ds-sim-trimmed episodes ({len(SIM_PHOTO_AUGS)} photo augs, distilling v5-s43-stage3c)...", flush=True)
    for sim_i, e in enumerate(sim_eps):
        ep_dir = Path(e["path"])
        sp = ep_dir / "samples.npz"
        used_files.add(assert_not_eval_path(sp))
        s = np.load(sp, allow_pickle=False)
        stop = int(e["export_stop_raw_frame"])
        st = s["state"][:stop].astype(np.float32)

        # Dense on hover+descent (0..22 step 2) + every 5th frame thereafter
        idxs = sorted(set(list(range(0, min(22, stop - 1), 2)) + list(range(22, stop - 1, 5))))
        states8 = st[idxs].copy()
        tops, wris = [], []
        for idx in idxs:
            tp = ep_dir / "top_cam" / f"{idx:06d}.png"
            wp = ep_dir / "gripper_cam" / f"{idx:06d}.png"
            used_files.add(assert_not_eval_path(tp))
            used_files.add(assert_not_eval_path(wp))
            tops.append(np.asarray(Image.open(tp).convert("RGB"), dtype=np.uint8))
            wris.append(np.asarray(Image.open(wp).convert("RGB"), dtype=np.uint8))
        top_u8 = np.stack(tops, axis=0)
        wri_u8 = np.stack(wris, axis=0)

        X, abc, ref_res14 = extract_batch_with_augs(extractor, ref_actor, states8, top_u8, wri_u8, SIM_PHOTO_AUGS)
        # For sim frames, target is exact v5-s43-stage3c action (a_bc + ref_res14) so sim performance is preserved!
        sim_tgt0 = abc[:, 0, :] + ref_res14[:, :7]
        sim_tgt9 = abc[:, 9, :] + ref_res14[:, 7:]
        rep_q0 = []
        bs = 24
        for start in range(0, len(idxs), bs):
            sl = slice(start, min(start + bs, len(idxs)))
            for _ in range(len(SIM_PHOTO_AUGS)):
                rep_q0.append(states8[sl, :7])
        rep_q0 = np.concatenate(rep_q0, axis=0)

        all_X.append(X)
        all_abc0.append(abc[:, 0, :])
        all_abc9.append(abc[:, 9, :])
        all_tgt0.append(sim_tgt0)
        all_tgt9.append(sim_tgt9)
        all_q0.append(rep_q0)
        all_is_real.append(np.zeros(len(X), dtype=np.bool_))
        all_ep_id.append(np.full(len(X), 100 + sim_i, dtype=np.int32))
        if (sim_i + 1) % 21 == 0:
            print(f"  sim {sim_i + 1}/63 done...", flush=True)

    data = {
        "X": np.concatenate(all_X, axis=0),
        "abc0": np.concatenate(all_abc0, axis=0),
        "abc9": np.concatenate(all_abc9, axis=0),
        "tgt0": np.concatenate(all_tgt0, axis=0),
        "tgt9": np.concatenate(all_tgt9, axis=0),
        "q0": np.concatenate(all_q0, axis=0),
        "is_real": np.concatenate(all_is_real, axis=0),
        "ep_id": np.concatenate(all_ep_id, axis=0),
    }
    return data, sorted(used_files)


def make_adapted_actor(ref_actor: Stage3cResidualActor, arm_scale: float = ARM_SCALE_RAD) -> Stage3cResidualActor:
    actor = copy.deepcopy(ref_actor)
    # Increase bounded arm residual scale only; preserve jaw scale (indices 7, 15) identically
    new_scale = actor.residual_scale.clone()
    for i in ARM_IDXS:
        new_scale[i] = float(arm_scale)
    actor.residual_scale.copy_(new_scale)

    # Freeze EVERYTHING except arm_net and arm_head
    for p in actor.parameters():
        p.requires_grad_(False)
    for p in actor.arm_net.parameters():
        p.requires_grad_(True)
    for p in actor.arm_head.parameters():
        p.requires_grad_(True)
    return actor


def train_arm_branch(
    ref_actor: Stage3cResidualActor,
    X_tr: np.ndarray,
    res_tgt_tr: np.ndarray,
    is_real_tr: np.ndarray,
    device: str = "cuda",
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    real_weight: float = 2.0,
    seed: int = 42,
) -> Stage3cResidualActor:
    torch.manual_seed(seed)
    np.random.seed(seed)
    actor = make_adapted_actor(ref_actor, arm_scale=ARM_SCALE_RAD).to(device)
    actor.train()

    X_t = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    Y_t = torch.as_tensor(res_tgt_tr, dtype=torch.float32, device=device)
    W_t = torch.where(
        torch.as_tensor(is_real_tr, dtype=torch.bool, device=device),
        torch.tensor(real_weight, dtype=torch.float32, device=device),
        torch.tensor(1.0, dtype=torch.float32, device=device),
    ).unsqueeze(-1)

    scale_arm = actor.residual_scale[ARM_IDXS].to(device)  # (14,)
    opt = torch.optim.AdamW(
        list(actor.arm_net.parameters()) + list(actor.arm_head.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n = len(X_tr)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            arm14 = actor.arm_head(actor.arm_net(X_t[idx]))
            pred = scale_arm * torch.tanh(arm14)
            loss = (W_t[idx] * F.smooth_l1_loss(pred, Y_t[idx], beta=0.02, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt.step()
        sched.step()

    actor.eval()
    return actor


@torch.no_grad()
def eval_split(actor: Stage3cResidualActor, data: dict, mask: np.ndarray, device: str = "cuda") -> dict:
    X_t = torch.as_tensor(data["X"][mask], dtype=torch.float32, device=device)
    scale_arm = actor.residual_scale[ARM_IDXS].to(device)
    preds = []
    for s in range(0, len(X_t), 512):
        arm14 = actor.arm_head(actor.arm_net(X_t[s : s + 512]))
        preds.append((scale_arm * torch.tanh(arm14)).cpu().numpy())
    pred = np.concatenate(preds, axis=0)

    q_pred0 = data["abc0"][mask] + pred[:, :7]
    q_pred9 = data["abc9"][mask] + pred[:, 7:]
    q_tgt0 = data["tgt0"][mask]
    q_tgt9 = data["tgt9"][mask]

    fk_p0 = fk_batch_mm(q_pred0)
    fk_t0 = fk_batch_mm(q_tgt0)
    fk_p9 = fk_batch_mm(q_pred9)
    fk_t9 = fk_batch_mm(q_tgt9)

    is_r = data["is_real"][mask]
    res = {}
    for name, sub in (("real", is_r), ("sim", ~is_r)):
        if not np.any(sub):
            continue
        err0_xyz = np.linalg.norm(fk_p0[sub] - fk_t0[sub], axis=1)
        err0_z = np.abs(fk_p0[sub, 2] - fk_t0[sub, 2])
        err9_xy = np.linalg.norm(fk_p9[sub, :2] - fk_t9[sub, :2], axis=1)
        err9_xyz = np.linalg.norm(fk_p9[sub] - fk_t9[sub], axis=1)
        res[name] = {
            "n": int(sub.sum()),
            "t0_xyz_mae_mm": round(float(err0_xyz.mean()), 2),
            "t0_z_mae_mm": round(float(err0_z.mean()), 2),
            "t9_xy_mae_mm": round(float(err9_xy.mean()), 2),
            "t9_xyz_mae_mm": round(float(err9_xyz.mean()), 2),
            "max_abs_res_rad": round(float(np.max(np.abs(pred[sub]))), 4),
        }
    return res


def assert_exact_jaw_gate_parity(ref_actor: Stage3cResidualActor, new_actor: Stage3cResidualActor) -> dict:
    jaw_keys = [
        k for k in ref_actor.state_dict().keys()
        if any(tok in k for tok in ("jaw_vis", "z_thresh", "log_z_slope", "log_std", "std0"))
    ]
    max_diff = 0.0
    for k in jaw_keys:
        d = float(torch.max(torch.abs(ref_actor.state_dict()[k].cpu() - new_actor.state_dict()[k].cpu())).item())
        max_diff = max(max_diff, d)
        assert d == 0.0, f"Jaw/std parameter {k} modified! diff={d}"
    for j_idx in (7, 15):
        d = abs(float(ref_actor.residual_scale[j_idx].item()) - float(new_actor.residual_scale[j_idx].item()))
        assert d == 0.0, f"Jaw residual_scale[{j_idx}] modified! diff={d}"
    return {"checked_keys": jaw_keys, "max_abs_diff": max_diff}


def main():
    STAGE4B_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    extractor, ref_actor, ckpt_meta = load_stage3c_actor(PINNED_STAGE3C_CKPT, device="cuda")

    data, used_files = build_feature_cache(extractor, ref_actor)
    train_files_path = STAGE4B_DIR / "stage4b_train_files.json"
    train_files_path.write_text(
        json.dumps({"n_files": len(used_files), "files": used_files}, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Dataset built in {time.perf_counter() - t0:.1f}s: total={len(data['X'])} "
        f"(real={int(data['is_real'].sum())}, sim={int((~data['is_real']).sum())}), "
        f"files={len(used_files)}",
        flush=True,
    )

    res_tgt = np.concatenate([data["tgt0"] - data["abc0"], data["tgt9"] - data["abc9"]], axis=1).astype(np.float32)

    # 4-fold Trajectory-Grouped Cross-Validation
    print("\n=== 4-Fold Trajectory-Grouped CV ===", flush=True)
    real_ep_ids = sorted(set(int(x) for x in data["ep_id"][data["is_real"]]))
    sim_ep_ids = sorted(set(int(x) for x in data["ep_id"][~data["is_real"]]))
    cv_folds = []
    for fold in range(4):
        val_real = set(real_ep_ids[fold::4])
        val_sim = set(sim_ep_ids[fold::4])
        val_mask = np.isin(data["ep_id"], list(val_real | val_sim))
        tr_mask = ~val_mask
        fold_actor = train_arm_branch(
            ref_actor,
            data["X"][tr_mask],
            res_tgt[tr_mask],
            data["is_real"][tr_mask],
            seed=42 + fold,
        )
        m = eval_split(fold_actor, data, val_mask)
        cv_folds.append({"fold": fold, "val_real_eps": sorted(val_real), "val_sim_n_eps": len(val_sim), "metrics": m})
        print(
            f"  [Fold {fold}] real: t0_z={m['real']['t0_z_mae_mm']:.2f}mm, t9_xy={m['real']['t9_xy_mae_mm']:.2f}mm | "
            f"sim: t0_z={m['sim']['t0_z_mae_mm']:.2f}mm, t9_xy={m['sim']['t9_xy_mae_mm']:.2f}mm",
            flush=True,
        )

    # Train full frozen-backbone arm probe on all train-only episodes
    print("\n=== Training Full Frozen-Backbone Stage 4b Arm Probe ===", flush=True)
    full_actor = train_arm_branch(ref_actor, data["X"], res_tgt, data["is_real"], seed=43)
    jaw_parity = assert_exact_jaw_gate_parity(ref_actor, full_actor)
    tr_metrics = eval_split(full_actor, data, np.ones(len(data["X"]), dtype=bool))

    ckpt_out = STAGE4B_DIR / "v5_s43_stage4b_arm_probe.pt"
    save_stage3c_checkpoint(
        ckpt_out,
        full_actor,
        ckpt_meta["base_checkpoint"],
        meta={
            "stage": "4b_frozen_backbone_arm_probe",
            "parent_stage3c_ckpt": str(PINNED_STAGE3C_CKPT),
            "arm_scale_rad": ARM_SCALE_RAD,
            "real_stride": REAL_STRIDE,
            "jaw_gate_max_diff": jaw_parity["max_abs_diff"],
            "train_files_json": str(train_files_path),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_out),
        "arm_scale_rad": ARM_SCALE_RAD,
        "real_stride": REAL_STRIDE,
        "n_train_total": int(len(data["X"])),
        "n_train_real": int(data["is_real"].sum()),
        "n_train_sim": int((~data["is_real"]).sum()),
        "jaw_gate_parity": jaw_parity,
        "cv_4fold_trajectory_grouped": cv_folds,
        "cv_mean": {
            "real_t0_z_mae_mm": round(float(np.mean([f["metrics"]["real"]["t0_z_mae_mm"] for f in cv_folds])), 2),
            "real_t9_xy_mae_mm": round(float(np.mean([f["metrics"]["real"]["t9_xy_mae_mm"] for f in cv_folds])), 2),
            "sim_t0_z_mae_mm": round(float(np.mean([f["metrics"]["sim"]["t0_z_mae_mm"] for f in cv_folds])), 2),
            "sim_t9_xy_mae_mm": round(float(np.mean([f["metrics"]["sim"]["t9_xy_mae_mm"] for f in cv_folds])), 2),
        },
        "full_train_fit": tr_metrics,
    }
    sum_path = STAGE4B_DIR / "step2_arm_probe_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved Stage 4b arm probe -> {ckpt_out}\n"
        f"  CV mean: real t0_z={summary['cv_mean']['real_t0_z_mae_mm']}mm, real t9_xy={summary['cv_mean']['real_t9_xy_mae_mm']}mm | "
        f"sim t0_z={summary['cv_mean']['sim_t0_z_mae_mm']}mm, sim t9_xy={summary['cv_mean']['sim_t9_xy_mae_mm']}mm\n"
        f"  Jaw gate max_abs_diff = {jaw_parity['max_abs_diff']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
