"""Stage 3b Step 2: Strictly offline jaw-head adaptation with frozen r18pt-30k & v5-s43-final arm residual.

Strict probe-level train/eval split:
  TRAIN ONLY:
    - Sim empty/cube raw bundles (raw_sim_frames.npz, static_q_grasp_frames.npz, v2_approach_pose00_frames.npz)
    - ds-cotrain sim episodes (sim-pilot-70, 20 episodes around grasp)
    - ds-cotrain real episodes (8 episodes ep 63..70 around grasp c0-75..c0+15)
    - p3_cube_absent (all 350 raw WB=3200 frames)
  HELD-OUT EVAL (NEVER OPENED OR TOUCHED HERE):
    - p2_cube_absent, p2_cube_present, p1_wb3200_*, p3_cube_present*

Logs every single training file path to stage3b_train_files.json for independent disjointness verification.
Asserts 0.0 weight diff on r18pt-30k and v5-s43-final's arm_net, arm_head, log_std, and buffers.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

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
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from act_rl_unified import FrozenACTExtractor, UnifiedResidualActor, load_unified_actor
from audit_v2_common import V5_S43_FINAL, file_record
from audit_v2_gate_b_linear_photometric import apply_linear_photometric
from analyze_shadow_audit import fk_tcp_mm
from xarm_twin.act_data import orient_usb_rgb

FORBIDDEN_EVAL_TOKENS = (
    "p2_cube_absent",
    "p2_cube_present",
    "p1_wb3200_",
    "p3_cube_present",
)

PHOTO_AUGS = [
    (0.80, -400.0),
    (0.80, +400.0),
    (1.20, -400.0),
    (1.20, +400.0),
    (1.00, -300.0),
    (1.00, +300.0),
]


def assert_not_eval_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    for tok in FORBIDDEN_EVAL_TOKENS:
        if tok in s:
            raise RuntimeError(f"DATA LEAKAGE BLOCKED: attempted to load eval path {s}")
    return str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else s


@torch.no_grad()
def extract_wrist_l4_center_border(
    extractor: FrozenACTExtractor, imgs_u8: np.ndarray, batch_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (wrist_center, wrist_border) from frozen r18pt-30k layer4 using exact extractor preprocessing."""
    extractor.policy.eval()
    n = len(imgs_u8)
    centers, borders = [], []
    dummy_state = torch.zeros((1, 8), dtype=torch.float32)
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        blk = np.ascontiguousarray(imgs_u8[sl])
        b = len(blk)
        t_img = torch.from_numpy(blk).permute(0, 3, 1, 2).float() / 255.0
        batch = {
            "observation.state": dummy_state.expand(b, 8).clone(),
            "observation.images.top_cam": t_img,
            "observation.images.gripper_cam": t_img,
        }
        pp = extractor.pre(batch)
        fmap = extractor.policy.model.backbone(pp["observation.images.gripper_cam"])["feature_map"].float()
        h, w = fmap.shape[2], fmap.shape[3]
        cm, bm = extractor._get_spatial_masks(h, w, fmap.device)
        wc = fmap[:, :, cm].mean(dim=-1).cpu().numpy()
        wb = fmap[:, :, bm].mean(dim=-1).cpu().numpy()
        centers.append(wc)
        borders.append(wb)
    return np.concatenate(centers, axis=0), np.concatenate(borders, axis=0)


def augment_images(imgs_u8: np.ndarray, augs: list[tuple[float, float]]) -> np.ndarray:
    out = [imgs_u8]
    for g, dk in augs:
        out.append(np.stack([apply_linear_photometric(im, gain=g, wb_delta_k=dk) for im in imgs_u8]))
    return np.concatenate(out, axis=0)


def load_training_images() -> tuple[dict[str, np.ndarray], list[str], dict]:
    """Load strictly allowed training images and record every source file path."""
    train_files: list[str] = []

    # 1. Sim empty & cube raw bundles
    p_raw_sim = UNIFIED_DIR / "raw_sim_frames.npz"
    p_static = AUDIT_DIR / "static_q_grasp_frames.npz"
    p_app = AUDIT_DIR / "v2_approach_pose00_frames.npz"
    for p in (p_raw_sim, p_static, p_app):
        train_files.append(assert_not_eval_path(p))

    raw_sim = np.load(p_raw_sim)
    static_sim = np.load(p_static)
    app_sim = np.load(p_app)

    sim_empty_imgs = np.concatenate(
        [raw_sim["sim_empty_wrist"], static_sim["empty_table_gripper_cam"][None, ...]], axis=0
    )
    sim_cube_list = [
        raw_sim["sim_grasp_wrist"],
        raw_sim["sim_mid_lift_wrist"],
        raw_sim["sim_static_cube_wrist"],
        static_sim["cube_present_gripper_cam"][None, ...],
        app_sim["gripper_cam"],
    ]

    # 2. ds-cotrain sim episodes (20 evenly spaced sim episodes around grasp)
    p_ds = DS_COTRAIN_DIR / "act-dataset.json"
    train_files.append(assert_not_eval_path(p_ds))
    ds_meta = json.loads(p_ds.read_text(encoding="utf-8"))

    sim_eps = [e for e in ds_meta["episodes"] if e["source"] == "sim"]
    sel_sim_eps = [sim_eps[i] for i in np.linspace(0, len(sim_eps) - 1, 20, dtype=int)]
    for ep in sel_sim_eps:
        ep_dir = Path(ep["path"])
        p_samp = ep_dir / "samples.npz"
        train_files.append(assert_not_eval_path(p_samp))
        s = np.load(p_samp)
        jaw = s["state"][:, 7]
        closed = np.flatnonzero(jaw >= 0.05)
        c0 = int(closed[0]) if len(closed) > 0 else 16
        # Grasp approach + grasp initiation + early lift
        idxs = [i for i in range(max(0, c0 - 6), min(len(jaw), c0 + 15), 2)]
        ep_imgs = []
        for idx in idxs:
            fp = ep_dir / "gripper_cam" / f"{idx:06d}.png"
            train_files.append(assert_not_eval_path(fp))
            ep_imgs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8))
        sim_cube_list.append(np.stack(ep_imgs))
    sim_cube_imgs = np.concatenate(sim_cube_list, axis=0)

    # 3. ds-cotrain real episodes (8 real episodes ep 63..70 around grasp c0-75..c0+15)
    real_eps = [e for e in ds_meta["episodes"] if e["source"] == "real"]
    real_cube_by_ep = {}
    for ep in real_eps:
        ep_dir = Path(ep["path"])
        p_samp = ep_dir / "samples.npz"
        train_files.append(assert_not_eval_path(p_samp))
        s = np.load(p_samp)
        jaw = s["state"][:, 7]
        closed = np.flatnonzero(jaw >= 0.05)
        c0 = int(closed[0])
        idxs = list(range(max(0, c0 - 75), min(len(jaw), c0 + 16), 3))
        ep_imgs = []
        for idx in idxs:
            fp = ep_dir / "gripper_cam" / f"{idx:06d}.npy"
            train_files.append(assert_not_eval_path(fp))
            ep_imgs.append(np.load(fp))
        real_cube_by_ep[int(ep["dataset_episode"])] = np.stack(ep_imgs)

    # 4. p3_cube_absent (TRAIN ONLY real empty WB=3200; apply orient_usb_rgb to match ACT camera orientation!)
    p3a_dir = SHADOW_DIR / "p3_cube_absent"
    p3a_frames = sorted((p3a_dir / "frames").glob("*_wrist_raw.npy"))
    real_empty_imgs = []
    for fp in p3a_frames:
        train_files.append(assert_not_eval_path(fp))
        real_empty_imgs.append(orient_usb_rgb("gripper_cam", np.load(fp)))
    real_empty_imgs = np.stack(real_empty_imgs)

    # Also compute Z profile of p3_cube_absent for internal train-only CV split
    from analyze_shadow_audit import load_pass_frames_and_states
    _, _, _, q_p3a, _, _ = load_pass_frames_and_states(p3a_dir)
    z_p3a = np.array([fk_tcp_mm(q)[2] for q in q_p3a], dtype=np.float64)

    counts = {
        "sim_empty_raw": int(len(sim_empty_imgs)),
        "sim_cube_raw": int(len(sim_cube_imgs)),
        "real_cube_raw": int(sum(len(v) for v in real_cube_by_ep.values())),
        "real_empty_raw_p3_cube_absent": int(len(real_empty_imgs)),
        "real_empty_low_z_lt35mm": int((z_p3a < 35.0).sum()),
    }
    return (
        {
            "sim_empty": sim_empty_imgs,
            "sim_cube": sim_cube_imgs,
            "real_cube_by_ep": real_cube_by_ep,
            "real_empty": real_empty_imgs,
            "real_empty_z_mm": z_p3a,
        },
        sorted(set(train_files)),
        counts,
    )


def forward_jaw_logit(actor: UnifiedResidualActor, contrast: torch.Tensor) -> torch.Tensor:
    jaw_in = contrast / math.sqrt(actor.jaw_contrast_dim)
    return actor.jaw_head(actor.jaw_net(jaw_in)).squeeze(-1)


def train_variant(
    base_actor: UnifiedResidualActor,
    feats: dict[str, torch.Tensor],
    train_jaw_net: bool,
    seed: int = 43,
    steps: int = 1200,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    center_inv_weight: float = 2.0,
) -> tuple[UnifiedResidualActor, dict]:
    """Train either jaw_head-only (65 params) or jaw_net+jaw_head with strictly frozen arm_net/arm_head/log_std."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    actor = copy.deepcopy(base_actor)
    for p in actor.parameters():
        p.requires_grad_(False)
    for p in actor.jaw_head.parameters():
        p.requires_grad_(True)
    if train_jaw_net:
        for p in actor.jaw_net.parameters():
            p.requires_grad_(True)

    opt_params = [p for p in actor.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in opt_params)
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Unpack GPU tensors
    sc_emp, sb_emp = feats["sim_empty_c"], feats["sim_empty_b"]
    rc_emp, rb_emp = feats["real_empty_c"], feats["real_empty_b"]
    sim_cube = feats["sim_cube_contrast"]
    real_cube = feats["real_cube_contrast"]

    sim_emp = sc_emp - sb_emp
    real_emp = rc_emp - rb_emp

    # Target pre-tanh logits:
    #   empty -> -4.0  (tanh(-4.0) = -0.9993 -> jaw_mult = 0.0007 -> pred_jaw ~ 0.0003 << 0.05)
    #   cube  -> +3.5  (tanh(+3.5) = +0.9982 -> dg >= 0 -> jaw_mult = 1.0000 -> pred_jaw = a_bc_jaw >= 0.36)
    TGT_EMPTY = -4.0
    TGT_CUBE = +3.5

    def sample_batch(x: torch.Tensor, k: int) -> torch.Tensor:
        idx = torch.randint(0, len(x), (k,), device=x.device)
        return x[idx]

    actor.train()
    for step in range(steps):
        opt.zero_grad()

        # Balanced class/domain batches
        se_i = torch.randint(0, len(sc_emp), (64,), device=sc_emp.device)
        re_i = torch.randint(0, len(rc_emp), (64,), device=rc_emp.device)

        sc_b, sb_b = sc_emp[se_i], sb_emp[se_i]
        rc_b, rb_b = rc_emp[re_i], rb_emp[re_i]
        scube_b = sample_batch(sim_cube, 64)
        rcube_b = sample_batch(real_cube, 64)

        # 2x2 empty-table cells: rr, sr, rs, ss
        l_rr = forward_jaw_logit(actor, rc_b - rb_b)
        l_sr = forward_jaw_logit(actor, sc_b - rb_b)
        l_rs = forward_jaw_logit(actor, rc_b - sb_b)
        l_ss = forward_jaw_logit(actor, sc_b - sb_b)

        l_scube = forward_jaw_logit(actor, scube_b)
        l_rcube = forward_jaw_logit(actor, rcube_b)

        # Smooth asymmetric margin + Huber regression to target logits (prevents logit explosion & keeps sham sensitivity low)
        loss_empty = (
            nn.functional.smooth_l1_loss(l_rr, torch.full_like(l_rr, TGT_EMPTY))
            + nn.functional.smooth_l1_loss(l_ss, torch.full_like(l_ss, TGT_EMPTY))
            + 0.5 * nn.functional.smooth_l1_loss(l_sr, torch.full_like(l_sr, TGT_EMPTY))
            + 0.5 * nn.functional.smooth_l1_loss(l_rs, torch.full_like(l_rs, TGT_EMPTY))
        )
        loss_cube = (
            nn.functional.smooth_l1_loss(l_scube, torch.full_like(l_scube, TGT_CUBE))
            + nn.functional.smooth_l1_loss(l_rcube, torch.full_like(l_rcube, TGT_CUBE))
        )

        # Explicit 2x2 center-invariance penalty: remove wrist_center domain-shift bias in pre-tanh logit space
        loss_center_inv = ((l_rr - l_sr).pow(2).mean() + (l_rs - l_ss).pow(2).mean())

        loss = loss_empty + loss_cube + center_inv_weight * loss_center_inv
        loss.backward()
        nn.utils.clip_grad_norm_(opt_params, 2.0)
        opt.step()
        sched.step()

    actor.eval()
    with torch.no_grad():
        l_se = forward_jaw_logit(actor, sim_emp)
        l_re = forward_jaw_logit(actor, real_emp)
        l_sc = forward_jaw_logit(actor, sim_cube)
        l_rc = forward_jaw_logit(actor, real_cube)
        # Train-split 2x2 factorization
        sc_m = sc_emp.mean(dim=0, keepdim=True).expand_as(rc_emp)
        sb_m = sb_emp.mean(dim=0, keepdim=True).expand_as(rb_emp)
        f_rr = float(forward_jaw_logit(actor, rc_emp - rb_emp).mean().item())
        f_sr = float(forward_jaw_logit(actor, sc_m - rb_emp).mean().item())
        f_rs = float(forward_jaw_logit(actor, rc_emp - sb_m).mean().item())
        f_ss = float(forward_jaw_logit(actor, sc_m - sb_m).mean().item())
        center_main = 0.5 * ((f_sr - f_rr) + (f_ss - f_rs))

        def to_mult(logit_t: torch.Tensor) -> np.ndarray:
            dg = torch.tanh(logit_t).clamp(-1.0, 0.0)
            return (1.0 + dg).cpu().numpy()

        metrics = {
            "n_trainable_params": int(n_trainable),
            "sim_empty_logit_mean": round(float(l_se.mean().item()), 4),
            "sim_empty_mult_max": round(float(to_mult(l_se).max()), 5),
            "real_empty_logit_mean": round(float(l_re.mean().item()), 4),
            "real_empty_mult_max": round(float(to_mult(l_re).max()), 5),
            "sim_cube_logit_mean": round(float(l_sc.mean().item()), 4),
            "sim_cube_mult_min": round(float(to_mult(l_sc).min()), 5),
            "real_cube_logit_mean": round(float(l_rc.mean().item()), 4),
            "real_cube_mult_min": round(float(to_mult(l_rc).min()), 5),
            "train_2x2_logits": {
                "rr": round(f_rr, 4),
                "sr": round(f_sr, 4),
                "rs": round(f_rs, 4),
                "ss": round(f_ss, 4),
                "center_main_effect": round(center_main, 4),
            },
        }
    return actor, metrics


@torch.no_grad()
def eval_cv(actor: UnifiedResidualActor, cv_feats: dict[str, torch.Tensor]) -> dict:
    actor.eval()
    l_re = forward_jaw_logit(actor, cv_feats["real_empty_c"] - cv_feats["real_empty_b"])
    l_rc = forward_jaw_logit(actor, cv_feats["real_cube_contrast"])
    l_se = forward_jaw_logit(actor, cv_feats["sim_empty_c"] - cv_feats["sim_empty_b"])
    l_sc = forward_jaw_logit(actor, cv_feats["sim_cube_contrast"])

    sc_m = cv_feats["sim_empty_c"].mean(dim=0, keepdim=True).expand_as(cv_feats["real_empty_c"])
    sb_m = cv_feats["sim_empty_b"].mean(dim=0, keepdim=True).expand_as(cv_feats["real_empty_b"])
    f_rr = float(l_re.mean().item())
    f_sr = float(forward_jaw_logit(actor, sc_m - cv_feats["real_empty_b"]).mean().item())
    f_rs = float(forward_jaw_logit(actor, cv_feats["real_empty_c"] - sb_m).mean().item())
    f_ss = float(forward_jaw_logit(actor, sc_m - sb_m).mean().item())
    center_main = 0.5 * ((f_sr - f_rr) + (f_ss - f_rs))

    def to_mult(t):
        return (1.0 + torch.tanh(t).clamp(-1.0, 0.0)).cpu().numpy()

    return {
        "cv_real_empty_logit_mean": round(f_rr, 4),
        "cv_real_empty_mult_mean": round(float(to_mult(l_re).mean()), 5),
        "cv_real_empty_mult_max": round(float(to_mult(l_re).max()), 5),
        "cv_real_cube_logit_mean": round(float(l_rc.mean().item()), 4),
        "cv_real_cube_mult_mean": round(float(to_mult(l_rc).mean()), 5),
        "cv_real_cube_mult_min": round(float(to_mult(l_rc).min()), 5),
        "cv_sim_empty_mult_max": round(float(to_mult(l_se).max()), 5),
        "cv_sim_cube_mult_min": round(float(to_mult(l_sc).min()), 5),
        "cv_2x2_center_main_effect": round(center_main, 4),
        "cv_2x2_logits": {"rr": round(f_rr, 4), "sr": round(f_sr, 4), "rs": round(f_rs, 4), "ss": round(f_ss, 4)},
    }


def verify_frozen_weights(base_actor: UnifiedResidualActor, new_actor: UnifiedResidualActor, allow_jaw_net: bool) -> dict:
    diffs = {}
    for (k1, v1), (k2, v2) in zip(base_actor.state_dict().items(), new_actor.state_dict().items()):
        assert k1 == k2
        d = float((v1.float() - v2.float()).abs().max().item())
        diffs[k1] = d
        is_jaw_head = k1.startswith("jaw_head.")
        is_jaw_net = k1.startswith("jaw_net.")
        if not is_jaw_head and not (allow_jaw_net and is_jaw_net):
            assert d == 0.0, f"FROZEN PARAMETER CHANGED: {k1} max_abs_diff={d}"
    return diffs


def main():
    device = "cuda"
    print("=== Stage 3b Step 2: Loading frozen r18pt-30k + v5-s43-final ===", flush=True)
    extractor, base_actor, base_ckpt = load_unified_actor(V5_S43_FINAL, device=device)

    # Snapshot r18pt-30k state dict hashes/tensors before anything
    r18_before = {k: v.detach().clone() for k, v in extractor.policy.state_dict().items()}

    print("Loading strictly allowed training images (ZERO held-out eval probes)...", flush=True)
    data, train_files, counts = load_training_images()
    print("Raw training counts:", counts, flush=True)

    # Save exact training file list for independent disjointness check
    (STAGE3B_DIR / "stage3b_train_files.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "counts": counts,
                "n_unique_files": len(train_files),
                "files": train_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Apply sensor-linear photometric augmentations to training sets
    print("Extracting frozen r18pt-30k layer4 features (raw + sensor-linear photometric augs)...", flush=True)
    sim_empty_aug = augment_images(data["sim_empty"], PHOTO_AUGS)
    # Subsample photometric augs for larger sets deterministically
    rng = np.random.default_rng(43)
    sim_cube_sub = data["sim_cube"][rng.choice(len(data["sim_cube"]), size=min(40, len(data["sim_cube"])), replace=False)]
    sim_cube_aug = np.concatenate([data["sim_cube"], augment_images(sim_cube_sub, PHOTO_AUGS)[len(sim_cube_sub):]], axis=0)

    # Real empty (p3_cube_absent): split into CV train (first 240 steps) and CV val (last 110 steps)
    p3a_all = data["real_empty"]
    p3a_cv_tr = p3a_all[:240]
    p3a_cv_va = p3a_all[240:]
    p3a_tr_sub = p3a_cv_tr[np.linspace(0, len(p3a_cv_tr) - 1, 30, dtype=int)]
    p3a_full_sub = p3a_all[np.linspace(0, len(p3a_all) - 1, 40, dtype=int)]
    p3a_cv_tr_aug = np.concatenate([p3a_cv_tr, augment_images(p3a_tr_sub, PHOTO_AUGS)[len(p3a_tr_sub):]], axis=0)
    p3a_full_aug = np.concatenate([p3a_all, augment_images(p3a_full_sub, PHOTO_AUGS)[len(p3a_full_sub):]], axis=0)

    # Real cube (ds-cotrain ep 63..70): CV train = ep 63..68, CV val = ep 69..70
    rc_cv_tr = np.concatenate([data["real_cube_by_ep"][e] for e in range(63, 69)], axis=0)
    rc_cv_va = np.concatenate([data["real_cube_by_ep"][e] for e in (69, 70)], axis=0)
    rc_full = np.concatenate([data["real_cube_by_ep"][e] for e in range(63, 71)], axis=0)
    rc_cv_tr_sub = rc_cv_tr[np.linspace(0, len(rc_cv_tr) - 1, 30, dtype=int)]
    rc_full_sub = rc_full[np.linspace(0, len(rc_full) - 1, 40, dtype=int)]
    rc_cv_tr_aug = np.concatenate([rc_cv_tr, augment_images(rc_cv_tr_sub, PHOTO_AUGS)[len(rc_cv_tr_sub):]], axis=0)
    rc_full_aug = np.concatenate([rc_full, augment_images(rc_full_sub, PHOTO_AUGS)[len(rc_full_sub):]], axis=0)

    def to_t(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32, device=device)

    se_c, se_b = extract_wrist_l4_center_border(extractor, sim_empty_aug)
    sc_c, sc_b = extract_wrist_l4_center_border(extractor, sim_cube_aug)
    re_tr_c, re_tr_b = extract_wrist_l4_center_border(extractor, p3a_cv_tr_aug)
    re_va_c, re_va_b = extract_wrist_l4_center_border(extractor, p3a_cv_va)
    re_full_c, re_full_b = extract_wrist_l4_center_border(extractor, p3a_full_aug)
    rc_tr_c, rc_tr_b = extract_wrist_l4_center_border(extractor, rc_cv_tr_aug)
    rc_va_c, rc_va_b = extract_wrist_l4_center_border(extractor, rc_cv_va)
    rc_full_c, rc_full_b = extract_wrist_l4_center_border(extractor, rc_full_aug)

    cv_train_feats = {
        "sim_empty_c": to_t(se_c),
        "sim_empty_b": to_t(se_b),
        "real_empty_c": to_t(re_tr_c),
        "real_empty_b": to_t(re_tr_b),
        "sim_cube_contrast": to_t(sc_c - sc_b),
        "real_cube_contrast": to_t(rc_tr_c - rc_tr_b),
    }
    cv_val_feats = {
        "sim_empty_c": to_t(se_c[: len(data["sim_empty"])]),
        "sim_empty_b": to_t(se_b[: len(data["sim_empty"])]),
        "real_empty_c": to_t(re_va_c),
        "real_empty_b": to_t(re_va_b),
        "sim_cube_contrast": to_t((sc_c - sc_b)[: len(data["sim_cube"])]),
        "real_cube_contrast": to_t(rc_va_c - rc_va_b),
    }
    full_train_feats = {
        "sim_empty_c": to_t(se_c),
        "sim_empty_b": to_t(se_b),
        "real_empty_c": to_t(re_full_c),
        "real_empty_b": to_t(re_full_b),
        "sim_cube_contrast": to_t(sc_c - sc_b),
        "real_cube_contrast": to_t(rc_full_c - rc_full_b),
    }

    # Internal train-only CV: compare Variant A (jaw_head-only, 65 params) vs Variant B (jaw_net+jaw_head)
    print("\n--- Internal Train-Only CV: Variant A (jaw_head linear only) vs Variant B (jaw_net + jaw_head) ---", flush=True)
    actor_a_cv, tr_a = train_variant(base_actor, cv_train_feats, train_jaw_net=False, seed=43, steps=1500, lr=1e-2, weight_decay=1e-3)
    val_a = eval_cv(actor_a_cv, cv_val_feats)
    print("Variant A (jaw_head-only, 65 params) CV:", json.dumps(val_a, indent=2), flush=True)

    actor_b_cv, tr_b = train_variant(base_actor, cv_train_feats, train_jaw_net=True, seed=43, steps=1200, lr=2e-3, weight_decay=2e-2)
    val_b = eval_cv(actor_b_cv, cv_val_feats)
    print("Variant B (jaw_net+jaw_head)         CV:", json.dumps(val_b, indent=2), flush=True)

    # Select Variant A if it meets strict CV thresholds (empty_mult_max < 0.05, cube_mult_min > 0.90, |center_main| < 0.5),
    # otherwise Variant B (still 0.0 diff on r18pt-30k + arm_net + arm_head + log_std).
    a_pass = (
        val_a["cv_real_empty_mult_max"] < 0.05
        and val_a["cv_sim_empty_mult_max"] < 0.05
        and val_a["cv_real_cube_mult_min"] > 0.90
        and val_a["cv_sim_cube_mult_min"] > 0.90
        and abs(val_a["cv_2x2_center_main_effect"]) < 0.5
    )
    use_jaw_net = not a_pass
    chosen_name = "variant_a_jaw_head_only" if not use_jaw_net else "variant_b_jaw_net_plus_head"
    print(f"\nSelected based purely on train-only CV: {chosen_name} (a_pass={a_pass})", flush=True)

    # Train final Stage 3b model on full allowed training split
    final_actor, full_tr_metrics = train_variant(
        base_actor,
        full_train_feats,
        train_jaw_net=use_jaw_net,
        seed=43,
        steps=1500 if not use_jaw_net else 1200,
        lr=1e-2 if not use_jaw_net else 2e-3,
        weight_decay=1e-3 if not use_jaw_net else 2e-2,
    )

    # Assert 0.0 weight diff on all frozen weights (actor + r18pt-30k)
    actor_diffs = verify_frozen_weights(base_actor, final_actor, allow_jaw_net=use_jaw_net)
    r18_max_diff = max(
        float((r18_before[k].float() - v.detach().float()).abs().max().item())
        for k, v in extractor.policy.state_dict().items()
    )
    assert r18_max_diff == 0.0, f"r18pt-30k weight changed! max_diff={r18_max_diff}"

    # Save checkpoint in exact UnifiedResidualActor format
    out_ckpt = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
    payload = copy.deepcopy(base_ckpt)
    payload["actor_state_dict"] = final_actor.state_dict()
    payload["meta"] = dict(payload.get("meta", {}))
    payload["meta"]["stage3b"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "parent_checkpoint": str(V5_S43_FINAL),
        "chosen_variant": chosen_name,
        "train_jaw_net": use_jaw_net,
        "seed": 43,
        "train_counts": counts,
        "full_train_metrics": full_tr_metrics,
    }
    torch.save(payload, out_ckpt)

    # Update SHA-256 manifest with output checkpoint
    manifest_path = STAGE3B_DIR / "stage3b_sha256_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("outputs", {})["v5_s43_stage3b_actor.pt"] = file_record(out_ckpt)
        manifest["outputs"]["stage3b_train_files.json"] = file_record(STAGE3B_DIR / "stage3b_train_files.json")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "chosen_variant": chosen_name,
        "cv_variant_a_jaw_head_only": {"train": tr_a, "val": val_a},
        "cv_variant_b_jaw_net_plus_head": {"train": tr_b, "val": val_b},
        "final_full_train_metrics": full_tr_metrics,
        "r18pt_30k_max_abs_diff": r18_max_diff,
        "actor_param_max_abs_diffs": actor_diffs,
        "output_checkpoint": file_record(out_ckpt),
    }
    (STAGE3B_DIR / "stage3b_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== Stage 3b Step 2 Complete ===", flush=True)
    print(f"Saved -> {out_ckpt}", flush=True)
    print(f"r18pt-30k max abs diff: {r18_max_diff}", flush=True)
    print("Full train metrics:", json.dumps(full_tr_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
