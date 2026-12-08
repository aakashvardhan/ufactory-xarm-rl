"""Stage 3c Step 3: 2-Round Offline Sim-DAgger + Real Shadow-DAgger Trainer (with Z-Shortcut Control).

Strictly offline. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
Does NOT overwrite outputs/act/rl-unified-02/stage3b/v5_s43_stage3b_actor.pt.
Strictly holds out p2_*, p1_wb3200_*, p3_cube_present* (asserted on every file path).
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
DS_COTRAIN_DIR = GATE1_DIR / "ds-cotrain"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(STAGE3C_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from analyze_shadow_audit import fk_tcp_mm, load_pass_frames_and_states
from audit_v2_common import V5_S43_FINAL, file_record
from audit_v2_gate_b_linear_photometric import bradford_wb_matrix_linrgb
from stage3c_model import (
    Stage3cExtractor,
    Stage3cResidualActor,
    load_stage3c_actor,
    save_stage3c_checkpoint,
)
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


def apply_linear_photometric_gpu(t_chw: torch.Tensor, gain: float, wb_delta_k: float, base_k: float = 3200.0) -> torch.Tensor:
    """Exact GPU equivalent of audit_v2_gate_b_linear_photometric.apply_linear_photometric on [B,3,H,W] in [0,1]."""
    if abs(gain - 1.0) < 1e-9 and abs(wb_delta_k) < 1e-9:
        return t_chw
    # Inverse sRGB
    lin = torch.where(t_chw <= 0.04045, t_chw / 12.92, ((t_chw + 0.055) / 1.055).pow(2.4))
    # Linear gain + Bradford 3x3 WB matrix
    M = torch.as_tensor(bradford_wb_matrix_linrgb(base_k, base_k + wb_delta_k), dtype=t_chw.dtype, device=t_chw.device) * float(gain)
    lin = torch.einsum("ij,bjhw->bihw", M, lin).clamp(0.0, 1.0)
    # Forward sRGB + uint8 quantization parity
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.pow(1.0 / 2.4) - 0.055)
    return torch.round(srgb.clamp(0.0, 1.0) * 255.0) / 255.0


@torch.no_grad()
def extract_cb1024_with_augs(
    extractor: Stage3cExtractor, imgs_u8: np.ndarray, z_arr: np.ndarray, augs: list[tuple[float, float]], batch_size: int = 48
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (wrist_center, wrist_border, z_mm) for identity + all GPU sensor-linear photometric augs."""
    extractor.policy.eval()
    device = extractor.device_str
    n = len(imgs_u8)
    all_specs = [(1.0, 0.0)] + list(augs)
    wc_list, wb_list, z_list = [], [], []
    dummy_state = torch.zeros((1, 8), dtype=torch.float32, device=device)

    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        blk = np.ascontiguousarray(imgs_u8[sl])
        b = len(blk)
        t_base = torch.from_numpy(blk).to(device=device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        for g, dk in all_specs:
            t_img = apply_linear_photometric_gpu(t_base, g, dk)
            batch = {
                "observation.state": dummy_state.expand(b, 8),
                "observation.images.top_cam": t_img,
                "observation.images.gripper_cam": t_img,
            }
            pp = extractor.pre(batch)
            fmap = extractor.policy.model.backbone(pp["observation.images.gripper_cam"])["feature_map"].float()
            h, w = fmap.shape[2], fmap.shape[3]
            cm, bm = extractor.base._get_spatial_masks(h, w, fmap.device)
            wc_list.append(fmap[:, :, cm].mean(dim=-1).cpu().numpy())
            wb_list.append(fmap[:, :, bm].mean(dim=-1).cpu().numpy())
            z_list.append(z_arr[sl])
    return np.concatenate(wc_list, axis=0), np.concatenate(wb_list, axis=0), np.concatenate(z_list, axis=0)


def load_stage3c_datasets(include_r1_dagger: bool) -> tuple[dict, list[str]]:
    train_files: list[str] = []

    buckets = {
        "sim_empty": ([], []),
        "sim_pre": ([], []),
        "sim_grasp": ([], []),
        "real_empty": ([], []),
        "real_pre": ([], []),
        "real_grasp": ([], []),
    }

    def add(key: str, imgs: np.ndarray, z: np.ndarray):
        if len(imgs) > 0:
            buckets[key][0].append(imgs)
            buckets[key][1].append(z.astype(np.float32))

    # 1. Harvested cl100 rollouts (Round 0 + optional Round 1 DAgger)
    harvest_dirs = [STAGE3C_DIR / "harvest_r0"]
    if include_r1_dagger:
        r1_dir = STAGE3C_DIR / "harvest_r1"
        if not r1_dir.exists():
            raise FileNotFoundError(f"Missing Round 1 DAgger harvest directory: {r1_dir}")
        harvest_dirs.append(r1_dir)

    for hdir in harvest_dirs:
        for p in sorted(hdir.glob("empty_*.npz")):
            train_files.append(assert_not_eval_path(p))
            d = np.load(p)
            g = d["gripper_cam"]
            z = d["tcp_base_fk_mm"][:, 2]
            # Subsample open empty trajectories every 2nd tick to keep photometric aug memory clean,
            # while keeping ALL ticks where Z < 60 mm or closed-loop failure trajectories
            if "s3b" in p.stem or "r1" in p.stem:
                sel = np.ones(len(g), dtype=bool)
            else:
                sel = (np.arange(len(g)) % 2 == 0) | (z < 60.0)
            add("sim_empty", g[sel], z[sel])

        for p in sorted(hdir.glob("cube_*.npz")):
            train_files.append(assert_not_eval_path(p))
            d = np.load(p)
            g = d["gripper_cam"]
            z = d["tcp_base_fk_mm"][:, 2]
            between = d["cube_between_fingers"].astype(bool)
            jmeas = d["jaw_meas"]
            pre_m = (~between) & (z > 45.1) & (jmeas < 0.15)
            grasp_m = between & (z <= 42.0)
            add("sim_pre", g[pre_m], z[pre_m])
            add("sim_grasp", g[grasp_m], z[grasp_m])

    # 2. Height-matched Sim Z-ladder (cube + empty)
    p_zl_cube = STAGE3B_DIR / "sim_traces" / "zladder" / "sim_zladder_frames.npz"
    p_zl_emp = STAGE3C_DIR / "harvest_r0" / "sim_zladder_empty_frames.npz"
    for p, is_emp in ((p_zl_cube, False), (p_zl_emp, True)):
        train_files.append(assert_not_eval_path(p))
        d = np.load(p)
        g = d["gripper_cam"]
        z = np.array([fk_tcp_mm(st[:7])[2] for st in d["state"]], dtype=np.float32)
        if is_emp:
            add("sim_empty", g, z)
        else:
            add("sim_pre", g[z > 45.1], z[z > 45.1])
            add("sim_grasp", g[z <= 42.0], z[z <= 42.0])

    # 3. Static sim raw bundles (low-Z Z ~ 17.2 mm)
    p_raw_sim = UNIFIED_DIR / "raw_sim_frames.npz"
    p_static = AUDIT_DIR / "static_q_grasp_frames.npz"
    for p in (p_raw_sim, p_static):
        train_files.append(assert_not_eval_path(p))
    raw_sim = np.load(p_raw_sim)
    static_sim = np.load(p_static)
    se = np.concatenate([raw_sim["sim_empty_wrist"], static_sim["empty_table_gripper_cam"][None, ...]], axis=0)
    add("sim_empty", se, np.full(len(se), 17.2, dtype=np.float32))
    sc = np.concatenate(
        [raw_sim["sim_grasp_wrist"], raw_sim["sim_static_cube_wrist"], static_sim["cube_present_gripper_cam"][None, ...]],
        axis=0,
    )
    add("sim_grasp", sc, np.full(len(sc), 17.2, dtype=np.float32))

    # 4. ds-cotrain sim episodes (20 evenly spaced episodes, labeled by FK tcp_z_mm)
    p_ds = DS_COTRAIN_DIR / "act-dataset.json"
    train_files.append(assert_not_eval_path(p_ds))
    ds_meta = json.loads(p_ds.read_text(encoding="utf-8"))
    sim_eps = [e for e in ds_meta["episodes"] if e["source"] == "sim"]
    for ep in [sim_eps[i] for i in np.linspace(0, len(sim_eps) - 1, 20, dtype=int)]:
        ep_dir = Path(ep["path"])
        p_samp = ep_dir / "samples.npz"
        train_files.append(assert_not_eval_path(p_samp))
        s = np.load(p_samp)
        st = s["state"]
        jaw = st[:, 7]
        z = np.array([fk_tcp_mm(q[:7])[2] for q in st], dtype=np.float32)
        closed = np.flatnonzero(jaw >= 0.05)
        c0 = int(closed[0]) if len(closed) > 0 else 16
        pre_i = [i for i in range(0, c0, 2) if z[i] > 48.0 and jaw[i] < 0.05]
        gr_i = [i for i in range(max(0, c0 - 6), min(len(jaw), c0 + 15), 2) if z[i] <= 42.0]
        if pre_i:
            imgs = []
            for idx in pre_i:
                fp = ep_dir / "gripper_cam" / f"{idx:06d}.png"
                train_files.append(assert_not_eval_path(fp))
                imgs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8))
            add("sim_pre", np.stack(imgs), z[pre_i])
        if gr_i:
            imgs = []
            for idx in gr_i:
                fp = ep_dir / "gripper_cam" / f"{idx:06d}.png"
                train_files.append(assert_not_eval_path(fp))
                imgs.append(np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8))
            add("sim_grasp", np.stack(imgs), z[gr_i])

    # 5. Real empty: p3_cube_absent (orient_usb_rgb-corrected WB=3200)
    p3a_dir = SHADOW_DIR / "p3_cube_absent"
    assert_not_eval_path(p3a_dir)
    _, _, _, q_p3a, _, _ = load_pass_frames_and_states(p3a_dir)
    p3a_fps = sorted((p3a_dir / "frames").glob("*_wrist_raw.npy"))
    p3a_imgs = []
    for fp in p3a_fps:
        train_files.append(assert_not_eval_path(fp))
        p3a_imgs.append(orient_usb_rgb("gripper_cam", np.load(fp)))
    z_p3a = np.array([fk_tcp_mm(q)[2] for q in q_p3a], dtype=np.float32)
    add("real_empty", np.stack(p3a_imgs), z_p3a)

    # 6. Real pre-entry & in-grasp: train-only ds-cotrain real episodes (ep 63..70)
    for ep in [e for e in ds_meta["episodes"] if e["source"] == "real"]:
        ep_dir = Path(ep["path"])
        p_samp = ep_dir / "samples.npz"
        train_files.append(assert_not_eval_path(p_samp))
        s = np.load(p_samp)
        st = s["state"]
        jaw = st[:, 7]
        z = np.array([fk_tcp_mm(q[:7])[2] for q in st], dtype=np.float32)
        closed = np.flatnonzero(jaw >= 0.05)
        c0 = int(closed[0])
        pre_i = [i for i in range(0, c0, 8) if z[i] > 48.0 and jaw[i] < 0.05]
        gr_i = [i for i in range(max(0, c0 - 25), min(len(jaw), c0 + 16), 2) if z[i] <= 42.0]
        if pre_i:
            imgs = []
            for idx in pre_i:
                fp = ep_dir / "gripper_cam" / f"{idx:06d}.npy"
                train_files.append(assert_not_eval_path(fp))
                imgs.append(np.load(fp))
            add("real_pre", np.stack(imgs), z[pre_i])
        if gr_i:
            imgs = []
            for idx in gr_i:
                fp = ep_dir / "gripper_cam" / f"{idx:06d}.npy"
                train_files.append(assert_not_eval_path(fp))
                imgs.append(np.load(fp))
            add("real_grasp", np.stack(imgs), z[gr_i])

    merged = {}
    for k, (im_l, z_l) in buckets.items():
        merged[k] = (np.concatenate(im_l, axis=0), np.concatenate(z_l, axis=0))
    return merged, sorted(set(train_files))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round", type=int, choices=(1, 2), required=True)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== Stage 3c Round {args.round} Training (device={device}) ===", flush=True)
    _, base_v5_actor, base_ckpt = load_unified_actor(V5_S43_FINAL, device=device)
    extractor = Stage3cExtractor(base_ckpt["base_checkpoint"], masked_jaw=True, device=device)

    datasets, train_files = load_stage3c_datasets(include_r1_dagger=(args.round == 2))
    raw_counts = {k: int(len(v[0])) for k, v in datasets.items()}
    print(f"Raw bucket counts: {raw_counts}", flush=True)

    # Extract frozen layer4 [wc, wb] with sensor-linear photometric augmentation (+/-20% gain x +/-400 K WB)
    # Apply full 6-corner photometric augs to empty & grasp & sim_pre; 2-corner to real_pre (already large)
    feats_gpu = {}
    aug_counts = {}
    for k, (imgs, z_arr) in datasets.items():
        augs = PHOTO_AUGS if k != "real_pre" else [(0.80, -400.0), (1.20, +400.0)]
        wc, wb, z_aug = extract_cb1024_with_augs(extractor, imgs, z_arr, augs, batch_size=48)
        cb = np.concatenate([wc, wb], axis=1).astype(np.float32)
        feats_gpu[k] = {
            "wc": torch.from_numpy(wc.astype(np.float32)).to(device),
            "wb": torch.from_numpy(wb.astype(np.float32)).to(device),
            "cb": torch.from_numpy(cb).to(device),
            "z": torch.from_numpy(z_aug.astype(np.float32)).to(device),
        }
        aug_counts[k] = int(len(cb))
        print(f"  extracted {k}: {len(cb)} aug frames", flush=True)
    print(f"Augmented feature counts: {aug_counts}", flush=True)

    # Round 2 Real Shadow-DAgger: mine hard frames from p3_cube_absent + train-only real_pre/real_grasp using R1 model
    r2_shadow_mined = {}
    if args.round == 2:
        r1_ckpt = STAGE3C_DIR / "v5_s43_stage3c_r1_actor.pt"
        _, r1_actor, _ = load_stage3c_actor(r1_ckpt, device=device)
        with torch.no_grad():
            for k, target_sign in (("real_empty", -1), ("real_pre", -1), ("real_grasp", +1), ("sim_empty", -1), ("sim_pre", -1)):
                j_l, l_v, _ = r1_actor.jaw_components(feats_gpu[k]["cb"], feats_gpu[k]["z"].unsqueeze(-1))
                hard = (l_v > -2.5) if target_sign < 0 else (l_v < +2.5)
                n_hard = int(hard.sum().item())
                r2_shadow_mined[k] = n_hard
                if n_hard > 0:
                    # Oversample hard frames 3x in DAgger Round 2
                    for field in ("wc", "wb", "cb", "z"):
                        hard_t = feats_gpu[k][field][hard]
                        feats_gpu[k][field] = torch.cat([feats_gpu[k][field], hard_t, hard_t, hard_t], dim=0)
        del r1_actor
        print(f"Round 2 Shadow-DAgger hard-mined counts (3x upweighted): {r2_shadow_mined}", flush=True)

    # Build fresh Stage3cResidualActor with strictly frozen v5-s43-final arm branch
    actor = Stage3cResidualActor.from_v5_final(base_v5_actor).to(device)
    for p in actor.parameters():
        p.requires_grad_(False)
    for p in list(actor.jaw_vis_net.parameters()) + list(actor.jaw_vis_head.parameters()) + [actor.z_thresh_mm, actor.log_z_slope]:
        p.requires_grad_(True)

    opt_params = [p for p in actor.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in opt_params)
    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    B = 96
    TARGET_POS = 4.0
    TARGET_NEG = -4.0

    def sample(k: str, bsz: int = B):
        n = len(feats_gpu[k]["cb"])
        idx = torch.randint(0, n, (bsz,), device=device)
        return feats_gpu[k]["wc"][idx], feats_gpu[k]["wb"][idx], feats_gpu[k]["cb"][idx], feats_gpu[k]["z"][idx]

    actor.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad()

        se_wc, se_wb, se_cb, se_z = sample("sim_empty")
        sp_wc, sp_wb, sp_cb, sp_z = sample("sim_pre")
        sg_wc, sg_wb, sg_cb, sg_z = sample("sim_grasp")
        re_wc, re_wb, re_cb, re_z = sample("real_empty")
        rp_wc, rp_wb, rp_cb, rp_z = sample("real_pre")
        rg_wc, rg_wb, rg_cb, rg_z = sample("real_grasp")

        # 1. Direct visual head supervision (L_vis, MSE to +/-4) + Joint conjunction (one-sided margin >= 4)
        loss_vis = 0.0
        loss_joint = 0.0
        specs = [
            (se_cb, se_z, TARGET_NEG, 2.0),
            (sp_cb, sp_z, TARGET_NEG, 1.5),
            (sg_cb, sg_z, TARGET_POS, 2.0),
            (re_cb, re_z, TARGET_NEG, 2.0),
            (rp_cb, rp_z, TARGET_NEG, 1.5),
            (rg_cb, rg_z, TARGET_POS, 2.0),
        ]
        for cb, z, tgt, w in specs:
            j_l, l_v, _ = actor.jaw_components(cb, z.unsqueeze(-1))
            t_vec = torch.full_like(l_v, tgt)
            loss_vis = loss_vis + w * F.mse_loss(l_v, t_vec)
            if tgt < 0:
                loss_joint = loss_joint + w * F.relu(j_l - TARGET_NEG).pow(2).mean()
            else:
                loss_joint = loss_joint + w * F.relu(TARGET_POS - j_l).pow(2).mean()

        # 2. Explicit counterfactual Z-shortcut falsification loss (one-sided margin >= 4)
        z20 = torch.full((B, 1), 20.0, device=device)
        z65 = torch.full((B, 1), 65.0, device=device)
        jl_se_z20, _, _ = actor.jaw_components(se_cb, z20)
        jl_re_z20, _, _ = actor.jaw_components(re_cb, z20)
        jl_sg_z65, _, _ = actor.jaw_components(sg_cb, z65)
        jl_rg_z65, _, _ = actor.jaw_components(rg_cb, z65)
        jl_sg_z20, _, _ = actor.jaw_components(sg_cb, z20)
        jl_rg_z20, _, _ = actor.jaw_components(rg_cb, z20)
        loss_cf = (
            F.relu(jl_se_z20 - TARGET_NEG).pow(2).mean()
            + F.relu(jl_re_z20 - TARGET_NEG).pow(2).mean()
            + F.relu(jl_sg_z65 - TARGET_NEG).pow(2).mean()
            + F.relu(jl_rg_z65 - TARGET_NEG).pow(2).mean()
            + F.relu(TARGET_POS - jl_sg_z20).pow(2).mean()
            + F.relu(TARGET_POS - jl_rg_z20).pow(2).mean()
        )

        # 3. Sharp physical entry Z-gate anchor: strictly suppress >= 45.106 mm, allow <= 40.507 mm
        z_hi = torch.linspace(45.15, 75.0, 32, device=device)
        z_lo = torch.linspace(15.0, 40.45, 32, device=device)
        slope = torch.exp(actor.log_z_slope.clamp(min=math.log(0.2), max=math.log(2.5)))
        lz_hi = slope * (actor.z_thresh_mm - z_hi)
        lz_lo = slope * (actor.z_thresh_mm - z_lo)
        loss_z_anchor = F.relu(lz_hi + 3.5).pow(2).mean() + F.relu(3.5 - lz_lo).pow(2).mean()

        # 4. 2x2 wrist_center domain-invariance loss on sim/real empty
        cb_rr = torch.cat([re_wc, re_wb], dim=-1)
        cb_sr = torch.cat([se_wc, re_wb], dim=-1)
        cb_rs = torch.cat([re_wc, se_wb], dim=-1)
        cb_ss = torch.cat([se_wc, se_wb], dim=-1)
        _, lv_rr, _ = actor.jaw_components(cb_rr, z20)
        _, lv_sr, _ = actor.jaw_components(cb_sr, z20)
        _, lv_rs, _ = actor.jaw_components(cb_rs, z20)
        _, lv_ss, _ = actor.jaw_components(cb_ss, z20)
        loss_dom = (lv_rr - lv_sr).pow(2).mean() + (lv_rs - lv_ss).pow(2).mean()

        loss = loss_vis + loss_joint + 1.5 * loss_cf + 2.0 * loss_z_anchor + 1.5 * loss_dom
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == args.steps:
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"(vis={loss_vis.item():.3f}, joint={loss_joint.item():.3f}, cf={loss_cf.item():.3f}, "
                f"z_anc={loss_z_anchor.item():.3f}, dom={loss_dom.item():.3f}) | "
                f"z_thresh={actor.z_thresh_mm.item():.2f}mm slope={math.exp(actor.log_z_slope.item()):.3f}",
                flush=True,
            )

    actor.eval()

    # Assert exact 0.0 frozen arm weight diff vs v5-s43-final
    frozen_diffs = {}
    for mod_name in ("arm_net", "arm_head"):
        sd_new = getattr(actor, mod_name).state_dict()
        sd_ref = getattr(base_v5_actor, mod_name).state_dict()
        for k in sd_ref:
            diff = float((sd_new[k] - sd_ref[k]).abs().max().item())
            frozen_diffs[f"{mod_name}.{k}"] = diff
            assert diff == 0.0, f"FROZEN WEIGHT MODIFIED: {mod_name}.{k} diff={diff}"
    for buf_name in ("log_std", "residual_scale", "std0", "log_std0"):
        diff = float((getattr(actor, buf_name) - getattr(base_v5_actor, buf_name)).abs().max().item())
        frozen_diffs[buf_name] = diff
        assert diff == 0.0, f"FROZEN BUFFER MODIFIED: {buf_name} diff={diff}"
    max_frozen_diff = max(frozen_diffs.values())
    print(f"Verified exact frozen arm/buffer max abs diff = {max_frozen_diff}", flush=True)

    # Counterfactual Z-shortcut falsification on training distribution (nominal a_bc_jaw = 0.42)
    A_BC_NOM = 0.42
    with torch.no_grad():
        def eval_cf(k: str, z_val: float) -> dict:
            cb = feats_gpu[k]["cb"]
            zv = torch.full((len(cb), 1), z_val, device=device)
            jl, lv, lz = actor.jaw_components(cb, zv)
            dg = torch.tanh(jl).clamp(-1.0, 0.0)
            pred = (A_BC_NOM * (1.0 + dg)).cpu().numpy()
            return {
                "mean_pred_jaw": round(float(pred.mean()), 5),
                "max_pred_jaw": round(float(pred.max()), 5),
                "min_pred_jaw": round(float(pred.min()), 5),
                "mean_jaw_logit": round(float(jl.mean().item()), 3),
                "mean_l_vis": round(float(lv.mean().item()), 3),
                "mean_l_z": round(float(lz.mean().item()), 3),
            }

        cf_checks = {
            "sim_empty_at_z20": eval_cf("sim_empty", 20.0),
            "real_empty_at_z20": eval_cf("real_empty", 20.0),
            "sim_grasp_at_z65": eval_cf("sim_grasp", 65.0),
            "real_grasp_at_z65": eval_cf("real_grasp", 65.0),
            "sim_grasp_at_z20": eval_cf("sim_grasp", 20.0),
            "real_grasp_at_z20": eval_cf("real_grasp", 20.0),
        }
    cf_pass = bool(
        cf_checks["sim_empty_at_z20"]["max_pred_jaw"] < 0.05
        and cf_checks["real_empty_at_z20"]["max_pred_jaw"] < 0.05
        and cf_checks["sim_grasp_at_z65"]["max_pred_jaw"] < 0.05
        and cf_checks["real_grasp_at_z65"]["max_pred_jaw"] < 0.05
        and cf_checks["sim_grasp_at_z20"]["min_pred_jaw"] >= 0.30
        and cf_checks["real_grasp_at_z20"]["min_pred_jaw"] >= 0.30
    )
    print(f"Counterfactual Z-shortcut falsification pass = {cf_pass}", flush=True)
    for k, v in cf_checks.items():
        print(f"  [CF {k:20s}] pred_jaw mean={v['mean_pred_jaw']:.4f} min={v['min_pred_jaw']:.4f} max={v['max_pred_jaw']:.4f} (l_vis={v['mean_l_vis']:+.2f}, l_z={v['mean_l_z']:+.2f})", flush=True)

    ckpt_name = "v5_s43_stage3c_r1_actor.pt" if args.round == 1 else "v5_s43_stage3c_actor.pt"
    ckpt_path = STAGE3C_DIR / ckpt_name
    meta = {
        "round": args.round,
        "seed": args.seed,
        "steps": args.steps,
        "n_trainable_params": n_trainable,
        "z_thresh_mm": round(float(actor.z_thresh_mm.item()), 4),
        "z_slope": round(float(math.exp(actor.log_z_slope.item())), 4),
        "max_frozen_arm_diff": max_frozen_diff,
        "cf_z_shortcut_pass": cf_pass,
    }
    save_stage3c_checkpoint(ckpt_path, actor, base_ckpt["base_checkpoint"], meta=meta)

    files_path = STAGE3C_DIR / (f"stage3c_train_files_r{args.round}.json" if args.round == 1 else "stage3c_train_files.json")
    files_path.write_text(json.dumps({"round": args.round, "n_files": len(train_files), "files": train_files}, indent=2), encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "round": args.round,
        "checkpoint": file_record(ckpt_path),
        "base_v5_final": file_record(V5_S43_FINAL),
        "n_trainable_params": n_trainable,
        "z_thresh_mm": round(float(actor.z_thresh_mm.item()), 4),
        "z_slope": round(float(math.exp(actor.log_z_slope.item())), 4),
        "max_frozen_arm_diff": max_frozen_diff,
        "raw_counts": raw_counts,
        "aug_counts": aug_counts,
        "r2_shadow_mined": r2_shadow_mined,
        "cf_z_shortcut_checks": cf_checks,
        "cf_z_shortcut_pass": cf_pass,
        "n_train_files": len(train_files),
    }
    sum_path = STAGE3C_DIR / (f"stage3c_train_summary_r{args.round}.json" if args.round == 1 else "stage3c_train_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Round {args.round} checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
