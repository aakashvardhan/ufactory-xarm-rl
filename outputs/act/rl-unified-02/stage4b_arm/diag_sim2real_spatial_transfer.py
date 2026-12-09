"""Diagnostic: Does frozen r18pt-30k ResNet-18 layer4 (15x20) spatial cube localization transfer
zero-shot from 63 ds-sim-trimmed randomized-cube episodes (+ photometric augs) to held-out real p1_wb3200_*?

Strictly offline; zero training on p1_wb3200_*.
"""
from __future__ import annotations

import json
import os
import sys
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
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

for p in (ROOT, UNIFIED_DIR, STAGE3C_DIR, AUDIT_DIR, GATE1_DIR, SHADOW_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm, load_pass_frames_and_states
from audit_v2_gate_b_linear_photometric import bradford_wb_matrix_linrgb
from eval_cotrain_shadow import P1_WB3200
from stage3c_model import load_stage3c_actor

PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
DS_SIM_TRIMMED_JSON = ROOT / "outputs/act/cotrain-gate-02/ds-sim-trimmed/act-dataset.json"


def apply_linear_photometric_gpu(t_chw: torch.Tensor, gain: float, wb_delta_k: float, base_k: float = 3200.0) -> torch.Tensor:
    if abs(gain - 1.0) < 1e-9 and abs(wb_delta_k) < 1e-9:
        return t_chw
    lin = torch.where(t_chw <= 0.04045, t_chw / 12.92, ((t_chw + 0.055) / 1.055).pow(2.4))
    M = torch.as_tensor(bradford_wb_matrix_linrgb(base_k, base_k + wb_delta_k), dtype=t_chw.dtype, device=t_chw.device) * float(gain)
    lin = torch.einsum("ij,bjhw->bihw", M, lin).clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.pow(1.0 / 2.4) - 0.055)
    return torch.round(srgb.clamp(0.0, 1.0) * 255.0) / 255.0


@torch.no_grad()
def extract_spatial_feat(extractor, imgs_u8: np.ndarray, cam_key: str, augs: list[tuple[float, float]]) -> np.ndarray:
    """Extract normalized 3x4 spatial-grid pooled layer4 features (512 * 12 = 6144-d) with per-frame spatial L2 norm."""
    device = extractor.device_str
    dummy_st = torch.zeros((1, 8), dtype=torch.float32, device=device)
    out = []
    bs = 32
    for s in range(0, len(imgs_u8), bs):
        sl = slice(s, min(s + bs, len(imgs_u8)))
        t_base = torch.from_numpy(np.ascontiguousarray(imgs_u8[sl])).to(device=device).permute(0, 3, 1, 2).float() / 255.0
        b = t_base.shape[0]
        for g, dk in augs:
            t_img = apply_linear_photometric_gpu(t_base, g, dk)
            batch = {
                "observation.state": dummy_st.expand(b, 8),
                "observation.images.top_cam": t_img,
                "observation.images.gripper_cam": t_img,
            }
            pp = extractor.pre(batch)
            fmap = extractor.policy.model.backbone(pp[f"observation.images.{cam_key}"])["feature_map"].float()  # (B,512,15,20)
            # Subtract per-frame spatial mean (lighting-invariant spatial contrast map!) then pool to 3x4 grid
            fmap_c = fmap - fmap.mean(dim=(2, 3), keepdim=True)
            grid = F.adaptive_avg_pool2d(fmap_c, (3, 4))  # (B, 512, 3, 4)
            vec = F.normalize(grid.reshape(b, -1), dim=-1)
            out.append(vec.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def main():
    extractor, _, _ = load_stage3c_actor(PINNED_STAGE3C_CKPT, device="cuda")
    ds_sim = json.loads(DS_SIM_TRIMMED_JSON.read_text(encoding="utf-8"))

    # Collect sim frames around Z in [50, 160] mm (t = 0..14) with ground-truth cube XY relative to TCP XY
    sim_tops, sim_wris, sim_dxy_mm = [], [], []
    for e in ds_sim["episodes"]:
        ep_dir = Path(e["path"])
        s = np.load(ep_dir / "samples.npz", allow_pickle=False)
        st = s["state"][:15].astype(np.float64)
        fk = fk_batch_mm(st[:, :7])
        # Grasp XY in robot base frame = FK at min-Z frame of this episode
        st_all = s["state"][: int(e["export_stop_raw_frame"])].astype(np.float64)
        fk_all = fk_batch_mm(st_all[:, :7])
        i_minz = int(np.argmin(fk_all[:40, 2]))
        cube_xy_mm = fk_all[i_minz, :2]

        for idx in (0, 4, 8, 11, 13):
            sim_tops.append(np.asarray(Image.open(ep_dir / "top_cam" / f"{idx:06d}.png").convert("RGB"), dtype=np.uint8))
            sim_wris.append(np.asarray(Image.open(ep_dir / "gripper_cam" / f"{idx:06d}.png").convert("RGB"), dtype=np.uint8))
            sim_dxy_mm.append(cube_xy_mm - fk[idx, :2])

    sim_tops = np.stack(sim_tops, axis=0)
    sim_wris = np.stack(sim_wris, axis=0)
    sim_dxy_mm = np.asarray(sim_dxy_mm, dtype=np.float32)

    augs = [(1.0, 0.0), (0.8, -400.0), (1.2, +400.0)]
    X_wri = extract_spatial_feat(extractor, sim_wris, "gripper_cam", augs)
    X_top = extract_spatial_feat(extractor, sim_tops, "top_cam", augs)
    Y_list = []
    for s in range(0, len(sim_dxy_mm), 32):
        sl = slice(s, min(s + 32, len(sim_dxy_mm)))
        for _ in augs:
            Y_list.append(sim_dxy_mm[sl])
    Y = np.concatenate(Y_list, axis=0)

    # Load held-out p1_wb3200_* (zero training!)
    p1_data = {k: load_pass_frames_and_states(SHADOW_DIR / v) for k, v in P1_WB3200.items()}
    dirs = [("x_plus20", 0, +20.0), ("x_minus20", 0, -20.0), ("y_plus20", 1, +20.0), ("y_minus20", 1, -20.0)]

    for cam_name, X_sim, cam_key, p_idx in (("gripper_cam", X_wri, "gripper_cam", 2), ("top_cam", X_top, "top_cam", 1)):
        # Closed-form Ridge regression on sim only
        Xt = torch.as_tensor(X_sim, dtype=torch.float32, device="cuda")
        Yt = torch.as_tensor(Y, dtype=torch.float32, device="cuda")
        lam = 1.0
        I = torch.eye(Xt.shape[1], device="cuda")
        W = torch.linalg.solve(Xt.T @ Xt + lam * I, Xt.T @ Yt)  # (D, 2)
        b = Yt.mean(dim=0) - Xt.mean(dim=0) @ W

        # Center prediction on real p1_wb3200_center
        c_imgs = np.stack(p1_data["center"][p_idx], axis=0)
        Xc = torch.as_tensor(extract_spatial_feat(extractor, c_imgs, cam_key, [(1.0, 0.0)]), device="cuda")
        pred_c = (Xc @ W + b).mean(dim=0).cpu().numpy()

        gains = []
        agrees = 0
        details = []
        for dname, axis, shift in dirs:
            d_imgs = np.stack(p1_data[dname][p_idx], axis=0)
            Xd = torch.as_tensor(extract_spatial_feat(extractor, d_imgs, cam_key, [(1.0, 0.0)]), device="cuda")
            pred_d = (Xd @ W + b).mean(dim=0).cpu().numpy()
            delta = pred_d - pred_c
            g = float(delta[axis] / shift)
            gains.append(g)
            agrees += int(g > 0.0)
            details.append(f"{dname}:{g:+.3f}")
        print(
            f"[Sim->Real Zero-Shot Ridge on {cam_name:11s} layer4 3x4] "
            f"sign={agrees}/4 | mean_gain={np.mean(gains):+.4f} | " + " ".join(details),
            flush=True,
        )


if __name__ == "__main__":
    main()
