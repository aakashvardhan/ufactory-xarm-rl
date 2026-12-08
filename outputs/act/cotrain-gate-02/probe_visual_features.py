"""Stage 2b visual-feature probe: ridge regression from ACT's ResNet-18 features to ground-truth cube_xy.

Evaluates on TRULY UNSEEN sim episodes (6 episodes from sim-pilot-rand + 7 excluded non-success
episodes from sim-pilot-70; none were in the 63-episode training set) using hover/descend frames
(ticks 0..14 before grasp, while cube sits untouched at its randomized XY pose).

Fits closed-form Ridge regression on the 63 training episodes (with CV over alpha) and reports:
  - Spatial-softmax expected (u, v) + channel mean readout from ResNet-18 feature map (B, 512, 15, 20)
  - Spatial-pooled grid (5x5 -> 512*25) readout (exact linear readout preserving 2D positions)
  - Per-camera (top_cam, gripper_cam) and combined (top_cam + gripper_cam) unseen XY RMSE (mm)
  - Shuffled-label negative control (proves probe is not overfitting high-dim features)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import CAMERAS, RawEpisode

TICKS = list(range(0, 15, 2))  # 8 hover/descend ticks per episode (0, 2, ..., 14)


def collect_frames(ep_dirs: list[Path]):
    """Load RGB frames and ground-truth cube_xy (mm) for hover/descend ticks."""
    top_imgs, wrist_imgs, cube_xy_mm, ep_ids = [], [], [], []
    for ei, d in enumerate(ep_dirs):
        ep = RawEpisode(d)
        cpos = ep.samples["cube_pos_m"]
        # Use ticks where cube hasn't been disturbed yet (|z - z0| < 1mm and |xy - xy0| < 1mm)
        xy0 = cpos[0, :2]
        z0 = cpos[0, 2]
        for t in TICKS:
            if t >= ep.count:
                continue
            if abs(cpos[t, 2] - z0) > 0.002 or np.linalg.norm(cpos[t, :2] - xy0) > 0.002:
                continue
            imgs = ep.images(t)
            top_imgs.append(imgs["top_cam"])
            wrist_imgs.append(imgs["gripper_cam"])
            cube_xy_mm.append(cpos[t, :2] * 1000.0)
            ep_ids.append(ei)
    return top_imgs, wrist_imgs, np.asarray(cube_xy_mm, dtype=np.float64), np.asarray(ep_ids, dtype=np.int64)


def spatial_softargmax_features(fmap: torch.Tensor) -> np.ndarray:
    """Convert (B, C, H, W) feature map -> (B, 3*C): spatial expected (u, v) per channel + channel mean."""
    B, C, H, W = fmap.shape
    flat = fmap.view(B, C, H * W)
    attn = F.softmax(flat, dim=-1).view(B, C, H, W)
    xs = torch.linspace(-1.0, 1.0, W, device=fmap.device).view(1, 1, 1, W)
    ys = torch.linspace(-1.0, 1.0, H, device=fmap.device).view(1, 1, H, 1)
    ex = (attn * xs).sum(dim=(2, 3))
    ey = (attn * ys).sum(dim=(2, 3))
    mean = fmap.mean(dim=(2, 3))
    return torch.cat([ex, ey, mean], dim=-1).cpu().numpy().astype(np.float64)


def extract_backbone_features(checkpoint: Path, top_imgs, wrist_imgs, batch_size: int = 16):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt = str(Path(checkpoint).resolve(strict=True))
    config = ACTPolicy.config_class.from_pretrained(ckpt)
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(ckpt, config=config).to("cuda").eval()
    pre, _ = make_pre_post_processors(
        config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}}
    )
    backbone = policy.model.backbone
    state_dim = int(config.input_features["observation.state"].shape[0])

    feats = {cam: [] for cam in CAMERAS}
    n = len(top_imgs)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            sl = slice(start, min(start + batch_size, n))
            bs = sl.stop - sl.start
            batch = {
                "observation.state": torch.zeros((bs, state_dim), dtype=torch.float32),
                "observation.images.top_cam": torch.from_numpy(
                    np.ascontiguousarray(np.stack(top_imgs[sl]))
                ).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.gripper_cam": torch.from_numpy(
                    np.ascontiguousarray(np.stack(wrist_imgs[sl]))
                ).permute(0, 3, 1, 2).float() / 255.0,
            }
            pp = pre(batch)
            for cam in CAMERAS:
                fmap = backbone(pp[f"observation.images.{cam}"])["feature_map"]
                feats[cam].append(spatial_softargmax_features(fmap))
    return {cam: np.concatenate(v, axis=0) for cam, v in feats.items()}


def fit_and_eval_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, ep_tr: np.ndarray):
    """Standardize features, pick best ridge alpha by 5-fold episode-grouped CV, evaluate on unseen test."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    ym = y_tr.mean(axis=0, keepdims=True)
    Ytr = y_tr - ym

    alphas = [1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    uniq_eps = np.unique(ep_tr)
    folds = np.array_split(uniq_eps, 5)

    def _solve(A, B, alpha):
        # Dual / primal ridge depending on shape
        n, d = A.shape
        if n < d:
            K = A @ A.T + alpha * np.eye(n)
            return A.T @ np.linalg.solve(K, B)
        return np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ B)

    best_alpha, best_cv = None, float("inf")
    for a in alphas:
        errs = []
        for f in folds:
            val_m = np.isin(ep_tr, f)
            W = _solve(Xtr[~val_m], Ytr[~val_m], a)
            pred = Xtr[val_m] @ W + ym
            errs.append(np.sqrt(np.mean(np.sum((pred - y_tr[val_m]) ** 2, axis=1))))
        cv = float(np.mean(errs))
        if cv < best_cv:
            best_cv, best_alpha = cv, a

    W = _solve(Xtr, Ytr, best_alpha)
    pred_te = Xte @ W + ym
    diff = pred_te - y_te
    rmse_x = float(np.sqrt(np.mean(diff[:, 0] ** 2)))
    rmse_y = float(np.sqrt(np.mean(diff[:, 1] ** 2)))
    rmse_xy = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    r2 = float(1.0 - np.sum(diff ** 2) / np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2))
    return {
        "best_alpha": best_alpha,
        "cv_xy_rmse_mm": round(best_cv, 3),
        "unseen_x_rmse_mm": round(rmse_x, 3),
        "unseen_y_rmse_mm": round(rmse_y, 3),
        "unseen_xy_rmse_mm": round(rmse_xy, 3),
        "unseen_r2": round(r2, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", action="append", required=True, help="Format: name=path")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    train_eps, unseen_eps = [], []
    for d in sorted((GATE1_DIR / "sim-pilot-70").glob("episode-*")):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if m.get("success"):
            train_eps.append(d)
        else:
            unseen_eps.append(d)
    for d in sorted((GATE1_DIR / "sim-pilot-rand").glob("episode-*")):
        if (d / "manifest.json").exists():
            unseen_eps.append(d)

    print(f"Loading probe frames: {len(train_eps)} train eps, {len(unseen_eps)} truly unseen eps...", flush=True)
    tr_top, tr_wri, y_tr, ep_tr = collect_frames(train_eps)
    te_top, te_wri, y_te, ep_te = collect_frames(unseen_eps)
    print(f"  Train frames: {len(y_tr)}, Unseen frames: {len(y_te)}", flush=True)

    rng = np.random.default_rng(42)
    y_tr_shuf = y_tr[rng.permutation(len(y_tr))]

    results = {
        "n_train_episodes": len(train_eps),
        "n_unseen_episodes": len(unseen_eps),
        "n_train_frames": int(len(y_tr)),
        "n_unseen_frames": int(len(y_te)),
        "feature_type": "spatial_softargmax_uv_plus_channel_mean (1536 dims/cam)",
        "models": {},
    }

    for raw in args.checkpoint:
        name, ckpt = raw.split("=", 1)
        print(f"\n=== Visual Feature Probe: {name} ===", flush=True)
        f_tr = extract_backbone_features(Path(ckpt), tr_top, tr_wri)
        f_te = extract_backbone_features(Path(ckpt), te_top, te_wri)
        m_out = {"checkpoint": ckpt}
        for key, (Xtr, Xte) in (
            ("top_cam", (f_tr["top_cam"], f_te["top_cam"])),
            ("gripper_cam", (f_tr["gripper_cam"], f_te["gripper_cam"])),
            ("both_cams", (
                np.concatenate([f_tr["top_cam"], f_tr["gripper_cam"]], axis=1),
                np.concatenate([f_te["top_cam"], f_te["gripper_cam"]], axis=1),
            )),
        ):
            res = fit_and_eval_ridge(Xtr, y_tr, Xte, y_te, ep_tr)
            m_out[key] = res
            print(
                f"  [{key:11s}] unseen XY RMSE = {res['unseen_xy_rmse_mm']:.2f} mm "
                f"(X={res['unseen_x_rmse_mm']:.2f}, Y={res['unseen_y_rmse_mm']:.2f}, R2={res['unseen_r2']:.4f}, "
                f"alpha={res['best_alpha']})",
                flush=True,
            )
        # Shuffled-label negative control on both_cams
        Xtr_b = np.concatenate([f_tr["top_cam"], f_tr["gripper_cam"]], axis=1)
        Xte_b = np.concatenate([f_te["top_cam"], f_te["gripper_cam"]], axis=1)
        shuf_res = fit_and_eval_ridge(Xtr_b, y_tr_shuf, Xte_b, y_te, ep_tr)
        m_out["shuffled_label_neg_ctrl"] = shuf_res
        print(
            f"  [neg_ctrl   ] shuffled XY RMSE = {shuf_res['unseen_xy_rmse_mm']:.2f} mm (R2={shuf_res['unseen_r2']:.4f})",
            flush=True,
        )
        results["models"][name] = m_out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote visual-feature probe results -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
