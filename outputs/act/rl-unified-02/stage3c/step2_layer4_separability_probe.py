"""Stage 3c Step 2: Frozen-layer4 Separability Probe (Trajectory-Grouped CV).

Strictly offline. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
Strictly holds out p2_*, p1_wb3200_*, p3_cube_present* (asserted on every file path).

Compares frozen r18pt-30k layer4 (512, 15, 20) feature representations via trajectory-grouped CV:
  (a)  contrast_512          : wrist_center - wrist_border (Stage 3b baseline)
  (b1) center_border_1024    : [wrist_center, wrist_border]
  (b2) spatial_3x4_6144      : AdaptiveAvgPool2d((3, 4)) flattened
  (c1) contrast_512 + tcp_z  : (a) + analytical FK tcp_z from q1..q7 (NO jaw_meas)
  (c2) center_border + tcp_z : (b1) + tcp_z
  (c3) spatial_3x4 + tcp_z   : (b2) + tcp_z

Evaluates both Linear and compact MLP (LayerNorm+Tanh) probes on separating:
  - Class 0: High/low-Z empty (sim cl100 empty + sim_zladder_empty + real p3_cube_absent)
  - Class 1: Pre-entry cube (Z > 48 mm, cube_between_fingers == False, sim + train-only real ds-cotrain)
  - Class 2: In-grasp cube (Z <= 42 mm, cube_between_fingers == True, sim + train-only real ds-cotrain)
and checks counterfactual Z-shortcut falsification on held-out folds.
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

from act_rl_unified import FrozenACTExtractor
from analyze_shadow_audit import fk_tcp_mm, load_pass_frames_and_states
from audit_v2_common import BASE_MODEL_DIR
from xarm_twin.act_data import orient_usb_rgb

FORBIDDEN_EVAL_TOKENS = (
    "p2_cube_absent",
    "p2_cube_present",
    "p1_wb3200_",
    "p3_cube_present",
)


def assert_not_eval_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    for tok in FORBIDDEN_EVAL_TOKENS:
        if tok in s:
            raise RuntimeError(f"DATA LEAKAGE BLOCKED: attempted to load eval path {s}")
    return str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else s


@torch.no_grad()
def extract_layer4_features(
    extractor: FrozenACTExtractor, imgs_u8: np.ndarray, batch_size: int = 32
) -> dict[str, np.ndarray]:
    """Extract frozen r18pt-30k layer4 pooled features: contrast_512, center_512, border_512, spatial_3x4."""
    extractor.policy.eval()
    n = len(imgs_u8)
    wc_list, wb_list, sp_list = [], [], []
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
        wc = fmap[:, :, cm].mean(dim=-1)
        wb = fmap[:, :, bm].mean(dim=-1)
        sp = F.adaptive_avg_pool2d(fmap, (3, 4)).flatten(1)
        wc_list.append(wc.cpu().numpy())
        wb_list.append(wb.cpu().numpy())
        sp_list.append(sp.cpu().numpy())
    wc_all = np.concatenate(wc_list, axis=0)
    wb_all = np.concatenate(wb_list, axis=0)
    sp_all = np.concatenate(sp_list, axis=0)
    return {
        "wc": wc_all,
        "wb": wb_all,
        "contrast": wc_all - wb_all,
        "center_border": np.concatenate([wc_all, wb_all], axis=1),
        "spatial_3x4": sp_all,
    }


def load_probe_dataset() -> dict:
    """Load strictly allowed raw primary data for trajectory-grouped separability probing."""
    harvest_dir = STAGE3C_DIR / "harvest_r0"
    zladder_cube_p = STAGE3B_DIR / "sim_traces" / "zladder" / "sim_zladder_frames.npz"
    zladder_emp_p = harvest_dir / "sim_zladder_empty_frames.npz"

    imgs_all = []
    z_all = []
    y3_all = []     # 0=empty, 1=pre-entry cube (Z>48mm), 2=in-grasp cube (Z<=42mm)
    dom_all = []    # 0=sim, 1=real
    grp_all = []    # trajectory group string
    used_files = []

    # 1. Harvested cl100 empty trajectories
    for p in sorted(harvest_dir.glob("empty_*.npz")):
        used_files.append(assert_not_eval_path(p))
        d = np.load(p)
        g = d["gripper_cam"]
        z = d["tcp_base_fk_mm"][:, 2]
        # Exclude closed-finger frames in empty_nom_s3b? Keep ALL ticks (0..99) for true cl100 distribution,
        # or note that open-jaw empty trajectories have jaw_meas ~ 0 across all 100 ticks.
        n = len(g)
        imgs_all.append(g)
        z_all.append(z)
        y3_all.append(np.zeros(n, dtype=np.int64))
        dom_all.append(np.zeros(n, dtype=np.int64))
        grp_all.extend([p.stem] * n)

    # 2. Harvested cl100 cube-present trajectories
    for p in sorted(harvest_dir.glob("cube_*.npz")):
        used_files.append(assert_not_eval_path(p))
        d = np.load(p)
        g = d["gripper_cam"]
        z = d["tcp_base_fk_mm"][:, 2]
        between = d["cube_between_fingers"].astype(bool)
        jmeas = d["jaw_meas"]
        # Only approach/grasp-initiation frames (before gripper is already latched closed in lift/carry)
        # Pre-entry: not between AND z > 48 mm AND jmeas < 0.15
        # In-grasp: between AND z <= 42 mm
        pre_mask = (~between) & (z > 48.0) & (jmeas < 0.15)
        grasp_mask = between & (z <= 42.0)
        sel = pre_mask | grasp_mask
        if sel.any():
            y = np.where(grasp_mask[sel], 2, 1).astype(np.int64)
            imgs_all.append(g[sel])
            z_all.append(z[sel])
            y3_all.append(y)
            dom_all.append(np.zeros(int(sel.sum()), dtype=np.int64))
            grp_all.extend([p.stem] * int(sel.sum()))

    # 3. Sim Z-ladder (cube + empty)
    for p, is_empty in ((zladder_cube_p, False), (zladder_emp_p, True)):
        used_files.append(assert_not_eval_path(p))
        d = np.load(p)
        g = d["gripper_cam"]
        z = np.array([fk_tcp_mm(st[:7])[2] for st in d["state"]], dtype=np.float64)
        if is_empty:
            imgs_all.append(g)
            z_all.append(z)
            y3_all.append(np.zeros(len(g), dtype=np.int64))
            dom_all.append(np.zeros(len(g), dtype=np.int64))
            grp_all.extend(["sim_zladder_empty"] * len(g))
        else:
            pre_m = z > 48.0
            grasp_m = z <= 42.0
            sel = pre_m | grasp_m
            y = np.where(grasp_m[sel], 2, 1).astype(np.int64)
            imgs_all.append(g[sel])
            z_all.append(z[sel])
            y3_all.append(y)
            dom_all.append(np.zeros(int(sel.sum()), dtype=np.int64))
            grp_all.extend(["sim_zladder_cube"] * int(sel.sum()))

    # 4. Real empty: p3_cube_absent (orient_usb_rgb-corrected)
    p3a_dir = SHADOW_DIR / "p3_cube_absent"
    assert_not_eval_path(p3a_dir)
    _, _, _, q_p3a, _, _ = load_pass_frames_and_states(p3a_dir)
    p3a_fps = sorted((p3a_dir / "frames").glob("*_wrist_raw.npy"))
    p3a_imgs = []
    for fp in p3a_fps:
        used_files.append(assert_not_eval_path(fp))
        p3a_imgs.append(orient_usb_rgb("gripper_cam", np.load(fp)))
    p3a_imgs = np.stack(p3a_imgs, axis=0)
    z_p3a = np.array([fk_tcp_mm(q)[2] for q in q_p3a], dtype=np.float64)
    # Split p3_cube_absent into 2 temporal halves (descent vs ascent) for trajectory-grouped CV
    mid = len(p3a_imgs) // 2
    imgs_all.append(p3a_imgs)
    z_all.append(z_p3a)
    y3_all.append(np.zeros(len(p3a_imgs), dtype=np.int64))
    dom_all.append(np.ones(len(p3a_imgs), dtype=np.int64))
    grp_all.extend(["p3_cube_absent_h1"] * mid + ["p3_cube_absent_h2"] * (len(p3a_imgs) - mid))

    # 5. Train-only real ds-cotrain episodes (ep 63..70): pre-entry (Z>48mm, jaw<0.05) vs in-grasp (Z<=42mm)
    p_ds = DS_COTRAIN_DIR / "act-dataset.json"
    used_files.append(assert_not_eval_path(p_ds))
    ds_meta = json.loads(p_ds.read_text(encoding="utf-8"))
    for ep in [e for e in ds_meta["episodes"] if e["source"] == "real"]:
        ep_dir = Path(ep["path"])
        p_samp = ep_dir / "samples.npz"
        used_files.append(assert_not_eval_path(p_samp))
        s = np.load(p_samp)
        st = s["state"]
        jaw = st[:, 7]
        z = np.array([fk_tcp_mm(q[:7])[2] for q in st], dtype=np.float64)
        closed = np.flatnonzero(jaw >= 0.05)
        c0 = int(closed[0])
        # Pre-entry approach before c0 with Z > 48 mm (subsampled stride 4)
        pre_idxs = [i for i in range(0, c0, 4) if z[i] > 48.0 and jaw[i] < 0.05]
        # In-grasp window around c0 where Z <= 42 mm (stride 2)
        grasp_idxs = [i for i in range(max(0, c0 - 20), min(len(jaw), c0 + 16), 2) if z[i] <= 42.0]
        sel_idxs = pre_idxs + grasp_idxs
        if not sel_idxs:
            continue
        ep_imgs = []
        for idx in sel_idxs:
            fp = ep_dir / "gripper_cam" / f"{idx:06d}.npy"
            used_files.append(assert_not_eval_path(fp))
            ep_imgs.append(np.load(fp))
        imgs_all.append(np.stack(ep_imgs, axis=0))
        z_all.append(z[sel_idxs])
        y3_all.append(np.array([1] * len(pre_idxs) + [2] * len(grasp_idxs), dtype=np.int64))
        dom_all.append(np.ones(len(sel_idxs), dtype=np.int64))
        grp_all.extend([f"real_ep_{int(ep['dataset_episode'])}"] * len(sel_idxs))

    return {
        "imgs": np.concatenate(imgs_all, axis=0),
        "z_mm": np.concatenate(z_all, axis=0),
        "y3": np.concatenate(y3_all, axis=0),
        "domain": np.concatenate(dom_all, axis=0),
        "groups": np.array(grp_all),
        "used_files": sorted(set(used_files)),
    }


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact Mann-Whitney U
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n1, n0 = len(pos), len(neg)
    u = ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def fit_and_eval_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    is_mlp: bool,
    device: str,
    seed: int = 43,
    steps: int = 500,
) -> tuple[nn.Module, np.ndarray]:
    torch.manual_seed(seed)
    d = X_tr.shape[1]
    if is_mlp:
        model = nn.Sequential(
            nn.Linear(d, 64),
            nn.LayerNorm(64),
            nn.Tanh(),
            nn.Linear(64, 1),
        ).to(device)
    else:
        model = nn.Linear(d, 1).to(device)

    # Standardize using train fold stats (for fair comparison across 512 / 1024 / 6144 dims)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xv = torch.from_numpy(((X_va - mu) / sd).astype(np.float32)).to(device)

    # Balanced pos_weight
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = max(1, int((y_tr == 0).sum()))
    pos_w = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3 if is_mlp else 1e-2, weight_decay=2e-2)
    for _ in range(steps):
        opt.zero_grad()
        logits = model(Xt).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_w)
        loss.backward()
        opt.step()

    with torch.no_grad():
        va_probs = torch.sigmoid(model(Xv).squeeze(-1)).cpu().numpy()
    return (model, mu, sd), va_probs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading probe dataset (strictly train-only)...", flush=True)
    ds = load_probe_dataset()
    n = len(ds["imgs"])
    y3 = ds["y3"]
    y_bin = (y3 == 2).astype(np.int64)  # 1 = in-grasp cube (ALLOW), 0 = empty or pre-entry (SUPPRESS)
    dom = ds["domain"]
    z_mm = ds["z_mm"]
    groups = ds["groups"]

    print(
        f"Loaded {n} frames across {len(np.unique(groups))} trajectories: "
        f"sim_empty={int(((y3==0)&(dom==0)).sum())}, real_empty={int(((y3==0)&(dom==1)).sum())}, "
        f"sim_pre={int(((y3==1)&(dom==0)).sum())}, real_pre={int(((y3==1)&(dom==1)).sum())}, "
        f"sim_grasp={int(((y3==2)&(dom==0)).sum())}, real_grasp={int(((y3==2)&(dom==1)).sum())}",
        flush=True,
    )

    extractor = FrozenACTExtractor(BASE_MODEL_DIR, masked_jaw=True, device=device)
    feats = extract_layer4_features(extractor, ds["imgs"], batch_size=32)
    z_norm = ((z_mm - 50.0) / 50.0).astype(np.float32)[:, None]

    # Build 4 balanced trajectory-grouped folds (stratified by group type so every fold has empty+pre+grasp & sim+real)
    uniq_groups = sorted(np.unique(groups).tolist())
    fold_of_group = {}
    # Assign groups round-robin within each prefix category
    for prefix in ("empty_", "cube_", "sim_zladder_", "p3_cube_absent_", "real_ep_"):
        gs = [g for g in uniq_groups if g.startswith(prefix)]
        for idx, g in enumerate(gs):
            fold_of_group[g] = idx % 4
    fold_ids = np.array([fold_of_group[g] for g in groups], dtype=np.int64)

    configs = [
        ("a_contrast_512", feats["contrast"], False),
        ("b1_center_border_1024", feats["center_border"], False),
        ("b2_spatial_3x4_6144", feats["spatial_3x4"], False),
        ("c1_contrast_512_plus_z", np.concatenate([feats["contrast"], z_norm], axis=1), True),
        ("c2_center_border_1024_plus_z", np.concatenate([feats["center_border"], z_norm], axis=1), True),
        ("c3_spatial_3x4_6144_plus_z", np.concatenate([feats["spatial_3x4"], z_norm], axis=1), True),
    ]

    results = {}
    for name, X, uses_z in configs:
        results[name] = {}
        for head_kind, is_mlp in (("linear", False), ("mlp64", True)):
            oof_probs = np.zeros(n, dtype=np.float64)
            cf_emp_lowz = []
            cf_cube_highz = []
            cf_cube_lowz = []

            for f in range(4):
                va_m = fold_ids == f
                tr_m = ~va_m
                (model, mu, sd), va_p = fit_and_eval_fold(
                    X[tr_m], y_bin[tr_m], X[va_m], y_bin[va_m], is_mlp=is_mlp, device=device, seed=43 + f
                )
                oof_probs[va_m] = va_p

                if uses_z:
                    # Counterfactual Z-shortcut probe on held-out fold:
                    # 1. Empty images paired with Z = 20 mm
                    emp_va = X[va_m & (y3 == 0)].copy()
                    if len(emp_va) > 0:
                        emp_va[:, -1] = (20.0 - 50.0) / 50.0
                        with torch.no_grad():
                            p = torch.sigmoid(model(torch.from_numpy(((emp_va - mu) / sd).astype(np.float32)).to(device)).squeeze(-1)).cpu().numpy()
                        cf_emp_lowz.append(p)
                    # 2. In-grasp cube images paired with Z = 65 mm vs Z = 20 mm
                    cube_va = X[va_m & (y3 == 2)].copy()
                    if len(cube_va) > 0:
                        cube_hi = cube_va.copy()
                        cube_hi[:, -1] = (65.0 - 50.0) / 50.0
                        cube_lo = cube_va.copy()
                        cube_lo[:, -1] = (20.0 - 50.0) / 50.0
                        with torch.no_grad():
                            p_hi = torch.sigmoid(model(torch.from_numpy(((cube_hi - mu) / sd).astype(np.float32)).to(device)).squeeze(-1)).cpu().numpy()
                            p_lo = torch.sigmoid(model(torch.from_numpy(((cube_lo - mu) / sd).astype(np.float32)).to(device)).squeeze(-1)).cpu().numpy()
                        cf_cube_highz.append(p_hi)
                        cf_cube_lowz.append(p_lo)

            pred = oof_probs >= 0.5
            auroc = compute_auroc(y_bin, oof_probs)
            m_sim_emp = (y3 == 0) & (dom == 0)
            m_real_emp = (y3 == 0) & (dom == 1)
            m_sim_pre = (y3 == 1) & (dom == 0)
            m_real_pre = (y3 == 1) & (dom == 1)
            m_sim_gr = (y3 == 2) & (dom == 0)
            m_real_gr = (y3 == 2) & (dom == 1)

            rec = {
                "dim": int(X.shape[1]),
                "uses_z": bool(uses_z),
                "auroc": round(auroc, 5),
                "sim_empty_fp_rate": round(float(pred[m_sim_emp].mean()), 4),
                "real_empty_fp_rate": round(float(pred[m_real_emp].mean()), 4),
                "sim_pre_entry_fp_rate": round(float(pred[m_sim_pre].mean()), 4),
                "real_pre_entry_fp_rate": round(float(pred[m_real_pre].mean()), 4),
                "sim_in_grasp_recall": round(float(pred[m_sim_gr].mean()), 4),
                "real_in_grasp_recall": round(float(pred[m_real_gr].mean()), 4),
            }
            if uses_z:
                e_lo = np.concatenate(cf_emp_lowz) if cf_emp_lowz else np.array([np.nan])
                c_hi = np.concatenate(cf_cube_highz) if cf_cube_highz else np.array([np.nan])
                c_lo = np.concatenate(cf_cube_lowz) if cf_cube_lowz else np.array([np.nan])
                rec["cf_empty_at_z20_mean_p"] = round(float(np.mean(e_lo)), 4)
                rec["cf_empty_at_z20_fp_rate"] = round(float(np.mean(e_lo >= 0.5)), 4)
                rec["cf_cube_at_z65_mean_p"] = round(float(np.mean(c_hi)), 4)
                rec["cf_cube_at_z65_fp_rate"] = round(float(np.mean(c_hi >= 0.5)), 4)
                rec["cf_cube_at_z20_mean_p"] = round(float(np.mean(c_lo)), 4)
                rec["cf_cube_at_z20_recall"] = round(float(np.mean(c_lo >= 0.5)), 4)

            results[name][head_kind] = rec
            print(
                f"  [{name:28s} | {head_kind:6s}] AUROC={rec['auroc']:.5f} | "
                f"FP(sim_emp={rec['sim_empty_fp_rate']:.3f}, real_emp={rec['real_empty_fp_rate']:.3f}, "
                f"sim_pre={rec['sim_pre_entry_fp_rate']:.3f}, real_pre={rec['real_pre_entry_fp_rate']:.3f}) | "
                f"Rec(sim={rec['sim_in_grasp_recall']:.3f}, real={rec['real_in_grasp_recall']:.3f})",
                flush=True,
            )

    out_path = STAGE3C_DIR / "stage3c_separability_probe.json"
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_frames": int(n),
        "n_trajectories": int(len(uniq_groups)),
        "counts": {
            "sim_empty": int(((y3 == 0) & (dom == 0)).sum()),
            "real_empty": int(((y3 == 0) & (dom == 1)).sum()),
            "sim_pre_entry": int(((y3 == 1) & (dom == 0)).sum()),
            "real_pre_entry": int(((y3 == 1) & (dom == 1)).sum()),
            "sim_in_grasp": int(((y3 == 2) & (dom == 0)).sum()),
            "real_in_grasp": int(((y3 == 2) & (dom == 1)).sum()),
        },
        "n_used_files": len(ds["used_files"]),
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved separability probe results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
