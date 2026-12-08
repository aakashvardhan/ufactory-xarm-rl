"""Raw unpooled ResNet-18 layer4 (512, 15, 20) feature separation & sim->real covariate shift audit.

Compares:
  1. global_centered: [wrist_mean, wrist_center] (1024-d) normalized by ppo-s42-20it's sim-only jaw_obs_mean/std
  2. spatial_contrast_raw: wrist_center - wrist_border (512-d)
  3. spatial_contrast_l2: L2-normalized (wrist_center - wrist_border) (512-d)
  4. spatial_contrast_ln: per-frame zero-mean unit-std (wrist_center - wrist_border) (512-d)

Across:
  - sim_static_cube (Z=17.2mm cube_present across J1 offsets)
  - sim_grasp (closed-loop t=15..29)
  - sim_mid_lift (closed-loop t=30..60)
  - sim_empty (Z=17.2mm empty_table across J1 offsets)
  - real_P2_present (untouched WB=3200 Probe 2 cube_present)
  - real_P2_absent (untouched WB=3200 Probe 2 cube_absent)

Also logs Part 1a (2x2 factorial head-swap) + Part 1b (feature-shift) diagnostics to W&B project xarm7-act-cotrain.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
PILOT_DIR = ROOT / "outputs/act/rl-pilot-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PILOT_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from analyze_shadow_audit import load_pass_frames_and_states
from act_rl_policy import FrozenACTExtractor, WRIST_GATE_DIM


def extract_layer4_fmaps(extractor: FrozenACTExtractor, rgb_u8_list: np.ndarray, batch_size: int = 16) -> torch.Tensor:
    """Extract raw unpooled ResNet-18 layer4 feature maps (N, 512, 15, 20) using exact ACT preprocessing."""
    m = extractor.policy.model
    fmaps = []
    n = len(rgb_u8_list)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            sl = rgb_u8_list[start : min(start + batch_size, n)]
            bsz = len(sl)
            dummy_state = torch.zeros((bsz, 8), dtype=torch.float32)
            img_t = torch.from_numpy(np.ascontiguousarray(sl)).permute(0, 3, 1, 2).float() / 255.0
            raw_batch = {
                "observation.state": dummy_state,
                "observation.images.top_cam": img_t,
                "observation.images.gripper_cam": img_t,
            }
            pp = extractor.pre(raw_batch)
            fmap = m.backbone(pp["observation.images.gripper_cam"])["feature_map"].float().cpu()
            fmaps.append(fmap)
    return torch.cat(fmaps, dim=0)  # (N, 512, 15, 20)


def compute_representations(fmaps: torch.Tensor, jaw_obs_mean: torch.Tensor, jaw_obs_std: torch.Tensor) -> dict[str, np.ndarray]:
    """Compute all candidate representations from raw (N, 512, 15, 20) layer4 feature maps."""
    n, c, h, w = fmaps.shape
    assert (c, h, w) == (512, 15, 20), f"Unexpected layer4 shape: {fmaps.shape}"

    r0, r1 = h // 4, (3 * h) // 4 + 1  # 3:12 (9 rows)
    c0, c1 = w // 4, (3 * w) // 4      # 5:15 (10 cols)
    center_mask = torch.zeros((h, w), dtype=torch.bool)
    center_mask[r0:r1, c0:c1] = True
    border_mask = ~center_mask

    wrist_mean = fmaps.mean(dim=(2, 3))                              # (N, 512)
    wrist_center = fmaps[:, :, center_mask].mean(dim=-1)             # (N, 512)
    wrist_border = fmaps[:, :, border_mask].mean(dim=-1)             # (N, 512)

    gc_raw = torch.cat([wrist_mean, wrist_center], dim=-1)           # (N, 1024)
    gc_norm = ((gc_raw - jaw_obs_mean) / jaw_obs_std).clamp(-5.0, 5.0) / math.sqrt(WRIST_GATE_DIM)

    sc_raw = wrist_center - wrist_border                             # (N, 512)
    sc_l2 = F.normalize(sc_raw, p=2, dim=-1, eps=1e-6)
    sc_ln = (sc_raw - sc_raw.mean(dim=-1, keepdim=True)) / (sc_raw.std(dim=-1, keepdim=True) + 1e-5)

    return {
        "global_centered_s42": gc_norm.numpy(),
        "global_uncentered": gc_raw.numpy(),
        "spatial_contrast_raw": sc_raw.numpy(),
        "spatial_contrast_l2": sc_l2.numpy(),
        "spatial_contrast_ln": sc_ln.numpy(),
    }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    diffs = pos_scores[:, None] - neg_scores[None, :]
    return float((diffs > 0).mean() + 0.5 * (diffs == 0).mean())


def evaluate_representation(name: str, groups: dict[str, np.ndarray]) -> dict:
    """Quantify within-sim separation, mid-lift shift, and sim->real covariate shift."""
    mu = {k: v.mean(axis=0) for k, v in groups.items()}
    # Sim linear discriminant direction from sim_static_cube vs sim_empty
    d_sim = mu["sim_static_cube"] - mu["sim_empty"]
    d_sim_norm = float(np.linalg.norm(d_sim))
    w_dir = d_sim / (d_sim_norm + 1e-12)

    # Project every group onto w_dir, normalized so sim_empty = 0.0 and sim_static_cube = 1.0
    s_empty_0 = float(np.dot(mu["sim_empty"], w_dir))
    s_cube_1 = float(np.dot(mu["sim_static_cube"], w_dir))
    denom = max(s_cube_1 - s_empty_0, 1e-12)

    proj = {}
    proj_stats = {}
    for k, arr in groups.items():
        s = (arr @ w_dir - s_empty_0) / denom
        proj[k] = s
        proj_stats[k] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    # Cohen's d helper on w_dir
    def cohens_d(k_pos: str, k_neg: str) -> float:
        a, b = proj[k_pos], proj[k_neg]
        pooled = math.sqrt(0.5 * (float(a.var()) + float(b.var())) + 1e-12)
        return round(float((a.mean() - b.mean()) / pooled), 3)

    # Sim->Real covariate shift: distance from real_P2_absent centroid to sim_empty centroid
    # normalized by within-sim_empty RMS radius
    sim_empty_rms = float(np.sqrt(np.mean(np.sum((groups["sim_empty"] - mu["sim_empty"]) ** 2, axis=-1))) + 1e-12)
    sim_all_rms = float(np.sqrt(np.mean(np.sum(
        (np.vstack([groups["sim_empty"], groups["sim_static_cube"]]) -
         0.5 * (mu["sim_empty"] + mu["sim_static_cube"])) ** 2, axis=-1
    ))) + 1e-12)
    shift_empty_l2 = float(np.linalg.norm(mu["real_P2_absent"] - mu["sim_empty"]))
    shift_cube_l2 = float(np.linalg.norm(mu["real_P2_present"] - mu["sim_static_cube"]))
    d_real = mu["real_P2_present"] - mu["real_P2_absent"]

    # Condition number / cosine similarity between sim_static_cube and sim_empty centroids
    cos_sim_cube_empty = cosine(mu["sim_static_cube"], mu["sim_empty"])
    cos_sim_grasp_midlift = cosine(mu["sim_grasp"], mu["sim_mid_lift"])
    cos_sim_real_dir = cosine(d_sim, d_real)

    return {
        "name": name,
        "dim": int(groups["sim_empty"].shape[1]),
        "centroid_cos_sim_cube_vs_empty": round(cos_sim_cube_empty, 4),
        "centroid_cos_sim_grasp_vs_midlift": round(cos_sim_grasp_midlift, 4),
        "direction_alignment_cos_sim_vs_real": round(cos_sim_real_dir, 4),
        "cohens_d_sim_static_cube_vs_empty": cohens_d("sim_static_cube", "sim_empty"),
        "cohens_d_sim_grasp_vs_empty": cohens_d("sim_grasp", "sim_empty"),
        "cohens_d_sim_midlift_vs_empty": cohens_d("sim_mid_lift", "sim_empty"),
        "cohens_d_real_P2_pres_vs_abs_zeroshot": cohens_d("real_P2_present", "real_P2_absent"),
        "auroc_sim_grasp_vs_empty": round(auroc(proj["sim_grasp"], proj["sim_empty"]), 4),
        "auroc_sim_midlift_vs_empty": round(auroc(proj["sim_mid_lift"], proj["sim_empty"]), 4),
        "auroc_real_P2_zeroshot": round(auroc(proj["real_P2_present"], proj["real_P2_absent"]), 4),
        "sim_to_real_empty_shift_l2": round(shift_empty_l2, 4),
        "sim_to_real_empty_shift_over_sim_rms": round(shift_empty_l2 / sim_all_rms, 3),
        "sim_to_real_cube_shift_over_sim_rms": round(shift_cube_l2 / sim_all_rms, 3),
        "real_P2_absent_bias_on_sim_axis": round(float(proj["real_P2_absent"].mean() - proj["sim_empty"].mean()), 4),
        "real_P2_contrast_on_sim_axis": round(float(proj["real_P2_present"].mean() - proj["real_P2_absent"].mean()), 4),
        "sim_midlift_pos_on_sim_axis": round(float(proj["sim_mid_lift"].mean()), 4),
        "sim_grasp_pos_on_sim_axis": round(float(proj["sim_grasp"].mean()), 4),
        "projected_group_stats": proj_stats,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
    )
    ap.add_argument(
        "--s42-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/rl-pilot-01/runs/ppo-s42-20it/final_actor.pt",
    )
    ap.add_argument("--sim-frames", type=Path, default=UNIFIED_DIR / "raw_sim_frames.npz")
    ap.add_argument("--factorial-json", type=Path, default=UNIFIED_DIR / "factorial_head_swap_audit.json")
    ap.add_argument("--output", type=Path, default=UNIFIED_DIR / "feature_shift_audit.json")
    ap.add_argument("--wandb-project", type=str, default="xarm7-act-cotrain")
    ap.add_argument("--run-name", type=str, default="rl-unified-02-part1-audit")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    # Load sim frames
    sim_npz = np.load(args.sim_frames)
    sim_groups_u8 = {
        "sim_static_cube": sim_npz["sim_static_cube_wrist"],
        "sim_grasp": sim_npz["sim_grasp_wrist"],
        "sim_mid_lift": sim_npz["sim_mid_lift_wrist"],
        "sim_empty": sim_npz["sim_empty_wrist"],
    }

    # Load untouched real WB=3200 Probe 2 frames
    _, _, wi_pres, _, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, _, wi_abs, _, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    sim_groups_u8["real_P2_present"] = np.asarray(wi_pres, dtype=np.uint8)
    sim_groups_u8["real_P2_absent"] = np.asarray(wi_abs, dtype=np.uint8)

    # Load ppo-s42-20it jaw_obs_mean / jaw_obs_std
    s42_ckpt = torch.load(str(args.s42_checkpoint), map_location="cpu", weights_only=False)
    jaw_obs_mean = s42_ckpt["actor_state_dict"]["jaw_obs_mean"].float()
    jaw_obs_std = s42_ckpt["actor_state_dict"]["jaw_obs_std"].float()

    # Extract raw unpooled layer4 (512, 15, 20) feature maps from frozen r18pt-30k
    extractor = FrozenACTExtractor(args.base_checkpoint, masked_jaw=True, device="cuda")
    raw_fmaps = {}
    for k, arr in sim_groups_u8.items():
        raw_fmaps[k] = extract_layer4_fmaps(extractor, arr)
        print(f"Extracted layer4 {k}: {tuple(raw_fmaps[k].shape)}", flush=True)

    # Build representations
    rep_names = [
        "global_centered_s42",
        "global_uncentered",
        "spatial_contrast_raw",
        "spatial_contrast_l2",
        "spatial_contrast_ln",
    ]
    by_rep = {r: {} for r in rep_names}
    for k, fmap in raw_fmaps.items():
        reps = compute_representations(fmap, jaw_obs_mean, jaw_obs_std)
        for r in rep_names:
            by_rep[r][k] = reps[r]

    # Also evaluate ppo-s42-20it's actual trained jaw_head logits on every group!
    jaw_w = s42_ckpt["actor_state_dict"]["jaw_head.weight"].float().numpy()  # (1, 1024)
    jaw_b = s42_ckpt["actor_state_dict"]["jaw_head.bias"].float().numpy()    # (1,)
    s42_jaw_gate_by_group = {}
    for k, x in by_rep["global_centered_s42"].items():
        logits = x @ jaw_w.T + jaw_b
        dg = np.tanh(logits[:, 0])
        s42_jaw_gate_by_group[k] = {
            "dg_mean": round(float(dg.mean()), 4),
            "dg_std": round(float(dg.std()), 4),
            "mult_mean": round(float(np.clip(1.0 + dg, 0.0, 2.0).mean()), 4),
        }

    rep_reports = {}
    for r in rep_names:
        rep_reports[r] = evaluate_representation(r, by_rep[r])

    report = {
        "frame_counts": {k: int(len(v)) for k, v in sim_groups_u8.items()},
        "s42_actual_jaw_head_on_groups": s42_jaw_gate_by_group,
        "representations": rep_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Feature Separation & Sim->Real Shift Audit ===", flush=True)
    print(f"{'Representation':24s} | {'cos(c,e)':8s} | {'cos_dir':7s} | {'d_grasp':7s} | {'d_midl':7s} | {'midl_pos':8s} | {'shift/rms':9s} | {'P2_abs_b':8s} | {'P2_cntrst':9s} | {'P2_AUC':6s}")
    print("-" * 125)
    for r in rep_names:
        m = rep_reports[r]
        print(
            f"{r:24s} | {m['centroid_cos_sim_cube_vs_empty']:+8.4f} | {m['direction_alignment_cos_sim_vs_real']:+7.4f} | "
            f"{m['cohens_d_sim_grasp_vs_empty']:+7.2f} | {m['cohens_d_sim_midlift_vs_empty']:+7.2f} | "
            f"{m['sim_midlift_pos_on_sim_axis']:+8.3f} | {m['sim_to_real_empty_shift_over_sim_rms']:9.3f} | "
            f"{m['real_P2_absent_bias_on_sim_axis']:+8.3f} | {m['real_P2_contrast_on_sim_axis']:+9.3f} | "
            f"{m['auroc_real_P2_zeroshot']:6.4f}"
        )
    print("\nActual ppo-s42-20it jaw_head output (dg, mult = 1+dg) across groups:")
    for k, v in s42_jaw_gate_by_group.items():
        print(f"  {k:18s}: dg={v['dg_mean']:+.4f} +/- {v['dg_std']:.4f}  (mult={v['mult_mean']:.4f})")

    # Log Part 1a + Part 1b to W&B
    if not args.no_wandb:
        os.environ.pop("WANDB_MODE", None)
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="part1-audit",
            config={
                "base_checkpoint": str(args.base_checkpoint),
                "s42_checkpoint": str(args.s42_checkpoint),
            },
        )
        # Log feature-shift table
        cols = [
            "representation", "dim", "cos_sim_cube_empty", "cos_dir_sim_real",
            "cohens_d_sim_grasp", "cohens_d_sim_midlift", "midlift_pos_on_sim_axis",
            "shift_over_sim_rms", "real_P2_abs_bias", "real_P2_contrast", "auroc_real_P2",
        ]
        rows = []
        for r in rep_names:
            m = rep_reports[r]
            rows.append([
                r, m["dim"], m["centroid_cos_sim_cube_vs_empty"], m["direction_alignment_cos_sim_vs_real"],
                m["cohens_d_sim_grasp_vs_empty"], m["cohens_d_sim_midlift_vs_empty"], m["sim_midlift_pos_on_sim_axis"],
                m["sim_to_real_empty_shift_over_sim_rms"], m["real_P2_absent_bias_on_sim_axis"],
                m["real_P2_contrast_on_sim_axis"], m["auroc_real_P2_zeroshot"],
            ])
        log_payload = {"part1b/feature_shift_table": wandb.Table(columns=cols, data=rows)}
        for r in rep_names:
            m = rep_reports[r]
            log_payload[f"part1b/{r}/shift_over_sim_rms"] = m["sim_to_real_empty_shift_over_sim_rms"]
            log_payload[f"part1b/{r}/real_P2_abs_bias"] = m["real_P2_absent_bias_on_sim_axis"]
            log_payload[f"part1b/{r}/real_P2_contrast"] = m["real_P2_contrast_on_sim_axis"]
            log_payload[f"part1b/{r}/auroc_real_P2"] = m["auroc_real_P2_zeroshot"]
            log_payload[f"part1b/{r}/sim_midlift_pos"] = m["sim_midlift_pos_on_sim_axis"]

        if args.factorial_json.exists():
            fac = json.loads(args.factorial_json.read_text(encoding="utf-8"))
            fcols = ["cell", "arm_mode", "jaw_mode", "full_pass_of_10", "settled_of_10", "dg_15_29", "dg_30_60", "cmd_15_29", "cmd_30_60"]
            frows = []
            for cname, cdata in fac["cells"].items():
                frows.append([
                    cname, cdata["arm_mode"], cdata["jaw_mode"], cdata["full_gate_pass"],
                    cdata["settled_in_bowl"], cdata["mean_dg_jaw_15_29"], cdata["mean_dg_jaw_30_60"],
                    cdata["mean_jaw_cmd_15_29"], cdata["mean_jaw_cmd_30_60"],
                ])
                log_payload[f"part1a/{cname}/full_pass"] = cdata["full_gate_pass"]
                log_payload[f"part1a/{cname}/dg_15_29"] = cdata["mean_dg_jaw_15_29"]
                log_payload[f"part1a/{cname}/dg_30_60"] = cdata["mean_dg_jaw_30_60"]
            log_payload["part1a/factorial_2x2_table"] = wandb.Table(columns=fcols, data=frows)

        wandb.log(log_payload)
        url = run.url
        (UNIFIED_DIR / "part1_audit_wandb_url.txt").write_text(f"{url}\n", encoding="utf-8")
        run.finish()
        print(f"\n[W&B] Logged Part 1 audit -> {url}", flush=True)


if __name__ == "__main__":
    main()
