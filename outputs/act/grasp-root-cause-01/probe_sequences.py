"""Prepare matched short sequences around the tick 0-60 divergence (trial 00 and trial 09),
and probe frozen baseline policies (seeds 42, 43, 44) by varying jaw, overhead, and wrist separately."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(JAW_EXP))
from raw_audit import CAMERAS, rgb, trial_paths


def prepare_sequences(output_npz: Path):
    # 8 consecutive replan ticks (stride 10) spanning t = 0..70 ticks (0.00..2.33s) of trial-00 and trial-09
    # covering the exact active action chunks around the tick 0-4 approach divergence and tick 0-58 jaw divergence.
    trials = []
    for n in (0, 9):
        with np.load(JAW_EXP / f"audit/trial-{n:02d}.npz") as f:
            indices = np.arange(0, 80, 10)  # ticks 0, 10, 20, 30, 40, 50, 60, 70
            jaw_src = f["measured"] if n == 0 else f["label"]
            closure = ((850.0 - jaw_src[indices]) / 854.0).clip(0.0, 1.0)
            state = np.column_stack((f["joint"][indices], closure)).astype(np.float32)
            cam_dir = trial_paths(n)[2]
            paired = f["camera_rows"][indices]
            imgs = [np.stack([rgb(cam_dir, view, int(row)) for row in paired[:, v]]) for v, view in enumerate(CAMERAS)]
            meta = np.c_[np.full(len(indices), n, dtype=np.int64), indices]
            trials.append((state, imgs, meta))
    np.savez_compressed(
        output_npz,
        states=np.concatenate([t[0] for t in trials]),
        metadata=np.concatenate([t[2] for t in trials]),
        **{view: np.concatenate([t[1][v] for t in trials]) for v, view in enumerate(CAMERAS)},
    )
    print(f"Prepared {output_npz} with {sum(len(t[0]) for t in trials)} matched sequence states")


def compute_train_rgb_stats(out_json: Path):
    """Compute per-camera RGB mean/std ONLY on the 8 training episodes (0, 2..8), zero held-out leakage."""
    sums = {v: np.zeros(3, dtype=np.float64) for v in CAMERAS}
    sq_sums = {v: np.zeros(3, dtype=np.float64) for v in CAMERAS}
    counts = {v: 0 for v in CAMERAS}
    for n in (0, 2, 3, 4, 5, 6, 7, 8):
        with np.load(JAW_EXP / f"audit/trial-{n:02d}.npz") as f:
            paired = f["camera_rows"][::30]  # 1 Hz subsample across full episode
        cam_dir = trial_paths(n)[2]
        for vi, view in enumerate(CAMERAS):
            for row in paired[:, vi]:
                img = rgb(cam_dir, view, int(row)).astype(np.float64)
                sums[view] += img.sum(axis=(0, 1))
                sq_sums[view] += (img * img).sum(axis=(0, 1))
                counts[view] += img.shape[0] * img.shape[1]
    stats = {}
    for view in CAMERAS:
        mean = sums[view] / counts[view]
        var = sq_sums[view] / counts[view] - mean * mean
        stats[view] = {"mean": mean.tolist(), "std": np.sqrt(np.maximum(var, 1e-6)).tolist()}
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("Training RGB stats:", stats)
    return stats


def color_align(frames, target_mean, target_std):
    arr = frames.astype(np.float32)
    m = arr.mean(axis=(1, 2), keepdims=True)
    s = arr.std(axis=(1, 2), keepdims=True) + 1e-6
    tm = np.asarray(target_mean, dtype=np.float32)[None, None, None, :]
    ts = np.asarray(target_std, dtype=np.float32)[None, None, None, :]
    return np.clip((arr - m) / s * ts + tm, 0, 255).astype(np.uint8)


def run_probes(real_npz: Path, sim_npz: Path, stats_json: Path, out_json: Path):
    from evaluate import Policy

    mr = np.load(real_npz)
    ms = np.load(sim_npz)
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    states = mr["states"]
    meta = mr["metadata"]
    pose_diff = np.rad2deg(np.abs(ms["states"][:, :7] - states[:, :7])).max(axis=1)
    if not np.array_equal(meta, ms["metadata"]) or pose_diff.max() > 0.35:
        raise ValueError(f"Pose mismatch: max={pose_diff.max():.4f} deg")

    # Ground-truth next 10-tick chunks from raw recordings
    gt_chunks = []
    for n, row in meta:
        with np.load(JAW_EXP / f"audit/trial-{int(n):02d}.npz") as f:
            gt_q = f["joint"][int(row) + 1 : int(row) + 11]
            jaw_src = f["measured"] if int(n) == 0 else f["label"]
            gt_j = ((850.0 - jaw_src[int(row) + 1 : int(row) + 11]) / 854.0).clip(0.0, 1.0)
            gt_chunks.append(np.column_stack((gt_q, gt_j)))
    gt_chunks = np.stack(gt_chunks)  # (N, 10, 8)

    ckpts = {
        42: ROOT / "outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model",
        43: JAW_EXP / "fits/baseline-s43/checkpoints/005000/pretrained_model",
        44: JAW_EXP / "fits/baseline-s44/checkpoints/005000/pretrained_model",
    }

    sim_top_cm = color_align(ms["top_cam"], stats["top_cam"]["mean"], stats["top_cam"]["std"])
    sim_wri_cm = color_align(ms["gripper_cam"], stats["gripper_cam"]["mean"], stats["gripper_cam"]["std"])

    report = {
        "max_matched_pose_err_deg": float(pose_diff.max()),
        "sequence_metadata": meta.tolist(),
        "seeds": {},
    }

    for seed, ckpt in ckpts.items():
        pol = Policy(ckpt, masked=False)
        conds = {
            "R+R": (mr["top_cam"], mr["gripper_cam"]),
            "S+R_overhead_only": (ms["top_cam"], mr["gripper_cam"]),
            "R+S_wrist_only": (mr["top_cam"], ms["gripper_cam"]),
            "S+S_both_sim": (ms["top_cam"], ms["gripper_cam"]),
            "S_cm+S_cm_color_aligned": (sim_top_cm, sim_wri_cm),
        }
        preds = {}
        for name, (top, wri) in conds.items():
            preds[name] = pol.predict(states, [top, wri])[:, :10, :]  # active 10-tick chunk

        # Jaw-input sweep at fixed R+R and fixed S+S
        jaw_sweep = {}
        for cam_name in ("R+R", "S+S_both_sim"):
            top, wri = conds[cam_name]
            jaw_sweep[cam_name] = {}
            for jval in (0.0, 0.05, 0.10, 0.41):
                st = states.copy()
                st[:, 7] = jval
                p = pol.predict(st, [top, wri])[:, :10, :]
                jaw_sweep[cam_name][f"{jval:.2f}"] = {
                    "mean_jaw_pred": float(p[:, :, 7].mean()),
                    "max_jaw_pred": float(p[:, :, 7].max()),
                    "mean_joint_shift_vs_0_deg": float(
                        np.rad2deg(np.abs(p[:, :, :7] - preds[cam_name][:, :, :7])).mean()
                    ),
                }

        base_rr = preds["R+R"]
        summary = {}
        for name, p in preds.items():
            d_vs_rr = p - base_rr
            d_vs_gt = p - gt_chunks
            summary[name] = {
                "joint_mae_vs_gt_deg": float(np.rad2deg(np.abs(d_vs_gt[:, :, :7])).mean()),
                "joint_shift_vs_RR_deg": float(np.rad2deg(np.abs(d_vs_rr[:, :, :7])).mean()),
                "joint_shift_vs_RR_p90_deg": float(np.percentile(np.rad2deg(np.abs(d_vs_rr[:, :, :7])).mean(axis=(1, 2)), 90)),
                "jaw_mean_over_seq": float(p[:, :, 7].mean()),
                "jaw_max_over_seq": float(p[:, :, 7].max()),
                "jaw_shift_vs_RR_signed": float(d_vs_rr[:, :, 7].mean()),
                "jaw_shift_vs_RR_abs": float(np.abs(d_vs_rr[:, :, 7]).mean()),
                "per_tick_jaw_mean": [float(x) for x in p[:, :, 7].mean(axis=1)],
                "per_tick_dJ2_deg": [float(np.rad2deg(p[i, 9, 1] - states[i, 1])) for i in range(len(states))],
            }
        report["seeds"][str(seed)] = {"image_conditions": summary, "jaw_sweep": jaw_sweep}
        print(f"\n=== Seed {seed} (16 ticks: trial 00 & 09 ticks 0..70) ===")
        for name, s in summary.items():
            print(
                f"  {name:24s}: err_gt={s['joint_mae_vs_gt_deg']:4.2f}deg | shift_RR={s['joint_shift_vs_RR_deg']:4.2f}deg "
                f"| jaw_mean={s['jaw_mean_over_seq']:+.4f} jaw_max={s['jaw_max_over_seq']:+.4f}"
            )

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Wrote", out_json)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "stats", "probe"))
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare_sequences(OUT / "seq-real.npz")
    elif args.mode == "stats":
        compute_train_rgb_stats(OUT / "train-rgb-stats.json")
    else:
        run_probes(OUT / "seq-real.npz", OUT / "seq-isaac.npz", OUT / "train-rgb-stats.json", OUT / "sequence_probes.json")
