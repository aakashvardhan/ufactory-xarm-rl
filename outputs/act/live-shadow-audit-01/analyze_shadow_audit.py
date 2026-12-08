"""Offline reproducible analyzer for the read-only live-bench ACT shadow audit.

Recomputes every metric directly from the saved raw files:
- Raw 640x480x3 uint8 RGB8 .npy frames + capture_meta.json
- Raw 192.168.1.220:30003 report.bin + report-recv.csv (envelope-minima sample_times)
- Raw .npy frames + controller reports from the 8 training episodes
  (studio-jaw-pilot-01, qualification-002..008) for frozen ResNet-18 + L_inf joint OOD
- Exact analytical xArm7 URDF forward kinematics (validated against live controller TCP)
- All 3 saved 5,000-step ACT checkpoints (baseline-s42, baseline-s43, baseline-s44)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(JAW_EXP))
os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

from evaluate import EARLY_CLOSE, REPLAN, Policy, sustained
from raw_audit import CAMERAS, encoder, rgb, trial_paths
from xarm_twin.act_data import orient_usb_rgb
from xarm_twin.controller_report import (
    SAMPLE_DISCONTINUITY_MS,
    load_recording,
    sample_times,
)

CKPTS = {
    42: ROOT / "outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model",
    43: JAW_EXP / "fits/baseline-s43/checkpoints/005000/pretrained_model",
    44: JAW_EXP / "fits/baseline-s44/checkpoints/005000/pretrained_model",
}
TRAIN_TRIALS = (0, 2, 3, 4, 5, 6, 7, 8)

# Official UFactory xArm7 URDF joint chain (xyz in m, rx in rad; all revolute about local +Z)
XARM7_URDF_JOINTS = (
    ((0.0, 0.0, 0.267), 0.0),
    ((0.0, 0.0, 0.0), -np.pi / 2),
    ((0.0, -0.293, 0.0), np.pi / 2),
    ((0.0525, 0.0, 0.0), np.pi / 2),
    ((0.0775, -0.3425, 0.0), np.pi / 2),
    ((0.0, 0.0, 0.0), np.pi / 2),
    ((0.076, 0.097, 0.0), -np.pi / 2),
)
TCP_OFFSET_M = 0.172


def _rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def _trans(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (x, y, z)
    return T


def fk_tcp_mm(q_rad: np.ndarray, tcp_z_m: float = TCP_OFFSET_M) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    for (xyz, rx), q in zip(XARM7_URDF_JOINTS, q_rad, strict=True):
        T = T @ _trans(*xyz) @ _rotx(rx) @ _rotz(float(q))
    T = T @ _trans(0.0, 0.0, tcp_z_m)
    return T[:3, 3] * 1000.0


def fk_batch_mm(q_rad_batch: np.ndarray) -> np.ndarray:
    return np.stack([fk_tcp_mm(q) for q in q_rad_batch], axis=0)


def build_or_load_train_ref(cache_path: Path, stride: int = 10) -> dict:
    if cache_path.exists():
        with np.load(cache_path) as f:
            return {k: f[k] for k in f.files}

    import torch
    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = encoder(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    top_embs, wrist_embs, joints_deg, trial_ids = [], [], [], []
    for n in TRAIN_TRIALS:
        with np.load(JAW_EXP / f"audit/trial-{n:02d}.npz") as f:
            cam_rows = f["camera_rows"][::stride]
            q_deg = np.rad2deg(f["joint"][::stride]).astype(np.float32)
        cam_dir = trial_paths(n)[2]
        with torch.inference_mode():
            for start in range(0, len(cam_rows), 32):
                blk = cam_rows[start : start + 32]
                frames = np.stack(
                    [rgb(cam_dir, view, int(idx)) for pair in blk for view, idx in zip(CAMERAS, pair, strict=True)]
                )
                px = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0
                px = F.interpolate(px, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
                emb = F.normalize(model((px - mean) / std), dim=1).cpu().numpy().reshape(-1, 2, 512)
                top_embs.append(emb[:, 0])
                wrist_embs.append(emb[:, 1])
        joints_deg.append(q_deg)
        trial_ids.append(np.full(len(q_deg), n, dtype=np.int32))

    ref = {
        "top_emb": np.concatenate(top_embs, axis=0).astype(np.float32),
        "wrist_emb": np.concatenate(wrist_embs, axis=0).astype(np.float32),
        "joints_deg": np.concatenate(joints_deg, axis=0).astype(np.float32),
        "trial_id": np.concatenate(trial_ids, axis=0),
    }
    np.savez_compressed(cache_path, **ref)
    return ref


def encode_live_frames(model, device: str, top_imgs: list[np.ndarray], wrist_imgs: list[np.ndarray]):
    import torch
    import torch.nn.functional as F

    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out_top, out_wrist = [], []
    with torch.inference_mode():
        for start in range(0, len(top_imgs), 32):
            t_blk = np.stack(top_imgs[start : start + 32])
            w_blk = np.stack(wrist_imgs[start : start + 32])
            for blk, dst in ((t_blk, out_top), (w_blk, out_wrist)):
                px = torch.from_numpy(np.ascontiguousarray(blk)).to(device).permute(0, 3, 1, 2).float() / 255.0
                px = F.interpolate(px, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
                emb = F.normalize(model((px - mean) / std), dim=1).cpu().numpy()
                dst.append(emb)
    return np.concatenate(out_top, axis=0), np.concatenate(out_wrist, axis=0)


def analyze_stream_integrity(pass_dir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    meta = json.loads((pass_dir / "capture_meta.json").read_text(encoding="utf-8"))
    rec = load_recording(pass_dir)
    arr_mono_s = rec["t_host_mono_s"]
    samp_unix_s = rec["t_sample_unix_s"]
    st_info = rec["sample_timing"]

    # Raw receive gaps from report-recv.csv
    recv_mono = np.unique(arr_mono_s)
    recv_gaps_ms = np.diff(recv_mono) * 1e3 if len(recv_mono) >= 2 else np.array([0.0])

    steps = meta["steps"]
    skews_ms = np.array([s["camera_pair_skew_ms"] for s in steps], dtype=np.float64)
    domains = sorted({s["camera_domain"] for s in steps})

    # True observation age using envelope-minima report timing and camera global_time
    rep_ages_ms, cam_ages_ms, obs_ages_ms = [], [], []
    fk_errs_mm = []
    for s in steps:
        cap_mono_s = s["capture_host_mono_ns"] / 1e9
        cap_unix_s = s["capture_host_unix_ns"] / 1e9
        idx = int(np.searchsorted(arr_mono_s, cap_mono_s, side="right")) - 1
        idx = max(0, min(idx, len(samp_unix_s) - 1))
        rep_s = float(samp_unix_s[idx])
        top_s = float(s["camera_rows"]["top_cam"][1]) / 1000.0
        wri_s = float(s["camera_rows"]["gripper_cam"][1]) / 1000.0
        rep_ages_ms.append((cap_unix_s - rep_s) * 1e3)
        cam_ages_ms.append((cap_unix_s - min(top_s, wri_s)) * 1e3)
        obs_ages_ms.append((cap_unix_s - min(top_s, wri_s, rep_s)) * 1e3)
        fk_pred = fk_tcp_mm(np.asarray(s["joints_rad"], dtype=np.float64))
        fk_errs_mm.append(float(np.linalg.norm(fk_pred - np.asarray(s["tcp_mm"], dtype=np.float64))))

    integrity = {
        "label": meta["label"],
        "n_steps": meta["n_steps"],
        "bytes_sent": int(meta["bytes_sent"]),
        "warmup_s": float(meta["warmup_s"]),
        "warmup_frames_discarded": meta["warmup_frames_discarded"],
        "camera_registers_before": meta["camera_registers_before"],
        "camera_registers_after": meta["camera_registers_after"],
        "camera_registers_stable": meta["camera_registers_before"] == meta["camera_registers_after"],
        "camera_domains": domains,
        "pair_skew_ms": {
            "median": round(float(np.median(skews_ms)), 3),
            "p95": round(float(np.percentile(skews_ms, 95)), 3),
            "max": round(float(np.max(skews_ms)), 3),
        },
        "report_packets": int(len(rec["joints_rad"])),
        "report_packet_bytes": int(rec["packet_length"]),
        "report_tail_bytes": int(rec["tail_bytes"]),
        "report_period_ms": round(st_info["period_s"] * 1e3, 4),
        "report_max_step_ms": round(st_info["max_step_ms"], 3),
        "report_sample_times_ok": bool(st_info["max_step_ms"] <= SAMPLE_DISCONTINUITY_MS),
        "report_arrival_latency_p99_ms": round(st_info["arrival_latency_p99_ms"], 3),
        "report_max_recv_gap_ms": round(float(np.max(recv_gaps_ms)), 3),
        "true_obs_age_ms": {
            "report_median": round(float(np.median(rep_ages_ms)), 2),
            "camera_median": round(float(np.median(cam_ages_ms)), 2),
            "combined_median": round(float(np.median(obs_ages_ms)), 2),
            "combined_p95": round(float(np.percentile(obs_ages_ms, 95)), 2),
        },
        "urdf_fk_vs_controller_tcp_mm": {
            "mean": round(float(np.mean(fk_errs_mm)), 3),
            "max": round(float(np.max(fk_errs_mm)), 3),
        },
    }
    return integrity, samp_unix_s, rec["joints_rad"]


def load_pass_frames_and_states(pass_dir: Path):
    meta = json.loads((pass_dir / "capture_meta.json").read_text(encoding="utf-8"))
    steps = meta["steps"]
    top_imgs, wrist_imgs = [], []
    q_rad = np.array([s["joints_rad"] for s in steps], dtype=np.float64)
    tcp_mm = np.array([s["tcp_mm"] for s in steps], dtype=np.float64)
    elapsed_s = np.array([s["elapsed_s"] for s in steps], dtype=np.float64)
    for s in steps:
        idx = s["step"]
        t_raw = np.load(pass_dir / f"frames/{idx:04d}_top_raw.npy", allow_pickle=False)
        w_raw = np.load(pass_dir / f"frames/{idx:04d}_wrist_raw.npy", allow_pickle=False)
        top_imgs.append(orient_usb_rgb("top_cam", t_raw))
        wrist_imgs.append(orient_usb_rgb("gripper_cam", w_raw))
    return meta, top_imgs, wrist_imgs, q_rad, tcp_mm, elapsed_s


def compute_ood(resnet, device: str, ref: dict, top_imgs, wrist_imgs, q_rad: np.ndarray) -> dict:
    t_emb, w_emb = encode_live_frames(resnet, device, top_imgs, wrist_imgs)
    t_dist = 1.0 - (t_emb @ ref["top_emb"].T).max(axis=1)
    w_dist = 1.0 - (w_emb @ ref["wrist_emb"].T).max(axis=1)
    q_deg = np.rad2deg(q_rad)
    # L_inf joint distance to nearest training frame (deg)
    j_linf = np.array([np.abs(ref["joints_deg"] - q).max(axis=1).min() for q in q_deg], dtype=np.float64)
    return {
        "top_cam_resnet18_cos_dist": {
            "median": round(float(np.median(t_dist)), 5),
            "min": round(float(np.min(t_dist)), 5),
            "max": round(float(np.max(t_dist)), 5),
        },
        "gripper_cam_resnet18_cos_dist": {
            "median": round(float(np.median(w_dist)), 5),
            "min": round(float(np.min(w_dist)), 5),
            "max": round(float(np.max(w_dist)), 5),
        },
        "joint_linf_deg_to_train": {
            "median": round(float(np.median(j_linf)), 3),
            "min": round(float(np.min(j_linf)), 3),
            "max": round(float(np.max(j_linf)), 3),
        },
        "per_step_top_cos_dist": [round(float(x), 5) for x in t_dist],
        "per_step_wrist_cos_dist": [round(float(x), 5) for x in w_dist],
        "per_step_joint_linf_deg": [round(float(x), 3) for x in j_linf],
    }


def predict_all_steps(policy: Policy, top_imgs, wrist_imgs, q_rad: np.ndarray, jaw_val: float, batch_size: int = 8):
    n = len(q_rad)
    states = np.column_stack([q_rad, np.full(n, jaw_val, dtype=np.float64)]).astype(np.float32)
    chunks = []
    inf_ms_list = []
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        t_blk = np.stack(top_imgs[sl])
        w_blk = np.stack(wrist_imgs[sl])
        t0 = time.perf_counter()
        out = policy.predict(states[sl], [t_blk, w_blk])[:, :REPLAN]
        dt_ms = 1000.0 * (time.perf_counter() - t0) / len(out)
        chunks.append(out)
        inf_ms_list.extend([dt_ms] * len(out))
    return np.concatenate(chunks, axis=0), float(np.mean(inf_ms_list))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("--blind-annotations", type=Path, default=OUT / "blind_annotations.json")
    ap.add_argument("--output", type=Path, default=OUT / "audit_results.json")
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Building/loading 8-episode raw training reference index on {device}...", flush=True)
    ref = build_or_load_train_ref(args.root / "train_ref_index.npz", stride=10)
    print(f"Reference index: {len(ref['joints_deg'])} frames across {len(TRAIN_TRIALS)} training episodes.", flush=True)
    resnet = encoder(device)

    all_passes = [
        "p1_center_v2",
        "p1_x_plus20",
        "p1_x_minus20",
        "p1_y_plus20",
        "p1_y_minus20",
        "p2_cube_present",
        "p2_cube_absent",
        "p3_cube_present_v3",
        "p3_cube_absent",
    ]
    present_passes = [p for p in all_passes if (args.root / p / "capture_meta.json").exists()]
    print("Found passes:", present_passes, flush=True)

    pass_data = {}
    results = {
        "checkpoints": {str(s): str(p) for s, p in CKPTS.items()},
        "train_reference_episodes": ["studio-jaw-pilot-01", *[f"qualification-{n:03d}" for n in range(2, 9)]],
        "train_reference_frames": int(len(ref["joints_deg"])),
        "stream_integrity": {},
        "ood_distance": {},
        "probe1_spatial_servoing": {},
        "probe2_grasp_counterfactual": {},
        "probe3_descent_shadow": {},
    }

    for name in present_passes:
        pdir = args.root / name
        integrity, _, _ = analyze_stream_integrity(pdir)
        meta, top_imgs, wrist_imgs, q_rad, tcp_mm, elapsed_s = load_pass_frames_and_states(pdir)
        ood = compute_ood(resnet, device, ref, top_imgs, wrist_imgs, q_rad)
        results["stream_integrity"][name] = integrity
        results["ood_distance"][name] = ood
        pass_data[name] = (meta, top_imgs, wrist_imgs, q_rad, tcp_mm, elapsed_s)
        print(
            f"  [INTEGRITY] {name:16s} | steps={integrity['n_steps']:3d} | bytes_sent={integrity['bytes_sent']} | "
            f"skew_max={integrity['pair_skew_ms']['max']:.2f}ms | obs_age={integrity['true_obs_age_ms']['combined_median']:.1f}ms | "
            f"top_ood={ood['top_cam_resnet18_cos_dist']['median']:.4f} | wri_ood={ood['gripper_cam_resnet18_cos_dist']['median']:.4f} | "
            f"j_linf={ood['joint_linf_deg_to_train']['median']:.2f}deg",
            flush=True,
        )

    # Load all 3 seeds one by one to keep GPU memory clean
    p1_names = ("p1_center_v2", "p1_x_plus20", "p1_x_minus20", "p1_y_plus20", "p1_y_minus20")
    p1_shifts = {
        "p1_x_plus20": (0, +20.0),
        "p1_x_minus20": (0, -20.0),
        "p1_y_plus20": (1, +20.0),
        "p1_y_minus20": (1, -20.0),
    }
    p2_names = ("p2_cube_present", "p2_cube_absent")
    p3_names = ("p3_cube_present_v3", "p3_cube_absent")

    # Pose constancy checks for Probe 1 and Probe 2
    if all(p in pass_data for p in p1_names):
        q0 = pass_data["p1_center_v2"][3].mean(axis=0)
        results["probe1_spatial_servoing"]["arm_pose_constancy_max_deg"] = {
            p: round(float(np.rad2deg(np.abs(pass_data[p][3] - q0)).max()), 4) for p in p1_names
        }
        results["probe1_spatial_servoing"]["center_tcp_mm"] = [
            round(float(x), 2) for x in pass_data["p1_center_v2"][4].mean(axis=0)
        ]
        results["probe1_spatial_servoing"]["per_seed"] = {}

    if all(p in pass_data for p in p2_names):
        qp = pass_data["p2_cube_present"][3].mean(axis=0)
        qa = pass_data["p2_cube_absent"][3].mean(axis=0)
        results["probe2_grasp_counterfactual"]["pose_diff_linf_deg"] = round(
            float(np.rad2deg(np.abs(qp - qa)).max()), 4
        )
        results["probe2_grasp_counterfactual"]["present_tcp_mm"] = [
            round(float(x), 2) for x in pass_data["p2_cube_present"][4].mean(axis=0)
        ]
        results["probe2_grasp_counterfactual"]["absent_tcp_mm"] = [
            round(float(x), 2) for x in pass_data["p2_cube_absent"][4].mean(axis=0)
        ]
        results["probe2_grasp_counterfactual"]["per_seed"] = {}

    blind_ann = {}
    if args.blind_annotations.exists():
        blind_ann = json.loads(args.blind_annotations.read_text(encoding="utf-8"))
    if any(p in pass_data for p in p3_names):
        results["probe3_descent_shadow"]["blind_annotations"] = blind_ann
        results["probe3_descent_shadow"]["per_seed"] = {}

    for seed, ckpt in CKPTS.items():
        print(f"\n=== Running Seed {seed} ({ckpt}) ===", flush=True)
        pol = Policy(ckpt, masked=False)

        # --- PROBE 1 ---
        if all(p in pass_data for p in p1_names):
            s_out = {"conditions": {}, "shifts": {}}
            for p in p1_names:
                _, top_i, wri_i, q_rad, _, _ = pass_data[p]
                chunks, inf_ms = predict_all_steps(pol, top_i, wri_i, q_rad, jaw_val=0.0)
                cur_fk = fk_batch_mm(q_rad)
                t10_fk = fk_batch_mm(chunks[:, 9, :7])
                d_t10 = t10_fk - cur_fk  # (N, 3) mm
                # Also mean over all 10 ticks
                d_mean = np.stack([fk_batch_mm(chunks[i, :, :7]) - cur_fk[i] for i in range(len(q_rad))]).mean(axis=1)
                s_out["conditions"][p] = {
                    "n_steps": len(q_rad),
                    "mean_inf_ms": round(inf_ms, 2),
                    "obs_to_action_age_ms": round(
                        results["stream_integrity"][p]["true_obs_age_ms"]["combined_median"] + inf_ms, 2
                    ),
                    "delta_tcp_t10_mean_mm": [round(float(x), 3) for x in d_t10.mean(axis=0)],
                    "delta_tcp_t10_std_mm": [round(float(x), 3) for x in d_t10.std(axis=0)],
                    "delta_tcp_chunk_mean_mm": [round(float(x), 3) for x in d_mean.mean(axis=0)],
                    "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
                    "pred_jaw_max": round(float(chunks[:, :, 7].max()), 4),
                }
            base_t10 = np.array(s_out["conditions"]["p1_center_v2"]["delta_tcp_t10_mean_mm"])
            base_cm = np.array(s_out["conditions"]["p1_center_v2"]["delta_tcp_chunk_mean_mm"])
            sign_hits = 0
            for p, (axis, shift_mm) in p1_shifts.items():
                resp_t10 = np.array(s_out["conditions"][p]["delta_tcp_t10_mean_mm"]) - base_t10
                resp_cm = np.array(s_out["conditions"][p]["delta_tcp_chunk_mean_mm"]) - base_cm
                gain_t10 = float(resp_t10[axis] / shift_mm)
                gain_cm = float(resp_cm[axis] / shift_mm)
                sign_ok = bool(np.sign(resp_t10[axis]) == np.sign(shift_mm) and abs(resp_t10[axis]) > 0.0)
                sign_hits += int(sign_ok)
                s_out["shifts"][p] = {
                    "cube_shift_mm": shift_mm,
                    "axis": "X" if axis == 0 else "Y",
                    "resp_t10_xyz_mm": [round(float(x), 3) for x in resp_t10],
                    "resp_chunk_mean_xyz_mm": [round(float(x), 3) for x in resp_cm],
                    "directional_gain_t10": round(gain_t10, 4),
                    "directional_gain_chunk_mean": round(gain_cm, 4),
                    "cross_axis_t10_mm": round(float(resp_t10[1 - axis]), 3),
                    "sign_agreement": sign_ok,
                }
            s_out["sign_agreement_count"] = f"{sign_hits}/4"
            results["probe1_spatial_servoing"]["per_seed"][str(seed)] = s_out
            print(
                f"  [P1 s{seed}] sign={sign_hits}/4 | gains_t10="
                + ", ".join(f"{k}:{v['directional_gain_t10']:+.3f}" for k, v in s_out["shifts"].items()),
                flush=True,
            )

        # --- PROBE 2 ---
        if all(p in pass_data for p in p2_names):
            s2 = {}
            for p in p2_names:
                _, top_i, wri_i, q_rad, _, _ = pass_data[p]
                s2[p] = {}
                for jaw_in in (0.0, 0.41):
                    chunks, inf_ms = predict_all_steps(pol, top_i, wri_i, q_rad, jaw_val=jaw_in)
                    cur_fk = fk_batch_mm(q_rad)
                    t10_fk = fk_batch_mm(chunks[:, 9, :7])
                    d_t10 = t10_fk - cur_fk
                    s2[p][f"jaw_{jaw_in:.2f}"] = {
                        "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
                        "pred_jaw_std": round(float(chunks[:, :, 7].mean(axis=1).std()), 4),
                        "pred_jaw_max": round(float(chunks[:, :, 7].max()), 4),
                        "frac_steps_ge_0_05": round(float((chunks[:, :, 7].mean(axis=1) >= EARLY_CLOSE).mean()), 3),
                        "delta_tcp_t10_mean_mm": [round(float(x), 3) for x in d_t10.mean(axis=0)],
                        "mean_inf_ms": round(inf_ms, 2),
                    }
            # Factorial contrasts
            p0 = s2["p2_cube_present"]["jaw_0.00"]["pred_jaw_mean"]
            a0 = s2["p2_cube_absent"]["jaw_0.00"]["pred_jaw_mean"]
            p4 = s2["p2_cube_present"]["jaw_0.41"]["pred_jaw_mean"]
            a4 = s2["p2_cube_absent"]["jaw_0.41"]["pred_jaw_mean"]
            s2["contrasts"] = {
                "visual_cube_effect_at_jaw0": round(p0 - a0, 4),
                "visual_cube_effect_at_jaw041": round(p4 - a4, 4),
                "jaw_shortcut_gain_present": round((p4 - p0) / 0.41, 4),
                "jaw_shortcut_gain_absent": round((a4 - a0) / 0.41, 4),
            }
            results["probe2_grasp_counterfactual"]["per_seed"][str(seed)] = s2
            print(
                f"  [P2 s{seed}] present(0.0)={p0:+.4f} absent(0.0)={a0:+.4f} (vis={p0-a0:+.4f}) | "
                f"present(0.41)={p4:+.4f} absent(0.41)={a4:+.4f} (jaw_gain_p={(p4-p0)/0.41:.3f}, a={(a4-a0)/0.41:.3f})",
                flush=True,
            )

        # --- PROBE 3 ---
        if any(p in pass_data for p in p3_names):
            s3 = {}
            for p in p3_names:
                if p not in pass_data:
                    continue
                meta, top_i, wri_i, q_rad, tcp_mm, elapsed_s = pass_data[p]
                # Evaluate at ~3 Hz replan cadence (stride = round(target_hz / 3.0))
                hz = float(meta["target_hz"])
                stride = max(1, int(round(hz / 3.0)))
                idxs = np.arange(0, len(q_rad), stride)
                chunks, inf_ms = predict_all_steps(
                    pol,
                    [top_i[i] for i in idxs],
                    [wri_i[i] for i in idxs],
                    q_rad[idxs],
                    jaw_val=0.0,
                )
                # Concatenated 30 Hz chunk stream (10 ticks per 3 Hz replan)
                jaw_30hz = chunks[:, :, 7].reshape(-1)
                onset_30hz = sustained(jaw_30hz >= EARLY_CLOSE)
                # Also 3 Hz step-level sustained (mean chunk jaw >= 0.05 for 3 consecutive replans)
                jaw_3hz = chunks[:, :, 7].mean(axis=1)
                onset_3hz = sustained(jaw_3hz >= EARLY_CLOSE)

                onset_30hz_info = None
                if onset_30hz is not None:
                    replan_i = onset_30hz // REPLAN
                    step_i = int(idxs[replan_i])
                    tick_in_chunk = onset_30hz % REPLAN
                    t_s = float(elapsed_s[step_i] + tick_in_chunk / 30.0)
                    onset_30hz_info = {
                        "tick_30hz": int(onset_30hz),
                        "replan_index": int(replan_i),
                        "capture_step": step_i,
                        "elapsed_s": round(t_s, 3),
                        "tcp_mm_at_replan": [round(float(x), 2) for x in tcp_mm[step_i]],
                    }

                onset_3hz_info = None
                if onset_3hz is not None:
                    step_i = int(idxs[onset_3hz])
                    onset_3hz_info = {
                        "replan_index": int(onset_3hz),
                        "capture_step": step_i,
                        "elapsed_s": round(float(elapsed_s[step_i]), 3),
                        "tcp_mm": [round(float(x), 2) for x in tcp_mm[step_i]],
                    }

                # Compare to blind annotation if available
                ann_entry_s = blind_ann.get(p, {}).get("cube_entry_elapsed_s")
                delta_vs_entry_s = None
                if ann_entry_s is not None and onset_30hz_info is not None:
                    delta_vs_entry_s = round(onset_30hz_info["elapsed_s"] - float(ann_entry_s), 3)

                s3[p] = {
                    "capture_hz": hz,
                    "replan_stride": stride,
                    "n_replans": int(len(idxs)),
                    "mean_inf_ms": round(inf_ms, 2),
                    "min_tcp_z_mm": round(float(tcp_mm[:, 2].min()), 2),
                    "max_pred_jaw_chunk_mean": round(float(jaw_3hz.max()), 4),
                    "max_pred_jaw_tick": round(float(jaw_30hz.max()), 4),
                    "first_sustained_close_30hz_3ticks": onset_30hz_info,
                    "first_sustained_close_3hz_3replans": onset_3hz_info,
                    "delta_close_minus_blind_entry_s": delta_vs_entry_s,
                    "per_replan_trace": [
                        {
                            "capture_step": int(idxs[k]),
                            "elapsed_s": round(float(elapsed_s[idxs[k]]), 3),
                            "tcp_z_mm": round(float(tcp_mm[idxs[k], 2]), 2),
                            "pred_jaw_mean": round(float(jaw_3hz[k]), 4),
                            "pred_jaw_max": round(float(chunks[k, :, 7].max()), 4),
                        }
                        for k in range(len(idxs))
                    ],
                }
                print(
                    f"  [P3 s{seed}] {p:16s} | minZ={tcp_mm[:,2].min():.1f}mm | "
                    f"max_jaw={jaw_3hz.max():+.4f} | first_30hz_close={onset_30hz_info}",
                    flush=True,
                )
            results["probe3_descent_shadow"]["per_seed"][str(seed)] = s3

    # Cross-seed summary
    cross = {}
    if results["probe1_spatial_servoing"].get("per_seed"):
        ps = results["probe1_spatial_servoing"]["per_seed"]
        cross["probe1_directional_gains_t10"] = {
            shift: {
                "per_seed": {s: ps[s]["shifts"][shift]["directional_gain_t10"] for s in ps},
                "mean": round(float(np.mean([ps[s]["shifts"][shift]["directional_gain_t10"] for s in ps])), 4),
                "std": round(float(np.std([ps[s]["shifts"][shift]["directional_gain_t10"] for s in ps])), 4),
                "sign_agreement_seeds": sum(int(ps[s]["shifts"][shift]["sign_agreement"]) for s in ps),
            }
            for shift in p1_shifts
        }
    if results["probe2_grasp_counterfactual"].get("per_seed"):
        ps = results["probe2_grasp_counterfactual"]["per_seed"]
        cross["probe2_contrasts"] = {
            k: {
                "per_seed": {s: ps[s]["contrasts"][k] for s in ps},
                "mean": round(float(np.mean([ps[s]["contrasts"][k] for s in ps])), 4),
                "std": round(float(np.std([ps[s]["contrasts"][k] for s in ps])), 4),
            }
            for k in (
                "visual_cube_effect_at_jaw0",
                "visual_cube_effect_at_jaw041",
                "jaw_shortcut_gain_present",
                "jaw_shortcut_gain_absent",
            )
        }
    results["cross_seed_agreement"] = cross

    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote full offline audit results -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
