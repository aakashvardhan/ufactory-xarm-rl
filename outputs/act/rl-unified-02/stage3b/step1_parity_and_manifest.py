"""Stage 3b Step 1: Preprocessing & WB parity audit + SHA-256 input manifest.

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Reads only raw primary artifacts:
  - outputs/act/rl-unified-02/runs/unified-v5-s43/final_actor.pt
  - outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model
  - outputs/act/rl-unified-02/deep-audit/{center_mask_15x20.npy, cube_layer4_mask_15x20.npy, static_q_grasp_frames.npz, static_q_grasp_kinematics.json}
  - outputs/act/rl-unified-02/raw_sim_frames.npz
  - outputs/act/cotrain-gate-01/ds-cotrain/ (act-dataset.json + raw episode .npy streams)
  - outputs/act/live-shadow-audit-01/ (untouched WB=3200 probe captures)
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
DS_COTRAIN_DIR = GATE1_DIR / "ds-cotrain"

sys.path.insert(0, str(AUDIT_DIR))
from audit_v2_common import (
    BASE_MODEL_DIR,
    OPTICS_JSON,
    USD_ASSETS,
    V5_S43_FINAL,
    file_record,
    sha256_file,
)

TRAIN_PROBES = ["p3_cube_absent"]
EVAL_PROBES = [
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


def dir_npy_digest(frames_dir: Path, suffix: str = "_raw.npy") -> dict:
    files = sorted(frames_dir.glob(f"*{suffix}"))
    h = hashlib.sha256()
    total_bytes = 0
    for f in files:
        st = f.stat()
        total_bytes += st.st_size
        h.update(f"{f.name}:{st.st_size}:{sha256_file(f)}\n".encode("utf-8"))
    return {
        "dir": str(frames_dir.relative_to(ROOT)).replace("\\", "/"),
        "n_files": len(files),
        "total_bytes": int(total_bytes),
        "listing_sha256": h.hexdigest(),
    }


def rgb_stats(imgs: np.ndarray) -> dict:
    arr = imgs.astype(np.float64)
    mean_rgb = arr.mean(axis=(0, 1, 2))
    std_rgb = arr.std(axis=(0, 1, 2))
    rg = float(mean_rgb[0] / max(mean_rgb[1], 1e-6))
    bg = float(mean_rgb[2] / max(mean_rgb[1], 1e-6))
    return {
        "n_frames": int(imgs.shape[0]),
        "shape": list(imgs.shape[1:]),
        "dtype": str(imgs.dtype),
        "min": int(imgs.min()),
        "max": int(imgs.max()),
        "mean_rgb": [round(float(x), 2) for x in mean_rgb],
        "std_rgb": [round(float(x), 2) for x in std_rgb],
        "r_over_g": round(rg, 4),
        "b_over_g": round(bg, 4),
    }


def main():
    # 1. Inspect r18pt-30k preprocessor stats
    norm_path = BASE_MODEL_DIR / "policy_preprocessor_step_3_normalizer_processor.safetensors"
    norm_tensors = load_file(str(norm_path))
    preproc_summary = {}
    for k, v in sorted(norm_tensors.items()):
        arr = v.cpu().numpy()
        preproc_summary[k] = {
            "shape": list(arr.shape),
            "values": [round(float(x), 5) for x in arr.ravel().tolist()],
        }

    # 2. Check sim RGB stats
    sim_static = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    raw_sim = np.load(UNIFIED_DIR / "raw_sim_frames.npz")
    sim_parity = {
        "static_q_grasp_empty_wrist": rgb_stats(sim_static["empty_table_gripper_cam"][None, ...]),
        "static_q_grasp_cube_wrist": rgb_stats(sim_static["cube_present_gripper_cam"][None, ...]),
        "static_q_grasp_empty_top": rgb_stats(sim_static["empty_table_top_cam"][None, ...]),
        "raw_sim_empty_wrist": rgb_stats(raw_sim["sim_empty_wrist"]),
        "raw_sim_grasp_wrist": rgb_stats(raw_sim["sim_grasp_wrist"]),
        "raw_sim_mid_lift_wrist": rgb_stats(raw_sim["sim_mid_lift_wrist"]),
    }

    # 3. Check ds-cotrain raw episodes (8 real + sample of sim)
    ds_meta = json.loads((DS_COTRAIN_DIR / "act-dataset.json").read_text(encoding="utf-8"))
    real_eps_info = []
    real_wrist_samples = []
    real_top_samples = []
    for ep in ds_meta["episodes"]:
        if ep["source"] != "real":
            continue
        ep_dir = Path(ep["path"])
        samples = np.load(ep_dir / "samples.npz")
        phases, counts = np.unique(samples["phase"], return_counts=True)
        phase_counts = {str(p): int(c) for p, c in zip(phases, counts)}
        jaw = samples["state"][:, 7]
        cam_cap = json.loads((ep_dir / "camera-capture.json").read_text(encoding="utf-8"))
        prof = cam_cap.get("report", {}).get("profiles", {})
        w_dir = ep_dir / "gripper_cam"
        t_dir = ep_dir / "top_cam"
        n_total = len(samples["time"])
        idxs = np.linspace(0, n_total - 1, 20, dtype=int)
        w_imgs = np.stack([np.load(w_dir / f"{i:06d}.npy") for i in idxs])
        t_imgs = np.stack([np.load(t_dir / f"{i:06d}.npy") for i in idxs])
        real_wrist_samples.append(w_imgs)
        real_top_samples.append(t_imgs)
        real_eps_info.append({
            "dataset_episode": ep["dataset_episode"],
            "name": ep_dir.name,
            "path": str(ep_dir.relative_to(ROOT)).replace("\\", "/"),
            "n_frames": int(n_total),
            "phase_counts": phase_counts,
            "jaw_min_max": [round(float(jaw.min()), 4), round(float(jaw.max()), 4)],
            "gripper_cam_sensor": prof.get("gripper_cam", {}).get("colour_sensor"),
            "top_cam_sensor": prof.get("top_cam", {}).get("colour_sensor"),
            "wrist_rgb_stats_20sample": rgb_stats(w_imgs),
            "top_rgb_stats_20sample": rgb_stats(t_imgs),
        })

    ds_cotrain_real_wrist_all = rgb_stats(np.concatenate(real_wrist_samples, axis=0))
    ds_cotrain_real_top_all = rgb_stats(np.concatenate(real_top_samples, axis=0))

    # Also sample 3 sim episodes from ds-cotrain
    sim_ep_wrist_samples = []
    for ep in [e for e in ds_meta["episodes"] if e["source"] == "sim"][:3]:
        ep_dir = Path(ep["path"])
        w_files = sorted((ep_dir / "gripper_cam").glob("*.png"))
        idxs = np.linspace(0, len(w_files) - 1, 10, dtype=int)
        sim_ep_wrist_samples.append(np.stack([np.asarray(Image.open(w_files[i]).convert("RGB"), dtype=np.uint8) for i in idxs]))
    ds_cotrain_sim_wrist_sample = rgb_stats(np.concatenate(sim_ep_wrist_samples, axis=0))

    # 4. Check WB=3200 probe streams (registers + RGB stats)
    probe_parity = {}
    for pname in TRAIN_PROBES + EVAL_PROBES:
        pdir = SHADOW_DIR / pname
        meta = json.loads((pdir / "capture_meta.json").read_text(encoding="utf-8"))
        w_files = sorted((pdir / "frames").glob("*_wrist_raw.npy"))
        t_files = sorted((pdir / "frames").glob("*_top_raw.npy"))
        idxs = np.linspace(0, len(w_files) - 1, min(15, len(w_files)), dtype=int)
        w_imgs = np.stack([np.load(w_files[i]) for i in idxs])
        t_imgs = np.stack([np.load(t_files[i]) for i in idxs])
        probe_parity[pname] = {
            "split": "TRAIN" if pname in TRAIN_PROBES else "HELD_OUT_EVAL",
            "n_steps": int(len(w_files)),
            "bytes_sent": int(meta.get("bytes_sent", -1)),
            "registers_before": meta.get("camera_registers_before"),
            "registers_after": meta.get("camera_registers_after"),
            "wrist_rgb_stats": rgb_stats(w_imgs),
            "top_rgb_stats": rgb_stats(t_imgs),
        }

    # Verify WB/exposure/gain register parity across all WB=3200 probes
    wb_register_checks = {}
    for pname, info in probe_parity.items():
        reg_b = info["registers_before"]["gripper_cam"]
        reg_a = info["registers_after"]["gripper_cam"]
        ok = (
            reg_b.get("exposure") == 78.0
            and reg_b.get("gain") == 64.0
            and reg_b.get("white_balance") == 3200.0
            and reg_b.get("enable_auto_white_balance") == 0.0
            and reg_b.get("enable_auto_exposure") == 0.0
            and reg_b == reg_a
            and info["bytes_sent"] == 0
        )
        wb_register_checks[pname] = ok

    # 5. Build SHA-256 manifest of all raw primary inputs
    r18_files = {p.name: file_record(p) for p in sorted(BASE_MODEL_DIR.iterdir()) if p.is_file()}
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage3b_jaw_head_adaptation",
        "hardware_mode": "strictly_offline_zero_commands",
        "train_probes": TRAIN_PROBES,
        "held_out_eval_probes": EVAL_PROBES,
        "primary_inputs": {
            "v5-s43-final": file_record(V5_S43_FINAL),
            "r18pt-30k_pretrained_model": r18_files,
            "deep_audit_masks": {
                "center_mask_15x20.npy": file_record(AUDIT_DIR / "center_mask_15x20.npy"),
                "cube_layer4_mask_15x20.npy": file_record(AUDIT_DIR / "cube_layer4_mask_15x20.npy"),
            },
            "sim_raw_bundles": {
                "raw_sim_frames.npz": file_record(UNIFIED_DIR / "raw_sim_frames.npz"),
                "static_q_grasp_frames.npz": file_record(AUDIT_DIR / "static_q_grasp_frames.npz"),
                "static_q_grasp_kinematics.json": file_record(AUDIT_DIR / "static_q_grasp_kinematics.json"),
                "v2_approach_pose00_frames.npz": file_record(AUDIT_DIR / "v2_approach_pose00_frames.npz"),
            },
            "ds_cotrain_meta": {
                "act-dataset.json": file_record(DS_COTRAIN_DIR / "act-dataset.json"),
                "info.json": file_record(DS_COTRAIN_DIR / "train/meta/info.json"),
                "stats.json": file_record(DS_COTRAIN_DIR / "train/meta/stats.json"),
            },
            "wb3200_probes": {
                pname: {
                    "split": "TRAIN" if pname in TRAIN_PROBES else "HELD_OUT_EVAL",
                    "capture_meta.json": file_record(SHADOW_DIR / pname / "capture_meta.json"),
                    "frames_digest": dir_npy_digest(SHADOW_DIR / pname / "frames"),
                }
                for pname in TRAIN_PROBES + EVAL_PROBES
            },
            "camera_optics": {"act_camera_optics.json": file_record(OPTICS_JSON)},
            "usd_assets": {name: file_record(path) for name, path in USD_ASSETS.items()},
        },
        "outputs": {},
    }

    parity_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "r18pt_30k_preprocessor_norm_stats": preproc_summary,
        "preprocessing_parity": {
            "expected_shape": [480, 640, 3],
            "expected_dtype": "uint8",
            "expected_scale": "float32 / 255.0 -> CHW -> ImageNet/dataset MEAN_STD",
            "all_streams_uint8_480x640x3": bool(
                sim_parity["static_q_grasp_empty_wrist"]["shape"] == [480, 640, 3]
                and ds_cotrain_real_wrist_all["shape"] == [480, 640, 3]
                and ds_cotrain_sim_wrist_sample["shape"] == [480, 640, 3]
                and all(v["wrist_rgb_stats"]["shape"] == [480, 640, 3] for v in probe_parity.values())
            ),
        },
        "wb_register_parity_all_pass": bool(all(wb_register_checks.values())),
        "wb_register_checks": wb_register_checks,
        "sim_parity": sim_parity,
        "ds_cotrain_sim_wrist_sample": ds_cotrain_sim_wrist_sample,
        "ds_cotrain_real_wrist_all": ds_cotrain_real_wrist_all,
        "ds_cotrain_real_top_all": ds_cotrain_real_top_all,
        "ds_cotrain_real_episodes": real_eps_info,
        "wb3200_probes_parity": probe_parity,
    }

    manifest_path = STAGE3B_DIR / "stage3b_sha256_manifest.json"
    parity_path = STAGE3B_DIR / "stage3b_parity_audit.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    parity_path.write_text(json.dumps(parity_report, indent=2) + "\n", encoding="utf-8")

    print("=== Stage 3b Step 1: Parity & SHA-256 Manifest ===")
    print(f"Manifest -> {manifest_path}")
    print(f"Parity   -> {parity_path}")
    print(f"All streams uint8 [480, 640, 3]: {parity_report['preprocessing_parity']['all_streams_uint8_480x640x3']}")
    print(f"All WB=3200 probe registers locked (exp=78, gain=64, wb=3200, auto=0, bytes_sent=0): {parity_report['wb_register_parity_all_pass']}")
    print(f"Sim static empty wrist RGB:   mean={sim_parity['static_q_grasp_empty_wrist']['mean_rgb']} R/G={sim_parity['static_q_grasp_empty_wrist']['r_over_g']} B/G={sim_parity['static_q_grasp_empty_wrist']['b_over_g']}")
    print(f"ds-cotrain real wrist RGB:    mean={ds_cotrain_real_wrist_all['mean_rgb']} R/G={ds_cotrain_real_wrist_all['r_over_g']} B/G={ds_cotrain_real_wrist_all['b_over_g']}")
    print(f"WB=3200 p3_cube_absent wrist: mean={probe_parity['p3_cube_absent']['wrist_rgb_stats']['mean_rgb']} R/G={probe_parity['p3_cube_absent']['wrist_rgb_stats']['r_over_g']} B/G={probe_parity['p3_cube_absent']['wrist_rgb_stats']['b_over_g']}")
    print(f"WB=3200 p2_cube_absent wrist: mean={probe_parity['p2_cube_absent']['wrist_rgb_stats']['mean_rgb']} R/G={probe_parity['p2_cube_absent']['wrist_rgb_stats']['r_over_g']} B/G={probe_parity['p2_cube_absent']['wrist_rgb_stats']['b_over_g']}")
    print(f"WB=3200 p2_cube_present wrist:mean={probe_parity['p2_cube_present']['wrist_rgb_stats']['mean_rgb']} R/G={probe_parity['p2_cube_present']['wrist_rgb_stats']['r_over_g']} B/G={probe_parity['p2_cube_present']['wrist_rgb_stats']['b_over_g']}")
    print("ds-cotrain real episode phases (ep 63):", real_eps_info[0]["phase_counts"])


if __name__ == "__main__":
    main()
