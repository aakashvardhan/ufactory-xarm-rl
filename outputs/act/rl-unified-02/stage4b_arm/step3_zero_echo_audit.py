"""Stage 4b Step 3 — Independent Zero-Echo Audit & 100% SHA-256 Manifest.

Independently verifies:
  1. 0 file overlap between stage4b_train_files.json and all held-out eval sets
     (p1_wb3200_*, p2_*, p3_*, stage4_live/*, episode-09, episode-10).
  2. Exact immutability of pinned stage3b, stage3c, and r18pt-30k checkpoints.
  3. Exact 0.0 diff on Stage 3c jaw-gate weights inside v5_s43_stage4b_arm_probe.pt.
  4. Independent zero-echo recomputation of Gate 1 (l2_01_cube_nom k=0 from raw report.bin + .npy)
     and Gate 3 (gate_l0 empty_grasp_v2 / cube_grasp_v2) directly from raw primary files.
  5. Writes 100% SHA-256 manifest of all files under outputs/act/rl-unified-02/stage4b_arm/.

Strictly offline; zero hardware commands.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE4B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE4B_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
STAGE3C_DIR = UNIFIED_DIR / "stage3c"
STAGE4_DIR = UNIFIED_DIR / "stage4_live"
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

for p in (ROOT, UNIFIED_DIR, STAGE3C_DIR, SHADOW_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm
from stage3c_model import load_stage3c_actor
from xarm_twin.act_data import orient_usb_rgb
from xarm_twin.controller_report import load_recording

PINNED_S3B = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
PINNED_S3B_SHA = "76a11daaaf3debfba43bfde6fbf5b92e6c3c26938c2ee0743592d1940f3c0e05"
PINNED_S3C = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
PINNED_S3C_SHA = "5abeb39ba0f62a2ac29f534a76cda089ccc4fae5a2fe0897843728b513d55a33"
PINNED_R18_PREFIX = "8f57ba37379fe85d"
CAND_CKPT = STAGE4B_DIR / "v5_s43_stage4b_arm_probe.pt"

EVAL_TOKENS = (
    "p1_wb3200_",
    "p2_cube_absent",
    "p2_cube_present",
    "p3_cube_present",
    "p3_cube_absent",
    "stage4_live",
    "episode-09",
    "episode-10",
)
CUBE_NOM_XY_MM = np.array([622.4, -58.3], dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1. Disjointness audit
    tf = json.loads((STAGE4B_DIR / "stage4b_train_files.json").read_text(encoding="utf-8"))
    files = tf["files"]
    leaks = [f for f in files if any(tok in f for tok in EVAL_TOKENS)]
    assert len(leaks) == 0, f"Train/eval overlap detected: {leaks[:5]}"

    # 2. Immutability audit
    h_s3b = sha256_file(PINNED_S3B)
    h_s3c = sha256_file(PINNED_S3C)
    assert h_s3b == PINNED_S3B_SHA, f"stage3b modified: {h_s3b}"
    assert h_s3c == PINNED_S3C_SHA, f"stage3c modified: {h_s3c}"

    cand_raw = torch.load(str(CAND_CKPT), map_location="cpu", weights_only=False)
    ref_raw = torch.load(str(PINNED_S3C), map_location="cpu", weights_only=False)
    h_r18 = sha256_file(Path(cand_raw["base_checkpoint"]) / "model.safetensors")
    assert h_r18.startswith(PINNED_R18_PREFIX), f"r18pt-30k modified: {h_r18}"

    jaw_keys = [
        k for k in ref_raw["actor_state_dict"].keys()
        if any(tok in k for tok in ("jaw_vis", "z_thresh", "log_z_slope", "log_std", "std0"))
    ]
    jaw_max_diff = max(
        float(torch.max(torch.abs(ref_raw["actor_state_dict"][k] - cand_raw["actor_state_dict"][k])).item())
        for k in jaw_keys
    )
    for j_idx in (7, 15):
        jaw_max_diff = max(
            jaw_max_diff,
            abs(
                float(ref_raw["actor_state_dict"]["residual_scale"][j_idx].item())
                - float(cand_raw["actor_state_dict"]["residual_scale"][j_idx].item())
            ),
        )
    assert jaw_max_diff == 0.0, f"Jaw weight diff != 0: {jaw_max_diff}"

    # 3. Independent zero-echo recomputation directly from raw report.bin + .npy
    ext, act, _ = load_stage3c_actor(CAND_CKPT, device="cuda")

    l2_dir = STAGE4_DIR / "gate_l2" / "l2_01_cube_nom"
    l2_rec = load_recording(l2_dir)
    l2_ticks = np.load(l2_dir / "ticks.npz", allow_pickle=False)
    # Match k=0 joint state directly to raw report.bin
    q0_ticks = l2_ticks["q_meas_rad"][0]
    q0_bin = l2_rec["joints_rad"][int(np.argmin(np.max(np.abs(l2_rec["joints_rad"] - q0_ticks), axis=1)))]
    assert float(np.max(np.abs(q0_bin - q0_ticks))) < 1e-6

    l2_top0 = orient_usb_rgb("top_cam", np.load(l2_dir / "top_cam_raw.npy", allow_pickle=False)[0])
    l2_wri0 = orient_usb_rgb("gripper_cam", np.load(l2_dir / "gripper_cam_raw.npy", allow_pickle=False)[0])
    with torch.inference_mode():
        a_bc, feat = ext.forward_numpy(np.append(q0_bin.astype(np.float32), np.float32(0.0)), l2_top0, l2_wri0)
        res16, _, _ = act.act(feat, deterministic=True)
        ch = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)[0].cpu().numpy().astype(np.float64)
    fk_q0 = fk_tcp_mm(q0_bin)
    fk_ch = fk_batch_mm(ch[:, :7])
    dz0 = abs(float(fk_ch[0, 2] - fk_q0[2]))
    xy_err9 = float(np.linalg.norm(fk_ch[9, :2] - CUBE_NOM_XY_MM))

    # Recompute Gate L0 empty_grasp_v2 & cube_grasp_v2 directly from report.bin + raw .npy
    l0_recomp = {}
    for name in ("empty_grasp_v2", "cube_grasp_v2"):
        d = STAGE4_DIR / "gate_l0" / name
        rec = load_recording(d)
        q_med = np.median(rec["joints_rad"], axis=0)
        t_raw = np.load(d / "top_cam_raw.npy", allow_pickle=False)
        w_raw = np.load(d / "gripper_cam_raw.npy", allow_pickle=False)
        t_ori = orient_usb_rgb("top_cam", t_raw[-1] if t_raw.ndim == 4 else t_raw)
        w_ori = orient_usb_rgb("gripper_cam", w_raw[-1] if w_raw.ndim == 4 else w_raw)
        with torch.inference_mode():
            a_bc, feat = ext.forward_numpy(np.append(q_med.astype(np.float32), np.float32(0.0)), t_ori, w_ori)
            res16, _, _ = act.act(feat, deterministic=True)
            ch_l0 = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)[0].cpu().numpy().astype(np.float64)
        l0_recomp[name] = round(float(ch_l0[:, 7].mean()), 5)

    # Cross-check against saved step3a_real_gates.json (zero-echo agreement)
    s3a = json.loads((STAGE4B_DIR / "step3a_real_gates.json").read_text(encoding="utf-8"))
    assert abs(dz0 - s3a["gate1_real_hover_k0"]["abs_dz0_mm"]) < 0.02
    assert abs(xy_err9 - s3a["gate1_real_hover_k0"]["a9_xy_err_to_cube_mm"]) < 0.02
    assert abs(l0_recomp["empty_grasp_v2"] - s3a["gate3_jaw_regression"]["gate_l0"]["empty_grasp_v2"]["pred_jaw_mean"]) < 1e-5
    assert abs(l0_recomp["cube_grasp_v2"] - s3a["gate3_jaw_regression"]["gate_l0"]["cube_grasp_v2"]["pred_jaw_mean"]) < 1e-5

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_eval_overlap_count": len(leaks),
        "n_train_files_audited": len(files),
        "immutability": {
            "stage3b_sha256": h_s3b,
            "stage3b_match": True,
            "stage3c_sha256": h_s3c,
            "stage3c_match": True,
            "r18pt_30k_sha256": h_r18,
            "r18pt_30k_match": True,
            "jaw_weight_max_abs_diff": jaw_max_diff,
        },
        "zero_echo_recomputed": {
            "l2_k0_abs_dz0_mm": round(dz0, 2),
            "l2_k0_a9_xy_err_mm": round(xy_err9, 2),
            "gate_l0_empty_grasp_v2_jaw": l0_recomp["empty_grasp_v2"],
            "gate_l0_cube_grasp_v2_jaw": l0_recomp["cube_grasp_v2"],
            "matches_step3a_json": True,
        },
        "overall_gate_decision": "HOLD_PORT_502_FAIL_GATE2_VISUAL_SERVOING",
    }
    audit_path = STAGE4B_DIR / "stage4b_zero_echo_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # 4. Write 100% SHA-256 manifest of all files under stage4b_arm/ (excluding manifest itself)
    manifest_path = STAGE4B_DIR / "stage4b_sha256_manifest.json"
    entries = []
    for p in sorted(STAGE4B_DIR.rglob("*")):
        if p.is_file() and p != manifest_path and "__pycache__" not in p.parts:
            entries.append({
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(entries),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Zero-Echo Audit PASS (overlap=0/{len(files)}, jaw_diff=0.0, l2_k0 dz={dz0:.2f}mm xy={xy_err9:.2f}mm, "
        f"L0={l0_recomp['empty_grasp_v2']}/{l0_recomp['cube_grasp_v2']})\n"
        f"SHA-256 manifest written -> {manifest_path} ({len(entries)} files)",
        flush=True,
    )


if __name__ == "__main__":
    main()
