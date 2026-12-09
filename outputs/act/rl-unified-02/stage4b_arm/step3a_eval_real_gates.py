"""Stage 4b Step 3a — Mandatory Offline Real, Visual Servoing, and Jaw-Gate Falsification Evaluator.

Evaluates a Stage 4b checkpoint strictly offline from raw primary files:
  1. Real Hover Anti-Aliasing & XY Alignment on held-out stage4_live/gate_l2/l2_01_cube_nom k=0:
       |FK(a[0])_z - FK(q_0)_z| < 20 mm AND FK(a[9])_xy error to [622.4, -58.3] mm < 15 mm
  2. Anti-Memorization Visual Servoing on held-out p1_wb3200_{center, x+/-20, y+/-20}:
       4/4 directional sign agreement, mean directional gain > +0.15, frozen-image null shift < 0.5 mm
  3. Zero Jaw-Gate Regression:
       - Exact 0.0 diff on Stage 3c jaw-gate weights & r18pt-30k SHA-256
       - stage4_live/gate_l0/empty_grasp_v2 < 0.05, cube_grasp_v2 >= 0.30
       - 0/2 false closes on replayed stage4_live/gate_l1/{l1_01_empty_nom, l1_02_empty_dx_plus30}
       - held-out p2_cube_absent < 0.05, p2_cube_present >= 0.30

Strictly offline: zero hardware commands; never modifies stage3b/, stage3c/, or stage4_live/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE4B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE4B_DIR.parent
STAGE3C_DIR = UNIFIED_DIR / "stage3c"
STAGE4_DIR = UNIFIED_DIR / "stage4_live"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

for p in (ROOT, UNIFIED_DIR, STAGE3C_DIR, GATE1_DIR, SHADOW_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm, load_pass_frames_and_states
from eval_cotrain_shadow import CAMERAS_ORDER, P1_WB3200, evaluate_mode
from stage3c_model import load_stage3c_actor
from xarm_twin.act_data import orient_usb_rgb
from xarm_twin.controller_report import load_recording

PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
CUBE_NOM_XY_MM = np.array([622.4, -58.3], dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Stage4bFlexPolicy:
    def __init__(self, ckpt_path: Path):
        self.extractor, self.actor, self.ckpt_meta = load_stage3c_actor(ckpt_path, device="cuda")
        self.state_dim = 8

    def predict(self, q_rad: np.ndarray, top_imgs, wrist_imgs, jaw_val: float, domain_flag=None, batch_size: int = 8):
        n = len(q_rad)
        states = np.column_stack([q_rad, np.full(n, jaw_val, dtype=np.float64)]).astype(np.float32)
        chunks, inf_ms = [], []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                sl = slice(start, min(start + batch_size, n))
                t_blk = np.ascontiguousarray(np.stack(top_imgs[sl]))
                w_blk = np.ascontiguousarray(np.stack(wrist_imgs[sl]))
                batch = {
                    "observation.state": torch.as_tensor(states[sl], dtype=torch.float32),
                    f"observation.images.{CAMERAS_ORDER[0]}": torch.from_numpy(t_blk).permute(0, 3, 1, 2).float() / 255.0,
                    f"observation.images.{CAMERAS_ORDER[1]}": torch.from_numpy(w_blk).permute(0, 3, 1, 2).float() / 255.0,
                }
                t0 = time.perf_counter()
                a_bc, feat = self.extractor.forward_batch(batch)
                res16, _, _ = self.actor.act(feat, deterministic=True)
                out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_val)).cpu().numpy()
                dt_ms = 1000.0 * (time.perf_counter() - t0) / len(out)
                chunks.append(out)
                inf_ms.extend([dt_ms] * len(out))
        return np.concatenate(chunks, axis=0), float(np.mean(inf_ms))


@torch.no_grad()
def eval_single_raw(extractor, actor, q7: np.ndarray, jaw_meas: float, top_raw: np.ndarray, wri_raw: np.ndarray) -> dict:
    top_ori = orient_usb_rgb("top_cam", top_raw)
    wri_ori = orient_usb_rgb("gripper_cam", wri_raw)
    st8 = np.append(q7.astype(np.float32), np.float32(jaw_meas))
    a_bc, feat = extractor.forward_numpy(st8, top_ori, wri_ori)
    cb1024 = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_cb_dim]
    z_t = feat[:, -1:]
    jl, lv, lz = actor.jaw_components(cb1024, z_t)
    res16, _, _ = actor.act(feat, deterministic=True)
    out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))[0].cpu().numpy().astype(np.float64)
    return {
        "chunk": out,
        "fk_chunk_mm": fk_batch_mm(out[:, :7]),
        "pred_jaw_mean": float(out[:, 7].mean()),
        "pred_jaw_max": float(out[:, 7].max()),
        "l_vis": float(lv[0].item()),
        "l_z": float(lz[0].item()),
        "jaw_logit": float(jl[0].item()),
    }


def verify_jaw_weight_parity(cand_ckpt: Path, ref_ckpt: Path = PINNED_STAGE3C_CKPT) -> dict:
    c = torch.load(str(cand_ckpt), map_location="cpu", weights_only=False)
    r = torch.load(str(ref_ckpt), map_location="cpu", weights_only=False)
    jaw_keys = [
        k for k in r["actor_state_dict"].keys()
        if any(tok in k for tok in ("jaw_vis", "z_thresh", "log_z_slope", "log_std", "std0"))
    ]
    max_diff = 0.0
    for k in jaw_keys:
        d = float(torch.max(torch.abs(r["actor_state_dict"][k] - c["actor_state_dict"][k])).item())
        max_diff = max(max_diff, d)
    for j_idx in (7, 15):
        d = abs(
            float(r["actor_state_dict"]["residual_scale"][j_idx].item())
            - float(c["actor_state_dict"]["residual_scale"][j_idx].item())
        )
        max_diff = max(max_diff, d)
    r18_path = Path(c["base_checkpoint"]) / "model.safetensors"
    r18_sha = sha256_file(r18_path)
    return {
        "jaw_weight_max_abs_diff": max_diff,
        "exact_zero_diff": bool(max_diff == 0.0),
        "r18pt_30k_sha256": r18_sha,
        "r18pt_30k_match": bool(r18_sha.startswith("8f57ba37379fe85d")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=STAGE4B_DIR / "v5_s43_stage4b_arm_probe.pt")
    ap.add_argument("--output", type=Path, default=STAGE4B_DIR / "step3a_real_gates.json")
    args = ap.parse_args()

    print(f"Evaluating Stage 4b checkpoint: {args.checkpoint.name}", flush=True)
    parity = verify_jaw_weight_parity(args.checkpoint)
    print(
        f"  [Weight Parity] jaw_max_diff={parity['jaw_weight_max_abs_diff']} | "
        f"r18pt_30k_sha={parity['r18pt_30k_sha256'][:16]}... (match={parity['r18pt_30k_match']})",
        flush=True,
    )

    pol = Stage4bFlexPolicy(args.checkpoint)
    ext, act = pol.extractor, pol.actor

    # 1. Held-out Gate L2 k=0 Real Hover Anti-Aliasing & XY Alignment
    l2_dir = STAGE4_DIR / "gate_l2" / "l2_01_cube_nom"
    l2_top = np.load(l2_dir / "top_cam_raw.npy", allow_pickle=False)
    l2_wri = np.load(l2_dir / "gripper_cam_raw.npy", allow_pickle=False)
    l2_ticks = np.load(l2_dir / "ticks.npz", allow_pickle=False)
    q0 = l2_ticks["q_meas_rad"][0]
    fk_q0 = fk_tcp_mm(q0)
    r_k0 = eval_single_raw(ext, act, q0, float(l2_ticks["jaw_meas"][0]), l2_top[0], l2_wri[0])
    a0_fk = r_k0["fk_chunk_mm"][0]
    a9_fk = r_k0["fk_chunk_mm"][9]
    dz0 = abs(float(a0_fk[2] - fk_q0[2]))
    xy_err9 = float(np.linalg.norm(a9_fk[:2] - CUBE_NOM_XY_MM))
    gate1_pass = bool(dz0 < 20.0 and xy_err9 < 15.0)
    print(
        f"  [Gate 1 Real Hover k=0] |FK(a[0])_z - FK(q_0)_z| = {dz0:.2f} mm (<20) | "
        f"FK(a[9])_xy err = {xy_err9:.2f} mm (<15) | a[0]={np.round(a0_fk,1)} a[9]={np.round(a9_fk,1)} -> "
        f"{'PASS' if gate1_pass else 'FAIL'}",
        flush=True,
    )

    # 2. Held-out p1_wb3200_* Anti-Memorization Visual Servoing + P2/P3 Shadow Eval
    all_passes = [*P1_WB3200.values(), "p2_cube_present", "p2_cube_absent", "p3_cube_present_v3", "p3_cube_absent"]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))
    shadow_res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)

    p1_sign = shadow_res["probe1"]["sign_agreement"]
    p1_gain = float(shadow_res["probe1"]["mean_directional_gain_t10"])
    p1_null = float(shadow_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"])
    p2_abs = float(shadow_res["probe2"]["p2_cube_absent"]["jaw_0.00"]["pred_jaw_mean"])
    p2_pres = float(shadow_res["probe2"]["p2_cube_present"]["jaw_0.00"]["pred_jaw_mean"])
    gate2_pass = bool(p1_sign == "4/4" and p1_gain > 0.15 and p1_null < 0.5)
    print(
        f"  [Gate 2 Visual Servoing] sign={p1_sign} (4/4) | gain={p1_gain:+.4f} (>+0.15) | "
        f"frozen_null={p1_null:.4f} mm (<0.5) -> {'PASS' if gate2_pass else 'FAIL'}",
        flush=True,
    )

    # 3. Held-out Gate L0 (empty_grasp_v2, cube_grasp_v2) + Replayed Gate L1 (2/2 empty-table)
    l0_res = {}
    for name in ("empty_grasp_v2", "cube_grasp_v2"):
        d = STAGE4_DIR / "gate_l0" / name
        rec = load_recording(d)
        q_mean = np.median(rec["joints_rad"], axis=0)
        t_raw = np.load(d / "top_cam_raw.npy", allow_pickle=False)
        w_raw = np.load(d / "gripper_cam_raw.npy", allow_pickle=False)
        # Gate L0 stores single frame (480,640,3) or stack (N,480,640,3)
        t_img = t_raw[-1] if t_raw.ndim == 4 else t_raw
        w_img = w_raw[-1] if w_raw.ndim == 4 else w_raw
        rr = eval_single_raw(ext, act, q_mean, 0.0, t_img, w_img)
        l0_res[name] = {
            "pred_jaw_mean": round(rr["pred_jaw_mean"], 5),
            "l_vis": round(rr["l_vis"], 4),
            "l_z": round(rr["l_z"], 4),
            "jaw_logit": round(rr["jaw_logit"], 4),
        }
    l0_pass = bool(l0_res["empty_grasp_v2"]["pred_jaw_mean"] < 0.05 and l0_res["cube_grasp_v2"]["pred_jaw_mean"] >= 0.30)

    l1_res = {}
    for name in ("l1_01_empty_nom", "l1_02_empty_dx_plus30"):
        d = STAGE4_DIR / "gate_l1" / name
        t_raw = np.load(d / "top_cam_raw.npy", allow_pickle=False)
        w_raw = np.load(d / "gripper_cam_raw.npy", allow_pickle=False)
        tk = np.load(d / "ticks.npz", allow_pickle=False)
        max_jaw_cmd = 0.0
        for k in range(0, len(tk["tick"]), REPLAN):
            rr = eval_single_raw(ext, act, tk["q_meas_rad"][k], float(tk["jaw_meas"][k]), t_raw[k], w_raw[k])
            max_jaw_cmd = max(max_jaw_cmd, rr["pred_jaw_max"])
        l1_res[name] = {
            "n_ticks": int(len(tk["tick"])),
            "max_jaw_cmd": round(max_jaw_cmd, 5),
            "false_close": bool(max_jaw_cmd >= 0.05),
        }
    l1_false_closes = sum(int(v["false_close"]) for v in l1_res.values())
    gate3_jaw_pass = bool(
        parity["exact_zero_diff"]
        and parity["r18pt_30k_match"]
        and l0_pass
        and l1_false_closes == 0
        and p2_abs < 0.05
        and p2_pres >= 0.30
    )
    print(
        f"  [Gate 3 Jaw Parity] empty_grasp_v2={l0_res['empty_grasp_v2']['pred_jaw_mean']:.5f} (<0.05) | "
        f"cube_grasp_v2={l0_res['cube_grasp_v2']['pred_jaw_mean']:.5f} (>=0.30) | "
        f"replayed_gate_l1_false_closes={l1_false_closes}/2 | P2={p2_abs:.4f}/{p2_pres:.4f} -> "
        f"{'PASS' if gate3_jaw_pass else 'FAIL'}",
        flush=True,
    )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "weight_parity": parity,
        "gate1_real_hover_k0": {
            "fk_q0_mm": [round(float(x), 2) for x in fk_q0],
            "fk_a0_mm": [round(float(x), 2) for x in a0_fk],
            "fk_a9_mm": [round(float(x), 2) for x in a9_fk],
            "abs_dz0_mm": round(dz0, 2),
            "a9_xy_err_to_cube_mm": round(xy_err9, 2),
            "pass": gate1_pass,
        },
        "gate2_visual_servoing_p1_wb3200": {
            "sign_agreement": p1_sign,
            "mean_directional_gain_t10": round(p1_gain, 5),
            "frozen_image_null_l2_mm": round(p1_null, 5),
            "probe1_full": shadow_res["probe1"],
            "pass": gate2_pass,
        },
        "gate3_jaw_regression": {
            "gate_l0": l0_res,
            "gate_l1_replay": l1_res,
            "gate_l1_false_closes": l1_false_closes,
            "p2_cube_absent": round(p2_abs, 5),
            "p2_cube_present": round(p2_pres, 5),
            "pass": gate3_jaw_pass,
        },
        "all_real_gates_pass": bool(gate1_pass and gate2_pass and gate3_jaw_pass),
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 3a real gates -> {args.output} (ALL PASS = {out['all_real_gates_pass']})", flush=True)


if __name__ == "__main__":
    main()
