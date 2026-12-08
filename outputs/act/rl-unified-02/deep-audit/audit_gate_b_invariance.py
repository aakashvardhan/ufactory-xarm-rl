"""Audit 3: Adversarial Gate (b) invariance (+/-20% exposure gain, +/-400 K white balance)
and jaw_meas hysteresis / grasp-scope latch curve on static q_grasp_rad empty-table frames
(plus cube_present positive control).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor


def kelvin_to_rgb_tanner(temp_k: float) -> np.ndarray:
    """Tanner Helland blackbody approximation for color temperature in Kelvin -> normalized linear RGB."""
    t = max(1000.0, min(40000.0, float(temp_k))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0
    rgb = np.clip(np.array([r, g, b], dtype=np.float64) / 255.0, 1e-4, 1.0)
    return rgb


def apply_photometric_perturbation(img_u8: np.ndarray, gain: float = 1.0, wb_delta_k: float = 0.0, base_k: float = 3200.0) -> np.ndarray:
    """Apply exposure gain and white-balance Kelvin shift (preserving Rec.709 luminance before gain)."""
    x = img_u8.astype(np.float64)
    if wb_delta_k != 0.0:
        # Shifting camera WB setting by +dK warms/cools the white point:
        # relative RGB channel gains = rgb(base_k + wb_delta_k) / rgb(base_k), normalized by luminance
        c_base = kelvin_to_rgb_tanner(base_k)
        c_new = kelvin_to_rgb_tanner(base_k + wb_delta_k)
        wb_gains = c_new / c_base
        luma = 0.2126 * wb_gains[0] + 0.7152 * wb_gains[1] + 0.0722 * wb_gains[2]
        wb_gains = wb_gains / luma
        x = x * wb_gains[None, None, :]
    x = x * float(gain)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


@torch.no_grad()
def eval_single(extractor, actor, state8: np.ndarray, top_u8: np.ndarray, wrist_u8: np.ndarray, jaw_meas: float = 0.0) -> dict:
    st = state8.copy().astype(np.float32)
    st[7] = float(jaw_meas)
    a_bc, feat = extractor.forward_numpy(st, top_u8, wrist_u8)
    res16, _, _ = actor.act(feat, deterministic=True)
    out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))[0].cpu().numpy()
    dg = float(res16[0, 7].item())
    w_gate = float(max(0.0, min(1.0, (0.18 - float(jaw_meas)) / 0.10)))
    jaw_mult = 1.0 + w_gate * max(-1.0, min(0.0, dg))
    a_bc_jaw = float(a_bc[0, :, 7].mean().item())
    pred_jaw_mean = float(out[:, 7].mean())
    pred_jaw_max = float(out[:, 7].max())
    return {
        "jaw_meas": round(float(jaw_meas), 4),
        "w_gate": round(w_gate, 4),
        "a_bc_jaw_mean": round(a_bc_jaw, 4),
        "dg_jaw": round(dg, 4),
        "jaw_mult": round(jaw_mult, 4),
        "pred_jaw_mean": round(pred_jaw_mean, 4),
        "pred_jaw_max": round(pred_jaw_max, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-frames", type=Path, default=AUDIT_DIR / "static_q_grasp_frames.npz")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "gate_b_invariance_and_hysteresis.json")
    args = ap.parse_args()

    sim_npz = np.load(args.sim_frames)
    emp_st = sim_npz["empty_table_state"]
    emp_top = sim_npz["empty_table_top_cam"]
    emp_wrist = sim_npz["empty_table_gripper_cam"]
    pres_st = sim_npz["cube_present_state"]
    pres_top = sim_npz["cube_present_top_cam"]
    pres_wrist = sim_npz["cube_present_gripper_cam"]

    gains = [0.80, 0.90, 1.00, 1.10, 1.20]
    wb_deltas = [-400.0, -200.0, 0.0, +200.0, +400.0]
    joint_corners = [(g, d) for g in (0.80, 1.20) for d in (-400.0, +400.0)]
    jaw_grid = [0.00, 0.05, 0.08, 0.10, 0.15, 0.18, 0.20]

    checkpoints = {
        "v5-s43-final": UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt",
        "v4-s42-final": UNIFIED_DIR / "runs/unified-v4-s42/final_actor.pt",
    }

    report = {
        "base_wb_kelvin": 3200.0,
        "exposure_gains": gains,
        "wb_deltas_k": wb_deltas,
        "jaw_meas_grid": jaw_grid,
        "models": {},
    }

    for name, ckpt in checkpoints.items():
        print(f"\n=== Audit 3: Adversarial Gate (b) Invariance & Hysteresis ({name}) ===", flush=True)
        extractor, actor, _ = load_unified_actor(ckpt, device="cuda")

        # (a1) Exposure gain sweep on empty_table (+ cube_present positive control)
        exp_emp, exp_pres = [], []
        for g in gains:
            r_e = eval_single(extractor, actor, emp_st, apply_photometric_perturbation(emp_top, gain=g), apply_photometric_perturbation(emp_wrist, gain=g), 0.0)
            r_e["gain"] = g
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            exp_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_photometric_perturbation(pres_top, gain=g), apply_photometric_perturbation(pres_wrist, gain=g), 0.0)
            r_p["gain"] = g
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            exp_pres.append(r_p)

        # (a2) White-balance Kelvin sweep on empty_table (+ cube_present positive control)
        wb_emp, wb_pres = [], []
        for dk in wb_deltas:
            r_e = eval_single(extractor, actor, emp_st, apply_photometric_perturbation(emp_top, wb_delta_k=dk), apply_photometric_perturbation(emp_wrist, wb_delta_k=dk), 0.0)
            r_e["wb_delta_k"] = dk
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            wb_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_photometric_perturbation(pres_top, wb_delta_k=dk), apply_photometric_perturbation(pres_wrist, wb_delta_k=dk), 0.0)
            r_p["wb_delta_k"] = dk
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            wb_pres.append(r_p)

        # (a3) Joint worst-case corners (±20% gain x ±400 K WB)
        corner_emp, corner_pres = [], []
        for g, dk in joint_corners:
            r_e = eval_single(extractor, actor, emp_st, apply_photometric_perturbation(emp_top, gain=g, wb_delta_k=dk), apply_photometric_perturbation(emp_wrist, gain=g, wb_delta_k=dk), 0.0)
            r_e["gain"], r_e["wb_delta_k"] = g, dk
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            corner_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_photometric_perturbation(pres_top, gain=g, wb_delta_k=dk), apply_photometric_perturbation(pres_wrist, gain=g, wb_delta_k=dk), 0.0)
            r_p["gain"], r_p["wb_delta_k"] = g, dk
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            corner_pres.append(r_p)

        # (b) jaw_meas hysteresis / grasp-scope latch curve on empty_table
        jaw_curve = []
        for jm in jaw_grid:
            r = eval_single(extractor, actor, emp_st, emp_top, emp_wrist, jaw_meas=jm)
            r["pass_lt_005"] = bool(r["pred_jaw_mean"] < 0.05)
            jaw_curve.append(r)

        max_emp_photometric = max(
            max(x["pred_jaw_mean"] for x in exp_emp),
            max(x["pred_jaw_mean"] for x in wb_emp),
            max(x["pred_jaw_mean"] for x in corner_emp),
        )
        min_pres_photometric = min(
            min(x["pred_jaw_mean"] for x in exp_pres),
            min(x["pred_jaw_mean"] for x in wb_pres),
            min(x["pred_jaw_mean"] for x in corner_pres),
        )

        report["models"][name] = {
            "exposure_sweep_empty": exp_emp,
            "exposure_sweep_cube_present": exp_pres,
            "wb_sweep_empty": wb_emp,
            "wb_sweep_cube_present": wb_pres,
            "joint_corners_empty": corner_emp,
            "joint_corners_cube_present": corner_pres,
            "photometric_empty_max_pred_jaw": round(max_emp_photometric, 4),
            "photometric_empty_all_pass_lt_005": bool(max_emp_photometric < 0.05),
            "photometric_cube_present_min_pred_jaw": round(min_pres_photometric, 4),
            "photometric_cube_present_all_pass_ge_020": bool(min_pres_photometric >= 0.20),
            "jaw_meas_latch_curve_empty": jaw_curve,
        }
        print(
            f"  [{name}] photometric empty max={max_emp_photometric:.4f} (PASS<0.05={max_emp_photometric < 0.05}) | "
            f"cube_present min={min_pres_photometric:.4f} (PASS>=0.20={min_pres_photometric >= 0.20})",
            flush=True,
        )
        for r in jaw_curve:
            print(
                f"    jaw_meas={r['jaw_meas']:.2f} | w_gate={r['w_gate']:.2f} | dg={r['dg_jaw']:+.4f} | "
                f"mult={r['jaw_mult']:.4f} | pred_jaw={r['pred_jaw_mean']:.4f}",
                flush=True,
            )
        del extractor, actor
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote Gate (b) invariance & hysteresis audit -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
