"""Audit 3a (v2): Sensor-linear Gate (b) photometric invariance (inverse-sRGB -> gain /
Planckian-Bradford WB -> sRGB) & static jaw_meas hysteresis curve with predicted self-latching
bifurcation threshold.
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
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from audit_v2_common import V4_S42_FINAL, V5_S43_FINAL, build_sha256_manifest

# Standard IEC 61966-2-1 sRGB <-> CIE XYZ (D65) matrices
M_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

M_XYZ_TO_SRGB = np.linalg.inv(M_SRGB_TO_XYZ)

# Bradford chromatic adaptation cone-response matrix
M_BRADFORD = np.array([
    [+0.8951000, +0.2664000, -0.1614000],
    [-0.7502000, +1.7135000, +0.0367000],
    [+0.0389000, -0.0685000, +1.0296000],
], dtype=np.float64)
M_BRADFORD_INV = np.linalg.inv(M_BRADFORD)


def srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    c = u8.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def planckian_xy(temp_k: float) -> tuple[float, float]:
    """Kang et al. (2002) CIE 1931 Planckian locus chromaticity (1667 K <= T <= 25000 K)."""
    t = float(temp_k)
    if t <= 4000.0:
        x = -0.2661239e9 / (t ** 3) - 0.2343589e6 / (t ** 2) + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / (t ** 3) + 2.1070379e6 / (t ** 2) + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * (x ** 3) - 1.34811020 * (x ** 2) + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * (x ** 3) - 1.37418593 * (x ** 2) + 2.09137015 * x - 0.16748867
    else:
        y = +3.0817580 * (x ** 3) - 5.87338670 * (x ** 2) + 3.75112997 * x - 0.37001483
    return x, y


def planckian_xyz(temp_k: float) -> np.ndarray:
    x, y = planckian_xy(temp_k)
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def bradford_wb_matrix_linrgb(base_k: float, target_k: float) -> np.ndarray:
    """Linear-sRGB 3x3 matrix for Bradford chromatic adaptation from base_k to target_k."""
    if abs(target_k - base_k) < 1e-9:
        return np.eye(3, dtype=np.float64)
    xyz_src = planckian_xyz(base_k)
    xyz_dst = planckian_xyz(target_k)
    lms_src = M_BRADFORD @ xyz_src
    lms_dst = M_BRADFORD @ xyz_dst
    m_xyz = M_BRADFORD_INV @ np.diag(lms_dst / lms_src) @ M_BRADFORD
    return M_XYZ_TO_SRGB @ m_xyz @ M_SRGB_TO_XYZ


def apply_linear_photometric(img_u8: np.ndarray, gain: float = 1.0, wb_delta_k: float = 0.0, base_k: float = 3200.0) -> np.ndarray:
    """Sensor-linear photometric transform: inverse-sRGB -> Bradford Planckian WB + gain -> sRGB."""
    lin = srgb_to_linear(img_u8)
    if abs(wb_delta_k) > 1e-9:
        m = bradford_wb_matrix_linrgb(base_k, base_k + wb_delta_k)
        lin = np.einsum("hwc,dc->hwd", lin, m)
    lin = lin * float(gain)
    return linear_to_srgb(lin)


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
        "pred_minus_meas": round(pred_jaw_mean - float(jaw_meas), 4),
    }


def solve_bifurcation_threshold(a_bc_jaw: float, dg_jaw: float) -> float | None:
    """Solve j* in (0.08, 0.18) where a_bc_jaw * (1 + ((0.18 - j*)/0.10) * clamp(dg_jaw, -1, 0)) = j*."""
    d = max(-1.0, min(0.0, float(dg_jaw)))
    if a_bc_jaw <= 0.08 or d >= 0.0:
        return None
    # a * (1 + 1.8*d - 10*d*j) = j  =>  j * (1 + 10*a*d) = a * (1 + 1.8*d)
    denom = 1.0 + 10.0 * a_bc_jaw * d
    if abs(denom) < 1e-9:
        return None
    j_star = a_bc_jaw * (1.0 + 1.8 * d) / denom
    return round(float(j_star), 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-frames", type=Path, default=AUDIT_DIR / "static_q_grasp_frames.npz")
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "v2_gate_b_linear_photometric.json")
    args = ap.parse_args()

    sim_npz = np.load(args.sim_frames)
    emp_st = sim_npz["empty_table_state"]
    emp_top = sim_npz["empty_table_top_cam"]
    emp_wrist = sim_npz["empty_table_gripper_cam"]
    pres_st = sim_npz["cube_present_state"]
    pres_top = sim_npz["cube_present_top_cam"]
    pres_wrist = sim_npz["cube_present_gripper_cam"]

    # Identity round-trip self-check
    id_diff = int(np.abs(apply_linear_photometric(emp_wrist, 1.0, 0.0).astype(np.int16) - emp_wrist.astype(np.int16)).max())
    assert id_diff == 0, f"Linear sRGB identity round-trip failed: max_diff={id_diff}"

    gains = [0.80, 0.90, 1.00, 1.10, 1.20]
    wb_deltas = [-400.0, -200.0, 0.0, +200.0, +400.0]
    joint_corners = [(g, d) for g in (0.80, 1.20) for d in (-400.0, +400.0)]
    jaw_grid = [0.00, 0.05, 0.08, 0.10, 0.15, 0.18, 0.20]

    checkpoints = {
        "v5-s43-final": V5_S43_FINAL,
        "v4-s42-final": V4_S42_FINAL,
    }

    report = {
        "sha256_manifest": build_sha256_manifest(),
        "photometric_model": "inverse-sRGB (IEC 61966-2-1) -> Kang-Planckian Bradford chromatic adaptation + linear gain -> sRGB",
        "identity_roundtrip_max_u8_diff": id_diff,
        "base_wb_kelvin": 3200.0,
        "exposure_gains": gains,
        "wb_deltas_k": wb_deltas,
        "jaw_meas_grid": jaw_grid,
        "models": {},
    }

    for name, ckpt in checkpoints.items():
        print(f"\n=== Audit 3a v2: Sensor-Linear Photometric & Jaw Hysteresis ({name}) ===", flush=True)
        extractor, actor, _ = load_unified_actor(ckpt, device="cuda")

        exp_emp, exp_pres = [], []
        for g in gains:
            r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, gain=g), apply_linear_photometric(emp_wrist, gain=g), 0.0)
            r_e["gain"] = g
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            exp_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, gain=g), apply_linear_photometric(pres_wrist, gain=g), 0.0)
            r_p["gain"] = g
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            exp_pres.append(r_p)

        wb_emp, wb_pres = [], []
        for dk in wb_deltas:
            r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, wb_delta_k=dk), apply_linear_photometric(emp_wrist, wb_delta_k=dk), 0.0)
            r_e["wb_delta_k"] = dk
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            wb_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, wb_delta_k=dk), apply_linear_photometric(pres_wrist, wb_delta_k=dk), 0.0)
            r_p["wb_delta_k"] = dk
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            wb_pres.append(r_p)

        corner_emp, corner_pres = [], []
        for g, dk in joint_corners:
            r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, gain=g, wb_delta_k=dk), apply_linear_photometric(emp_wrist, gain=g, wb_delta_k=dk), 0.0)
            r_e["gain"], r_e["wb_delta_k"] = g, dk
            r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
            corner_emp.append(r_e)

            r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, gain=g, wb_delta_k=dk), apply_linear_photometric(pres_wrist, gain=g, wb_delta_k=dk), 0.0)
            r_p["gain"], r_p["wb_delta_k"] = g, dk
            r_p["pass_ge_020"] = bool(r_p["pred_jaw_mean"] >= 0.20)
            corner_pres.append(r_p)

        jaw_curve = []
        for jm in jaw_grid:
            r = eval_single(extractor, actor, emp_st, emp_top, emp_wrist, jaw_meas=jm)
            r["pass_lt_005"] = bool(r["pred_jaw_mean"] < 0.05)
            jaw_curve.append(r)

        j_star = solve_bifurcation_threshold(jaw_curve[0]["a_bc_jaw_mean"], jaw_curve[0]["dg_jaw"])
        max_emp = max(
            max(x["pred_jaw_mean"] for x in exp_emp),
            max(x["pred_jaw_mean"] for x in wb_emp),
            max(x["pred_jaw_mean"] for x in corner_emp),
        )
        min_pres = min(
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
            "photometric_empty_max_pred_jaw": round(max_emp, 4),
            "photometric_empty_all_pass_lt_005": bool(max_emp < 0.05),
            "photometric_cube_present_min_pred_jaw": round(min_pres, 4),
            "photometric_cube_present_all_pass_ge_020": bool(min_pres >= 0.20),
            "jaw_meas_latch_curve_empty": jaw_curve,
            "predicted_bifurcation_jaw_star": j_star,
        }
        print(
            f"  [{name}] linear photometric empty max={max_emp:.4f} (PASS<0.05={max_emp < 0.05}) | "
            f"cube_present min={min_pres:.4f} (PASS>=0.20={min_pres >= 0.20}) | predicted j*={j_star}",
            flush=True,
        )
        del extractor, actor
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote Audit 3a v2 report -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
