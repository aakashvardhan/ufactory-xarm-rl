"""Stage 3b Step 3: Real WB=3200 & Static-Sim Falsification Suite (Checks 1, 2, 3, 4).

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Evaluates v5-s43-stage3b alongside v5-s43-final on COMPLETELY HELD-OUT real WB=3200 probes:
  - Check 1: Pre-tanh 2x2 logit factorization (sim/real x center/border)
  - Check 2: Held-out WB=3200 controls (p2_cube_absent < 0.05, p2_cube_present & p3_cube_present* >= 0.30,
             p1_wb3200_* frozen-image null < 0.5 mm and non-degraded visual-servoing gain)
  - Check 3: Causal counterfactual on held-out real P2 (12 px feathered cube-ROI insert/remove crosses
             < 0.05 / >= 0.30; area-matched feathered sham-background swaps move pred_jaw by < 0.02)
  - Check 4: Sensor-linear photometric stress test (+/-20% linear gain x +/-400 K Planckian-Bradford WB)
             and jaw_meas bifurcation check on BOTH sim and held-out real P2 frames.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3B_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3B_DIR.parent
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from analyze_shadow_audit import load_pass_frames_and_states
from eval_cotrain_shadow import P1_WB3200, evaluate_mode
from eval_unified_shadow import UnifiedRLFlexPolicy
from audit_v2_common import V5_S43_FINAL, file_record
from audit_v2_roi_and_counterfactual import (
    blend_bbox,
    eval_frames_detailed,
    eval_jaw_from_contrast,
    find_area_matched_sham_bbox,
    project_pose_to_l4,
    spatial_masks_15x20,
    strip_private,
)
from audit_v2_gate_b_linear_photometric import (
    apply_linear_photometric,
    eval_single,
    solve_bifurcation_threshold,
)
from xarm_twin.act_data import ACT_CAMERA_OPTICS, IMAGE_SHAPE, act_camera_intrinsics
from xarm_twin.wrist_calibration import act_matrix

STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"


def run_photometric_and_bifurcation(
    extractor, actor, emp_st, emp_top, emp_wrist, pres_st, pres_top, pres_wrist, pres_thresh: float = 0.30
) -> dict:
    gains = [0.80, 0.90, 1.00, 1.10, 1.20]
    wb_deltas = [-400.0, -200.0, 0.0, +200.0, +400.0]
    joint_corners = [(g, d) for g in (0.80, 1.20) for d in (-400.0, +400.0)]
    jaw_grid = [0.00, 0.05, 0.08, 0.10, 0.15, 0.18, 0.20]

    exp_emp, exp_pres = [], []
    for g in gains:
        r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, gain=g), apply_linear_photometric(emp_wrist, gain=g), 0.0)
        r_e["gain"] = g
        r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
        exp_emp.append(r_e)

        r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, gain=g), apply_linear_photometric(pres_wrist, gain=g), 0.0)
        r_p["gain"] = g
        r_p["pass_ge_thresh"] = bool(r_p["pred_jaw_mean"] >= pres_thresh)
        exp_pres.append(r_p)

    wb_emp, wb_pres = [], []
    for dk in wb_deltas:
        r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, wb_delta_k=dk), apply_linear_photometric(emp_wrist, wb_delta_k=dk), 0.0)
        r_e["wb_delta_k"] = dk
        r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
        wb_emp.append(r_e)

        r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, wb_delta_k=dk), apply_linear_photometric(pres_wrist, wb_delta_k=dk), 0.0)
        r_p["wb_delta_k"] = dk
        r_p["pass_ge_thresh"] = bool(r_p["pred_jaw_mean"] >= pres_thresh)
        wb_pres.append(r_p)

    corner_emp, corner_pres = [], []
    for g, dk in joint_corners:
        r_e = eval_single(extractor, actor, emp_st, apply_linear_photometric(emp_top, gain=g, wb_delta_k=dk), apply_linear_photometric(emp_wrist, gain=g, wb_delta_k=dk), 0.0)
        r_e["gain"], r_e["wb_delta_k"] = g, dk
        r_e["pass_lt_005"] = bool(r_e["pred_jaw_mean"] < 0.05)
        corner_emp.append(r_e)

        r_p = eval_single(extractor, actor, pres_st, apply_linear_photometric(pres_top, gain=g, wb_delta_k=dk), apply_linear_photometric(pres_wrist, gain=g, wb_delta_k=dk), 0.0)
        r_p["gain"], r_p["wb_delta_k"] = g, dk
        r_p["pass_ge_thresh"] = bool(r_p["pred_jaw_mean"] >= pres_thresh)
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
    return {
        "exposure_sweep_empty": exp_emp,
        "exposure_sweep_cube_present": exp_pres,
        "wb_sweep_empty": wb_emp,
        "wb_sweep_cube_present": wb_pres,
        "joint_corners_empty": corner_emp,
        "joint_corners_cube_present": corner_pres,
        "photometric_empty_max_pred_jaw": round(max_emp, 4),
        "photometric_empty_all_pass_lt_005": bool(max_emp < 0.05),
        "photometric_cube_present_min_pred_jaw": round(min_pres, 4),
        "photometric_cube_present_all_pass_ge_thresh": bool(min_pres >= pres_thresh),
        "pres_thresh": pres_thresh,
        "jaw_meas_latch_curve_empty": jaw_curve,
        "predicted_bifurcation_jaw_star": j_star,
    }


def main():
    # Load static sim frames & kinematics
    sim_npz = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    sim_bundle = {k: sim_npz[k] for k in sim_npz.files}
    kin = json.loads((AUDIT_DIR / "static_q_grasp_kinematics.json").read_text(encoding="utf-8"))

    # Load all held-out WB=3200 passes (plus p3_cube_absent only for evaluate_mode compatibility, reported separately)
    all_passes = [
        *P1_WB3200.values(),
        "p2_cube_present",
        "p2_cube_absent",
        "p3_cube_present",
        "p3_cube_present_v2",
        "p3_cube_present_v3",
        "p3_cube_absent",
    ]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))

    # Compute P2 bboxes (exact 3D projected, empirical diff, and area-matched sham-background)
    K = act_matrix("gripper_cam")
    T_g_c = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], dtype=float)
    center_mask, border_mask = spatial_masks_15x20()
    cp = kin["cube_present"]
    static_proj, _ = project_pose_to_l4(
        np.asarray(cp["cube_center_in_gripper_m"], dtype=float),
        np.asarray(cp["cube_R_in_gripper"], dtype=float),
        np.asarray(cp["left_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(cp["right_finger_pad_in_gripper_m"], dtype=float),
        np.asarray(cp["tcp_in_gripper_m"], dtype=float),
        K, T_g_c, center_mask, border_mask,
    )
    bbox_exact = static_proj["projected_cube_bbox_uv"]

    _, top_pres_l, wrist_pres_l, q_pres, _, _ = pass_data["p2_cube_present"]
    _, top_abs_l, wrist_abs_l, q_abs, _, _ = pass_data["p2_cube_absent"]
    n_p2 = min(len(q_pres), len(q_abs))
    st_pres = np.column_stack([q_pres[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    st_abs = np.column_stack([q_abs[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    top_pres = np.stack(top_pres_l[:n_p2])
    top_abs = np.stack(top_abs_l[:n_p2])
    wrist_pres = np.stack(wrist_pres_l[:n_p2])
    wrist_abs = np.stack(wrist_abs_l[:n_p2])

    real_diff_map = np.abs(wrist_pres.mean(axis=0) - wrist_abs.mean(axis=0)).mean(axis=-1)
    ys_r, xs_r = np.where(real_diff_map > 25.0)
    bbox_real_emp = [int(xs_r.min()), int(ys_r.min()), int(xs_r.max()) + 1, int(ys_r.max()) + 1]
    sham_bbox_emp = find_area_matched_sham_bbox(real_diff_map, bbox_real_emp, bbox_real_emp)
    sham_bbox_exact = find_area_matched_sham_bbox(real_diff_map, bbox_exact, bbox_real_emp)

    models_to_eval = {
        "v5-s43-final": V5_S43_FINAL,
        "v5-s43-stage3b": STAGE3B_CKPT,
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_mode": "strictly_offline_zero_commands",
        "bboxes_uv": {
            "cube_exact_3d": bbox_exact,
            "cube_real_p2_emp": bbox_real_emp,
            "sham_bg_exact_area": sham_bbox_exact,
            "sham_bg_emp_area": sham_bbox_emp,
        },
        "models": {},
    }

    for name, ckpt in models_to_eval.items():
        print(f"\n==================== Evaluating {name} ====================", flush=True)
        pol = UnifiedRLFlexPolicy(ckpt)
        extractor, actor = pol.extractor, pol.actor

        # Check 2: Shadow eval (P1 WB=3200, P2 present/absent, P3_v3 present/absent) + P3 present & v2
        shadow_res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)

        p3_all_present = {}
        for p3name in ("p3_cube_present", "p3_cube_present_v2", "p3_cube_present_v3"):
            _, t_l, w_l, q_arr, _, _ = pass_data[p3name]
            chunks, _ = pol.predict(q_arr, t_l, w_l, jaw_val=0.0, domain_flag=None, batch_size=16)
            j_means = chunks[:, :, 7].mean(axis=-1)
            p3_all_present[p3name] = {
                "n_steps": int(len(q_arr)),
                "max_pred_jaw_chunk_mean": round(float(j_means.max()), 4),
                "p95_pred_jaw_chunk_mean": round(float(np.percentile(j_means, 95)), 4),
                "pass_max_ge_030": bool(float(j_means.max()) >= 0.30),
            }

        # Check 1 & Check 3: Pre-tanh 2x2 logit factorization + P2 feathered cube & sham swaps
        sim_pres = eval_frames_detailed(
            extractor, actor,
            sim_bundle["cube_present_state"][None, :],
            sim_bundle["cube_present_top_cam"][None, ...],
            sim_bundle["cube_present_gripper_cam"][None, ...],
        )
        sim_emp = eval_frames_detailed(
            extractor, actor,
            sim_bundle["empty_table_state"][None, :],
            sim_bundle["empty_table_top_cam"][None, ...],
            sim_bundle["empty_table_gripper_cam"][None, ...],
        )
        real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
        real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

        def run_swap_pair(bbox, feather_px: int):
            ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bbox, feather_px))
            rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bbox, feather_px))
            return {
                "bbox_uv": bbox,
                "feather_px": feather_px,
                "absent_with_present_roi": strip_private(ins),
                "present_with_absent_roi": strip_private(rem),
                "delta_pred_jaw_insert": round(ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"], 4),
                "delta_pred_jaw_remove": round(rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"], 4),
                "delta_dg_insert": round(ins["dg_jaw_mean"] - real_abs["dg_jaw_mean"], 4),
                "delta_dg_remove": round(rem["dg_jaw_mean"] - real_pres["dg_jaw_mean"], 4),
                "delta_logit_insert": round(ins["jaw_logit_mean"] - real_abs["jaw_logit_mean"], 4),
                "delta_logit_remove": round(rem["jaw_logit_mean"] - real_pres["jaw_logit_mean"], 4),
            }

        swaps = {
            "cube_emp_feathered_12px": run_swap_pair(bbox_real_emp, 12),
            "cube_exact_feathered_12px": run_swap_pair(bbox_exact, 12),
            "sham_bg_emp_area_feathered_12px": run_swap_pair(sham_bbox_emp, 12),
            "sham_bg_exact_area_feathered_12px": run_swap_pair(sham_bbox_exact, 12),
        }

        # Check 1: 2x2 pre-tanh logit factorization
        a_bc_ref = real_abs["a_bc_jaw_mean"]
        rc, rb = real_abs["_w_center"], real_abs["_w_border"]
        sc = np.repeat(sim_emp["_w_center"], n_p2, axis=0)
        sb = np.repeat(sim_emp["_w_border"], n_p2, axis=0)
        fac = {
            "real_center__real_border": eval_jaw_from_contrast(actor, rc - rb, a_bc_ref),
            "sim_center__real_border": eval_jaw_from_contrast(actor, sc - rb, a_bc_ref),
            "real_center__sim_border": eval_jaw_from_contrast(actor, rc - sb, a_bc_ref),
            "sim_center__sim_border": eval_jaw_from_contrast(actor, sc - sb, a_bc_ref),
        }
        L_rr = fac["real_center__real_border"]["jaw_logit_mean"]
        L_sr = fac["sim_center__real_border"]["jaw_logit_mean"]
        L_rs = fac["real_center__sim_border"]["jaw_logit_mean"]
        L_ss = fac["sim_center__sim_border"]["jaw_logit_mean"]
        fac["pre_tanh_logit_decomposition"] = {
            "total_gap_sim_minus_real": round(L_ss - L_rr, 4),
            "center_effect_at_real_border": round(L_sr - L_rr, 4),
            "border_effect_at_real_center": round(L_rs - L_rr, 4),
            "center_main_effect": round(0.5 * ((L_sr - L_rr) + (L_ss - L_rs)), 4),
            "border_main_effect": round(0.5 * ((L_rs - L_rr) + (L_ss - L_sr)), 4),
            "interaction_term": round((L_ss - L_sr) - (L_rs - L_rr), 4),
        }

        # Check 4: Sensor-linear photometric stress test & jaw_meas bifurcation on BOTH sim & held-out real P2 (mid frame idx=7)
        photo_sim = run_photometric_and_bifurcation(
            extractor, actor,
            sim_bundle["empty_table_state"], sim_bundle["empty_table_top_cam"], sim_bundle["empty_table_gripper_cam"],
            sim_bundle["cube_present_state"], sim_bundle["cube_present_top_cam"], sim_bundle["cube_present_gripper_cam"],
            pres_thresh=0.30,
        )
        mid = n_p2 // 2
        photo_real = run_photometric_and_bifurcation(
            extractor, actor,
            st_abs[mid], top_abs[mid], wrist_abs[mid],
            st_pres[mid], top_pres[mid], wrist_pres[mid],
            pres_thresh=0.30,
        )

        # Pass/fail summary for Checks 1-4
        c_ins = swaps["cube_emp_feathered_12px"]["absent_with_present_roi"]["pred_jaw_mean"]
        c_rem = swaps["cube_emp_feathered_12px"]["present_with_absent_roi"]["pred_jaw_mean"]
        sham_max_move = max(
            abs(swaps["sham_bg_emp_area_feathered_12px"]["delta_pred_jaw_insert"]),
            abs(swaps["sham_bg_emp_area_feathered_12px"]["delta_pred_jaw_remove"]),
            abs(swaps["sham_bg_exact_area_feathered_12px"]["delta_pred_jaw_insert"]),
            abs(swaps["sham_bg_exact_area_feathered_12px"]["delta_pred_jaw_remove"]),
        )
        verdicts = {
            "check1_2x2_center_bias_removed": bool(abs(fac["pre_tanh_logit_decomposition"]["center_main_effect"]) < 1.0 and L_rr < -2.0),
            "check2_p2_absent_lt_005": bool(real_abs["pred_jaw_mean"] < 0.05),
            "check2_p2_present_ge_030": bool(real_pres["pred_jaw_mean"] >= 0.30),
            "check2_p3_present_all_ge_030": bool(all(v["pass_max_ge_030"] for v in p3_all_present.values())),
            "check2_p1_frozen_null_lt_05mm": bool(shadow_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"] < 0.5),
            "check3_feathered_cube_swap_clean_cross": bool(c_ins >= 0.30 and c_rem < 0.05),
            "check3_feathered_sham_move_lt_002": bool(sham_max_move < 0.02),
            "check4_sim_photometric_pass": bool(photo_sim["photometric_empty_all_pass_lt_005"] and photo_sim["photometric_cube_present_all_pass_ge_thresh"]),
            "check4_real_photometric_pass": bool(photo_real["photometric_empty_all_pass_lt_005"] and photo_real["photometric_cube_present_all_pass_ge_thresh"]),
        }

        report["models"][name] = {
            "checkpoint": file_record(ckpt),
            "check1_2x2_logit_factorization": fac,
            "check2_heldout_wb3200": {
                "p1_gain_t10": shadow_res["probe1"]["mean_directional_gain_t10"],
                "p1_sign_agreement": shadow_res["probe1"]["sign_agreement"],
                "p1_frozen_image_max_l2_mm": shadow_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"],
                "p2_cube_absent": strip_private(real_abs),
                "p2_cube_present": strip_private(real_pres),
                "p3_cube_present_all": p3_all_present,
                "p3_cube_absent_train_ref_max": shadow_res["probe3"]["p3_cube_absent"]["max_pred_jaw_chunk_mean"],
            },
            "check3_p2_feathered_counterfactuals": swaps,
            "check3_sham_max_abs_pred_jaw_move": round(sham_max_move, 5),
            "check4_photometric_and_bifurcation_sim": photo_sim,
            "check4_photometric_and_bifurcation_real_p2": photo_real,
            "verdicts": verdicts,
        }

        print(f"  [Check 1] 2x2 logits: rr={L_rr:+.3f}, sr={L_sr:+.3f}, rs={L_rs:+.3f}, ss={L_ss:+.3f} | center_main={fac['pre_tanh_logit_decomposition']['center_main_effect']:+.3f}")
        print(f"  [Check 2] P2_abs={real_abs['pred_jaw_mean']:.4f}, P2_pres={real_pres['pred_jaw_mean']:.4f}, P3_pres={[v['max_pred_jaw_chunk_mean'] for v in p3_all_present.values()]}, P1_gain={shadow_res['probe1']['mean_directional_gain_t10']:+.4f} ({shadow_res['probe1']['sign_agreement']}), P1_null={shadow_res['image_swap_controls']['p1_frozen_image_max_l2_mm']:.4f}mm")
        print(f"  [Check 3] Feathered cube_emp: ins_jaw={c_ins:.4f}, rem_jaw={c_rem:.4f} | sham_max_move={sham_max_move:.5f}")
        print(f"  [Check 4] Sim photo: emp_max={photo_sim['photometric_empty_max_pred_jaw']:.4f}, pres_min={photo_sim['photometric_cube_present_min_pred_jaw']:.4f}, j*={photo_sim['predicted_bifurcation_jaw_star']}")
        print(f"  [Check 4] Real photo: emp_max={photo_real['photometric_empty_max_pred_jaw']:.4f}, pres_min={photo_real['photometric_cube_present_min_pred_jaw']:.4f}, j*={photo_real['predicted_bifurcation_jaw_star']}")
        print(f"  [Verdicts] {verdicts}", flush=True)

        del pol
        torch.cuda.empty_cache()

    out_path = STAGE3B_DIR / "stage3b_real_falsification.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Update SHA-256 manifest
    manifest_path = STAGE3B_DIR / "stage3b_sha256_manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        m.setdefault("outputs", {})["stage3b_real_falsification.json"] = file_record(out_path)
        manifest_path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote real falsification report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
