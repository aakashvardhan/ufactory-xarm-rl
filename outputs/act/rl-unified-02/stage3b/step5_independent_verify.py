"""Stage 3b Step 5: Independent Second Verification Script (Check 6).

Strictly offline. Zero hardware commands; 192.168.1.241 and port 502 untouched.
Does NOT import step1, step2, step3, or step4. Independently verifies from raw files on disk:
  1. SHA-256 manifest integrity (all primary inputs & outputs).
  2. Strict train/eval file disjointness (0 overlap between stage3b_train_files.json and held-out probes).
  3. Exact 0.0 frozen-weight diff between v5-s43-final and v5_s43_stage3b_actor.pt on arm_net, arm_head,
     log_std, buffers, and r18pt-30k base checkpoint.
  4. Independent recomputation of real-bench Checks 1-4 directly from raw .npy files and cross-check
     against stage3b_real_falsification.json.
  5. Independent recomputation of sim Check 5 (Gate b cl100 trace, 30-pose Gate a via independent_scorer.py,
     geom_flag_mismatch_ticks == 0, and Definition A >30 N contact impulse from raw 120 Hz substep arrays)
     and cross-check against stage3b_sim_nonregression.json.
"""
from __future__ import annotations

import hashlib
import json
import math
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
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(AUDIT_DIR))

from act_rl_unified import REPLAN, apply_residual_to_chunk, load_unified_actor
from analyze_shadow_audit import load_pass_frames_and_states
from eval_cotrain_shadow import P1_WB3200, evaluate_mode
from eval_unified_shadow import UnifiedRLFlexPolicy
from independent_scorer import score_raw_trace
from audit_v2_roi_and_counterfactual import blend_bbox, eval_frames_detailed, eval_jaw_from_contrast
from audit_v2_gate_b_linear_photometric import apply_linear_photometric, eval_single, solve_bifurcation_threshold

DT_SUB = 1.0 / 120.0
HELD_OUT_PROBES = [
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_entries(manifest: dict) -> tuple[int, list[str]]:
    checked = 0
    mismatches = []

    def walk(obj, prefix=""):
        nonlocal checked
        if isinstance(obj, dict):
            if "path" in obj and "sha256" in obj and obj.get("exists"):
                p = ROOT / obj["path"]
                checked += 1
                if not p.exists():
                    mismatches.append(f"MISSING: {obj['path']}")
                else:
                    actual = sha256_file(p)
                    if actual != obj["sha256"]:
                        mismatches.append(f"SHA_MISMATCH: {obj['path']} expected={obj['sha256'][:12]} actual={actual[:12]}")
            else:
                for k, v in obj.items():
                    walk(v, f"{prefix}.{k}")

    walk(manifest)
    return checked, mismatches


def main():
    print("=== Stage 3b Independent Second Verification (from Raw Files) ===", flush=True)

    # 1. SHA-256 manifest verification
    manifest = json.loads((STAGE3B_DIR / "stage3b_sha256_manifest.json").read_text(encoding="utf-8"))
    n_sha_checked, sha_mismatches = verify_manifest_entries(manifest)
    assert len(sha_mismatches) == 0, f"Manifest SHA-256 failures: {sha_mismatches}"
    print(f"[1/5] SHA-256 manifest: {n_sha_checked}/{n_sha_checked} files verified exact match.", flush=True)

    # 2. Train/eval file disjointness
    train_files_doc = json.loads((STAGE3B_DIR / "stage3b_train_files.json").read_text(encoding="utf-8"))
    train_set = {f.replace("\\", "/") for f in train_files_doc["files"]}
    eval_set = set()
    for pname in HELD_OUT_PROBES:
        for fp in (SHADOW_DIR / pname).rglob("*"):
            if fp.is_file():
                eval_set.add(str(fp.relative_to(ROOT)).replace("\\", "/"))
    overlap = sorted(train_set & eval_set)
    forbidden_hits = [
        f for f in train_set
        if any(tok in f for tok in ("p2_cube_absent", "p2_cube_present", "p1_wb3200_", "p3_cube_present"))
    ]
    assert len(overlap) == 0, f"TRAIN/EVAL OVERLAP DETECTED: {overlap[:5]}"
    assert len(forbidden_hits) == 0, f"FORBIDDEN EVAL TOKEN IN TRAIN FILES: {forbidden_hits[:5]}"
    print(
        f"[2/5] Train/eval disjointness: PASS (n_train={len(train_set)}, n_eval={len(eval_set)}, overlap=0, forbidden_hits=0).",
        flush=True,
    )

    # 3. 0.0 frozen-weight diff verification
    base_pt = UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt"
    s3b_pt = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
    c_base = torch.load(str(base_pt), map_location="cpu", weights_only=False)
    c_s3b = torch.load(str(s3b_pt), map_location="cpu", weights_only=False)
    assert c_base["base_checkpoint"] == c_s3b["base_checkpoint"], "base_checkpoint path mismatch!"

    frozen_diffs = {}
    changed_diffs = {}
    for k, v0 in c_base["actor_state_dict"].items():
        v1 = c_s3b["actor_state_dict"][k]
        d = float((v0.float() - v1.float()).abs().max().item())
        if k.startswith("jaw_head.") or k.startswith("jaw_net."):
            changed_diffs[k] = round(d, 6)
        else:
            frozen_diffs[k] = d
            assert d == 0.0, f"FROZEN PARAM CHANGED: {k} diff={d}"
    max_frozen_diff = max(frozen_diffs.values())
    assert max_frozen_diff == 0.0
    print(
        f"[3/5] Frozen-weight diff: PASS (arm_net + arm_head + log_std + buffers max_abs_diff = {max_frozen_diff}; "
        f"r18pt-30k base checkpoint identical & SHA-verified).",
        flush=True,
    )

    # 4. Independent recomputation of real-bench Checks 1-4 from raw .npy files
    real_rep = json.loads((STAGE3B_DIR / "stage3b_real_falsification.json").read_text(encoding="utf-8"))
    s3b_rep = real_rep["models"]["v5-s43-stage3b"]
    bboxes = real_rep["bboxes_uv"]

    pol = UnifiedRLFlexPolicy(s3b_pt)
    extractor, actor = pol.extractor, pol.actor

    sim_npz = np.load(AUDIT_DIR / "static_q_grasp_frames.npz")
    _, top_pres_l, wrist_pres_l, q_pres, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    _, top_abs_l, wrist_abs_l, q_abs, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    n_p2 = min(len(q_pres), len(q_abs))
    st_pres = np.column_stack([q_pres[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    st_abs = np.column_stack([q_abs[:n_p2], np.zeros(n_p2)]).astype(np.float32)
    top_pres, top_abs = np.stack(top_pres_l[:n_p2]), np.stack(top_abs_l[:n_p2])
    wrist_pres, wrist_abs = np.stack(wrist_pres_l[:n_p2]), np.stack(wrist_abs_l[:n_p2])

    sim_emp = eval_frames_detailed(
        extractor, actor,
        sim_npz["empty_table_state"][None, :],
        sim_npz["empty_table_top_cam"][None, ...],
        sim_npz["empty_table_gripper_cam"][None, ...],
    )
    real_pres = eval_frames_detailed(extractor, actor, st_pres, top_pres, wrist_pres)
    real_abs = eval_frames_detailed(extractor, actor, st_abs, top_abs, wrist_abs)

    # 2x2 logits
    rc, rb = real_abs["_w_center"], real_abs["_w_border"]
    sc = np.repeat(sim_emp["_w_center"], n_p2, axis=0)
    sb = np.repeat(sim_emp["_w_border"], n_p2, axis=0)
    a_bc_ref = real_abs["a_bc_jaw_mean"]
    L_rr = eval_jaw_from_contrast(actor, rc - rb, a_bc_ref)["jaw_logit_mean"]
    L_sr = eval_jaw_from_contrast(actor, sc - rb, a_bc_ref)["jaw_logit_mean"]
    L_rs = eval_jaw_from_contrast(actor, rc - sb, a_bc_ref)["jaw_logit_mean"]
    L_ss = eval_jaw_from_contrast(actor, sc - sb, a_bc_ref)["jaw_logit_mean"]
    c_main = round(0.5 * ((L_sr - L_rr) + (L_ss - L_rs)), 4)

    # Feathered swaps
    ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bboxes["cube_real_p2_emp"], 12))
    rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bboxes["cube_real_p2_emp"], 12))
    sham_ins = eval_frames_detailed(extractor, actor, st_abs, top_abs, blend_bbox(wrist_abs, wrist_pres, bboxes["sham_bg_emp_area"], 12))
    sham_rem = eval_frames_detailed(extractor, actor, st_pres, top_pres, blend_bbox(wrist_pres, wrist_abs, bboxes["sham_bg_emp_area"], 12))
    sham_move = max(abs(sham_ins["pred_jaw_mean"] - real_abs["pred_jaw_mean"]), abs(sham_rem["pred_jaw_mean"] - real_pres["pred_jaw_mean"]))

    # P3 present* & P1 WB=3200
    all_passes = [*P1_WB3200.values(), "p2_cube_present", "p2_cube_absent", "p3_cube_present_v3", "p3_cube_absent"]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))
    sh_res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)

    p3_maxes = {}
    for p3n in ("p3_cube_present", "p3_cube_present_v2", "p3_cube_present_v3"):
        _, tl, wl, qa, _, _ = load_pass_frames_and_states(SHADOW_DIR / p3n)
        ch, _ = pol.predict(qa, tl, wl, jaw_val=0.0, domain_flag=None, batch_size=16)
        p3_maxes[p3n] = round(float(ch[:, :, 7].mean(axis=-1).max()), 4)

    # Photometric worst corners on sim & real P2 mid frame
    mid = n_p2 // 2
    corners = [(g, d) for g in (0.80, 1.20) for d in (-400.0, +400.0)]
    sim_emp_corner_max = max(
        eval_single(
            extractor, actor, sim_npz["empty_table_state"],
            apply_linear_photometric(sim_npz["empty_table_top_cam"], gain=g, wb_delta_k=d),
            apply_linear_photometric(sim_npz["empty_table_gripper_cam"], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )
    real_emp_corner_max = max(
        eval_single(
            extractor, actor, st_abs[mid],
            apply_linear_photometric(top_abs[mid], gain=g, wb_delta_k=d),
            apply_linear_photometric(wrist_abs[mid], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )
    real_pres_corner_min = min(
        eval_single(
            extractor, actor, st_pres[mid],
            apply_linear_photometric(top_pres[mid], gain=g, wb_delta_k=d),
            apply_linear_photometric(wrist_pres[mid], gain=g, wb_delta_k=d), 0.0
        )["pred_jaw_mean"]
        for g, d in corners
    )

    # Cross-check against stage3b_real_falsification.json
    assert abs(real_abs["pred_jaw_mean"] - s3b_rep["check2_heldout_wb3200"]["p2_cube_absent"]["pred_jaw_mean"]) < 1e-4
    assert abs(real_pres["pred_jaw_mean"] - s3b_rep["check2_heldout_wb3200"]["p2_cube_present"]["pred_jaw_mean"]) < 1e-4
    assert abs(c_main - s3b_rep["check1_2x2_logit_factorization"]["pre_tanh_logit_decomposition"]["center_main_effect"]) < 1e-3
    assert real_abs["pred_jaw_mean"] < 0.05
    assert real_pres["pred_jaw_mean"] >= 0.30
    assert all(v >= 0.30 for v in p3_maxes.values())
    assert sh_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"] < 0.5
    assert ins["pred_jaw_mean"] >= 0.30 and rem["pred_jaw_mean"] < 0.05
    assert sham_move < 0.02
    assert sim_emp_corner_max < 0.05 and real_emp_corner_max < 0.05 and real_pres_corner_min >= 0.30

    print(
        f"[4/5] Real WB=3200 & photometric independent recomputation: ALL PASS "
        f"(P2_abs={real_abs['pred_jaw_mean']:.4f}, P2_pres={real_pres['pred_jaw_mean']:.4f}, "
        f"2x2_center_main={c_main:+.4f}, swap_ins={ins['pred_jaw_mean']:.4f}, swap_rem={rem['pred_jaw_mean']:.4f}, "
        f"sham_move={sham_move:.5f}, P1_null={sh_res['image_swap_controls']['p1_frozen_image_max_l2_mm']:.4f}mm).",
        flush=True,
    )
    del pol
    torch.cuda.empty_cache()

    # 5. Independent recomputation of sim Check 5 directly from raw sim_traces/*.npy
    sim_rep = json.loads((STAGE3B_DIR / "stage3b_sim_nonregression.json").read_text(encoding="utf-8"))
    cl_tr = np.load(STAGE3B_DIR / "sim_traces/gate_b/empty_table_100tick_cl.npy")
    cl_max = float(cl_tr[:, 1].max())
    assert abs(cl_max - sim_rep["strengthened_gate_b"]["closed_loop_100tick_empty"]["max_jaw_cmd"]) < 1e-3
    assert cl_max < 0.05

    h_pass, f_pass, geom_mm = 0, 0, 0
    imp_dom_list = []
    n_bilat = 0
    max_sub_parity_err = 0.0

    for split, n_poses in (("10heldout", 10), ("20fresh", 20)):
        for idx in range(n_poses):
            tr_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}.npy"
            sub_p = STAGE3B_DIR / "sim_traces" / split / f"pose-{idx:02d}_substep_forces.npy"
            assert tr_p.exists() and sub_p.exists(), f"Missing raw trace: {tr_p}"
            sc = score_raw_trace(tr_p)
            geom_mm += int(sc["geom_flag_mismatch_ticks"])
            both_before_lift = (
                sc.get("first_both_fingers_force_tick") is not None
                and sc.get("first_lift_20mm_tick") is not None
                and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
            )
            passed = bool(sc["close_follows_entry"] and both_before_lift and sc["settled_1s_in_bowl"] and sc["geom_flag_mismatch_ticks"] == 0)
            if split == "10heldout":
                h_pass += int(passed)
            else:
                f_pass += int(passed)

            tr = np.load(tr_p)
            sub_f = np.load(sub_p)
            sub_norms = np.linalg.norm(sub_f, axis=-1)
            err_L = float(np.abs(tr[:, 3] - sub_norms[:, 0, :].max(axis=-1)).max())
            err_R = float(np.abs(tr[:, 4] - sub_norms[:, 1, :].max(axis=-1)).max())
            max_sub_parity_err = max(max_sub_parity_err, err_L, err_R)

            f_max = np.maximum(tr[:, 3], tr[:, 4])
            spike_ticks = np.flatnonzero(f_max > 30.0)
            if len(spike_ticks) > 0:
                t_pk = int(spike_ticks[np.argmax(f_max[spike_ticks])])
                dom_idx = 1 if tr[t_pk, 4] >= tr[t_pk, 3] else 0
                j_dom = float(sub_norms[spike_ticks, dom_idx, :].sum() * DT_SUB)
                imp_dom_list.append(j_dom)
                if any(tr[t, 3] >= 5.0 and tr[t, 4] >= 5.0 for t in spike_ticks):
                    n_bilat += 1

    assert geom_mm == 0, f"geom_flag_mismatch_ticks != 0 ({geom_mm})"
    assert max_sub_parity_err < 1e-4, f"Substep vs trace force mismatch: {max_sub_parity_err}"
    assert h_pass == sim_rep["gate_a_summary"]["heldout_10_pass"]
    assert f_pass == sim_rep["gate_a_summary"]["fresh_20_pass"]
    med_imp = round(float(np.median(imp_dom_list)), 4) if imp_dom_list else 0.0
    max_imp = round(float(np.max(imp_dom_list)), 4) if imp_dom_list else 0.0
    assert abs(med_imp - sim_rep["def_a_gt30N_impulse"]["def_a_impulse_dom_median_Ns"]) < 1e-3

    print(
        f"[5/5] Sim Gate (a), (b) & Def A >30 N impulse independent recomputation: ALL PASS "
        f"(Gate a={h_pass}/10 + {f_pass}/20 = {h_pass+f_pass}/30, geom_mismatch={geom_mm}, "
        f"Gate b cl100_max={cl_max:.4f}, >30N spikes={len(imp_dom_list)}/30 bilat={n_bilat}, "
        f"Def A med={med_imp} N*s max={max_imp} N*s, substep_parity_err={max_sub_parity_err:.2e} N).",
        flush=True,
    )

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_checks_passed": True,
        "sha256_manifest_files_verified": int(n_sha_checked),
        "train_eval_disjointness": {
            "n_train_files": len(train_set),
            "n_eval_files": len(eval_set),
            "overlap_count": 0,
            "forbidden_hits": 0,
        },
        "frozen_weights_max_abs_diff": float(max_frozen_diff),
        "changed_jaw_weights_max_abs_diff": changed_diffs,
        "recomputed_real_metrics": {
            "2x2_logits": {"rr": L_rr, "sr": L_sr, "rs": L_rs, "ss": L_ss, "center_main": c_main},
            "p2_cube_absent": real_abs["pred_jaw_mean"],
            "p2_cube_present": real_pres["pred_jaw_mean"],
            "p3_cube_present_max": p3_maxes,
            "p1_gain_t10": sh_res["probe1"]["mean_directional_gain_t10"],
            "p1_sign_agreement": sh_res["probe1"]["sign_agreement"],
            "p1_frozen_null_mm": sh_res["image_swap_controls"]["p1_frozen_image_max_l2_mm"],
            "feathered_cube_insert_pred_jaw": ins["pred_jaw_mean"],
            "feathered_cube_remove_pred_jaw": rem["pred_jaw_mean"],
            "feathered_sham_max_move": round(sham_move, 5),
            "sim_photo_corners_empty_max": round(sim_emp_corner_max, 4),
            "real_photo_corners_empty_max": round(real_emp_corner_max, 4),
            "real_photo_corners_pres_min": round(real_pres_corner_min, 4),
        },
        "recomputed_sim_metrics": {
            "gate_b_cl100_max": round(cl_max, 4),
            "gate_a_heldout_10": int(h_pass),
            "gate_a_fresh_20": int(f_pass),
            "gate_a_combined_30": int(h_pass + f_pass),
            "geom_flag_mismatch_ticks": int(geom_mm),
            "gt30N_spike_trials": int(len(imp_dom_list)),
            "gt30N_bilateral_ge5N": int(n_bilat),
            "def_a_impulse_dom_median_Ns": med_imp,
            "def_a_impulse_dom_max_Ns": max_imp,
            "trace_vs_substep_max_err_N": round(max_sub_parity_err, 6),
        },
    }
    out_path = STAGE3B_DIR / "stage3b_independent_verification.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL INDEPENDENT VERIFICATION CHECKS PASSED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
