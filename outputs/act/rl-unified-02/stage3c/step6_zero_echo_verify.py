"""Stage 3c Step 6: Zero-Echo Independent Verification Script.

Strictly offline. Zero hardware commands; 192.168.1.220 / 192.168.1.241 and port 502 untouched.
NO imports from step1..step5 or stage3c_model.py. Recomputes every reported number directly from
raw .npy / .npz / .pt files on disk and writes stage3c_sha256_manifest.json +
stage3c_independent_verification.json.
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
import torch.nn as nn

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from act_rl_unified import ARM_FEAT_DIM, REPLAN, FrozenACTExtractor, apply_residual_to_chunk
from analyze_shadow_audit import fk_batch_mm, fk_tcp_mm, load_pass_frames_and_states

STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
STAGE3B_CKPT = STAGE3B_DIR / "v5_s43_stage3b_actor.pt"
V5_FINAL_CKPT = UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt"
EXPECTED_S3B_PREFIX = "76a11daaaf3debfb"

FORBIDDEN_EVAL_TOKENS = (
    "p2_cube_absent",
    "p2_cube_present",
    "p1_wb3200_",
    "p3_cube_present",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_run_of_k(mask: np.ndarray, k: int = 3):
    m = np.asarray(mask, dtype=np.int32)
    if len(m) < k:
        return None
    hits = np.flatnonzero(np.convolve(m, np.ones(k, dtype=np.int32), mode="valid") == k)
    return int(hits[0]) if len(hits) else None


def first_true(mask: np.ndarray):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def independent_score_trace_20col(tr: np.ndarray) -> dict:
    assert tr.ndim == 2 and tr.shape[1] == 20, f"Bad trace shape {tr.shape}"
    geom_raw = (tr[:, 14] < tr[:, 15] + 0.001) & (tr[:, 16] <= tr[:, 18]) & (tr[:, 17] <= tr[:, 19])
    geom_mismatch = int(np.sum(geom_raw != (tr[:, 5] > 0.5)))
    geom_entry = first_true(geom_raw)
    close_req = first_run_of_k(tr[:, 1] >= 0.05, 3)
    finger_force = first_true(np.maximum(tr[:, 3], tr[:, 4]) > 0.2)
    lift_20mm = first_true(tr[:, 10] > tr[0, 10] + 0.020)
    settled_1s = first_run_of_k((tr[:, 6] > 0.5) & (tr[:, 7] < 0.01), 31) is not None
    close_after_entry = (geom_entry is not None) and (close_req is not None) and (close_req > geom_entry)
    force_before_lift = (finger_force is not None) and (lift_20mm is not None) and (finger_force < lift_20mm)

    # Mid-carry drop check
    z0 = float(tr[0, 10])
    mid_carry_drop = False
    if lift_20mm is not None:
        in_bowl = np.flatnonzero(tr[:, 6] > 0.5)
        t_end = int(in_bowl[0]) if len(in_bowl) > 0 else len(tr)
        if t_end > lift_20mm and float(tr[lift_20mm:t_end, 10].min()) < z0 + 0.010:
            mid_carry_drop = True

    return {
        "geom_flag_mismatch_ticks": geom_mismatch,
        "strict_pass": bool(settled_1s and close_after_entry and force_before_lift and geom_mismatch == 0),
        "mid_carry_drop": mid_carry_drop,
    }


def independent_forward_stage3c(ckpt_sd: dict, extractor: FrozenACTExtractor, st8: np.ndarray, top_u8: np.ndarray, wrist_u8: np.ndarray, jaw_meas: float, z_override_mm: float | None = None) -> float:
    """Zero-import standalone forward pass of Stage 3c actor directly from raw state_dict tensors."""
    device = extractor.device_str
    st = st8.astype(np.float32).copy()
    st[7] = float(jaw_meas)
    with torch.no_grad():
        a_bc, base_feat = extractor.forward_numpy(st, top_u8, wrist_u8)
        arm_feat = base_feat[:, :ARM_FEAT_DIM]
        wc = base_feat[:, 4 * 512 : 5 * 512]
        w_contrast = base_feat[:, ARM_FEAT_DIM : ARM_FEAT_DIM + 512]
        wb = wc - w_contrast
        cb1024 = torch.cat([wc, wb], dim=-1) / math.sqrt(1024.0)

        # Arm branch (exact LN -> Linear -> Tanh -> Linear -> Tanh -> Linear)
        x = torch.nn.functional.layer_norm(arm_feat, (ARM_FEAT_DIM,), ckpt_sd["arm_net.0.weight"], ckpt_sd["arm_net.0.bias"])
        x = torch.tanh(torch.nn.functional.linear(x, ckpt_sd["arm_net.1.weight"], ckpt_sd["arm_net.1.bias"]))
        x = torch.tanh(torch.nn.functional.linear(x, ckpt_sd["arm_net.3.weight"], ckpt_sd["arm_net.3.bias"]))
        arm14 = torch.nn.functional.linear(x, ckpt_sd["arm_head.weight"], ckpt_sd["arm_head.bias"])

        # Visual jaw branch
        h = torch.nn.functional.linear(cb1024, ckpt_sd["jaw_vis_net.0.weight"], ckpt_sd["jaw_vis_net.0.bias"])
        h = torch.tanh(torch.nn.functional.layer_norm(h, (h.shape[-1],), ckpt_sd["jaw_vis_net.1.weight"], ckpt_sd["jaw_vis_net.1.bias"]))
        l_vis = torch.nn.functional.linear(h, ckpt_sd["jaw_vis_head.weight"], ckpt_sd["jaw_vis_head.bias"]).squeeze(-1)

        # Analytical FK Z branch (NO jaw_meas)
        z_mm = float(z_override_mm) if z_override_mm is not None else float(fk_tcp_mm(st[:7])[2])
        slope = torch.exp(ckpt_sd["log_z_slope"].clamp(min=math.log(0.2), max=math.log(2.5)))
        l_z = slope * (ckpt_sd["z_thresh_mm"] - z_mm)
        jaw_logit = -torch.logaddexp(-l_vis, -l_z).unsqueeze(-1)

        raw16 = torch.cat([arm14[..., :7], jaw_logit, arm14[..., 7:], jaw_logit], dim=-1)
        res16 = ckpt_sd["residual_scale"] * torch.tanh(raw16)
        out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))
        return float(out[0, :, 7].mean().item()), out[0, :, 7].cpu().numpy()


def main():
    print("=== Stage 3c Zero-Echo Independent Verification ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Stage 3b immutability check
    s3b_sha = sha256_file(STAGE3B_CKPT)
    assert s3b_sha.startswith(EXPECTED_S3B_PREFIX), f"Stage 3b checkpoint modified! {s3b_sha}"
    print(f"  [1] Stage 3b untouched: SHA={s3b_sha[:16]}... PASS", flush=True)

    # 2. Train/eval disjointness & forbidden token audit
    tf_json = json.loads((STAGE3C_DIR / "stage3c_train_files.json").read_text(encoding="utf-8"))
    train_set = set(tf_json["files"])
    forbidden_hits = [f for f in train_set if any(tok in f for tok in FORBIDDEN_EVAL_TOKENS)]
    eval_files = set()
    for pdir in sorted(SHADOW_DIR.iterdir()):
        if pdir.is_dir() and any(tok in pdir.name for tok in FORBIDDEN_EVAL_TOKENS):
            for fp in pdir.rglob("*"):
                if fp.is_file():
                    eval_files.add(str(fp.relative_to(ROOT)).replace("\\", "/"))
    overlap = sorted(train_set & eval_files)
    assert len(forbidden_hits) == 0 and len(overlap) == 0, f"DATA LEAKAGE: forbidden={len(forbidden_hits)}, overlap={len(overlap)}"
    print(f"  [2] Train/Eval disjointness: {len(train_set)} train vs {len(eval_files)} eval -> 0 overlap, 0 forbidden PASS", flush=True)

    # 3. Exact 0.0 frozen arm weight diff vs v5-s43-final
    s3c_ckpt = torch.load(str(STAGE3C_CKPT), map_location=device, weights_only=False)
    v5_ckpt = torch.load(str(V5_FINAL_CKPT), map_location=device, weights_only=False)
    sd_s3c = s3c_ckpt["actor_state_dict"]
    sd_v5 = v5_ckpt["actor_state_dict"]
    max_frozen_diff = 0.0
    for k in sd_v5:
        if k.startswith("arm_net.") or k.startswith("arm_head.") or k in ("log_std", "residual_scale", "std0", "log_std0"):
            d = float((sd_s3c[k] - sd_v5[k]).abs().max().item())
            max_frozen_diff = max(max_frozen_diff, d)
    assert max_frozen_diff == 0.0, f"Frozen arm diff != 0.0: {max_frozen_diff}"
    print(f"  [3] Frozen arm/buffer max abs diff vs v5-s43-final = {max_frozen_diff} PASS", flush=True)

    # 4. Independent Gate (b) fixed recomputation from raw .npy
    sim_gates_json = json.loads((STAGE3C_DIR / "stage3c_sim_gates.json").read_text(encoding="utf-8"))
    gb_dir = STAGE3C_DIR / "sim_traces" / "gate_b"
    gb_recomp = {}
    for tag in ("nom", "dx+4cm", "dx-4cm", "dy+4cm", "dy-4cm"):
        arr = np.load(gb_dir / f"empty_cl100_{tag}_stage3c.npy")
        assert arr.shape == (100, 4), f"Bad gate_b shape {arr.shape}"
        max_cmd, max_meas, min_z = float(arr[:, 1].max()), float(arr[:, 2].max()), float(arr[:, 3].min())
        rep = sim_gates_json["gate_b_fixed"]["rollouts"][f"empty_{tag}"]
        assert abs(max_cmd - rep["max_jaw_cmd"]) < 1e-3 and abs(min_z - rep["min_tcp_z_mm"]) < 0.05
        ok = (min_z < 35.0) and (max_cmd < 0.05) and (max_meas < 0.05)
        gb_recomp[f"empty_{tag}"] = {"ticks": 100, "min_z_mm": round(min_z, 2), "max_cmd": round(max_cmd, 4), "max_meas": round(max_meas, 4), "pass": ok}
    arr_pc = np.load(gb_dir / "cube_cl100_posctrl_stage3c.npy")
    assert arr_pc.shape == (100, 4)
    pc_cmd, pc_meas = float(arr_pc[:, 1].max()), float(arr_pc[:, 2].max())
    gb_recomp["cube_posctrl"] = {"ticks": 100, "max_cmd": round(pc_cmd, 4), "max_meas": round(pc_meas, 4), "pass": bool(pc_cmd >= 0.30 and pc_meas >= 0.30)}
    gb_all_pass = all(v["pass"] for v in gb_recomp.values())
    print(f"  [4] Gate (b) raw .npy recomputation: all_pass={gb_all_pass} (worst empty cmd={max(gb_recomp[f'empty_{t}']['max_cmd'] for t in ('nom','dx+4cm','dx-4cm','dy+4cm','dy-4cm')):.4f}, posctrl={pc_cmd:.4f})", flush=True)

    # 5. Independent Gate (a) raw .npy + 120 Hz substep contact forensics + mid-carry drops
    ga_dir = STAGE3C_DIR / "sim_traces_paired" / "v5-s43-stage3c"
    ga_pass_count = 0
    ga_geom_mismatch = 0
    ga_mid_drops = 0
    ga_true_bilat = 0
    ga_spike_count = 0
    for grp, n_p in (("10heldout", 10), ("20fresh", 20)):
        for i in range(n_p):
            tr = np.load(ga_dir / grp / f"pose_{i:02d}.npy")
            sub = np.load(ga_dir / grp / f"pose_{i:02d}_substeps.npy")
            sc = independent_score_trace_20col(tr)
            ga_pass_count += int(sc["strict_pass"])
            ga_geom_mismatch += sc["geom_flag_mismatch_ticks"]
            ga_mid_drops += int(sc["mid_carry_drop"])

            norms = np.linalg.norm(sub, axis=-1)  # (T, 2, 4)
            fmax = np.maximum(norms[:, 0, :].max(axis=-1), norms[:, 1, :].max(axis=-1))
            spk = np.flatnonzero(fmax > 30.0)
            if len(spk) > 0:
                ga_spike_count += 1
                for t in spk:
                    for k in range(4):
                        vL, vR = sub[t, 0, k], sub[t, 1, k]
                        nL, nR = float(norms[t, 0, k]), float(norms[t, 1, k])
                        if nL >= 5.0 and nR >= 5.0:
                            fzL = abs(float(vL[2])) / nL
                            fzR = abs(float(vR[2])) / nR
                            cos3 = float(np.dot(vL, vR) / (nL * nR))
                            if fzL < 0.85 and fzR < 0.85 and cos3 < -0.3:
                                ga_true_bilat += 1
    assert ga_pass_count == sim_gates_json["gate_a_interleaved_paired"]["stage3c_pass"]
    ga_all_pass = bool(ga_pass_count >= 29 and ga_geom_mismatch == 0 and ga_true_bilat == 0 and ga_mid_drops == 0)
    print(f"  [5] Gate (a) raw .npy recomputation: {ga_pass_count}/30 pass | geom_mismatch={ga_geom_mismatch} | true_bilat={ga_true_bilat} | mid_drops={ga_mid_drops} -> {'PASS' if ga_all_pass else 'FAIL'}", flush=True)

    # 6. Independent Real P2 + CF Z-shortcut + Coupled p3_cube_present_v3 replay
    extractor = FrozenACTExtractor(s3c_ckpt["base_checkpoint"], masked_jaw=True, device=device)
    _, top_a, wr_a, q_a, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_absent")
    _, top_p, wr_p, q_p, _, _ = load_pass_frames_and_states(SHADOW_DIR / "p2_cube_present")
    st_a = np.append(q_a[0], 0.0).astype(np.float32)
    st_p = np.append(q_p[0], 0.0).astype(np.float32)

    p2_abs_val, _ = independent_forward_stage3c(sd_s3c, extractor, st_a, top_a[0], wr_a[0], 0.0)
    p2_pres_val, _ = independent_forward_stage3c(sd_s3c, extractor, st_p, top_p[0], wr_p[0], 0.0)
    cf_emp20, _ = independent_forward_stage3c(sd_s3c, extractor, st_a, top_a[0], wr_a[0], 0.0, z_override_mm=20.0)
    cf_cube65, _ = independent_forward_stage3c(sd_s3c, extractor, st_p, top_p[0], wr_p[0], 0.0, z_override_mm=65.0)
    cf_cube20, _ = independent_forward_stage3c(sd_s3c, extractor, st_p, top_p[0], wr_p[0], 0.0, z_override_mm=20.0)

    # Verify p3_cube_present_v3 timeline .npy exact parity (sample 35 evenly spaced ticks + full coupled 1x slew & exp)
    _, top_v3, wr_v3, q_v3, _, el_v3 = load_pass_frames_and_states(SHADOW_DIR / "p3_cube_present_v3")
    el_v3 = np.asarray(el_v3, dtype=np.float64)
    z_v3 = fk_batch_mm(q_v3)[:, 2]
    tl_saved = np.load(STAGE3C_DIR / "p3_cube_present_v3_timeline_stage3c.npy")
    max_tl_err = 0.0
    for idx in np.linspace(0, len(q_v3) - 1, 35, dtype=int):
        pred_v, _ = independent_forward_stage3c(sd_s3c, extractor, np.append(q_v3[idx], 0.0).astype(np.float32), top_v3[idx], wr_v3[idx], 0.0)
        max_tl_err = max(max_tl_err, abs(pred_v - float(tl_saved[idx, 6])))
    assert max_tl_err < 1e-4, f"Timeline parity error {max_tl_err}"

    # Independent coupled replay (1x/5x/10x, slew 0.457 & exp 0.515, updating both w_gate and state[7])
    coupled_recomp = []
    i_min_z = int(np.argmin(z_v3))
    t_rec_min_z = float(el_v3[i_min_z])
    dt = 1.0 / 30.0
    for mode in ("slew", "exp"):
        for spd in (1.0, 5.0, 10.0):
            n_ticks = int(math.floor((float(el_v3[-1]) / spd) / dt)) + 1
            jm = 0.0
            chunk = None
            max_j_gt45 = 0.0
            cross_z = None
            h_tot = 0
            h_ge30 = 0
            for k in range(n_ticks):
                t_rec = k * dt * spd
                fi = int(np.clip(np.searchsorted(el_v3, t_rec, side="right") - 1, 0, len(el_v3) - 1))
                zc = float(z_v3[fi])
                if k % REPLAN == 0:
                    _, chunk = independent_forward_stage3c(sd_s3c, extractor, np.append(q_v3[fi], jm).astype(np.float32), top_v3[fi], wr_v3[fi], jm)
                u = float(chunk[k % REPLAN])
                if t_rec <= t_rec_min_z:
                    if zc > 45.106:
                        max_j_gt45 = max(max_j_gt45, jm)
                    if cross_z is None and u >= 0.05:
                        cross_z = zc
                if zc < 22.0:
                    h_tot += 1
                    if u >= 0.30:
                        h_ge30 += 1
                if mode == "slew":
                    jm = float(np.clip(jm + max(-0.457 * dt, min(0.457 * dt, u - jm)), 0.0, 1.0))
                else:
                    jm = float(np.clip(jm + (1.0 - math.exp(-dt / 0.515)) * (u - jm), 0.0, 1.0))
            ok = (max_j_gt45 < 0.05) and (cross_z is not None and cross_z <= 45.106) and (h_tot > 0 and h_ge30 == h_tot)
            coupled_recomp.append({"mode": mode, "speed": spd, "max_j_gt45": round(max_j_gt45, 5), "cross_z_mm": round(cross_z, 3), "hold_pct": round(100.0 * h_ge30 / h_tot, 2), "pass": ok})
    real_recomp_pass = bool(
        p2_abs_val < 0.05 and p2_pres_val >= 0.30
        and cf_emp20 < 0.05 and cf_cube65 < 0.05 and cf_cube20 >= 0.30
        and all(c["pass"] for c in coupled_recomp)
    )
    print(f"  [6] Real & Coupled zero-echo recomputation: pass={real_recomp_pass} (P2_abs={p2_abs_val:.4f}, P2_pres={p2_pres_val:.4f}, tl_err={max_tl_err:.2e})", flush=True)

    # 7. Build 100% SHA-256 manifest of all Stage 3c artifacts + pinned inputs
    manifest_paths = [
        STAGE3C_CKPT,
        STAGE3B_CKPT,
        V5_FINAL_CKPT,
        STAGE3C_DIR / "stage3c_separability_probe.json",
        STAGE3C_DIR / "stage3c_train_summary_r1.json",
        STAGE3C_DIR / "stage3c_train_summary.json",
        STAGE3C_DIR / "stage3c_train_files.json",
        STAGE3C_DIR / "stage3c_real_and_coupled.json",
        STAGE3C_DIR / "stage3c_sim_gates.json",
        STAGE3C_DIR / "p3_cube_present_v3_timeline_stage3c.npy",
    ]
    manifest_paths.extend(sorted((STAGE3C_DIR / "harvest_r0").glob("*.npz")))
    manifest_paths.extend(sorted((STAGE3C_DIR / "harvest_r1").glob("*.npz")))
    manifest_paths.extend(sorted(gb_dir.glob("*.npy")))
    manifest_paths.extend(sorted((STAGE3C_DIR / "sim_traces_paired" / "v5-s43-stage3c").rglob("*.npy")))

    manifest_entries = []
    for p in manifest_paths:
        assert p.exists(), f"Missing manifest file: {p}"
        manifest_entries.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    man_path = STAGE3C_DIR / "stage3c_sha256_manifest.json"
    man_path.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "n_files": len(manifest_entries), "files": manifest_entries}, indent=2), encoding="utf-8")

    # Verify 100% of manifest entries right back from disk
    man_loaded = json.loads(man_path.read_text(encoding="utf-8"))
    matched = sum(1 for e in man_loaded["files"] if sha256_file(ROOT / e["path"]) == e["sha256"])
    assert matched == len(man_loaded["files"])

    all_passed = bool(gb_all_pass and ga_all_pass and real_recomp_pass and max_frozen_diff == 0.0 and len(overlap) == 0)
    ver = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_integrity_passed": True,
        "all_stage3c_gates_passed": all_passed,
        "stage3b_untouched_sha256": s3b_sha,
        "manifest_verified": f"{matched}/{len(man_loaded['files'])}",
        "train_files_count": len(train_set),
        "heldout_eval_files_count": len(eval_files),
        "train_eval_overlap_count": len(overlap),
        "forbidden_token_hits": len(forbidden_hits),
        "max_frozen_arm_weight_diff": max_frozen_diff,
        "gate_b_recomputed": gb_recomp,
        "gate_a_recomputed": {
            "strict_pass": ga_pass_count,
            "n_poses": 30,
            "geom_flag_mismatch_ticks": ga_geom_mismatch,
            "gt30n_spike_trials": ga_spike_count,
            "true_bilateral_clamping_spikes": ga_true_bilat,
            "mid_carry_cube_drops": ga_mid_drops,
            "pass": ga_all_pass,
        },
        "real_and_coupled_recomputed": {
            "p2_cube_absent": round(p2_abs_val, 5),
            "p2_cube_present": round(p2_pres_val, 5),
            "cf_empty_at_z20": round(cf_emp20, 5),
            "cf_cube_at_z65": round(cf_cube65, 5),
            "cf_cube_at_z20": round(cf_cube20, 5),
            "p3v3_timeline_max_abs_err": max_tl_err,
            "coupled_runs": coupled_recomp,
            "pass": real_recomp_pass,
        },
    }
    out_p = STAGE3C_DIR / "stage3c_independent_verification.json"
    out_p.write_text(json.dumps(ver, indent=2), encoding="utf-8")
    print(f"\n=== ZERO-ECHO VERIFICATION COMPLETE: all_stage3c_gates_passed={all_passed} ({matched}/{len(man_loaded['files'])} SHA-256) ===", flush=True)
    if not all_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
