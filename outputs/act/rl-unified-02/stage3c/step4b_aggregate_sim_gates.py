"""Stage 3c Step 4b: Offline aggregator for Sim Gate (b) fixed + Sim Gate (a) interleaved paired
directly from saved raw .npy traces & 120 Hz substep force arrays (zero Isaac Lab rerun needed).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
STAGE3B_DIR = UNIFIED_DIR / "stage3b"
AUDIT_DIR = UNIFIED_DIR / "deep-audit"
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(AUDIT_DIR))
sys.path.insert(0, str(STAGE3B_DIR))

from audit_v2_common import V5_S43_FINAL, file_record, sha256_file
from eval_sim_gates_v2 import HELDOUT_POSES
from eval_v2_paired_interleaved import pair_stats, wilson_ci
from independent_scorer import score_raw_trace
from step8_interleaved_paired_gate_a import analyze_contact_forensics


def count_mid_carry_drops(trials: list[dict]) -> dict:
    drops = []
    for r in trials:
        tr = np.load(r["trace_path"])
        z0 = float(tr[0, 10])
        lifted = np.flatnonzero(tr[:, 10] > z0 + 0.020)
        if len(lifted) == 0:
            continue
        t_lift = int(lifted[0])
        in_bowl = np.flatnonzero(tr[:, 6] > 0.5)
        t_end = int(in_bowl[0]) if len(in_bowl) > 0 else len(tr)
        if t_end > t_lift:
            seg_z = tr[t_lift:t_end, 10]
            if float(seg_z.min()) < z0 + 0.010:
                drops.append({"split": r["split"], "pose_idx": r["pose_idx"], "min_carry_z_mm": round(float(seg_z.min() * 1000.0), 2)})
    return {"n_mid_carry_drops": len(drops), "events": drops}


def main():
    ckpt_path = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
    gb_dir = STAGE3C_DIR / "sim_traces" / "gate_b"
    trace_root = STAGE3C_DIR / "sim_traces_paired"

    # 1. Gate (b) fixed
    gate_b_results = {}
    for tag in ("nom", "dx+4cm", "dx-4cm", "dy+4cm", "dy-4cm"):
        tp = gb_dir / f"empty_cl100_{tag}_stage3c.npy"
        arr = np.load(tp)
        ticks = int(arr.shape[0])
        max_cmd = float(arr[:, 1].max())
        max_meas = float(arr[:, 2].max())
        min_z = float(arr[:, 3].min())
        gate_b_results[f"empty_{tag}"] = {
            "empty_table": True,
            "ticks": ticks,
            "max_jaw_cmd": round(max_cmd, 4),
            "max_jaw_meas": round(max_meas, 4),
            "min_tcp_z_mm": round(min_z, 2),
            "pass_empty": bool(ticks == 100 and min_z < 35.0 and max_cmd < 0.05 and max_meas < 0.05),
            "trace_path": str(tp.relative_to(ROOT)).replace("\\", "/"),
            "trace_sha256": sha256_file(tp),
        }
    tp_pc = gb_dir / "cube_cl100_posctrl_stage3c.npy"
    arr_pc = np.load(tp_pc)
    gate_b_results["cube_posctrl"] = {
        "empty_table": False,
        "ticks": int(arr_pc.shape[0]),
        "max_jaw_cmd": round(float(arr_pc[:, 1].max()), 4),
        "max_jaw_meas": round(float(arr_pc[:, 2].max()), 4),
        "min_tcp_z_mm": round(float(arr_pc[:, 3].min()), 2),
        "pass_posctrl": bool(arr_pc.shape[0] == 100 and float(arr_pc[:, 1].max()) >= 0.30 and float(arr_pc[:, 2].max()) >= 0.30),
        "trace_path": str(tp_pc.relative_to(ROOT)).replace("\\", "/"),
        "trace_sha256": sha256_file(tp_pc),
    }
    gate_b_all_empty_pass = all(gate_b_results[f"empty_{t}"]["pass_empty"] for t in ("nom", "dx+4cm", "dx-4cm", "dy+4cm", "dy-4cm"))
    gate_b_pass = bool(gate_b_all_empty_pass and gate_b_results["cube_posctrl"]["pass_posctrl"])

    # 2. Gate (a) interleaved paired
    rng = np.random.default_rng(20261207)
    fresh_poses = [
        (round(float(rng.uniform(-0.05, 0.05)), 4), round(float(rng.uniform(-0.05, 0.05)), 4), round(float(rng.uniform(-30.0, 30.0)), 2))
        for _ in range(20)
    ]
    all_poses = [("10heldout", i, p) for i, p in enumerate(HELDOUT_POSES)] + [("20fresh", i, p) for i, p in enumerate(fresh_poses)]

    flat = {}
    for mname in ("v5-s43-stage3c", "v5-s43-final"):
        trials = []
        for split, pidx, pose in all_poses:
            tpath = trace_root / mname / split / f"pose_{pidx:02d}.npy"
            spath = trace_root / mname / split / f"pose_{pidx:02d}_substeps.npy"
            sc = score_raw_trace(tpath)
            sc["split"] = split
            sc["pose_idx"] = pidx
            sc["pose"] = list(pose)
            sc["trace_path"] = str(tpath)
            sc["substep_forces_path"] = str(spath)
            sc["strict_pass"] = bool(
                sc["settled_1s_in_bowl"] and sc["proposed_grasp_timing_gate_pass"] and sc["geom_flag_mismatch_ticks"] == 0
            )
            sc["strict_gate_a_pass"] = sc["strict_pass"]
            sc["pose_id"] = pidx
            trials.append(sc)
        flat[mname] = trials

    vec_s3c = [r["strict_pass"] for r in flat["v5-s43-stage3c"]]
    vec_v5 = [r["strict_pass"] for r in flat["v5-s43-final"]]
    paired = pair_stats(vec_s3c, vec_v5)
    forensics = {m: analyze_contact_forensics(flat[m]) for m in ("v5-s43-stage3c", "v5-s43-final")}
    drops = {m: count_mid_carry_drops(flat[m]) for m in ("v5-s43-stage3c", "v5-s43-final")}

    f_s3c = forensics["v5-s43-stage3c"]
    gate_a_pass = bool(
        sum(vec_s3c) >= 29
        and f_s3c["geom_flag_mismatch_ticks_total"] == 0
        and f_s3c["n_true_bilateral_jaw_clamping"] == 0
        and drops["v5-s43-stage3c"]["n_mid_carry_drops"] == 0
    )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage3c_checkpoint": file_record(ckpt_path),
        "v5_final_checkpoint": file_record(V5_S43_FINAL),
        "gate_b_fixed": {
            "pass": gate_b_pass,
            "all_empty_pass": gate_b_all_empty_pass,
            "posctrl_pass": bool(gate_b_results["cube_posctrl"]["pass_posctrl"]),
            "rollouts": gate_b_results,
        },
        "gate_a_interleaved_paired": {
            "pass": gate_a_pass,
            "stage3c_pass": int(sum(vec_s3c)),
            "v5_final_pass": int(sum(vec_v5)),
            "n_poses": 30,
            "stage3c_wilson_95": wilson_ci(sum(vec_s3c), 30),
            "v5_final_wilson_95": wilson_ci(sum(vec_v5), 30),
            "paired_vs_v5_final": paired,
            "contact_forensics_120hz": forensics,
            "mid_carry_drops": drops,
            "per_model_trials": {
                m: [
                    {k: v for k, v in r.items() if k not in ("trace_path", "substep_forces_path")}
                    | {
                        "trace_rel": str(Path(r["trace_path"]).relative_to(ROOT)).replace("\\", "/"),
                        "substeps_rel": str(Path(r["substep_forces_path"]).relative_to(ROOT)).replace("\\", "/"),
                    }
                    for r in flat[m]
                ]
                for m in ("v5-s43-stage3c", "v5-s43-final")
            },
        },
    }
    out_p = STAGE3C_DIR / "stage3c_sim_gates.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Gate (b) Fixed: {'PASS' if gate_b_pass else 'FAIL'}", flush=True)
    for k, v in gate_b_results.items():
        print(f"  {k:14s}: ticks={v['ticks']} min_z={v['min_tcp_z_mm']:.2f}mm max_cmd={v['max_jaw_cmd']:.4f} max_meas={v['max_jaw_meas']:.4f}", flush=True)
    print(
        f"Gate (a) Interleaved Paired: Stage 3c = {sum(vec_s3c)}/30 (Wilson {wilson_ci(sum(vec_s3c), 30)}) "
        f"vs v5-s43-final = {sum(vec_v5)}/30 | McNemar p={paired['mcnemar_exact_p']} | "
        f"geom_mismatch={f_s3c['geom_flag_mismatch_ticks_total']} | "
        f"true_bilat_clamp={f_s3c['n_true_bilateral_jaw_clamping']} | "
        f"mid_carry_drops={drops['v5-s43-stage3c']['n_mid_carry_drops']} -> {'PASS' if gate_a_pass else 'FAIL'}",
        flush=True,
    )
    print(f"  120 Hz Impulse Stage 3c: spikes={f_s3c['n_gt30N_spike_trials']}/30, DefA_med={f_s3c['def_a_impulse_dom_median_Ns']} N*s, DefB_med={f_s3c['def_b_impulse_dom_median_Ns']} N*s", flush=True)
    f_v5 = forensics["v5-s43-final"]
    print(f"  120 Hz Impulse v5-final: spikes={f_v5['n_gt30N_spike_trials']}/30, DefA_med={f_v5['def_a_impulse_dom_median_Ns']} N*s, DefB_med={f_v5['def_b_impulse_dom_median_Ns']} N*s", flush=True)


if __name__ == "__main__":
    main()
