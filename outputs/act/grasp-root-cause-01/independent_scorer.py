"""Completely independent event scorer from raw trace.npy arrays (zero imports from sim.py or run_interventions.py).

Reconstructs all six required events + proposed grasp-timing gate vs original force-first criterion,
verifies agreement with runner results, and computes paired outcomes and perturbation-clustered CIs.
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"

# Raw trace.npy column schema (20 columns):
# 0:t_s, 1:jaw_cmd, 2:jaw_meas, 3:f_left_n, 4:f_right_n, 5:between_flag,
# 6:released_in_bowl, 7:cube_speed_mps, 8..10:cube_xyz, 11..13:tcp_xyz,
# 14:cube_across, 15:half_span, 16:cube_lateral, 17:cube_depth, 18:lateral_reach, 19:depth_reach


def first_run_of_k(mask: np.ndarray, k: int = 3):
    m = np.asarray(mask, dtype=np.int32)
    if len(m) < k:
        return None
    hits = np.flatnonzero(np.convolve(m, np.ones(k, dtype=np.int32), mode="valid") == k)
    return int(hits[0]) if len(hits) else None


def first_true(mask: np.ndarray):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def score_raw_trace(trace_path: Path):
    tr = np.load(trace_path)
    if tr.ndim != 2 or tr.shape[1] != 20:
        raise ValueError(f"Unexpected raw trace shape {tr.shape} in {trace_path}")

    # Reconstruct geometric entry independently from raw distances (columns 14..19)
    geom_raw = (
        (tr[:, 14] < tr[:, 15] + 0.001)
        & (tr[:, 16] <= tr[:, 18])
        & (tr[:, 17] <= tr[:, 19])
    )
    geom_flag_mismatch = int(np.sum(geom_raw != (tr[:, 5] > 0.5)))

    geom_entry = first_true(geom_raw)
    close_req = first_run_of_k(tr[:, 1] >= 0.05, 3)
    meas_travel = first_run_of_k(tr[:, 2] >= tr[0, 2] + 0.05, 3)
    finger_force = first_true(np.maximum(tr[:, 3], tr[:, 4]) > 0.2)
    both_fingers_force = first_true((tr[:, 3] > 0.2) & (tr[:, 4] > 0.2))
    lift_20mm = first_true(tr[:, 10] > tr[0, 10] + 0.020)
    settled_1s_start = first_run_of_k((tr[:, 6] > 0.5) & (tr[:, 7] < 0.01), 31)
    settled_1s = settled_1s_start is not None

    # Proposed grasp-timing gate: close request follows cube entry AND finger force registers before lift
    close_after_entry = (geom_entry is not None) and (close_req is not None) and (close_req > geom_entry)
    force_before_lift = (finger_force is not None) and (lift_20mm is not None) and (finger_force < lift_20mm)
    proposed_gate_pass = bool(close_after_entry and force_before_lift)

    # Original force-first criterion: no sustained measured jaw travel (+0.05 for 3 ticks) more than 1 tick before >0.2N force
    original_force_first_violation = bool(
        meas_travel is not None and (finger_force is None or meas_travel + 1 < finger_force)
    )
    original_force_first_pass = not original_force_first_violation

    return {
        "steps": int(len(tr)),
        "geom_flag_mismatch_ticks": geom_flag_mismatch,
        "geometric_entry_tick": geom_entry,
        "geometric_entry_s": None if geom_entry is None else round(geom_entry / 30.0, 3),
        "first_close_request_tick": close_req,
        "first_close_request_s": None if close_req is None else round(close_req / 30.0, 3),
        "first_measured_jaw_travel_tick": meas_travel,
        "first_measured_jaw_travel_s": None if meas_travel is None else round(meas_travel / 30.0, 3),
        "first_finger_force_tick": finger_force,
        "first_finger_force_s": None if finger_force is None else round(finger_force / 30.0, 3),
        "first_both_fingers_force_tick": both_fingers_force,
        "peak_force_n": round(float(np.maximum(tr[:, 3], tr[:, 4]).max()), 3),
        "first_lift_20mm_tick": lift_20mm,
        "first_lift_20mm_s": None if lift_20mm is None else round(lift_20mm / 30.0, 3),
        "max_cube_z_mm": round(float(tr[:, 10].max() * 1000.0), 2),
        "min_tcp_to_cube_mm": round(float(np.linalg.norm(tr[:, 11:14] - tr[:, 8:11], axis=1).min() * 1000.0), 2),
        "settled_1s_in_bowl": settled_1s,
        "close_follows_entry": close_after_entry,
        "force_before_lift": force_before_lift,
        "proposed_grasp_timing_gate_pass": proposed_gate_pass,
        "original_force_first_pass": original_force_first_pass,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def cluster_rate_ci(matrix_seeds_x_perts: np.ndarray):
    """Perturbation-clustered 95% CI across saved seeds, using perturbation IDs as the unit of comparison."""
    # matrix shape: (n_seeds, n_perts), binary 0/1
    per_pert = matrix_seeds_x_perts.mean(axis=0)  # cluster means over seeds
    n_clusters = len(per_pert)
    mean_rate = float(per_pert.mean())
    if np.all(per_pert == 0.0):
        # Exact binomial/cluster upper bound: 1 - 0.025^(1/M) for two-sided 95% (or Wilson on M clusters)
        upper = 1.0 - (0.025 ** (1.0 / n_clusters))
        return {"mean": 0.0, "n_clusters": n_clusters, "ci95": [0.0, round(upper, 4)], "method": "exact_cluster_boundary"}
    if np.all(per_pert == 1.0):
        lower = 0.025 ** (1.0 / n_clusters)
        return {"mean": 1.0, "n_clusters": n_clusters, "ci95": [round(lower, 4), 1.0], "method": "exact_cluster_boundary"}
    se = float(per_pert.std(ddof=1) / math.sqrt(n_clusters))
    # t-critical for df=n_clusters-1 (for df=6, t_0.975 = 2.4469)
    t_crit = 2.44691185 if n_clusters == 7 else 1.959964
    return {
        "mean": round(mean_rate, 4),
        "n_clusters": n_clusters,
        "ci95": [round(max(0.0, mean_rate - t_crit * se), 4), round(min(1.0, mean_rate + t_crit * se), 4)],
        "method": "cluster_t_interval",
    }


def main():
    report = {"branch_scores": {}, "runner_discrepancies": [], "existing_suite_paired_by_perturbation": {}}

    # 1. Score all branching experiments independently from raw trace.npy
    for sdir_name in ("branches-s42", "branches-s43", "branches-s44"):
        sdir = OUT / sdir_name
        if not sdir.exists():
            continue
        report["branch_scores"][sdir_name] = {}
        for bdir in sorted(sdir.iterdir()):
            tpath = bdir / "trace.npy"
            if not tpath.exists():
                continue
            sc = score_raw_trace(tpath)
            report["branch_scores"][sdir_name][bdir.name] = sc
            rpath = bdir / "result.json"
            if rpath.exists():
                rj = json.loads(rpath.read_text(encoding="utf-8"))
                checks = [
                    ("geometric_entry_tick", "first_geometric_entry_tick"),
                    ("first_close_request_tick", "first_command_tick"),
                    ("first_measured_jaw_travel_tick", "first_measured_close_tick"),
                    ("first_finger_force_tick", "first_force_contact_tick"),
                    ("first_lift_20mm_tick", "first_lift_20mm_tick"),
                    ("settled_1s_in_bowl", "success"),
                    ("proposed_grasp_timing_gate_pass", "proposed_grasp_timing_gate_pass"),
                    ("original_force_first_pass", "original_force_first_pass"),
                ]
                for k_ind, k_run in checks:
                    if sc[k_ind] != rj[k_run]:
                        report["runner_discrepancies"].append(
                            {"run": f"{sdir_name}/{bdir.name}", "field": k_ind, "independent": sc[k_ind], "runner": rj[k_run]}
                        )

    # 2. Independently re-score the existing 3-seed x 7-perturbation suite under BOTH gate definitions
    variants = ("baseline", "mask-jaw", "imagenet", "raw-rgb8", "trim-still", "ensemble")
    seeds = (42, 43, 44)
    perts = list(range(7))
    for var in variants:
        mat_succ = np.zeros((len(seeds), len(perts)), dtype=np.float64)
        mat_prop = np.zeros((len(seeds), len(perts)), dtype=np.float64)
        mat_orig = np.zeros((len(seeds), len(perts)), dtype=np.float64)
        mat_entry = np.zeros((len(seeds), len(perts)), dtype=np.float64)
        mat_force = np.zeros((len(seeds), len(perts)), dtype=np.float64)
        for si, s in enumerate(seeds):
            for pi, p in enumerate(perts):
                tp = JAW_EXP / f"rollouts-cpu-projected-cube/{var}-s{s}/rollout-{p:02d}.npy"
                sc = score_raw_trace(tp)
                mat_succ[si, pi] = float(sc["settled_1s_in_bowl"])
                mat_prop[si, pi] = float(sc["proposed_grasp_timing_gate_pass"])
                mat_orig[si, pi] = float(sc["original_force_first_pass"])
                mat_entry[si, pi] = float(sc["geometric_entry_tick"] is not None)
                mat_force[si, pi] = float(sc["first_finger_force_tick"] is not None)
        report["existing_suite_paired_by_perturbation"][var] = {
            "settled_1s": cluster_rate_ci(mat_succ),
            "proposed_gate": cluster_rate_ci(mat_prop),
            "original_force_first": cluster_rate_ci(mat_orig),
            "any_geom_entry": cluster_rate_ci(mat_entry),
            "any_finger_force": cluster_rate_ci(mat_force),
            "total_trials": 21,
            "per_seed_settled": [int(mat_succ[si].sum()) for si in range(len(seeds))],
            "per_seed_orig_force_first_pass": [int(mat_orig[si].sum()) for si in range(len(seeds))],
        }

    out_path = OUT / "independent_scores.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} | runner discrepancies: {len(report['runner_discrepancies'])}")
    for sname, branches in report["branch_scores"].items():
        print(f"\n=== {sname} ===")
        for bname, sc in branches.items():
            print(
                f"  {bname:18s}: entry={str(sc['geometric_entry_tick']):4s} cmd={str(sc['first_close_request_tick']):4s} "
                f"meas={str(sc['first_measured_jaw_travel_tick']):4s} force={str(sc['first_finger_force_tick']):4s} "
                f"lift={str(sc['first_lift_20mm_tick']):4s} settle={str(sc['settled_1s_in_bowl']):5s} | "
                f"prop_gate={str(sc['proposed_grasp_timing_gate_pass']):5s} orig_ff={str(sc['original_force_first_pass']):5s}"
            )


if __name__ == "__main__":
    main()
