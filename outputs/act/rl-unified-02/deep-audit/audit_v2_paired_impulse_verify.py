"""Independent pure-Python verifier for Audit 5 paired 30-pose Definition A impulse analysis.

Parses raw .npy binary files directly via struct (zero NumPy dependency), recomputes Audit 5
Definition A dominant-finger impulses for all 60 trials (30 poses x 2 models), runs an
independent stratified paired bootstrap via stdlib random.Random, and performs a cell-by-cell
verification against v2_paired_impulse_30pose.json.
"""
import ast
import json
import math
import random
import struct
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = AUDIT_DIR / "v2_paired_interleaved_30pose.json"
IMPL1_PATH = AUDIT_DIR / "v2_paired_impulse_30pose.json"
OUT_PATH = AUDIT_DIR / "v2_paired_impulse_verify.json"

DT_SUB = 1.0 / 120.0
THRESH = 30.0


def read_npy_pure_python(path: Path) -> tuple[tuple[int, ...], list[float]]:
    data = path.read_bytes()
    if data[:6] != b"\x93NUMPY":
        raise ValueError(f"Not an NPY file: {path}")
    major = data[6]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        hstart = 10
    elif major == 2:
        hlen = struct.unpack("<I", data[8:12])[0]
        hstart = 12
    else:
        raise ValueError(f"Unsupported NPY version {major}")
    header = ast.literal_eval(data[hstart : hstart + hlen].decode("latin1"))
    if header["fortran_order"]:
        raise ValueError("Fortran-order NPY not supported")
    descr = header["descr"]
    shape = tuple(header["shape"])
    n_elems = 1
    for s in shape:
        n_elems *= s
    payload = data[hstart + hlen :]
    if descr == "<f4":
        vals = list(struct.unpack(f"<{n_elems}f", payload))
    elif descr == "<f8":
        vals = list(struct.unpack(f"<{n_elems}d", payload))
    else:
        raise ValueError(f"Unsupported dtype {descr}")
    return shape, vals


def trial_defA_pure_python(substep_path: Path) -> dict:
    shape, flat = read_npy_pure_python(substep_path)
    if len(shape) != 4 or shape[1:] != (2, 4, 3):
        raise ValueError(f"Unexpected substep shape {shape}")
    T = shape[0]

    norms_L = []
    norms_R = []
    fL_tick = []
    fR_tick = []
    idx = 0
    for _ in range(T):
        sub_l = []
        for _ in range(4):
            fx, fy, fz = flat[idx], flat[idx + 1], flat[idx + 2]
            idx += 3
            sub_l.append(math.sqrt(fx * fx + fy * fy + fz * fz))
        sub_r = []
        for _ in range(4):
            fx, fy, fz = flat[idx], flat[idx + 1], flat[idx + 2]
            idx += 3
            sub_r.append(math.sqrt(fx * fx + fy * fy + fz * fz))
        norms_L.append(sub_l)
        norms_R.append(sub_r)
        fL_tick.append(max(sub_l))
        fR_tick.append(max(sub_r))

    qualifying = [t for t in range(T) if max(fL_tick[t], fR_tick[t]) > THRESH]
    if not qualifying:
        return {"crossed": False, "n_ticks": 0, "dom_finger": "none", "impulse_Ns": 0.0}

    t_pk = max(qualifying, key=lambda t: max(fL_tick[t], fR_tick[t]))
    if fR_tick[t_pk] >= fL_tick[t_pk]:
        dom = "right"
        dom_norms = norms_R
    else:
        dom = "left"
        dom_norms = norms_L

    total_force_sum = sum(dom_norms[t][k] for t in qualifying for k in range(4))
    return {"crossed": True, "n_ticks": len(qualifying), "dom_finger": dom, "impulse_Ns": total_force_sum * DT_SUB}


def median_pure(xs: list[float]) -> float:
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def percentile_linear(sorted_xs: list[float], p: float) -> float:
    pos = (p / 100.0) * (len(sorted_xs) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    impl1 = json.loads(IMPL1_PATH.read_text(encoding="utf-8"))

    rows = []
    for split_key, split_label in (("heldout_10", "10heldout"), ("fresh_20", "20fresh")):
        act_trials = sorted(manifest["models"]["r18pt-30k"][split_key]["trials"], key=lambda x: x["pose_idx"])
        v5_trials = sorted(manifest["models"]["v5-s43-final"][split_key]["trials"], key=lambda x: x["pose_idx"])
        for ta, tv in zip(act_trials, v5_trials):
            assert ta["pose_idx"] == tv["pose_idx"]
            assert ta["pose_dx_dy_dyaw"] == tv["pose_dx_dy_dyaw"]
            ra = trial_defA_pure_python(Path(ta["substep_forces_path"]))
            rv = trial_defA_pure_python(Path(tv["substep_forces_path"]))
            diff = rv["impulse_Ns"] - ra["impulse_Ns"]
            outcome = "improved" if diff < 0.0 else ("worsened" if diff > 0.0 else "tied")
            rows.append({
                "split": split_label,
                "pose_idx": ta["pose_idx"],
                "pose_dx_dy_dyaw": ta["pose_dx_dy_dyaw"],
                "act_crossed": ra["crossed"],
                "v5_crossed": rv["crossed"],
                "act_n_ticks": ra["n_ticks"],
                "v5_n_ticks": rv["n_ticks"],
                "act_dom_finger": ra["dom_finger"],
                "v5_dom_finger": rv["dom_finger"],
                "act_impulse_Ns": ra["impulse_Ns"],
                "v5_impulse_Ns": rv["impulse_Ns"],
                "diff_Ns": diff,
                "outcome": outcome,
            })

    impl1_by_key = {(r["split"], r["pose_idx"]): r for r in impl1["ledger_30_poses"]}
    max_act_err = max_v5_err = max_diff_err = 0.0
    mismatches = []
    for r2 in rows:
        r1 = impl1_by_key[(r2["split"], r2["pose_idx"])]
        if r2["pose_dx_dy_dyaw"] != r1["pose_dx_dy_dyaw"]:
            mismatches.append(("pose", r2["split"], r2["pose_idx"]))
        if r2["act_crossed"] != r1["act_crossed_30N"] or r2["v5_crossed"] != r1["v5_crossed_30N"]:
            mismatches.append(("crossed", r2["split"], r2["pose_idx"]))
        if r2["act_n_ticks"] != r1["act_n_ticks_gt30N"] or r2["v5_n_ticks"] != r1["v5_n_ticks_gt30N"]:
            mismatches.append(("n_ticks", r2["split"], r2["pose_idx"]))
        if r2["act_dom_finger"] != r1["act_dom_finger"] or r2["v5_dom_finger"] != r1["v5_dom_finger"]:
            mismatches.append(("dom_finger", r2["split"], r2["pose_idx"]))
        if r2["outcome"] != r1["outcome"]:
            mismatches.append(("outcome", r2["split"], r2["pose_idx"]))
        max_act_err = max(max_act_err, abs(r2["act_impulse_Ns"] - r1["act_impulse_defA_dom_Ns"]))
        max_v5_err = max(max_v5_err, abs(r2["v5_impulse_Ns"] - r1["v5_impulse_defA_dom_Ns"]))
        max_diff_err = max(max_diff_err, abs(r2["diff_Ns"] - r1["diff_v5_minus_act_Ns"]))

    act_pos = [r["act_impulse_Ns"] for r in rows if r["act_crossed"]]
    v5_pos = [r["v5_impulse_Ns"] for r in rows if r["v5_crossed"]]
    cond_ratio = median_pure(act_pos) / median_pure(v5_pos)

    d_h = [r["diff_Ns"] for r in rows if r["split"] == "10heldout"]
    d_f = [r["diff_Ns"] for r in rows if r["split"] == "20fresh"]
    obs_mean = (sum(d_h) + sum(d_f)) / 30.0

    rng = random.Random(99991)
    boot_means = sorted(
        (sum(d_h[rng.randrange(10)] for _ in range(10)) + sum(d_f[rng.randrange(20)] for _ in range(20))) / 30.0
        for _ in range(50_000)
    )
    ci_lo = percentile_linear(boot_means, 2.5)
    ci_hi = percentile_linear(boot_means, 97.5)

    verification = {
        "n_rows_verified": len(rows),
        "categorical_mismatches": mismatches,
        "max_abs_err_paired_diff_Ns": max_diff_err,
        "obs_mean_diff_Ns": obs_mean,
        "reproduction": {
            "act_crossing_count": len(act_pos),
            "v5_crossing_count": len(v5_pos),
            "cond_median_ratio": cond_ratio,
        },
        "stratified_bootstrap_95_ci_Ns": [ci_lo, ci_hi],
        "all_verified": (
            len(mismatches) == 0
            and max_act_err < 1e-5
            and max_v5_err < 1e-5
            and max_diff_err < 1e-5
            and len(act_pos) == 14
            and len(v5_pos) == 9
            and abs(cond_ratio - 8.895624554307798) < 1e-5
        ),
    }
    OUT_PATH.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    assert verification["all_verified"], "Verification FAILED!"
    print(f"Verified 30/30 rows (max_diff_err={max_diff_err:.2e}, mean={obs_mean:.4f}, 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}])")


if __name__ == "__main__":
    main()
