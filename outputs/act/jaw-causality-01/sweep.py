"""Run or summarize the preregistered offline ACT ablations."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from raw_audit import OUT, read_json
from train import HISTORIC, VARIANTS

SEEDS = (42, 43, 44)
ALL = (*VARIANTS, "ensemble")
ISAAC = Path("C:/IsaacLab3/.venv/Scripts/python.exe")
INTERMEDIATE = OUT / "fits"
RUNTIME_OPTIONS = ["--visualizer", "none", "--kit_args",
                   "--/app/extensions/registryEnabled=false --/app/telemetry/enabled=false"]
ROLLOUT_ROOT = OUT / "rollouts-cpu-projected-cube"


def checkpoint(variant, seed):
    trained = "baseline" if variant == "ensemble" else variant
    if trained == "baseline" and seed == 42:
        return HISTORIC
    return INTERMEDIATE / f"{trained}-s{seed}/checkpoints/005000/pretrained_model"


def run_process(interpreter, name, arguments, log_path):
    command = [str(interpreter), "-u", str(OUT / name), *map(str, arguments)]
    print(subprocess.list2cmdline(command), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def evaluate_fit(variant, seed, stages, wait_active, count=20):
    key = f"{variant}-s{seed}"
    ckpt = checkpoint(variant, seed)
    if not (ckpt / "model.safetensors").exists() and "fit" in stages:
        trained = "baseline" if variant == "ensemble" else variant
        destination = INTERMEDIATE / f"{trained}-s{seed}"
        if destination.exists() or destination.with_suffix(".experiment.json").exists():
            logs = list(OUT.glob(f"fit-{trained}-s{seed}*.log"))
            while (wait_active and logs and time.time() - max(log.stat().st_mtime for log in logs) < 600
                   and not (ckpt / "train_config.json").exists()):
                time.sleep(30)
            if not (ckpt / "train_config.json").exists():
                raise RuntimeError(f"Existing incomplete fit at {destination}")
        else:
            extra = []
            if (OUT / "decoded-video-cache/verified.json").exists() and trained != "raw-rgb8":
                extra = ["--decoded-cache", OUT / "decoded-video-cache"]
            run_process(sys.executable, "train.py", [trained, seed, destination, *extra], OUT / f"fit-{trained}-s{seed}.log")
    if not (ckpt / "model.safetensors").exists():
        raise RuntimeError(f"Missing 5000-step checkpoint {ckpt}")
    common = ["--checkpoint", ckpt, "--variant", variant]
    if "recorded" in stages:
        for mode in ("recorded", "matched"):
            report = OUT / f"{key}-{'gap' if mode == 'matched' else mode}.json"
            if not report.exists():
                run_process(sys.executable, "evaluate.py", [mode, report, *common], report.with_suffix(".log"))
    if "rollout" in stages:
        run_process(ISAAC, "sim.py", ["rollout", ROLLOUT_ROOT / key, "--device", "cpu", "--count", count,
                                       *common, *RUNTIME_OPTIONS],
                    OUT / f"rollout-{key}.log")


def wilson(successes, total):
    if total == 0:
        return None
    z = 1.95996398454
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    divisor = 1 + z * z / total
    return [max(0, (centre - margin) / divisor), min(1, (centre + margin) / divisor)]


def summarize():
    summary = {}
    for variant in ALL:
        seeds = {}
        by_perturbation = []
        for seed in SEEDS:
            key = f"{variant}-s{seed}"
            fit = checkpoint(variant, seed) / "model.safetensors"
            recorded = OUT / f"{key}-recorded.json"
            gap = OUT / f"{key}-gap.json"
            trials = sorted((ROLLOUT_ROOT / key).glob("rollout-*.json"))
            runs = {run["perturbation"]: run for run in map(read_json, trials)}
            successes = sum(run["success"] for run in runs.values())
            ci = wilson(successes, len(runs))
            seeds[seed] = {
                "checkpoint_available": fit.exists(), "recorded": read_json(recorded) if recorded.exists() else None,
                "gap": read_json(gap) if gap.exists() else None,
                "closed_loop": {"successes": successes, "trials": len(runs),
                                "rate": successes / len(runs) if runs else None, "wilson_95": ci,
                                "contact_timing_violations": sum(run["measured_early"] for run in runs.values()),
                                "geometric_timing_violations": sum(run["command_early"] for run in runs.values()),
                                "no_contact": sum(run["first_force_contact_tick"] is None for run in runs.values())},
            }
            by_perturbation.append(runs)
        interval = None
        full_suite = all(set(range(20)) <= set(r) for r in by_perturbation)
        stage = 20 if full_suite else 7
        if all(set(range(stage)) <= set(r) for r in by_perturbation):
            cluster_means = np.array([[r[i]["success"] for r in by_perturbation] for i in range(stage)]).mean(axis=1)
            mean = float(cluster_means.mean())
            if mean in (0., 1.):
                # When all clusters are at one boundary, bootstrap percentiles
                # collapse. The incidence of any opposite outcome per cluster
                # bounds its contribution to the seed-averaged success rate.
                limit = .025 ** (1 / len(cluster_means))
                limits = [0., 1 - limit] if mean == 0. else [limit, 1.]
                method = "exact perturbation-cluster boundary bound"
            else:
                samples = np.random.default_rng(20261204).choice(cluster_means, (20000, stage))
                limits = np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()
                method = "paired perturbation-cluster bootstrap"
            interval = {"mean_success_rate": mean, "cluster_95": limits, "method": method,
                        "trials_per_seed": stage}
        loops = [seed["closed_loop"] for seed in seeds.values()]
        eliminated = any(
            c["contact_timing_violations"] or c["geometric_timing_violations"] or
            c["successes"] + (20 - c["trials"]) < 17 for c in loops)
        loop_pass = False if eliminated else None if not full_suite else all(
            c["successes"] >= 17 and c["wilson_95"][0] > .60 for c in loops)
        views = [seed["gap"] for seed in seeds.values()]
        failed_view = any(not view["passes"] for gap in views if gap is not None
                          for view in gap["substitutions"].values())
        gap_pass = False if failed_view else None if any(gap is None for gap in views) else True
        summary[variant] = {"seeds": seeds, "closed_loop_across_seeds": interval,
                            "closed_loop_pass": loop_pass, "transfer_gate_pass": gap_pass}
    atomic_write(OUT / "results.json", json.dumps(summary, indent=2))
    report_table(summary)


def atomic_write(path, value):
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(value, encoding="utf-8")
    pending.replace(path)


def report_table(summary):
    lines = [
        "# ACT ablation results",
        "",
        "Each cell shows successes and completed simulations with a two-sided Wilson 95% confidence interval. "
        "Seven trials per seed provide the 21-trial comparison. The promotion gate applies to 20 per seed. "
        "Each seed uses the same perturbation IDs.",
        "",
        "| Variant | 42 | 43 | 44 | Across seeds | Closed-loop gate | Transfer gate |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant, data in summary.items():
        cells = []
        for seed in data["seeds"].values():
            c = seed["closed_loop"]
            if c["trials"]:
                low, high = c["wilson_95"]
                cells.append(f'{c["successes"]}/{c["trials"]} ({c["rate"]:.0%}, {low:.0%}–{high:.0%})')
            else:
                cells.append("Pending")
        whole = data["closed_loop_across_seeds"]
        mean = "Pending"
        if whole is not None:
            low, high = whole["cluster_95"]
            mean = f'{whole["mean_success_rate"]:.0%} ({low:.0%}–{high:.0%}, n={whole["trials_per_seed"]}/seed)'
        gates = ["Pending" if data[key] is None else ("Pass" if data[key] else "Fail")
                 for key in ("closed_loop_pass", "transfer_gate_pass")]
        lines.append(f"| {variant} | {' | '.join(cells)} | {mean} | {' | '.join(gates)} |")
    lines.extend(["", "## Held-out raw recordings and contact checks", "",
                  "| Variant and seed | Program jaw MAE (pulses, 009 / 010) | First close from descent end (s, 009 / 010) | "
                  "Early measured closure / tested | Early command / tested | No cube contact / tested | Camera gap |",
                  "|---|---|---|---|---|---|---|"])
    for variant, data in summary.items():
        for seed, value in data["seeds"].items():
            rec, c, gap = value["recorded"], value["closed_loop"], value["gap"]
            program = timing = "Pending"
            if rec:
                program = " / ".join(f'{rec[n]["program_stable_target_mae_pulses"]:.1f}' for n in ("9", "10"))
                timing = " / ".join(
                    "No close" if rec[n]["first_close_command_s"] is None else
                    f'{rec[n]["first_close_command_s"] - rec[n]["reference_close_window_s"][0]:+.2f}' for n in ("9", "10"))
            gap_state = "Pending" if gap is None else ("Pass" if all(
                view["passes"] for view in gap["substitutions"].values()) else "Fail")
            fractions = [f'{c[k]}/{c["trials"]}' if c["trials"] else "Pending" for k in
                         ("contact_timing_violations", "geometric_timing_violations", "no_contact")]
            lines.append(f"| {variant} {seed} | {program} | {timing} | {' | '.join(fractions)} | {gap_state} |")
    lines.extend(["", "The across-seed interval uses perturbation IDs as clusters and conditions on the three seeds. "
                  "All-zero or all-one outcomes use an exact cluster boundary bound.",
                  "A gate can fail early when a timing violation occurs, a measured camera gap exceeds the limit, "
                  "or too few trials remain to reach the required success count.",
                  "The two recorded trials share one estimated jaw-label source. Their individual values are shown.",
                  "A missed camera gate limits the rollout claim to Isaac.", ""])
    atomic_write(OUT / "RESULTS.md", "\n".join(lines))


def queued_rollouts(variants, seeds, count):
    remaining = list(itertools.product(variants, seeds))
    failures = []
    last_ready = time.monotonic()
    while remaining:
        ready = [pair for pair in remaining if (checkpoint(*pair) / "train_config.json").exists()]
        if not ready:
            if time.monotonic() - last_ready <= 3 * 60 * 60:
                time.sleep(30)
                continue
            failures.extend(f"{v}-{s}" for v, s in remaining)
            break
        for variant, seed in ready:
            key = f"{variant}-s{seed}"
            remaining.remove((variant, seed))
            if len(list((ROLLOUT_ROOT / key).glob("rollout-*.json"))) < count:
                try:
                    evaluate_fit(variant, seed, ("rollout",), False, count)
                except (RuntimeError, subprocess.CalledProcessError) as error:
                    print(f"{key}: {error}", file=sys.stderr, flush=True)
                    failures.append(key)
            last_ready = time.monotonic()
            summarize()
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=ALL, nargs="+", default=("mask-jaw", "baseline", "imagenet",
                                                                      "raw-rgb8", "ensemble", "trim-still"))
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--stages", choices=("fit", "recorded", "rollout"), nargs="+",
                        default=("fit", "recorded", "rollout"))
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--wait-active", action="store_true")
    parser.add_argument("--count", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--queued-rollouts", action="store_true",
                        help="Wait for checkpoints from the active training driver and run Isaac serially.")
    parser.add_argument("--after-checkpoint", type=Path,
                        help="Wait for another fit's checkpoint before using its GPU slot.")
    args = parser.parse_args()
    if args.after_checkpoint is not None:
        limit = time.monotonic() + 90 * 60
        while not args.after_checkpoint.exists():
            if time.monotonic() >= limit:
                raise SystemExit(f"Dependency checkpoint did not arrive: {args.after_checkpoint}")
            time.sleep(30)
    failures = []
    if args.queued_rollouts:
        # Cover all seeds with at least 21 trials per change before filling the
        # 60-trial promotion suite. The fixed perturbation IDs never change.
        first = min(args.count, 7)
        failures = queued_rollouts(args.variants, args.seeds, first)
        if not failures and args.count > first:
            summary = read_json(OUT / "results.json")
            eligible = [v for v in args.variants if summary[v]["closed_loop_pass"] is not False
                        and summary[v]["transfer_gate_pass"] is not False]
            failures = queued_rollouts(eligible, args.seeds, args.count)
    elif not args.summary_only:
        for variant, seed in itertools.product(args.variants, args.seeds):
            try:
                evaluate_fit(variant, seed, args.stages, args.wait_active, args.count)
            except (RuntimeError, subprocess.CalledProcessError) as error:
                print(f"{variant} seed {seed}: {error}", file=sys.stderr, flush=True)
                failures.append(f"{variant}-{seed}")
            summarize()
    else:
        summarize()
    if failures:
        raise SystemExit(f"Incomplete runs: {', '.join(failures)}")
