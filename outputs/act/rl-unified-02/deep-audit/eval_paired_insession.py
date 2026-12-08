"""Audit 4: In-session paired Gate (a) evaluation (r18pt-30k vs v5-s43-final vs v4-s42-final)
on 10 held-out + 20 fresh unseen ±5 cm / ±30 deg poses (seed=20261207), scoring every raw trace.npy
via independent_scorer.py and computing Wilson 95% CIs, paired exact McNemar p-values, and
Holm-Bonferroni adjusted p-values across both pre-registered seeds.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))
sys.path.insert(0, str(UNIFIED_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, run_closed_loop_trial, start_worker


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    prob = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        p_adj = min(1.0, max(running_max, (m - rank) * p))
        running_max = p_adj
        adj[name] = round(p_adj, 6)
    return adj


def pair_stats(vec: list[bool], bvec: list[bool]) -> dict:
    k, n = sum(vec), len(vec)
    b = sum(1 for a, r in zip(vec, bvec) if a and not r)
    c = sum(1 for a, r in zip(vec, bvec) if (not a) and r)
    both_p = sum(1 for a, r in zip(vec, bvec) if a and r)
    both_f = sum(1 for a, r in zip(vec, bvec) if (not a) and (not r))
    return {
        "pass": int(k),
        "n": int(n),
        "rate": round(k / n, 4),
        "wilson_95": wilson_ci(k, n),
        "discordant_rl_pass_base_fail_b": int(b),
        "discordant_rl_fail_base_pass_c": int(c),
        "both_pass": int(both_p),
        "both_fail": int(both_f),
        "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 6),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "paired_insession_30pose.json")
    add_launcher_args(ap)
    args = ap.parse_args()

    import gymnasium as gym
    import xarm_twin  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS

    robot_path = JAW_EXP / "xarm7-offline.usda"
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    start_deg = json.loads(
        (ROOT / "outputs/act/qualification-live-isaac-01/qualification-009-start-degrees.json").read_text(encoding="utf-8")
    )
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], np.deg2rad(start_deg).tolist(), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.events.reset_bowl_position = None
    cfg.episode_length_s = (MAX_STEPS + 5) / 30.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    cfg.scene.robot.spawn.activate_contact_sensors = True
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            history_length=4,
        ))

    rng = np.random.default_rng(args.fresh_seed)
    fresh_poses = [
        (round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-0.05, 0.05)), 4),
         round(float(rng.uniform(-30.0, 30.0)), 2))
        for _ in range(20)
    ]

    model_specs = [
        (
            "r18pt-30k",
            GATE2_DIR / "fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
            GATE1_DIR / "policy_worker_gate.py",
        ),
        (
            "v5-s43-final",
            UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt",
            UNIFIED_DIR / "rl_policy_worker_unified.py",
        ),
        (
            "v4-s42-final",
            UNIFIED_DIR / "runs/unified-v4-s42/final_actor.pt",
            UNIFIED_DIR / "rl_policy_worker_unified.py",
        ),
    ]

    trace_root = AUDIT_DIR / "paired_traces"
    results = {
        "fresh_seed": args.fresh_seed,
        "heldout_poses": [list(p) for p in HELDOUT_POSES],
        "fresh_poses": [list(p) for p in fresh_poses],
        "models": {},
    }

    with launch_simulation(cfg, args):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(robot_path))
        bbox = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        offsets = [
            tuple(
                bbox.ComputeUntransformedBound(
                    stage.GetPrimAtPath(f"/UF_ROBOT/gripper/{fname}")
                ).ComputeAlignedRange().GetMidpoint()
            )
            for fname in FINGERS
        ]
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        u = env.unwrapped
        try:
            for name, ckpt, wscript in model_specs:
                print(f"\n=== In-Session Paired Eval: {name} ===", flush=True)
                worker = start_worker(args.lerobot_python, ckpt, masked_jaw=True, domain_flag=None, worker_script=wscript)
                try:
                    def eval_split(split_label: str, poses_list):
                        trials = []
                        for idx, (dx, dy, dyaw) in enumerate(poses_list):
                            tpath = trace_root / name / split_label / f"pose-{idx:02d}.npy"
                            sc = run_closed_loop_trial(u, worker, offsets, dx, dy, dyaw, tpath)
                            both_before_lift = (
                                sc.get("first_both_fingers_force_tick") is not None
                                and sc.get("first_lift_20mm_tick") is not None
                                and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
                            )
                            strict_pass = bool(
                                sc["close_follows_entry"]
                                and both_before_lift
                                and sc["settled_1s_in_bowl"]
                            )
                            sc["both_fingers_force_before_lift"] = bool(both_before_lift)
                            sc["strict_gate_a_pass"] = strict_pass
                            sc["pose_idx"] = idx
                            sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                            sc["trace_path"] = str(tpath)
                            trials.append(sc)
                            print(
                                f"  [{name} {split_label} p{idx:02d}] entry={sc['geometric_entry_tick']} "
                                f"cmd={sc['first_close_request_tick']} bothF={sc['first_both_fingers_force_tick']} "
                                f"lift={sc['first_lift_20mm_tick']} settled={sc['settled_1s_in_bowl']} pass={strict_pass}",
                                flush=True,
                            )
                        n_pass = sum(1 for t in trials if t["strict_gate_a_pass"])
                        return {
                            "n_poses": len(trials),
                            "strict_gate_a_pass": n_pass,
                            "rate": round(n_pass / len(trials), 4),
                            "wilson_95": wilson_ci(n_pass, len(trials)),
                            "trials": trials,
                        }

                    h10 = eval_split("10heldout", HELDOUT_POSES)
                    f20 = eval_split("20fresh", fresh_poses)
                    c30_pass = h10["strict_gate_a_pass"] + f20["strict_gate_a_pass"]
                    results["models"][name] = {
                        "checkpoint": str(ckpt),
                        "worker_script": str(wscript),
                        "heldout_10": h10,
                        "fresh_20": f20,
                        "combined_30": {
                            "n_poses": 30,
                            "strict_gate_a_pass": c30_pass,
                            "rate": round(c30_pass / 30.0, 4),
                            "wilson_95": wilson_ci(c30_pass, 30),
                        },
                    }
                    print(
                        f"  ==> {name}: 10h={h10['strict_gate_a_pass']}/10, "
                        f"20f={f20['strict_gate_a_pass']}/20, 30c={c30_pass}/30 "
                        f"(Wilson 95% CI {results['models'][name]['combined_30']['wilson_95']})",
                        flush=True,
                    )
                finally:
                    worker.stdin.close()
                    worker.wait(timeout=15)

            # Paired exact McNemar & Holm-Bonferroni across both pre-registered seeds vs in-session r18pt-30k
            base = results["models"]["r18pt-30k"]
            b10 = [bool(t["strict_gate_a_pass"]) for t in base["heldout_10"]["trials"]]
            b20 = [bool(t["strict_gate_a_pass"]) for t in base["fresh_20"]["trials"]]
            b30 = b10 + b20

            paired = {}
            for name in ("v5-s43-final", "v4-s42-final"):
                m = results["models"][name]
                v10 = [bool(t["strict_gate_a_pass"]) for t in m["heldout_10"]["trials"]]
                v20 = [bool(t["strict_gate_a_pass"]) for t in m["fresh_20"]["trials"]]
                v30 = v10 + v20
                paired[name] = {
                    "heldout_10": pair_stats(v10, b10),
                    "fresh_20": pair_stats(v20, b20),
                    "combined_30": pair_stats(v30, b30),
                }

            for split in ("heldout_10", "fresh_20", "combined_30"):
                raw_p = {name: paired[name][split]["mcnemar_exact_p"] for name in ("v5-s43-final", "v4-s42-final")}
                adj_p = holm_bonferroni(raw_p)
                for name in ("v5-s43-final", "v4-s42-final"):
                    paired[name][split]["holm_bonferroni_p"] = adj_p[name]

            results["paired_vs_insession_r18pt_30k"] = paired

            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print("\n=== Paired In-Session Summary vs r18pt-30k ===", flush=True)
            print(json.dumps(paired, indent=2), flush=True)
            print(f"\nWrote paired in-session eval -> {args.output}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
