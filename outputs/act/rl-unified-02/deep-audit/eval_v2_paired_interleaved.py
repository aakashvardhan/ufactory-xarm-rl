"""Audit 4 (v2): Per-pose interleaved (counterbalanced) paired Gate (a) evaluation of
r18pt-30k, v5-s43-final, and v4-s42-final in the exact same Isaac Lab session on
10 held-out + 20 fresh poses (seed=20261207).

Also:
  - Saves 120 Hz substep 3D force vectors (T, 2, 4, 3) alongside every raw 20-col trace.npy for Audit 5.
  - Scores every raw trace.npy via independent_scorer.py (entry < close_cmd, both_fingers_force < lift,
    settled_1s_in_bowl == True, geom_flag_mismatch_ticks == 0).
  - Computes Wilson 95% CIs, paired exact McNemar p-values, Holm-Bonferroni p_adj (m = 2),
    paired risk-difference 95% CIs (Newcombe-Wilson + Wald), and McNemar fragility index.
  - Runs 3x RTX-noise repeats on every discordant pose (within the same session) to verify
    significance exceeds the Task 1 RTX noise floor.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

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
sys.path.insert(0, str(AUDIT_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, query_worker, start_worker
from independent_scorer import score_raw_trace
from audit_v2_common import BASE_MODEL_DIR, V4_S42_FINAL, V5_S43_FINAL, build_sha256_manifest

PERMS = [
    ("r18pt-30k", "v5-s43-final", "v4-s42-final"),
    ("v5-s43-final", "v4-s42-final", "r18pt-30k"),
    ("v4-s42-final", "r18pt-30k", "v5-s43-final"),
    ("r18pt-30k", "v4-s42-final", "v5-s43-final"),
    ("v4-s42-final", "v5-s43-final", "r18pt-30k"),
    ("v5-s43-final", "r18pt-30k", "v4-s42-final"),
]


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


def paired_rd_ci_newcombe(a: int, b: int, c: int, d: int, z: float = 1.959963984540054) -> dict:
    """Newcombe (1998) Method 10 paired risk-difference 95% CI + Wald paired CI.
    Table: a=both_pass, b=rl_pass_base_fail, c=rl_fail_base_pass, d=both_fail; n=a+b+c+d.
    RD = p1 - p2 = (a + b)/n - (a + c)/n = (b - c)/n.
    """
    n = a + b + c + d
    if n == 0:
        return {"rd": 0.0, "newcombe_95": [0.0, 0.0], "wald_95": [0.0, 0.0]}
    p1 = (a + b) / n
    p2 = (a + c) / n
    rd = p1 - p2

    # Marginal Wilson CIs
    l1, u1 = wilson_ci(a + b, n, z)
    l2, u2 = wilson_ci(a + c, n, z)

    # Phi correlation (with Newcombe's continuity-adjusted phi)
    denom_phi = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom_phi > 0:
        num_phi = a * d - b * c
        if num_phi > 0:
            phi = max(0.0, num_phi - n / 2.0) / denom_phi
        else:
            phi = num_phi / denom_phi
    else:
        phi = 0.0

    delta_lo = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    delta_hi = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    nw_lo = max(-1.0, rd - delta_lo)
    nw_hi = min(1.0, rd + delta_hi)

    se_wald = math.sqrt(max(0.0, (b + c - ((b - c) ** 2) / n))) / n
    w_lo = max(-1.0, rd - z * se_wald)
    w_hi = min(1.0, rd + z * se_wald)
    return {
        "rd": round(rd, 4),
        "newcombe_95": [round(nw_lo, 4), round(nw_hi, 4)],
        "wald_95": [round(w_lo, 4), round(w_hi, 4)],
    }


def mcnemar_fragility_index(b: int, c: int, alpha: float = 0.05) -> dict:
    """Fragility index for paired exact McNemar test at alpha=0.05."""
    p0 = exact_mcnemar_p(b, c)
    if p0 >= alpha:
        return {"significant_at_005": False, "fi_single_outcome_flip": 0, "fi_discordant_swap": 0}

    # Single-outcome flip: flip RL pass -> fail on a discordant pair (b -> b - 1, c unchanged)
    fi_single = 0
    bt, ct = b, c
    while bt > 0 and exact_mcnemar_p(bt, ct) < alpha:
        bt -= 1
        fi_single += 1

    # Worst-case paired swap: discordant b -> c (b -> b - 1, c -> c + 1)
    fi_swap = 0
    bt, ct = b, c
    while bt > 0 and exact_mcnemar_p(bt, ct) < alpha:
        bt -= 1
        ct += 1
        fi_swap += 1

    return {
        "significant_at_005": True,
        "fi_single_outcome_flip": int(fi_single),
        "fi_discordant_swap": int(fi_swap),
    }


def pair_stats(vec: list[bool], bvec: list[bool]) -> dict:
    k, n = sum(vec), len(vec)
    a = sum(1 for x, y in zip(vec, bvec) if x and y)
    b = sum(1 for x, y in zip(vec, bvec) if x and not y)
    c = sum(1 for x, y in zip(vec, bvec) if (not x) and y)
    d = sum(1 for x, y in zip(vec, bvec) if (not x) and (not y))
    rd_info = paired_rd_ci_newcombe(a, b, c, d)
    fi_info = mcnemar_fragility_index(b, c)
    return {
        "pass": int(k),
        "n": int(n),
        "rate": round(k / n, 4),
        "wilson_95": wilson_ci(k, n),
        "both_pass_a": int(a),
        "discordant_rl_pass_base_fail_b": int(b),
        "discordant_rl_fail_base_pass_c": int(c),
        "both_fail_d": int(d),
        "mcnemar_exact_p": round(exact_mcnemar_p(b, c), 6),
        "paired_rd": rd_info["rd"],
        "paired_rd_newcombe_95": rd_info["newcombe_95"],
        "paired_rd_wald_95": rd_info["wald_95"],
        "fragility_index": fi_info,
    }


def run_closed_loop_trial_with_substeps(
    env, worker, offsets, dx_m: float, dy_m: float, dyaw_deg: float, trace_path: Path, substep_path: Path
):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.reset_render import settle_render_after_reset
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH

    env.reset()
    env._sim_step_counter = 0
    robot, cube, bowl = (env.scene[name] for name in ("robot", "object", "bowl"))
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    cube_pose = cube.data.default_root_pose.torch.clone()
    cube_pose[:, 0] += dx_m
    cube_pose[:, 1] += dy_m
    theta = math.radians(dyaw_deg)
    cube_pose[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=cube_pose)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    env.scene.write_data_to_sim()
    settle_render_after_reset(env)
    for _ in range(2):
        env.sim.render()
        env.scene.update(env.step_dt)

    worker.stdin.write((-1).to_bytes(4, "little", signed=True))
    worker.stdin.flush()

    trace = []
    substep_forces = []
    settled = 0
    action_chunk = None
    for step in range(MAX_STEPS):
        coordinates = robot.data.joint_pos.torch[0, joints]
        if step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            action_chunk = query_worker(worker, step, state, images)
        command = action_chunk[step % REPLAN]

        # Capture exact 120 Hz substep 3D force vectors (2 fingers, 4 substeps, 3 xyz)
        sub_f_list = []
        contact = []
        for name in FINGERS:
            fhist = env.scene[name].data.normal_force_matrix_w_history.torch  # (1, 4, 1, 1, 3)
            contact.append(torch.linalg.vector_norm(fhist, dim=-1).amax())
            sub_f_list.append(fhist[0, :, 0, 0, :].detach().cpu().numpy())  # (4, 3)
        substep_forces.append(np.stack(sub_f_list, axis=0))  # (2, 4, 3)

        frame = env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[:, 0]
        obj = cube.data.root_pos_w.torch
        centre, _ = subtract_frame_transforms(bowl.data.root_pos_w.torch, bowl.data.root_quat_w.torch, obj)
        speed = torch.linalg.norm(cube.data.root_lin_vel_w.torch)
        released = (
            (centre[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH)
            & (centre[0, 2] > lab.BOWL_FLOOR)
            & (centre[0, 2] < lab.BOWL_H)
            & (torch.linalg.norm(obj - tcp) > 0.06)
        )
        pads = robot.data.body_link_pos_w.torch[0, fingers] + quat_apply(
            robot.data.body_link_quat_w.torch[0, fingers], offsets_t
        )
        axis = pads[1] - pads[0]
        span = torch.linalg.norm(axis)
        axis /= span.clamp_min(1e-6)
        across = torch.dot(obj[0] - pads.mean(0), axis).abs()
        tool_z = matrix_from_quat(frame.target_quat_w.torch[0, 0])[:, 2]
        depth = tool_z - torch.dot(tool_z, axis) * axis
        depth /= torch.linalg.norm(depth).clamp_min(1e-6)
        side = torch.linalg.cross(axis, depth)
        directions = torch.stack([side, depth])
        offsets_from_tcp = (directions @ (obj[0] - tcp[0])).abs()
        cube_axes = matrix_from_quat(cube.data.root_quat_w.torch[0])
        half_cube = (directions @ cube_axes).abs().sum(dim=1) * (lab.CUBE_EDGE / 2)
        reach = half_cube + torch.as_tensor([0.016, 0.006], device=env.device)
        between = (across < span / 2 + 0.001) & (offsets_from_tcp <= reach).all()
        closure = ((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1)
        sample = torch.cat((
            torch.stack([closure, *contact, between.float(), released.float(), speed]),
            obj[0], tcp[0], torch.stack([across, span / 2]), offsets_from_tcp, reach,
        )).cpu().tolist()
        trace.append([step / 30.0, float(command[7]), *sample])
        settled = settled + 1 if sample[4] and sample[5] < 0.01 else 0
        if settled >= 31:
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            break

    trace_arr = np.asarray(trace, dtype=np.float64)
    sub_arr = np.asarray(substep_forces, dtype=np.float32)  # (T, 2, 4, 3)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(trace_path, trace_arr, allow_pickle=False)
    np.save(substep_path, sub_arr, allow_pickle=False)

    sc = score_raw_trace(trace_path)
    both_before_lift = (
        sc.get("first_both_fingers_force_tick") is not None
        and sc.get("first_lift_20mm_tick") is not None
        and sc["first_both_fingers_force_tick"] < sc["first_lift_20mm_tick"]
    )
    sc["both_fingers_force_before_lift"] = bool(both_before_lift)
    sc["strict_gate_a_pass"] = bool(
        sc["close_follows_entry"]
        and both_before_lift
        and sc["settled_1s_in_bowl"]
        and sc["geom_flag_mismatch_ticks"] == 0
    )
    sc["trace_path"] = str(trace_path)
    sc["substep_forces_path"] = str(substep_path)
    return sc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--fresh-seed", type=int, default=20261207)
    ap.add_argument("--discordant-repeats", type=int, default=3)
    ap.add_argument("--output", type=Path, default=AUDIT_DIR / "v2_paired_interleaved_30pose.json")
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
        (
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-0.05, 0.05)), 4),
            round(float(rng.uniform(-30.0, 30.0)), 2),
        )
        for _ in range(20)
    ]

    all_poses = (
        [("10heldout", i, p) for i, p in enumerate(HELDOUT_POSES)]
        + [("20fresh", i, p) for i, p in enumerate(fresh_poses)]
    )

    model_specs = {
        "r18pt-30k": (BASE_MODEL_DIR, GATE1_DIR / "policy_worker_gate.py"),
        "v5-s43-final": (V5_S43_FINAL, UNIFIED_DIR / "rl_policy_worker_unified.py"),
        "v4-s42-final": (V4_S42_FINAL, UNIFIED_DIR / "rl_policy_worker_unified.py"),
    }

    trace_root = AUDIT_DIR / "v2_interleaved_traces"
    per_model_trials = {m: {"10heldout": [], "20fresh": []} for m in model_specs}
    pose_orders = []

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
        physics_dt = float(u.physics_dt)

        workers = {
            m: start_worker(args.lerobot_python, ckpt, masked_jaw=True, domain_flag=None, worker_script=wscript)
            for m, (ckpt, wscript) in model_specs.items()
        }
        try:
            # 1 warm-up reset+render before starting interleaved eval
            dx0, dy0, dyaw0 = HELDOUT_POSES[0]
            _ = run_closed_loop_trial_with_substeps(
                u, workers["r18pt-30k"], offsets, dx0, dy0, dyaw0,
                trace_root / "_warmup.npy", trace_root / "_warmup_substep.npy",
            )

            print("=== Audit 4 v2: Interleaved Counterbalanced 30-Pose Evaluation ===", flush=True)
            for gidx, (split, pidx, (dx, dy, dyaw)) in enumerate(all_poses):
                order = PERMS[gidx % len(PERMS)]
                pose_orders.append({"global_idx": gidx, "split": split, "pose_idx": pidx, "order": list(order)})
                row_str = []
                for mname in order:
                    tpath = trace_root / mname / split / f"pose-{pidx:02d}.npy"
                    spath = trace_root / mname / split / f"pose-{pidx:02d}_substep_forces.npy"
                    sc = run_closed_loop_trial_with_substeps(u, workers[mname], offsets, dx, dy, dyaw, tpath, spath)
                    sc["pose_idx"] = pidx
                    sc["pose_dx_dy_dyaw"] = [dx, dy, dyaw]
                    sc["eval_order_pos"] = order.index(mname)
                    per_model_trials[mname][split].append(sc)
                    row_str.append(f"{mname}={'PASS' if sc['strict_gate_a_pass'] else 'FAIL'}")
                print(f"  [{split} p{pidx:02d} order={order[0][:2]}>{order[1][:2]}>{order[2][:2]}] " + " | ".join(row_str), flush=True)

            # Identify all discordant poses (where either v5-s43-final or v4-s42-final differs from r18pt-30k)
            discordant_poses = []
            for split in ("10heldout", "20fresh"):
                n_split = len(per_model_trials["r18pt-30k"][split])
                for pidx in range(n_split):
                    p_base = per_model_trials["r18pt-30k"][split][pidx]["strict_gate_a_pass"]
                    p_v5 = per_model_trials["v5-s43-final"][split][pidx]["strict_gate_a_pass"]
                    p_v4 = per_model_trials["v4-s42-final"][split][pidx]["strict_gate_a_pass"]
                    if (p_v5 != p_base) or (p_v4 != p_base):
                        pose_xyz = per_model_trials["r18pt-30k"][split][pidx]["pose_dx_dy_dyaw"]
                        discordant_poses.append((split, pidx, pose_xyz, p_base, p_v5, p_v4))

            print(f"\n=== 3x RTX-Noise Repeats on {len(discordant_poses)} Discordant Poses ===", flush=True)
            discordant_repeat_results = []
            for split, pidx, (dx, dy, dyaw), p_base0, p_v50, p_v40 in discordant_poses:
                entry = {
                    "split": split,
                    "pose_idx": pidx,
                    "pose_dx_dy_dyaw": [dx, dy, dyaw],
                    "initial_pass": {"r18pt-30k": p_base0, "v5-s43-final": p_v50, "v4-s42-final": p_v40},
                    "repeats": {},
                }
                for mname in ("r18pt-30k", "v5-s43-final", "v4-s42-final"):
                    passes = []
                    for rep in range(args.discordant_repeats):
                        tpath = trace_root / "discordant_repeats" / mname / split / f"pose-{pidx:02d}-rep{rep}.npy"
                        spath = trace_root / "discordant_repeats" / mname / split / f"pose-{pidx:02d}-rep{rep}_substep.npy"
                        sc = run_closed_loop_trial_with_substeps(u, workers[mname], offsets, dx, dy, dyaw, tpath, spath)
                        passes.append(bool(sc["strict_gate_a_pass"]))
                    entry["repeats"][mname] = {
                        "passes": passes,
                        "pass_count": sum(passes),
                        "n_repeats": args.discordant_repeats,
                        "majority_pass": bool(sum(passes) >= (args.discordant_repeats + 1) // 2),
                    }
                discordant_repeat_results.append(entry)
                print(
                    f"  [DISC {split} p{pidx:02d}] r18={entry['repeats']['r18pt-30k']['pass_count']}/3 "
                    f"v5={entry['repeats']['v5-s43-final']['pass_count']}/3 "
                    f"v4={entry['repeats']['v4-s42-final']['pass_count']}/3",
                    flush=True,
                )
            # Assemble statistics INSIDE launch_simulation before exit
            results = {
                "sha256_manifest": build_sha256_manifest(),
                "fresh_seed": args.fresh_seed,
                "physics_dt_s": physics_dt,
                "heldout_poses": [list(p) for p in HELDOUT_POSES],
                "fresh_poses": [list(p) for p in fresh_poses],
                "interleaved_pose_orders": pose_orders,
                "models": {},
                "paired_vs_r18pt_30k": {},
                "discordant_pose_3x_repeats": discordant_repeat_results,
            }

            for mname, (ckpt, wscript) in model_specs.items():
                h_trials = per_model_trials[mname]["10heldout"]
                f_trials = per_model_trials[mname]["20fresh"]
                h_pass = sum(1 for t in h_trials if t["strict_gate_a_pass"])
                f_pass = sum(1 for t in f_trials if t["strict_gate_a_pass"])
                c_pass = h_pass + f_pass
                results["models"][mname] = {
                    "checkpoint": str(ckpt),
                    "worker_script": str(wscript),
                    "heldout_10": {
                        "n_poses": len(h_trials),
                        "strict_gate_a_pass": h_pass,
                        "rate": round(h_pass / len(h_trials), 4),
                        "wilson_95": wilson_ci(h_pass, len(h_trials)),
                        "total_geom_flag_mismatch_ticks": sum(t["geom_flag_mismatch_ticks"] for t in h_trials),
                        "trials": h_trials,
                    },
                    "fresh_20": {
                        "n_poses": len(f_trials),
                        "strict_gate_a_pass": f_pass,
                        "rate": round(f_pass / len(f_trials), 4),
                        "wilson_95": wilson_ci(f_pass, len(f_trials)),
                        "total_geom_flag_mismatch_ticks": sum(t["geom_flag_mismatch_ticks"] for t in f_trials),
                        "trials": f_trials,
                    },
                    "combined_30": {
                        "n_poses": 30,
                        "strict_gate_a_pass": c_pass,
                        "rate": round(c_pass / 30.0, 4),
                        "wilson_95": wilson_ci(c_pass, 30),
                        "total_geom_flag_mismatch_ticks": sum(t["geom_flag_mismatch_ticks"] for t in h_trials + f_trials),
                    },
                }

            b10 = [bool(t["strict_gate_a_pass"]) for t in results["models"]["r18pt-30k"]["heldout_10"]["trials"]]
            b20 = [bool(t["strict_gate_a_pass"]) for t in results["models"]["r18pt-30k"]["fresh_20"]["trials"]]
            b30 = b10 + b20

            paired = {}
            for mname in ("v5-s43-final", "v4-s42-final"):
                v10 = [bool(t["strict_gate_a_pass"]) for t in results["models"][mname]["heldout_10"]["trials"]]
                v20 = [bool(t["strict_gate_a_pass"]) for t in results["models"][mname]["fresh_20"]["trials"]]
                v30 = v10 + v20
                paired[mname] = {
                    "heldout_10": pair_stats(v10, b10),
                    "fresh_20": pair_stats(v20, b20),
                    "combined_30": pair_stats(v30, b30),
                }

            for split in ("heldout_10", "fresh_20", "combined_30"):
                raw_p = {m: paired[m][split]["mcnemar_exact_p"] for m in ("v5-s43-final", "v4-s42-final")}
                adj_p = holm_bonferroni(raw_p)
                for m in ("v5-s43-final", "v4-s42-final"):
                    paired[m][split]["holm_bonferroni_p"] = adj_p[m]

            disc_lookup = {(d["split"], d["pose_idx"]): d["repeats"] for d in discordant_repeat_results}
            maj_vecs = {}
            for mname in ("r18pt-30k", "v5-s43-final", "v4-s42-final"):
                vec = []
                for split in ("10heldout", "20fresh"):
                    for pidx, t in enumerate(per_model_trials[mname][split]):
                        if (split, pidx) in disc_lookup:
                            vec.append(bool(disc_lookup[(split, pidx)][mname]["majority_pass"]))
                        else:
                            vec.append(bool(t["strict_gate_a_pass"]))
                maj_vecs[mname] = vec
            maj_paired = {}
            for mname in ("v5-s43-final", "v4-s42-final"):
                maj_paired[mname] = pair_stats(maj_vecs[mname], maj_vecs["r18pt-30k"])
            adj_maj = holm_bonferroni({m: maj_paired[m]["mcnemar_exact_p"] for m in ("v5-s43-final", "v4-s42-final")})
            for m in ("v5-s43-final", "v4-s42-final"):
                maj_paired[m]["holm_bonferroni_p"] = adj_maj[m]

            results["paired_vs_r18pt_30k"] = paired
            results["discordant_majority_vote_30pose_paired"] = maj_paired

            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print("\n=== Audit 4 v2 Paired Interleaved Summary ===", flush=True)
            print(json.dumps({"interleaved_30": {m: paired[m]["combined_30"] for m in paired}, "majority_3x_discordant_30": maj_paired}, indent=2), flush=True)
            print(f"\nWrote Audit 4 v2 report -> {args.output}", flush=True)
        finally:
            for w in workers.values():
                w.stdin.close()
                w.wait(timeout=15)
            env.close()


if __name__ == "__main__":
    main()
