"""Deterministic repeatability null control in Isaac Lab:
Runs pose 00 twice back-to-back with init_actor_control.pt and verifies:
  - 0 tick drift on geometric_entry_tick, first_close_request_tick, first_finger_force_tick, first_lift_20mm_tick
  - < 0.1 mm max TCP and cube position drift across all ticks
"""
import argparse
import json
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE2_DIR))
sys.path.insert(0, str(GRASP_DIR))

from isaaclab.app import add_launcher_args, launch_simulation
from eval_sim_gates_v2 import FINGERS, HELDOUT_POSES, MAX_STEPS, REPLAN, run_closed_loop_trial, start_worker


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    ap.add_argument("--rl-checkpoint", type=Path, default=UNIFIED_DIR / "init_actor_control.pt")
    ap.add_argument("--pose-idx", type=int, default=0)
    ap.add_argument("--output", type=Path, default=UNIFIED_DIR / "repeatability_null_control.json")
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

    dx, dy, dyaw = HELDOUT_POSES[args.pose_idx]
    t1_path = UNIFIED_DIR / "repeatability_run1.npy"
    t2_path = UNIFIED_DIR / "repeatability_run2.npy"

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
        worker = start_worker(
            args.lerobot_python,
            args.rl_checkpoint,
            masked_jaw=True,
            domain_flag=None,
            worker_script=UNIFIED_DIR / "rl_policy_worker_unified.py",
        )
        try:
            # One warm-up reset+render so RTX TAA/shader cache is initialized identically before paired repeats
            _ = run_closed_loop_trial(env.unwrapped, worker, offsets, dx, dy, dyaw, UNIFIED_DIR / "repeatability_warmup.npy")
            s1 = run_closed_loop_trial(env.unwrapped, worker, offsets, dx, dy, dyaw, t1_path)
            s2 = run_closed_loop_trial(env.unwrapped, worker, offsets, dx, dy, dyaw, t2_path)
            tr1 = np.load(t1_path)
            tr2 = np.load(t2_path)
            n_min = min(len(tr1), len(tr2))
            len_diff = abs(len(tr1) - len(tr2))
            cube_drift_mm = float(np.linalg.norm(tr1[:n_min, 8:11] - tr2[:n_min, 8:11], axis=-1).max() * 1000.0)
            tcp_drift_mm = float(np.linalg.norm(tr1[:n_min, 11:14] - tr2[:n_min, 11:14], axis=-1).max() * 1000.0)
            jaw_drift = float(np.abs(tr1[:n_min, 1] - tr2[:n_min, 1]).max())
            tick_keys = [
                "geometric_entry_tick",
                "first_close_request_tick",
                "first_finger_force_tick",
                "first_both_fingers_force_tick",
                "first_lift_20mm_tick",
            ]
            tick_diffs = {}
            for k in tick_keys:
                v1, v2 = s1.get(k), s2.get(k)
                tick_diffs[k] = 0 if v1 == v2 else abs((v1 or -1) - (v2 or -1))
            max_tick_diff = max(tick_diffs.values())
            passed = (len_diff == 0) and (max_tick_diff == 0) and (tcp_drift_mm < 0.1) and (cube_drift_mm < 0.1)
            report = {
                "pose_idx": args.pose_idx,
                "len_run1": int(len(tr1)),
                "len_run2": int(len(tr2)),
                "len_diff_ticks": int(len_diff),
                "tick_diffs": tick_diffs,
                "max_tick_diff": int(max_tick_diff),
                "max_tcp_drift_mm": round(tcp_drift_mm, 6),
                "max_cube_drift_mm": round(cube_drift_mm, 6),
                "max_jaw_cmd_drift": round(jaw_drift, 6),
                "repeatability_null_pass": bool(passed),
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2), flush=True)
        finally:
            worker.stdin.close()
            worker.wait(timeout=15)
            env.close()

    return

    tr1 = np.load(t1_path)
    tr2 = np.load(t2_path)
    n_min = min(len(tr1), len(tr2))
    len_diff = abs(len(tr1) - len(tr2))
    # cols 8..10 = cube xyz (m), cols 11..13 = tcp xyz (m)
    cube_drift_mm = float(np.linalg.norm(tr1[:n_min, 8:11] - tr2[:n_min, 8:11], axis=-1).max() * 1000.0)
    tcp_drift_mm = float(np.linalg.norm(tr1[:n_min, 11:14] - tr2[:n_min, 11:14], axis=-1).max() * 1000.0)
    jaw_drift = float(np.abs(tr1[:n_min, 1] - tr2[:n_min, 1]).max())

    tick_keys = [
        "geometric_entry_tick",
        "first_close_request_tick",
        "first_finger_force_tick",
        "first_both_fingers_force_tick",
        "first_lift_20mm_tick",
    ]
    tick_diffs = {}
    for k in tick_keys:
        v1, v2 = s1.get(k), s2.get(k)
        tick_diffs[k] = 0 if v1 == v2 else abs((v1 or -1) - (v2 or -1))
    max_tick_diff = max(tick_diffs.values())

    passed = (len_diff == 0) and (max_tick_diff == 0) and (tcp_drift_mm < 0.1) and (cube_drift_mm < 0.1)
    report = {
        "pose_idx": args.pose_idx,
        "len_run1": int(len(tr1)),
        "len_run2": int(len(tr2)),
        "len_diff_ticks": int(len_diff),
        "tick_diffs": tick_diffs,
        "max_tick_diff": int(max_tick_diff),
        "max_tcp_drift_mm": round(tcp_drift_mm, 6),
        "max_cube_drift_mm": round(cube_drift_mm, 6),
        "max_jaw_cmd_drift": round(jaw_drift, 6),
        "repeatability_null_pass": bool(passed),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
