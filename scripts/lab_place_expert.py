"""Scripted expert for XArm7-LabPlace-IK-v0: cube A into bowl B on the lab-bench layout.

A per-env state machine with a top-down gripper: hover over the cube, descend, close, lift, carry over the
bowl, lower, open, retreat. An episode succeeds if, at its time-out, the cube is inside the bowl and the TCP is
clear of it (the task's `released_in_bowl` condition). The script also reports how closely the IK reached its
hover and grasp targets: at this layout the cube sits about 64 cm from J1, near the xArm7's top-down reach.

  python scripts/lab_place_expert.py --num_envs 16 --episodes 32
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402,F401
import tensordict  # noqa: E402,F401
import h5py  # noqa: E402,F401  (must load before Kit's own HDF5 DLL when running with the GUI)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--episodes", type=int, help="Defaults to 32 for scoring or 1 when recording.")
parser.add_argument("--hover", type=float, default=0.10, help="TCP height above the cube centre before descending")
parser.add_argument("--grasp_dz", type=float, default=0.0, help="TCP height relative to the cube centre at grasp")
parser.add_argument("--record-root", type=Path, help="Record one or more raw ACT episodes under this directory.")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--replay", type=Path, help="Replay one recorded simulation episode.")
mode.add_argument("--policy", type=Path, help="Run one ACT checkpoint closed-loop in simulation.")
parser.add_argument("--policy-seconds", type=float, help="Set the simulated time limit for --policy.")
parser.add_argument("--label-lead", type=int, choices=(0, 1, 2, 3), default=0,
                    help="Replay recorded expert requests at 0, or future measured targets at 1–3.")
parser.add_argument("--lerobot-python", type=Path, help="Python for ACT policy inference in a separate process.")
parser.add_argument("--start-joints", type=Path, help="JSON array of seven verified start angles in degrees.")
parser.add_argument("--cube-xy-range", type=float, default=None, help="Half-range (m) for uniform cube XY reset randomization.")
parser.add_argument("--cube-yaw-deg", type=float, default=None, help="Half-range (deg) for uniform cube yaw reset randomization.")
parser.add_argument("--bowl-xy-range", type=float, default=None, help="Half-range (m) for uniform bowl XY reset randomization.")
parser.add_argument("--image-format", choices=("npy", "png"), default="npy", help="Raw episode image storage format.")
parser.add_argument("--seed", type=int, default=None, help="Override simulation random seed.")
parser.add_argument("--allow-failures", action="store_true", help="Continue recording when an episode fails (marked success=False).")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym  # noqa: E402

import xarm_twin  # noqa: E402,F401
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from xarm_twin import lab  # noqa: E402
from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH, CARRY_HEIGHT  # noqa: E402

TASK = "XArm7-LabPlace-IK-v0"
HOVER, DESCEND, GRASP, LIFT, CARRY, LOWER, RELEASE, RETREAT = range(8)
NAMES = ("hover", "descend", "grasp", "lift", "carry", "lower", "release", "retreat")
DOWN = torch.tensor([1.0, 0.0, 0.0, 0.0])  # x,y,z,w: 180 deg about x, gripper z-axis pointing at the table
# (state, distance tolerance or None, time budget in s). A state ends at its tolerance or its time budget.
PLAN = {HOVER: (0.01, 1.5), DESCEND: (0.006, 1.2), GRASP: (None, 0.5), LIFT: (None, 0.6), CARRY: (0.01, 2.0),
        LOWER: (0.01, 0.8), RELEASE: (None, 0.4), RETREAT: (None, 99.0)}
LOWER_CLEARANCE = 0.015  # cube underside this far above the bowl rim before opening


def main():
    if args.policy_seconds is not None:
        if not args.policy:
            parser.error("--policy-seconds requires --policy.")
        if not math.isfinite(args.policy_seconds) or args.policy_seconds <= 0:
            parser.error("--policy-seconds must be positive and finite.")
    if args.record_root or args.replay or args.policy:
        import numpy as np

        from xarm_twin.act_data import JOINTS, RawEpisode
        from xarm_twin.act_sim import ActSimCfg, CaptureCfg

        if args.replay or args.policy:
            if not args.record_root:
                parser.error("ACT playback requires --record-root for the evaluation trace.")
            if args.episodes not in (None, 1):
                parser.error("ACT playback runs one episode at a time.")
        if args.policy and not args.lerobot_python:
            parser.error("--policy requires --lerobot-python.")
        if args.replay and args.start_joints:
            parser.error("Replay restores the start angles recorded in its raw episode.")
        args.episodes = 1 if args.episodes is None else args.episodes
        if args.episodes < 1:
            parser.error("--episodes must be positive.")
        cfg = ActSimCfg()
        if args.seed is not None:
            cfg.seed = args.seed
        if args.policy_seconds is not None:
            cfg.episode_length_s = args.policy_seconds
        if args.cube_xy_range is not None or args.cube_yaw_deg is not None:
            from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
            from isaaclab_tasks.contrib.lift import mdp as lift_mdp
            xy = float(args.cube_xy_range or 0.0)
            yaw = math.radians(float(args.cube_yaw_deg or 0.0))
            cfg.events.reset_object_position = EventTerm(
                func=lift_mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-xy, xy), "y": (-xy, xy), "yaw": (-yaw, yaw)},
                    "velocity_range": {},
                    "asset_cfg": SceneEntityCfg("object"),
                },
            )
        if args.bowl_xy_range is not None:
            from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
            from isaaclab_tasks.contrib.lift import mdp as lift_mdp
            bxy = float(args.bowl_xy_range)
            cfg.events.reset_bowl_position = EventTerm(
                func=lift_mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-bxy, bxy), "y": (-bxy, bxy), "yaw": (-0.1, 0.1)},
                    "velocity_range": {},
                    "asset_cfg": SceneEntityCfg("bowl"),
                },
            )
        cfg.sim.device = args.device
        cfg.recorders = CaptureCfg()
        args.start_degrees = None
        if args.start_joints:
            args.start_degrees = json.loads(args.start_joints.read_text(encoding="utf-8"))
        elif args.replay:
            args.start_degrees = RawEpisode(args.replay).manifest["details"].get("start_joint_degrees")
        if args.start_degrees is not None:
            degrees = np.asarray(args.start_degrees, dtype=float)
            if degrees.shape != (7,) or not np.isfinite(degrees).all() or np.any(np.abs(degrees) > 360):
                parser.error("Expected seven finite start angles in the controller's joint branch.")
            cfg.scene.robot.init_state.joint_pos.update(zip(JOINTS, np.deg2rad(degrees).tolist(), strict=True))
        if args.policy or (args.replay and args.label_lead):
            cfg.use_absolute_joints()
        with launch_simulation(cfg, args):
            if args.replay or args.policy:
                playback(cfg)
            else:
                if not run(cfg):
                    raise SystemExit("The expert did not complete every requested ACT demonstration.")
        return

    args.episodes = 32 if args.episodes is None else args.episodes
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    with launch_simulation(cfg, args):
        run(cfg)


def run(cfg):
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    dev, n, dt = u.device, u.num_envs, u.step_dt
    robot = u.scene["robot"]
    down = DOWN.to(dev).repeat(n, 1)
    state = torch.zeros(n, dtype=torch.long, device=dev)
    timer = torch.zeros(n, device=dev)
    reached = {s: [] for s in (HOVER, DESCEND, CARRY)}  # TCP error when each state ended

    def in_root(pos_w):
        pos, _ = subtract_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, pos_w)
        return pos

    def bowl_frame(pos_w):
        bowl = u.scene["bowl"].data
        pos, _ = subtract_frame_transforms(bowl.root_pos_w.torch, bowl.root_quat_w.torch, pos_w)
        return pos

    env.reset()
    capture = getattr(u, "act_capture", None)
    if capture:
        capture.begin(args.record_root / "episode-0000", image_format=args.image_format)
    act_successes = 0
    done_eps, successes, early, in_bowl_end = 0, 0, 0, 0
    while done_eps < args.episodes and u.sim.is_running():
        cube_w = u.scene["object"].data.root_pos_w.torch
        cube, bowl = in_root(cube_w), in_root(u.scene["bowl"].data.root_pos_w.torch)
        tcp_w = u.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        tcp = in_root(tcp_w)
        hover = cube + torch.tensor([0.0, 0.0, args.hover], device=dev)
        grasp = cube + torch.tensor([0.0, 0.0, args.grasp_dz], device=dev)
        # Bowl targets for the cube centre; the TCP holds the cube at its centre, so they are TCP targets too.
        carry = bowl + torch.tensor([0.0, 0.0, CARRY_HEIGHT], device=dev)
        lower = bowl + torch.tensor([0.0, 0.0, lab.BOWL_H + lab.CUBE_EDGE / 2 + LOWER_CLEARANCE], device=dev)
        targets = {HOVER: hover, DESCEND: grasp, GRASP: grasp, CARRY: carry, LOWER: lower, RELEASE: lower,
                   RETREAT: carry}
        tgt = torch.zeros_like(tcp)
        for s, t in targets.items():
            tgt[state == s] = t[state == s]
        lifting = state == LIFT
        tgt[lifting] = torch.cat([tcp[lifting, :2], carry[lifting, 2:3]], -1)

        timer += dt
        err = (tcp - tgt).norm(dim=-1)
        nxt = state.clone()
        for s, (tol, budget) in PLAN.items():
            done = (state == s) & ((timer > budget) | ((err < tol) if tol is not None else False))
            if s in reached and done.any():
                reached[s] += err[done].tolist()
            nxt[done] = min(s + 1, RETREAT)
        timer[nxt != state] = 0.0
        state = nxt

        grip = torch.ones(n, device=dev)  # +1 open, -1 close
        grip[(state >= GRASP) & (state <= LOWER)] = -1.0
        action = torch.cat([tgt, down, grip.unsqueeze(-1)], dim=-1)
        if capture:
            capture.before_action(action, NAMES[state[0].item()])

        # Success test on the pre-step state: the env resets finished episodes inside env.step.
        rel = bowl_frame(cube_w)
        inside = (rel[:, :2].abs().amax(dim=1) < BOWL_INNER_HALF_WIDTH) & (rel[:, 2] > 0) & (rel[:, 2] < lab.BOWL_H)
        released = inside & ((cube_w - tcp_w).norm(dim=-1) > 0.06)
        _, _, terminated, truncated, _ = env.step(action)
        finished = (terminated | truncated).nonzero(as_tuple=False).flatten()[: args.episodes - done_eps]
        if len(finished) > 0:
            successes += int((released[finished] & ~terminated[finished]).sum())
            in_bowl_end += int(inside[finished].sum())
            early += int(terminated[finished].sum())
            done_eps += len(finished)
            if capture:
                succeeded = capture.finish(bool(terminated[0]), cfg.seed, "ik", args.start_degrees)
                act_successes += int(succeeded)
                print(f"ACT_CAPTURE episode={done_eps} success={succeeded}", flush=True)
                if done_eps < args.episodes:
                    capture.begin(args.record_root / f"episode-{done_eps:04d}", image_format=args.image_format)
        reset = u.episode_length_buf == 0
        state[reset] = HOVER
        timer[reset] = 0.0

    for s, errs in reached.items():
        if errs:
            e = torch.tensor(errs)
            print(f"LAB_EXPERT reach {NAMES[s]:8s}: TCP error when the state ended median {1000 * e.median():.1f} mm, "
                  f"max {1000 * e.max():.1f} mm over {len(errs)}", flush=True)
    if done_eps:
        print(f"LAB_EXPERT episodes={done_eps} success={successes / done_eps:.3f} cube_in_bowl_at_end="
              f"{in_bowl_end / done_eps:.3f} early_terminations={early}", flush=True)
    else:
        print("LAB_EXPERT episodes=0: no episode finished before the app closed", flush=True)
    env.close()
    return True if args.allow_failures else (act_successes == args.episodes)


def playback(cfg):
    from contextlib import nullcontext

    import numpy as np

    from xarm_twin.act_data import RawEpisode, UNLABELED
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views

    episode = RawEpisode(args.replay) if args.replay else None
    if episode and (episode.manifest["source"] != "sim" or episode.manifest["details"].get("action_kind") != "ik"):
        raise ValueError("--replay requires a raw simulated IK expert episode.")
    if episode and episode.manifest["details"]["seed"] != cfg.seed:
        raise ValueError("Replay seed must match the expert episode.")
    label = "policy" if args.policy else f"replay-{args.label_lead}"
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    try:
        env.reset()
        u.act_capture.begin(args.record_root / label)
        source = nullcontext(None)
        if args.policy:
            from xarm_twin.act_runtime import PolicyClient

            source = PolicyClient(args.lerobot_python, ROOT, args.policy)
        robot = u.scene["robot"]
        joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
        if episode:
            np.testing.assert_allclose(normalized_state(robot.data.joint_pos.torch[0, joints]),
                                       episode.samples["state"][0], atol=1e-5, rtol=0)
        with source as policy:
            chunk = None
            step = 0
            while u.sim.is_running():
                if policy:
                    if step % 10 == 0:
                        chunk = policy.predict(normalized_state(robot.data.joint_pos.torch[0, joints]), rgb_views(u))
                    action = absolute_action(chunk[step % 10], u.device)
                    phase = UNLABELED
                elif args.label_lead:
                    target = episode.samples["state"][min(step + args.label_lead, episode.count - 1)]
                    action = absolute_action(target, u.device)
                    phase = str(episode.samples["phase"][min(step + 1, episode.count - 1)])
                else:
                    action = torch.as_tensor(episode.samples["requested"][min(step + 1, episode.count - 1)],
                                             device=u.device).unsqueeze(0)
                    phase = str(episode.samples["phase"][min(step + 1, episode.count - 1)])
                u.act_capture.before_action(action, phase)
                _, _, terminated, truncated, _ = env.step(action)
                step += 1
                if terminated[0] or truncated[0]:
                    succeeded = u.act_capture.finish(bool(terminated[0]), cfg.seed, label, args.start_degrees)
                    print(f"ACT_EVALUATION mode={label} steps={step} success={succeeded}", flush=True)
                    if not succeeded:
                        raise SystemExit(1)
                    return
        raise RuntimeError("Simulation stopped before the evaluation episode finished.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
