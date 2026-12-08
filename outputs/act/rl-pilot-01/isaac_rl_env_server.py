"""Headless Isaac Lab chunk-level (1 RL step = REPLAN = 10 ticks) environment server for Asymmetric PPO.

Runs in C:\\IsaacLab3\\.venv\\Scripts\\python.exe and communicates over a binary stdin/stdout pipe
with train_act_ppo.py (running in .venv\\Scripts\\python.exe).

Enforces:
  - Tick-0 Fabric->RTX render sync via xarm_twin.reset_render.settle_render_after_reset(env) on every reset.
  - Contact sensors on left_finger & right_finger filtered against Object.
  - Exact same geometric-entry, bilateral-contact, lift-20mm, and settled-1s-in-bowl invariant definitions
    as outputs/act/grasp-root-cause-01/independent_scorer.py.
  - Three episode modes:
      0 = cube_present (randomized dx, dy in ±5 cm, dyaw in ±30 deg; max 220 ticks)
      1 = empty_table_full (cube moved to (5,5,-1), robot at start hover pose; max 50 ticks)
      2 = empty_table_grasp_z (cube moved to (5,5,-1), robot at Z=17.2mm p2_cube_absent pose + jitter; max 20 ticks)

Binary protocol:
  Commands from client:
    cmd=0 (QUIT)
    cmd=1 (RESET): int32 mode, float32 dx_m, float32 dy_m, float32 dyaw_deg, float32 jitter_seed_f
      -> returns: state8 (8xf4), priv46 (46xf4), top_rgb (480x640x3 u8), wrist_rgb (480x640x3 u8)
    cmd=2 (STEP): float32 chunk (10x8 = 80xf4), float32 res_jerk_sq (1xf4)
      -> returns: reward (f4), done (i4), info_vec (12xf4), state8 (8xf4), priv46 (46xf4),
                  top_rgb (480x640x3 u8), wrist_rgb (480x640x3 u8)
"""
import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import h5py  # noqa: F401
import numpy as np
import torch

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))

from isaaclab.app import add_launcher_args, launch_simulation

REPLAN = 10
MAX_TICKS_CUBE = 200
MAX_TICKS_EMPTY_FULL = 50
MAX_TICKS_EMPTY_GRASP = 10
FINGERS = ("left_finger", "right_finger")
PRIV_DIM = 47


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class ChunkEnvWrapper:
    def __init__(self, env, offsets, q_grasp_rad: np.ndarray):
        from xarm_twin.act_sim import SIM_JOINTS

        self.env = env
        self.robot = env.scene["robot"]
        self.cube = env.scene["object"]
        self.bowl = env.scene["bowl"]
        self.joints, _ = self.robot.find_joints(SIM_JOINTS, preserve_order=True)
        self.fingers, _ = self.robot.find_bodies(list(FINGERS), preserve_order=True)
        self.offsets_t = torch.tensor(offsets, dtype=torch.float32, device=env.device)
        self.q_grasp_rad = q_grasp_rad.astype(np.float32)
        self.mode = 0
        self.max_ticks = MAX_TICKS_CUBE
        self.tick = 0
        self._reset_trackers()

    def _reset_trackers(self):
        self.cube_z0 = 0.029
        self.geom_entry_tick = None
        self.close_run = 0
        self.close_req_tick = None
        self.first_force_tick = None
        self.bilateral_tick = None
        self.lift_20mm_tick = None
        self.released_ever = False
        self.settled_run = 0
        self.settled_1s = False
        self.entry_bonus_given = False
        self.early_close_pen_given = False
        self.bilateral_bonus_given = False
        self.lift_bonus_given = False
        self.release_bonus_given = False
        self.prev_xy_dist = None
        self.peak_force_ep = 0.0
        self.empty_max_jaw_ep = 0.0

    def _measure_tick(self, jaw_cmd: float):
        from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
        from xarm_twin import lab
        from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH

        contact = [
            float(torch.linalg.vector_norm(
                self.env.scene[name].data.normal_force_matrix_w_history.torch, dim=-1
            ).amax().item())
            for name in FINGERS
        ]
        frame = self.env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[0, 0]
        obj = self.cube.data.root_pos_w.torch[0]
        centre, _ = subtract_frame_transforms(
            self.bowl.data.root_pos_w.torch, self.bowl.data.root_quat_w.torch, obj.unsqueeze(0)
        )
        speed = float(torch.linalg.norm(self.cube.data.root_lin_vel_w.torch[0]).item())
        released = bool(
            (centre[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH)
            and (centre[0, 2] > lab.BOWL_FLOOR)
            and (centre[0, 2] < lab.BOWL_H)
            and (torch.linalg.norm(obj - tcp) > 0.06)
        )

        pads = self.robot.data.body_link_pos_w.torch[0, self.fingers] + quat_apply(
            self.robot.data.body_link_quat_w.torch[0, self.fingers], self.offsets_t
        )
        axis = pads[1] - pads[0]
        span = torch.linalg.norm(axis)
        axis = axis / span.clamp_min(1e-6)
        across = torch.dot(obj - pads.mean(0), axis).abs()
        tool_z = matrix_from_quat(frame.target_quat_w.torch[0, 0])[:, 2]
        depth = tool_z - torch.dot(tool_z, axis) * axis
        depth = depth / torch.linalg.norm(depth).clamp_min(1e-6)
        side = torch.linalg.cross(axis, depth)
        directions = torch.stack([side, depth])
        offsets_from_tcp = (directions @ (obj - tcp)).abs()
        cube_axes = matrix_from_quat(self.cube.data.root_quat_w.torch[0])
        half_cube = (directions @ cube_axes).abs().sum(dim=1) * (lab.CUBE_EDGE / 2)
        reach = half_cube + torch.as_tensor([0.016, 0.006], device=self.env.device)
        between = bool((across < span / 2 + 0.001) and (offsets_from_tcp <= reach).all())

        xy_dist = float(torch.linalg.norm(obj[:2] - tcp[:2]).item())
        cube_z = float(obj[2].item())
        return {
            "f_left": contact[0],
            "f_right": contact[1],
            "between": between,
            "released": released,
            "speed": speed,
            "xy_dist": xy_dist,
            "cube_z": cube_z,
            "jaw_cmd": jaw_cmd,
        }

    def _get_obs_and_priv(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from xarm_twin.act_sim import normalized_state, rgb_views

        q_pos = self.robot.data.joint_pos.torch[0, self.joints]
        q_vel = self.robot.data.joint_vel.torch[0, self.joints].cpu().numpy().astype(np.float32)
        state8 = normalized_state(q_pos).astype(np.float32)

        frame = self.env.scene["ee_frame"].data
        tcp_pos = frame.target_pos_w.torch[0, 0].cpu().numpy().astype(np.float32)
        tcp_quat = frame.target_quat_w.torch[0, 0].cpu().numpy().astype(np.float32)
        obj_pos = self.cube.data.root_pos_w.torch[0].cpu().numpy().astype(np.float32)
        obj_quat = self.cube.data.root_quat_w.torch[0].cpu().numpy().astype(np.float32)
        obj_vel = self.cube.data.root_lin_vel_w.torch[0].cpu().numpy().astype(np.float32)
        bowl_pos = self.bowl.data.root_pos_w.torch[0].cpu().numpy().astype(np.float32)

        is_empty = float(self.mode in (1, 2))
        if self.mode in (1, 2):
            tcp_to_cube = np.zeros(3, dtype=np.float32)
            cube_to_bowl = np.zeros(3, dtype=np.float32)
            obj_pos_feat = np.zeros(3, dtype=np.float32)
            obj_vel_feat = np.zeros(3, dtype=np.float32)
        else:
            tcp_to_cube = obj_pos - tcp_pos
            cube_to_bowl = bowl_pos - obj_pos
            obj_pos_feat = obj_pos
            obj_vel_feat = obj_vel

        f_left = float(torch.linalg.vector_norm(
            self.env.scene["left_finger"].data.normal_force_matrix_w_history.torch, dim=-1
        ).amax().item())
        f_right = float(torch.linalg.vector_norm(
            self.env.scene["right_finger"].data.normal_force_matrix_w_history.torch, dim=-1
        ).amax().item())

        flags = np.array([
            min(f_left / 50.0, 2.0),
            min(f_right / 50.0, 2.0),
            float(self.geom_entry_tick is not None),
            float(self.released_ever),
            float(self.close_req_tick is not None),
            float(self.bilateral_tick is not None),
            is_empty,
            float(self.tick) / float(max(1, self.max_ticks)),
        ], dtype=np.float32)

        priv47 = np.concatenate([
            state8,           # 8
            q_vel,            # 8
            tcp_pos,          # 3
            tcp_quat,         # 4
            obj_pos_feat,     # 3
            obj_quat,         # 4
            obj_vel_feat,     # 3
            tcp_to_cube,      # 3
            cube_to_bowl,     # 3
            flags,            # 8 -> total 47
        ]).astype(np.float32)

        imgs = rgb_views(self.env)
        top_u8 = np.ascontiguousarray(imgs["top_cam"], dtype=np.uint8)
        wrist_u8 = np.ascontiguousarray(imgs["gripper_cam"], dtype=np.uint8)
        return state8, priv47, top_u8, wrist_u8

    def reset(self, mode: int, dx_m: float, dy_m: float, dyaw_deg: float, jitter_seed: int):
        from xarm_twin.act_sim import absolute_action
        from xarm_twin.reset_render import settle_render_after_reset

        self.mode = int(mode)
        self.tick = 0
        self._reset_trackers()
        self.env.reset()
        self.env._sim_step_counter = 0

        if self.mode == 0:
            self.max_ticks = MAX_TICKS_CUBE
            cube_pose = self.cube.data.default_root_pose.torch.clone()
            cube_pose[:, 0] += dx_m
            cube_pose[:, 1] += dy_m
            theta = math.radians(dyaw_deg)
            cube_pose[:, 3:7] = torch.tensor(
                [0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=self.env.device
            )
            self.cube.write_root_pose_to_sim_index(root_pose=cube_pose)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=self.env.device)
            )
            self.env.scene.write_data_to_sim()
            settle_render_after_reset(self.env)
            for _ in range(2):
                self.env.sim.render()
                self.env.scene.update(self.env.step_dt)
            self.cube_z0 = float(self.cube.data.root_pos_w.torch[0, 2].item())
            tcp0 = self.env.scene["ee_frame"].data.target_pos_w.torch[0, 0]
            obj0 = self.cube.data.root_pos_w.torch[0]
            self.prev_xy_dist = float(torch.linalg.norm(obj0[:2] - tcp0[:2]).item())
        elif self.mode == 1:
            self.max_ticks = MAX_TICKS_EMPTY_FULL
            far_pose = self.cube.data.default_root_pose.torch.clone()
            far_pose[:, 0] = 5.0
            far_pose[:, 1] = 5.0
            far_pose[:, 2] = -1.0
            self.cube.write_root_pose_to_sim_index(root_pose=far_pose)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=self.env.device)
            )
            self.env.scene.write_data_to_sim()
            settle_render_after_reset(self.env)
            for _ in range(2):
                self.env.sim.render()
                self.env.scene.update(self.env.step_dt)
        elif self.mode == 2:
            # mode == 2: empty_table_grasp_z (exact Z=17.2mm empty table pose + small joint jitter)
            self.max_ticks = MAX_TICKS_EMPTY_GRASP
            far_pose = self.cube.data.default_root_pose.torch.clone()
            far_pose[:, 0] = 5.0
            far_pose[:, 1] = 5.0
            far_pose[:, 2] = -1.0
            self.cube.write_root_pose_to_sim_index(root_pose=far_pose)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=self.env.device)
            )
            rng = np.random.default_rng(jitter_seed)
            q_j = self.q_grasp_rad + rng.uniform(-0.004, 0.004, size=7).astype(np.float32)
            # Sweep base joint J1 across ±0.12 rad (~±6 cm XY arc) on half the rollouts so jaw_head
            # cannot overfit to a single table background while preserving exact Z = 17.2 mm.
            if rng.random() < 0.5:
                q_j[0] += float(rng.uniform(-0.08, 0.08))
            # Half open-jaw (Gate b Z=17.2mm), half closed-jaw (t=30..60 grasp/lift frames)
            # so jaw_head never suppresses jaw mid-lift when fingers close around the cube.
            jaw_init = 0.35 if rng.random() < 0.5 else 0.0
            q8 = np.concatenate([q_j, [jaw_init]]).astype(np.float32)
            hold = self.robot.data.default_joint_pos.torch.clone()
            hold[:, self.joints] = absolute_action(q8, self.env.device)
            self.robot.write_joint_position_to_sim_index(position=hold)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hold))
            self.robot.actuators.target_command.set_position_index(value=hold)
            self.env.scene.write_data_to_sim()
            for _ in range(15):
                self.env.sim.step(render=False)
                self.env.scene.update(self.env.physics_dt)
            self.env.sim.step(render=True)
            self.env.scene.update(self.env.physics_dt)
            for _ in range(2):
                self.env.sim.render()
                self.env.scene.update(self.env.step_dt)
        else:
            # mode == 3: cube_present_grasp_z (cube centered under sim TCP at Z=17.2mm + small jitter)
            self.max_ticks = MAX_TICKS_EMPTY_GRASP
            default_cube = self.cube.data.default_root_pose.torch.clone()
            far_pose = default_cube.clone()
            far_pose[:, 0] = 5.0
            far_pose[:, 1] = 5.0
            far_pose[:, 2] = -1.0
            self.cube.write_root_pose_to_sim_index(root_pose=far_pose)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=self.env.device)
            )
            rng = np.random.default_rng(jitter_seed)
            q_j = self.q_grasp_rad + rng.uniform(-0.004, 0.004, size=7).astype(np.float32)
            # Sweep base joint J1 across ±0.12 rad (~±6 cm XY arc) on half the rollouts so jaw_head
            # cannot overfit to a single table background while preserving exact Z = 17.2 mm.
            if rng.random() < 0.5:
                q_j[0] += float(rng.uniform(-0.08, 0.08))
            # Half open-jaw (Gate b Z=17.2mm), half closed-jaw (t=30..60 grasp/lift frames)
            # so jaw_head never suppresses jaw mid-lift when fingers close around the cube.
            jaw_init = 0.35 if rng.random() < 0.5 else 0.0
            q8 = np.concatenate([q_j, [jaw_init]]).astype(np.float32)
            hold = self.robot.data.default_joint_pos.torch.clone()
            hold[:, self.joints] = absolute_action(q8, self.env.device)
            self.robot.write_joint_position_to_sim_index(position=hold)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(hold))
            self.robot.actuators.target_command.set_position_index(value=hold)
            self.env.scene.write_data_to_sim()
            for _ in range(15):
                self.env.sim.step(render=False)
                self.env.scene.update(self.env.physics_dt)
            tcp_ref = self.env.scene["ee_frame"].data.target_pos_w.torch[0, 0].clone()
            centered = default_cube.clone()
            centered[:, 0] = tcp_ref[0]
            centered[:, 1] = tcp_ref[1]
            theta = math.radians(dyaw_deg)
            centered[:, 3:7] = torch.tensor(
                [0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)], device=self.env.device
            )
            self.cube.write_root_pose_to_sim_index(root_pose=centered)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=self.env.device)
            )
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=True)
            self.env.scene.update(self.env.physics_dt)
            for _ in range(2):
                self.env.sim.render()
                self.env.scene.update(self.env.step_dt)

        return self._get_obs_and_priv()

    def step_chunk(self, chunk_10x8: np.ndarray, res_jerk_sq: float):
        from xarm_twin.act_sim import absolute_action

        reward = 0.0
        done = False
        chunk_peak_force = 0.0
        chunk_jaws = []

        for k in range(REPLAN):
            cmd = chunk_10x8[k]
            jaw_cmd = float(cmd[7])
            chunk_jaws.append(jaw_cmd)
            m = self._measure_tick(jaw_cmd)
            f_max = max(m["f_left"], m["f_right"])
            chunk_peak_force = max(chunk_peak_force, f_max)
            self.peak_force_ep = max(self.peak_force_ep, f_max)

            if self.mode == 0:
                if m["between"] and self.geom_entry_tick is None:
                    self.geom_entry_tick = self.tick
                if jaw_cmd >= 0.05:
                    self.close_run += 1
                    if self.close_run >= 3 and self.close_req_tick is None:
                        self.close_req_tick = self.tick - 2
                else:
                    self.close_run = 0
                if f_max > 0.2 and self.first_force_tick is None:
                    self.first_force_tick = self.tick
                if m["f_left"] > 0.2 and m["f_right"] > 0.2 and self.bilateral_tick is None:
                    self.bilateral_tick = self.tick
                if m["cube_z"] > self.cube_z0 + 0.020 and self.lift_20mm_tick is None:
                    self.lift_20mm_tick = self.tick
                if m["released"]:
                    self.released_ever = True
                self.settled_run = self.settled_run + 1 if (m["released"] and m["speed"] < 0.01) else 0
                if self.settled_run >= 31:
                    self.settled_1s = True
                    done = True
            else:
                self.empty_max_jaw_ep = max(self.empty_max_jaw_ep, jaw_cmd)

            self.tick += 1
            if not done:
                _, _, terminated, _, _ = self.env.step(absolute_action(cmd, self.env.device))
                if bool(terminated[0]) or self.tick >= self.max_ticks:
                    done = True
            if done:
                break

        # Compute chunk-level reward
        if self.mode in (1, 2):
            jaws_arr = np.asarray(chunk_jaws, dtype=np.float32)
            excess = np.maximum(0.0, jaws_arr - 0.01)
            r_pen = -25.0 * float(excess.mean()) - 3.0 * float(np.any(jaws_arr >= 0.05))
            r_clean = +2.0 if float(jaws_arr.max()) < 0.025 else 0.0
            reward = r_pen + r_clean
        elif self.mode == 3:
            # cube_present_grasp_z positive contrast: keep jaw strong in [0.35, 0.55] so lift never slips
            jaws_arr = np.asarray(chunk_jaws, dtype=np.float32)
            j_mean = float(jaws_arr.mean())
            deficit = max(0.0, 0.38 - j_mean)
            overshoot = max(0.0, j_mean - 0.55)
            reward = -20.0 * deficit - 5.0 * overshoot + (2.0 if (0.35 <= j_mean <= 0.55) else 0.0)
        else:
            entry_before_close = (
                self.geom_entry_tick is not None
                and (self.close_req_tick is None or self.close_req_tick > self.geom_entry_tick)
            )
            force_before_lift = (
                self.first_force_tick is not None
                and self.lift_20mm_tick is not None
                and self.first_force_tick < self.lift_20mm_tick
            )

            # 1. Approach XY progress before lift
            tcp_now = self.env.scene["ee_frame"].data.target_pos_w.torch[0, 0]
            obj_now = self.cube.data.root_pos_w.torch[0]
            xy_dist = float(torch.linalg.norm(obj_now[:2] - tcp_now[:2]).item())
            if self.lift_20mm_tick is None and self.prev_xy_dist is not None:
                reward += 8.0 * float(np.clip(self.prev_xy_dist - xy_dist, -0.05, 0.05))
            self.prev_xy_dist = min(self.prev_xy_dist, xy_dist) if self.prev_xy_dist is not None else xy_dist

            # 2. Early-close violation penalty
            if self.close_req_tick is not None and not entry_before_close and not self.early_close_pen_given:
                reward -= 3.0
                self.early_close_pen_given = True

            # 3. Clean geometric entry bonus
            if self.geom_entry_tick is not None and entry_before_close and not self.entry_bonus_given:
                reward += 0.5
                self.entry_bonus_given = True

            # 4. Bilateral finger contact before lift (gated on entry < close_cmd)
            if self.bilateral_tick is not None and entry_before_close and not self.bilateral_bonus_given:
                reward += 2.0
                self.bilateral_bonus_given = True

            # 5. Lift >= 20 mm (gated on entry < close_cmd, bilateral contact, force < lift)
            if (
                self.lift_20mm_tick is not None
                and entry_before_close
                and force_before_lift
                and self.bilateral_tick is not None
                and not self.lift_bonus_given
            ):
                reward += 3.0
                self.lift_bonus_given = True

            # 6. Released in bowl
            if self.released_ever and entry_before_close and force_before_lift and not self.release_bonus_given:
                reward += 1.5
                self.release_bonus_given = True

            # 7. Settled 1s in bowl (strongly gated on physical invariants)
            if self.settled_1s:
                if entry_before_close and force_before_lift and self.bilateral_tick is not None:
                    reward += 10.0
                else:
                    reward += 1.0

            # 8. Bounded peak force & residual jerk penalties
            if chunk_peak_force > 40.0:
                reward -= 0.02 * (chunk_peak_force - 40.0)
            reward -= 0.2 * float(res_jerk_sq)

        entry_ok = (
            self.geom_entry_tick is not None
            and self.close_req_tick is not None
            and self.close_req_tick > self.geom_entry_tick
        )
        force_ok = (
            self.first_force_tick is not None
            and self.lift_20mm_tick is not None
            and self.first_force_tick < self.lift_20mm_tick
        )
        full_pass = bool(self.settled_1s and entry_ok and force_ok)
        info_vec = np.array([
            float(self.mode),
            float(self.settled_1s),
            float(entry_ok),
            float(force_ok),
            float(self.bilateral_tick is not None),
            float(full_pass),
            float(self.peak_force_ep),
            float(self.empty_max_jaw_ep),
            float(np.mean(chunk_jaws)),
            float(self.tick),
            float(self.lift_20mm_tick is not None),
            float(chunk_peak_force),
        ], dtype=np.float32)

        state8, priv46, top_u8, wrist_u8 = self._get_obs_and_priv()
        return float(reward), int(done), info_vec, state8, priv46, top_u8, wrist_u8


def main():
    # Reserve FD 1 exclusively for our binary protocol and redirect all C++/Python stdout logs to stderr
    bin_out_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(bin_out_fd, "wb", buffering=0)
    stdin = sys.stdin.buffer

    ap = argparse.ArgumentParser(description=__doc__)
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
    cfg.episode_length_s = (MAX_TICKS_CUBE + 10) / 30.0
    cfg.sim.render_interval = cfg.decimation * REPLAN
    cfg.scene.robot.spawn.activate_contact_sensors = True
    for name in FINGERS:
        setattr(cfg.scene, name, ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            history_length=4,
        ))

    p2_meta = json.loads((SHADOW_DIR / "p2_cube_absent/capture_meta.json").read_text(encoding="utf-8"))
    q_grasp_rad = np.mean([s["joints_rad"] for s in p2_meta["steps"]], axis=0)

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
        wrapper = ChunkEnvWrapper(env.unwrapped, offsets, q_grasp_rad)
        # Send 4-byte READY magic token so client knows Kit/Isaac Lab finished booting
        stdout.write(b"RDY1")
        stdout.flush()

        try:
            while True:
                hdr = read_exact(stdin, 4)
                cmd = struct.unpack("<i", hdr)[0]
                if cmd == 0:
                    break
                elif cmd == 1:
                    payload = read_exact(stdin, 20)
                    mode, dx, dy, dyaw, jseed = struct.unpack("<ifffi", payload)
                    state8, priv46, top_u8, wrist_u8 = wrapper.reset(mode, dx, dy, dyaw, jseed)
                    stdout.write(state8.tobytes())
                    stdout.write(priv46.tobytes())
                    stdout.write(top_u8.tobytes())
                    stdout.write(wrist_u8.tobytes())
                    stdout.flush()
                elif cmd == 2:
                    payload = read_exact(stdin, REPLAN * 8 * 4 + 4)
                    chunk = np.frombuffer(payload[: REPLAN * 8 * 4], dtype="<f4").reshape(REPLAN, 8).copy()
                    (res_jerk_sq,) = struct.unpack("<f", payload[REPLAN * 8 * 4 :])
                    reward, done, info_vec, state8, priv46, top_u8, wrist_u8 = wrapper.step_chunk(chunk, res_jerk_sq)
                    stdout.write(struct.pack("<fi", reward, done))
                    stdout.write(info_vec.tobytes())
                    stdout.write(state8.tobytes())
                    stdout.write(priv46.tobytes())
                    stdout.write(top_u8.tobytes())
                    stdout.write(wrist_u8.tobytes())
                    stdout.flush()
                else:
                    raise ValueError(f"Unknown command {cmd}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
