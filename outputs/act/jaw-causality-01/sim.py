"""Offline Isaac closed loop, contact scoring, and matched-state RGB renders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir

import h5py  # Load before Kit's HDF5 libraries.
import numpy as np
import torch

from raw_audit import ACT, CAMERAS, OUT, ROOT, read_json

sys.path.insert(0, str(ROOT))
from isaaclab.app import add_launcher_args, launch_simulation

FINGERS = ("left_finger", "right_finger")
STEPS = 105 * 30
REPLAN = 10


def local_robot():
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    source = ROOT / "assets/usd/xarm7_gripper.usd"
    cache = Path(gettempdir()) / "https"
    target = OUT / "xarm7-offline.usda"
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))

    def resolve(path):
        if path.startswith("https://"):
            local = cache / path.removeprefix("https://")
            if not local.is_file():
                raise FileNotFoundError(f"Offline USD cache miss: {local}")
            return local.as_posix()
        return path

    UsdUtils.ModifyAssetPaths(layer, resolve)
    layer.Export(str(target))
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(target))
    if any("://" in path for path in [*assets, *unresolved, *(v.identifier for v in layers)]):
        raise RuntimeError("Robot scene still contains a remote dependency")
    if set(unresolved) - {"OmniPBR.mdl"}:
        raise RuntimeError(f"Missing local USD dependencies: {unresolved}")
    stage = Usd.Stage.Open(str(target))
    bbox = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
    offsets = [tuple(bbox.ComputeUntransformedBound(stage.GetPrimAtPath(
        f"/UF_ROBOT/gripper/{name}")).ComputeAlignedRange().GetMidpoint()) for name in FINGERS]
    return target, offsets


def config(args, robot_path):
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES, SIM_JOINTS
    from xarm_twin import lab

    cfg = ActSimCfg()
    cfg.sim.device = args.device
    cfg.scene.robot.spawn.usd_path = str(robot_path)
    cfg.scene.object.init_state.pos = (*lab.FIXTURES["cube_xy_m"], lab.CUBE_EDGE / 2)
    cfg.scene.bowl.init_state.pos = (*lab.FIXTURES["bowl_xy_m"], 0)
    cube_yaw = np.deg2rad(lab.FIXTURES["measured_not_applied"]["cube_yaw_deg"])
    cfg.scene.object.init_state.rot = (0., 0., np.sin(cube_yaw / 2), np.cos(cube_yaw / 2))
    start = read_json(ACT / "qualification-live-isaac-01/qualification-009-start-degrees.json")
    cfg.scene.robot.init_state.joint_pos.update(zip(SIM_JOINTS[:7], np.deg2rad(start), strict=True))
    for entity in CAMERA_ENTITIES.values():
        getattr(cfg.scene, entity).update_latest_camera_pose = True
    cfg.use_absolute_joints()
    cfg.episode_length_s = (STEPS + 2) / 30
    if args.mode == "matched":
        cfg.scene.object.spawn.collision_props = CollisionPropertiesCfg(collision_enabled=False)
        cfg.scene.object.spawn.rigid_props = RigidBodyPropertiesCfg(disable_gravity=True)
    else:
        # Only replan ticks are visible to the model. Keep physics and contact
        # sampling at the original rates and render on those ticks.
        cfg.sim.render_interval = cfg.decimation * (REPLAN if args.mode == "rollout" else STEPS + 1)
        cfg.scene.robot.spawn.activate_contact_sensors = True
        for name in FINGERS:
            setattr(cfg.scene, name, ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/gripper/{name}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"], history_length=4,
            ))
        if args.mode == "pilot-control":
            for entity in CAMERA_ENTITIES.values():
                setattr(cfg.scene, entity, None)
    return cfg, cube_yaw


def set_joints(env, robot, position, render=False):
    robot.write_joint_position_to_sim_index(position=position)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(position))
    robot.actuators.target_command.set_position_index(value=position)
    env.scene.write_data_to_sim()
    env.sim.step(render=render)
    env.scene.update(env.physics_dt)


def render_matched(env, real, output):
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    with np.load(real) as f:
        states, metadata = f["states"], f["metadata"]
    bank = {view: [] for view in CAMERAS}
    measured = []
    for i, state in enumerate(states):
        env.reset()
        hold = robot.data.default_joint_pos.torch.clone()
        hold[:, ids] = absolute_action(state, env.device)
        set_joints(env, robot, hold)
        for _ in range(40):
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
        for _ in range(5):
            env.sim.render()
            env.scene.update(env.step_dt)
        measured.append(normalized_state(robot.data.joint_pos.torch[0, ids]))
        for view, image in rgb_views(env).items():
            bank[view].append(image.copy())
        print(f"Matched pose {i + 1}/{len(states)}", flush=True)
    np.savez_compressed(output, states=np.asarray(measured), metadata=metadata, **bank)


def perturbations(count):
    generator = np.random.default_rng(20261204)
    return generator.uniform(-1, 1, size=(count, 6)) * [.01, .01, 5, .01, .01, 5]


def apply_perturbation(env, delta, nominal_yaw):
    from isaaclab.utils.math import compute_pose_error, quat_from_euler_xyz, quat_mul
    from xarm_twin.act_sim import SIM_JOINTS
    robot, cube = env.scene["robot"], env.scene["object"]
    arm, _ = robot.find_joints(SIM_JOINTS[:7], preserve_order=True)
    (body,), _ = robot.find_bodies("xarm_gripper_base_link")
    tcp = env.scene["ee_frame"].data
    target_pos = tcp.target_pos_w.torch[:, 0].clone()
    target_pos[:, :2] += torch.as_tensor(delta[:2], device=env.device)
    yaw = torch.tensor([np.deg2rad(delta[2])], device=env.device, dtype=torch.float32)
    target_quat = quat_mul(quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw),
                           tcp.target_quat_w.torch[:, 0])
    for _ in range(8):
        tcp = env.scene["ee_frame"].data
        link_pos = robot.data.body_link_pos_w.torch[:, body]
        tcp_pos = tcp.target_pos_w.torch[:, 0]
        jacobian = robot.data.body_link_jacobian_w.torch[:, body - 1, :, arm].clone()
        jacobian[:, :3] += torch.linalg.cross(jacobian[:, 3:], (tcp_pos - link_pos)[:, :, None], dim=1)
        dpos, drot = compute_pose_error(tcp_pos, tcp.target_quat_w.torch[:, 0], target_pos, target_quat,
                                        rot_error_type="axis_angle")
        dq = torch.linalg.pinv(jacobian, rcond=1e-4) @ torch.cat((dpos, drot), dim=-1).unsqueeze(-1)
        hold = robot.data.joint_pos.torch.clone()
        hold[:, arm] += dq.squeeze(-1)
        set_joints(env, robot, hold)
    tcp = env.scene["ee_frame"].data
    dpos, drot = compute_pose_error(tcp.target_pos_w.torch[:, 0], tcp.target_quat_w.torch[:, 0],
                                    target_pos, target_quat, rot_error_type="axis_angle")
    positional_error = float(torch.linalg.norm(dpos))
    angular_error = float(torch.linalg.norm(drot))
    if positional_error > .002 or angular_error > np.deg2rad(.5):
        raise RuntimeError(f"Requested starting perturbation missed by {1000 * positional_error:.2f} mm, "
                           f"{np.rad2deg(angular_error):.2f} deg")
    cube_pos = cube.data.default_root_pose.torch.clone()
    cube_pos[:, :2] += torch.as_tensor(delta[3:5], device=env.device)
    theta = nominal_yaw + np.deg2rad(delta[5])
    cube_pos[:, 3:7] = torch.tensor([0, 0, np.sin(theta / 2), np.cos(theta / 2)], device=env.device)
    cube.write_root_pose_to_sim_index(root_pose=cube_pos)
    cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=env.device))
    set_joints(env, robot, robot.data.joint_pos.torch.clone(), render=True)
    return positional_error


def sustained(condition):
    if len(condition) < 3:
        return None
    hit = np.flatnonzero(np.convolve(np.asarray(condition, int), np.ones(3, int), "valid") == 3)
    return int(hit[0]) if len(hit) else None


def run_rollout(env, worker, offsets, delta, yaw, max_steps, replay=None):
    from isaaclab.utils.math import matrix_from_quat, quat_apply, subtract_frame_transforms
    from xarm_twin import lab
    from xarm_twin.act_sim import SIM_JOINTS, absolute_action, normalized_state, rgb_views
    from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
    from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH

    env.reset()
    env._sim_step_counter = 0
    residual = apply_perturbation(env, delta, yaw)
    robot, cube, bowl = (env.scene[name] for name in ("robot", "object", "bowl"))
    joints, _ = robot.find_joints(SIM_JOINTS, preserve_order=True)
    fingers, _ = robot.find_bodies(list(FINGERS), preserve_order=True)
    offsets = torch.tensor(offsets, dtype=torch.float32, device=env.device)
    if worker is not None:
        worker.stdin.write((-1).to_bytes(4, "little", signed=True))
        worker.stdin.flush()
    trace = []
    settled = 0
    reason = "timeout"
    for step in range(max_steps):
        if step and step % 600 == 0:
            print(f"Simulated {step / 30:.0f} s of this trajectory", flush=True)
        coordinates = robot.data.joint_pos.torch[0, joints]
        if worker is not None and step % REPLAN == 0:
            state = normalized_state(coordinates)
            images = rgb_views(env)
            worker.stdin.write(step.to_bytes(4, "little", signed=True))
            worker.stdin.write(state.astype("<f4").tobytes())
            for view in CAMERAS:
                worker.stdin.write(images[view].tobytes())
            worker.stdin.flush()
            message = worker.stdout.read(REPLAN * 8 * 4)
            if len(message) != REPLAN * 8 * 4:
                raise RuntimeError("The ACT inference process did not return a complete action chunk")
            action_chunk = np.frombuffer(message, dtype="<f4").reshape(REPLAN, 8)
        command = replay[min(step + 1, len(replay) - 1)] if replay is not None else action_chunk[step % REPLAN]
        contact = [torch.linalg.vector_norm(env.scene[name].data.normal_force_matrix_w_history.torch,
                                           dim=-1).amax() for name in FINGERS]
        frame = env.scene["ee_frame"].data
        tcp = frame.target_pos_w.torch[:, 0]
        obj = cube.data.root_pos_w.torch
        centre, _ = subtract_frame_transforms(bowl.data.root_pos_w.torch, bowl.data.root_quat_w.torch, obj)
        speed = torch.linalg.norm(cube.data.root_lin_vel_w.torch)
        released = ((centre[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH) &
                    (centre[0, 2] > lab.BOWL_FLOOR) & (centre[0, 2] < lab.BOWL_H) &
                    (torch.linalg.norm(obj - tcp) > .06))
        pads = robot.data.body_link_pos_w.torch[0, fingers] + quat_apply(
            robot.data.body_link_quat_w.torch[0, fingers], offsets)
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
        reach = half_cube + torch.as_tensor([.016, .006], device=env.device)
        between = (across < span / 2 + .001) & (offsets_from_tcp <= reach).all()
        closure = ((coordinates[7] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)).clamp(0, 1)
        sample = torch.cat((torch.stack([closure, *contact, between.float(), released.float(), speed]),
                            obj[0], tcp[0], torch.stack([across, span / 2]), offsets_from_tcp, reach)).cpu().tolist()
        trace.append([step / 30, float(command[7]), *sample])
        settled = settled + 1 if sample[4] and sample[5] < .01 else 0
        if settled >= 31:
            reason = "settled_in_bowl"
            break
        _, _, terminated, _, _ = env.step(absolute_action(command, env.device))
        if bool(terminated[0]):
            reason = "terminated"
            break
    trace = np.asarray(trace)
    first = lambda indices: int(indices[0]) if len(indices) else None
    measured = sustained(trace[:, 2] >= trace[0, 2] + .05)
    command = sustained(trace[:, 1] >= .05)
    contact = first(np.flatnonzero(trace[:, 3:5].max(axis=1) > .2))
    between = first(np.flatnonzero(trace[:, 5]))
    return {"success": reason == "settled_in_bowl", "reason": reason, "steps": len(trace),
            "start_ik_error_mm": 1000 * residual, "first_command_tick": command,
            "first_measured_close_tick": measured, "first_force_contact_tick": contact,
            "first_geometric_entry_tick": between,
            "measured_early": measured is not None and (contact is None or measured + 1 < contact),
            "command_early": command is not None and (between is None or command + 1 < between)}, trace


def rollout_suite(env, args, pad_offsets, yaw):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    command = [str(args.lerobot_python.resolve()), "-u", str(OUT / "evaluate.py"), "worker",
               "--checkpoint", str(args.checkpoint.resolve()), "--variant", args.variant]
    digest = hashlib.sha256((args.checkpoint / "model.safetensors").read_bytes()).hexdigest()
    manifest = {"checkpoint": str(args.checkpoint.resolve()), "sha256": digest, "variant": args.variant,
                "max_steps": args.max_steps, "pad_centres_in_finger_link_m": pad_offsets,
                "physics_device": str(env.device),
                "trace_columns": ["t_s", "jaw_command", "jaw_measured", "left_cube_force_n", "right_cube_force_n",
                                  "cube_between_fingers", "released_in_bowl", "cube_speed_mps",
                                  "cube_x_m", "cube_y_m", "cube_z_m", "tcp_x_m", "tcp_y_m", "tcp_z_m",
                                  "cube_across_m", "half_finger_span_m", "cube_lateral_m", "cube_depth_m",
                                  "lateral_reach_m", "depth_reach_m"],
                "render_interval_physics_ticks": env.cfg.sim.render_interval}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != json.loads(json.dumps(manifest)):
        raise ValueError("Existing rollout directory has a different checkpoint or setup")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env_vars = dict(os.environ)
    env_vars.pop("PYTHONHOME", None)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env_vars) as worker:
        for i, delta in enumerate(perturbations(max(args.count, args.first + args.count))):
            if i < args.first:
                continue
            result_file = output / f"rollout-{i:02d}.json"
            if result_file.exists():
                continue
            report, trace = run_rollout(env, worker, pad_offsets, delta, yaw, args.max_steps)
            np.save(output / f"rollout-{i:02d}.npy", trace)
            report.update(perturbation=i, delta_xyz_yaw_deg=delta.tolist())
            result_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(i, report, flush=True)
        worker.stdin.close()


def replay_pilot(env, output, offsets, yaw, max_steps):
    with np.load(OUT / "audit/trial-00.npz") as data:
        jaw = ((850 - data["measured"]) / 854).clip(0, 1)
        replay = np.column_stack((data["joint"], jaw)).astype(np.float32)
    result, trace = run_rollout(env, None, offsets, np.zeros(6), yaw, min(max_steps, len(replay) - 1), replay)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "trace.npy", trace)
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)


def main():
    if sys.argv[1:] == ["local-robot"]:
        robot, offsets = local_robot()
        (OUT / "offline-robot.json").write_text(json.dumps({"robot": str(robot), "offsets": offsets}),
                                                encoding="utf-8")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("matched", "rollout", "pilot-control"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--real", type=Path, default=OUT / "matched-real.npz")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--lerobot-python", type=Path, default=ROOT / ".venv/Scripts/python.exe")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=STEPS)
    add_launcher_args(parser)
    args = parser.parse_args()
    os.environ.update(OMNI_KIT_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")
    # Loading pxr from standalone Python before Kit loads incompatible USD DLLs.
    subprocess.run([sys.executable, __file__, "local-robot"], check=True)
    asset = read_json(OUT / "offline-robot.json")
    cfg, yaw = config(args, Path(asset["robot"]))
    with launch_simulation(cfg, args):
        import gymnasium as gym
        env = gym.make("XArm7-LabPlace-IK-v0", cfg=cfg)
        try:
            if args.mode == "matched":
                render_matched(env.unwrapped, args.real, args.output)
            elif args.mode == "rollout":
                rollout_suite(env.unwrapped, args, asset["offsets"], yaw)
            else:
                replay_pilot(env.unwrapped, args.output, asset["offsets"], yaw, args.max_steps)
        finally:
            env.close()


if __name__ == "__main__":
    main()
