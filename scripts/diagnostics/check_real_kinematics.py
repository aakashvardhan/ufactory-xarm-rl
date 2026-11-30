"""Compare the simulated xArm7 kinematics with the real controller's own reports. Sends nothing to the robot.

Every recorded real sample (joint angles + the TCP pose the controller computed from them) is loaded into the
simulated arm. The script compares the simulated TCP, in the robot base frame, with the reported one. This
checks the robot model, the joint conventions and wrapping, and the 172 mm TCP offset against the real arm.

Sources: assets/calibration/manual_trajectories/*/trajectory.csv, manual_waypoints/*.json and the hardware
record's controller reports (assets/calibration/hardware/*/arm_reports.jsonl).

Usage: C:\IsaacLab3\.venv\Scripts\python.exe scripts\diagnostics\check_real_kinematics.py
"""
import argparse
import csv
import glob
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args = parser.parse_args()
args.require_kit = True
_kit = launch_simulation(None, args)  # keep a reference: collecting the context manager closes Kit
_kit.__enter__()

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

from xarm_twin.assets import TCP_OFFSET, XARM7_CFG  # noqa: E402

CAL = os.path.join(ROOT, "assets", "calibration")
STEPS = 100  # PD settling after writing joint state; 5 steps left up to 3 deg of transient error


def load_samples():
    """[(label, joints_deg[7], tcp_mm_deg[6])], de-duplicated."""
    samples = []
    for path in glob.glob(os.path.join(CAL, "manual_trajectories", "*", "trajectory.csv")):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                samples.append((os.path.basename(os.path.dirname(path)),
                                [float(row[f"joint{i}_deg"]) for i in range(1, 8)],
                                [float(row[k]) for k in ("tcp_x_mm", "tcp_y_mm", "tcp_z_mm", "tcp_roll_deg",
                                                         "tcp_pitch_deg", "tcp_yaw_deg")]))
    for path in glob.glob(os.path.join(CAL, "manual_waypoints", "*.json")):
        with open(path, encoding="utf-8") as f:
            w = json.load(f)
        samples.append((w["label"], w["joint_angles_deg"], w["tcp_pose_mm_deg"]))
    for path in glob.glob(os.path.join(CAL, "hardware", "*", "arm_reports.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)["message"]
                if m.get("cmd") == "devices_status_report":
                    d = m["data"]  # positional report: [17] TCP pose (mm, deg), [18] joint angles (deg)
                    samples.append(("hardware_" + os.path.basename(os.path.dirname(path)), d[18], d[17]))
    unique, seen = [], set()
    for s in samples:
        key = tuple(round(v, 2) for v in s[1])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def main():
    samples = load_samples()
    n = len(samples)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=args.device))
    robots = []
    for i in range(n):
        robots.append(Articulation(XARM7_CFG.replace(
            prim_path=f"/World/Robot_{i}", init_state=XARM7_CFG.init_state.replace(pos=(2.0 * i, 0.0, 0.0)))))
    sim.reset()
    robot = robots[0]
    arm = [robot.joint_names.index(f"joint{i}") for i in range(1, 8)]
    lim = np.degrees(robot.data.joint_pos_limits.torch[0, arm].cpu().numpy())
    print("SIM joint limits (deg):", {f"joint{i + 1}": tuple(np.round(lim[i], 1)) for i in range(7)}, flush=True)

    outside = []
    for k, (label, joints, _) in enumerate(samples):
        for i, q in enumerate(joints):
            if not lim[i, 0] <= q <= lim[i, 1]:
                outside.append((k, label, f"joint{i + 1}", q))
    for k, label, j, q in outside:
        print(f"KIN WARN sample {k} ({label}): {j} = {q:.1f} deg is outside the simulated limits", flush=True)

    for k, (label, joints, _) in enumerate(samples):
        r = robots[k]
        q = r.data.default_joint_pos.torch.clone()
        q[0, arm] = torch.tensor(np.radians(joints), dtype=q.dtype, device=q.device)
        r.write_joint_position_to_sim_index(position=q)
        r.actuators.target_command.set_position_index(value=q)
    for _ in range(STEPS):
        for r in robots:
            r.write_data_to_sim()
        sim.step(render=False)
        for r in robots:
            r.update(0.01)

    pos_err, rot_err, rows = [], [], []
    offsets = []
    for k, (label, joints, tcp) in enumerate(samples):
        r = robots[k]
        bi = r.body_names.index("xarm_gripper_base_link")
        root_p = r.data.root_pos_w.torch[0].cpu().numpy()
        root_q = r.data.root_quat_w.torch[0].cpu().numpy()  # x, y, z, w
        body_p = r.data.body_pos_w.torch[0, bi].cpu().numpy()
        body_q = r.data.body_quat_w.torch[0, bi].cpu().numpy()
        r_root, r_body = Rotation.from_quat(root_q), Rotation.from_quat(body_q)
        sim_tcp = r_root.inv().apply(body_p + r_body.apply([0.0, 0.0, TCP_OFFSET]) - root_p)
        sim_rot = r_root.inv() * r_body
        real_rot = Rotation.from_euler("xyz", tcp[3:], degrees=True)  # xArm: R = Rz(yaw) Ry(pitch) Rx(roll)
        actual = np.degrees(r.data.joint_pos.torch[0, arm].cpu().numpy())
        pos_err.append(np.linalg.norm(sim_tcp * 1000 - np.array(tcp[:3])))
        rot_err.append(np.degrees((real_rot.inv() * sim_rot).magnitude()))
        offsets.append((real_rot.inv() * sim_rot).as_rotvec())
        rows.append((k, label, np.abs(actual - np.array(joints)).max(), sim_tcp * 1000, tcp[:3]))
        if k == 0:
            print("KIN sample 0 per-joint hold error (sim - commanded, deg):", np.round(actual - np.array(joints), 3),
                  "drive_joint", round(float(np.degrees(r.data.joint_pos.torch[0, r.joint_names.index('drive_joint')].item())), 2),
                  flush=True)

    pos_err, rot_err = np.array(pos_err), np.array(rot_err)
    for k, label, held, sim_mm, real_mm in rows[:: max(1, n // 8)]:
        print(f"KIN sample {k:3d} {label[:34]:34s} joint hold err {held:.2f} deg  sim TCP "
              f"{np.round(sim_mm, 1)} mm  real {np.round(real_mm, 1)} mm  |d| {pos_err[k]:.1f} mm, rot {rot_err[k]:.2f} deg",
              flush=True)
    mean_offset = Rotation.from_rotvec(np.mean(offsets, axis=0))
    print(f"KIN SUMMARY {n} real samples: TCP position error mean {pos_err.mean():.1f} mm, max {pos_err.max():.1f} mm; "
          f"orientation error mean {rot_err.mean():.2f} deg, max {rot_err.max():.2f} deg; "
          f"mean tool-frame rotation offset {np.round(mean_offset.as_euler('xyz', degrees=True), 2)} deg (xyz)",
          flush=True)
    ok = pos_err.max() < 5.0 and rot_err.max() < 1.0 and not outside
    print(f"CHECK_REAL_KINEMATICS {'OK' if ok else 'MISMATCH'}", flush=True)
    sys.stdout.flush()
    os._exit(0)  # closing Kit can hang on Windows once a SimulationContext exists


if __name__ == "__main__":
    main()
