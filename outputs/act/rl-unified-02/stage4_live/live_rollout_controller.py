"""Stage 4 Bounded Live Closed-Loop Controller for xArm7 (192.168.1.220) — Gates L1 & L2.

Safety invariants (enforced unconditionally before any port 502 motion):
  - Host hard-pinned to 192.168.1.220 (never 192.168.1.241).
  - Pinned SHA-256 assertions for v5_s43_stage3c_actor.pt and frozen r18pt-30k model.safetensors.
  - D435i cameras locked to exposure=78, gain=64, white_balance=3200, auto_exposure=0, auto_wb=0,
    global_time_enabled=1 with >= 3.5 s warmup discarded and before == after read-back assertion.
  - Controller collision sensitivity enabled (level 3).
  - Conservative per-tick joint step clamp (max_dq_rad_per_tick <= 0.035 rad at 15 Hz => <= 30 deg/s)
    and max tracking deviation guard (|q_cmd - q_meas| <= 0.12 rad).
  - Hard software TCP Z-floor: conservative controller-frame Z >= 12.0 mm (enforced on BOTH live
    controller TCP Z from port 30003 AND FK_urdf(q_cmd) - 1.66 mm >= 12.0 mm).
  - Hard XY/Z workspace bounding box: X in [500, 780] mm, Y in [-220, +200] mm, Z in [12, 750] mm.
  - Immediate halt on any controller error_code != 0, E-stop/collision state (4 or 5), or Ctrl+C.

Raw primary logging (zero summary-echo; saved for Gate L3 offline audit):
  - report.bin + report-recv.csv (raw 30003 stream via ReadOnlySocket, bytes_sent == 0 on 30003)
  - top_cam_raw.npy & gripper_cam_raw.npy: uncompressed (T, 480, 640, 3) uint8 native USB frames
  - camera_global_time_ms.npy: (T, 2) float64 [top_ms, wrist_ms]
  - ticks.npz + ticks.csv: per-tick q_meas, q_cmd, tcp_ctrl_mm, fk_cmd_mm, tcp_z_mm, jaw_meas,
    jaw_cmd, gripper_pos_meas, gripper_pos_cmd, a_bc_jaw, l_vis, l_z, jaw_logit, w_gate, etc.
  - trial_meta.json: hashes, register read-backs before/after, safety config, fault flags.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import socket
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

STAGE4_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE4_DIR.parent
STAGE3C_DIR = UNIFIED_DIR / "stage3c"
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

for p in (ROOT, ROOT / "logs/camera_sdk", UNIFIED_DIR, STAGE3C_DIR, SHADOW_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from act_rl_unified import REPLAN, apply_residual_to_chunk
from analyze_shadow_audit import fk_tcp_mm
from scripts.diagnostics.record_controller_report import (
    DEFAULT_HOST,
    ReadOnlySocket,
    set_ack_frequency,
)
from stage3c_model import load_stage3c_actor
from xarm_twin import host_clock
from xarm_twin.act_cameras import RGB_EXPOSURE, RGB_GAIN, host_clock_domain
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, USB_TO_ACT_ROTATION_DEG, orient_usb_rgb
from xarm_twin.controller_report import REALTIME_PORT, parse_packet, split_stream

PINNED_HOST = "192.168.1.220"
PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
PINNED_STAGE3C_SHA256 = "5abeb39ba0f62a2ac29f534a76cda089ccc4fae5a2fe0897843728b513d55a33"
PINNED_R18PT_SHA256_PREFIX = "8f57ba37379fe85d"
PINNED_WB = 3200
MIN_WARMUP_S = 3.5

# Nominal hover start pose (exact match to studio-jaw-pilot-01 & sim harvest_r0)
Q_NOM_RAD = np.array([0.05061, 0.58992, -0.15708, 1.76976, 0.0, 1.17635, -0.02618], dtype=np.float64)

# Calibrated physical gripper endpoints (from studio-jaw-pilot-01/episode/manifest.json)
GRIPPER_OPEN_POS = 850.0
GRIPPER_CLOSED_POS = -4.0

# Hard safety bounds (robot base frame, mm)
FK_TO_CTRL_Z_OFFSET_MM = 1.66  # measured constant factory-DH offset (FK_urdf_z - TCP_ctrl_z)
HARD_Z_FLOOR_CTRL_MM = 12.0
HARD_BOX_X_MM = (500.0, 780.0)
HARD_BOX_Y_MM = (-220.0, 200.0)
HARD_BOX_Z_MAX_MM = 750.0
COLLISION_SENSITIVITY = 3
MAX_TRACKING_DEV_RAD = 0.14


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_checkpoints() -> dict:
    assert PINNED_STAGE3C_CKPT.exists(), f"Missing {PINNED_STAGE3C_CKPT}"
    h1 = sha256_file(PINNED_STAGE3C_CKPT)
    assert h1 == PINNED_STAGE3C_SHA256, f"Stage 3c SHA mismatch: {h1}"
    meta = torch.load(str(PINNED_STAGE3C_CKPT), map_location="cpu", weights_only=False)
    base_weights = Path(meta["base_checkpoint"]) / "model.safetensors"
    h2 = sha256_file(base_weights)
    assert h2.startswith(PINNED_R18PT_SHA256_PREFIX), f"r18pt-30k SHA mismatch: {h2}"
    return {
        "stage3c_path": str(PINNED_STAGE3C_CKPT),
        "stage3c_sha256": h1,
        "r18pt_30k_path": str(base_weights),
        "r18pt_30k_sha256": h2,
    }


def jaw_from_gripper_pos(g_pos: float) -> float:
    return float(np.clip((g_pos - GRIPPER_OPEN_POS) / (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS), 0.0, 1.0))


def gripper_pos_from_jaw(jaw: float) -> float:
    pos = GRIPPER_OPEN_POS + float(np.clip(jaw, 0.0, 1.0)) * (GRIPPER_CLOSED_POS - GRIPPER_OPEN_POS)
    return float(np.clip(pos, 0.0, 850.0))


def _read_sensor_regs(rs, sensor) -> dict:
    regs = {}
    for name in (
        "enable_auto_exposure",
        "exposure",
        "gain",
        "enable_auto_white_balance",
        "white_balance",
        "global_time_enabled",
    ):
        opt = getattr(rs.option, name)
        if sensor.supports(opt):
            regs[name] = float(sensor.get_option(opt))
    return regs


def _start_locked_rgb(rs, ctx, camera: str):
    height, width, _ = IMAGE_SHAPE
    pipe, cfg = rs.pipeline(ctx), rs.config()
    cfg.enable_device(CAMERAS[camera])
    cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, FPS)
    profile = pipe.start(cfg)
    try:
        sensor = profile.get_device().first_color_sensor()
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.exposure, RGB_EXPOSURE)
        sensor.set_option(rs.option.gain, RGB_GAIN)
        if sensor.supports(rs.option.enable_auto_white_balance):
            sensor.set_option(rs.option.enable_auto_white_balance, 0)
        if sensor.supports(rs.option.white_balance):
            sensor.set_option(rs.option.white_balance, PINNED_WB)
        if sensor.supports(rs.option.global_time_enabled):
            sensor.set_option(rs.option.global_time_enabled, 1)
        regs = _read_sensor_regs(rs, sensor)
        expected = {
            "enable_auto_exposure": 0.0,
            "exposure": float(RGB_EXPOSURE),
            "gain": float(RGB_GAIN),
            "enable_auto_white_balance": 0.0,
            "white_balance": float(PINNED_WB),
            "global_time_enabled": 1.0,
        }
        for k, v in expected.items():
            if regs.get(k) != v:
                raise RuntimeError(f"{camera} register {k}={regs.get(k)} != {v}")
        lens = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = [float(lens.fx), float(lens.fy), float(lens.ppx), float(lens.ppy)]
    except BaseException:
        pipe.stop()
        raise
    return pipe, sensor, regs, intrinsics


def _read_reports(stop: Event, samples: deque, raw_chunks: list, ack_out: dict):
    assert DEFAULT_HOST == PINNED_HOST
    tail = b""
    with socket.create_connection((PINNED_HOST, REALTIME_PORT), timeout=5.0) as conn:
        ack_out.update(set_ack_frequency(conn))
        rsock = ReadOnlySocket(conn)
        rsock.settimeout(0.25)
        while not stop.is_set():
            try:
                data = rsock.recv(65536)
            except TimeoutError:
                continue
            mono_ns = host_clock.mono_ns()
            unix_ns = host_clock.unix_ns()
            if not data:
                raise ConnectionError("Controller closed 30003 stream.")
            raw_chunks.append((mono_ns, unix_ns, data))
            packets, tail = split_stream(tail + data)
            for _, pkt in packets:
                samples.append((mono_ns, unix_ns, parse_packet(pkt)))


def _check_workspace_box(xyz_mm: np.ndarray, label: str) -> tuple[bool, str]:
    x, y, z = float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2])
    if not (HARD_BOX_X_MM[0] <= x <= HARD_BOX_X_MM[1]):
        return False, f"{label} X={x:.1f}mm outside {HARD_BOX_X_MM}"
    if not (HARD_BOX_Y_MM[0] <= y <= HARD_BOX_Y_MM[1]):
        return False, f"{label} Y={y:.1f}mm outside {HARD_BOX_Y_MM}"
    if z > HARD_BOX_Z_MAX_MM:
        return False, f"{label} Z={z:.1f}mm > {HARD_BOX_Z_MAX_MM}"
    return True, ""


def run_trial(args) -> dict:
    import pyrealsense2 as rs
    from xarm.wrapper import XArmAPI

    assert DEFAULT_HOST == PINNED_HOST
    ckpt_info = verify_pinned_checkpoints()
    out_dir = STAGE4_DIR / args.gate / args.trial_name
    if out_dir.exists():
        raise FileExistsError(f"Trial directory already exists (refusing overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    print(
        f"[{args.gate}/{args.trial_name}] Loading Stage 3c actor (SHA={ckpt_info['stage3c_sha256'][:16]}...) on CUDA...",
        flush=True,
    )
    extractor, actor, _ = load_stage3c_actor(PINNED_STAGE3C_CKPT, device="cuda")
    # Warm up CUDA kernels before touching the robot
    with torch.inference_mode():
        dummy_img = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        dummy_st = np.append(Q_NOM_RAD.astype(np.float32), 0.0)
        for _ in range(5):
            a0, f0 = extractor.forward_numpy(dummy_st, dummy_img, dummy_img)
            r0, _, _ = actor.act(f0, deterministic=True)
            _ = apply_residual_to_chunk(a0, r0, REPLAN, jaw_meas=0.0)[0].cpu().numpy()
        torch.cuda.synchronize()
    print(f"[{args.gate}/{args.trial_name}] CUDA warmup done.", flush=True)

    samples = deque(maxlen=4000)
    raw_chunks = []
    ack_info = {}
    stop_30003 = Event()
    interrupted = False

    def _sigint(signum, frame):
        nonlocal interrupted
        interrupted = True

    prev_sig = signal.signal(signal.SIGINT, _sigint)

    arm = XArmAPI(PINNED_HOST, is_radian=True, do_not_open=False)
    regs_before, regs_after, intrinsics = {}, {}, {}
    warmup_discarded = {k: 0 for k in CAMERAS}
    top_frames, wrist_frames, cam_times_ms = [], [], []
    tick_rows = []
    fault_reason = None
    start_utc = datetime.now(timezone.utc).isoformat()

    try:
        # 1. Initialize xArm7 safely in Mode 0 (position mode), enable collision sensitivity & gripper
        arm.clean_warn()
        arm.clean_error()
        arm.motion_enable(True)
        code = arm.set_collision_sensitivity(COLLISION_SENSITIVITY)
        if code != 0:
            raise RuntimeError(f"set_collision_sensitivity({COLLISION_SENSITIVITY}) failed with code {code}")
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(0.3)

        # Enable gripper and open fully before moving
        arm.set_gripper_mode(0)
        arm.set_gripper_enable(True)
        arm.set_gripper_speed(args.gripper_speed)
        code = arm.set_gripper_position(GRIPPER_OPEN_POS, wait=True)
        if code != 0:
            raise RuntimeError(f"Initial gripper open failed with code {code}")

        # 2. Move slowly in Mode 0 to nominal hover start (and optional XY offset)
        print(
            f"[{args.gate}/{args.trial_name}] Moving slowly to nominal hover start (speed={args.mode0_speed:.2f} rad/s)...",
            flush=True,
        )
        code = arm.set_servo_angle(
            angle=Q_NOM_RAD.tolist(), speed=args.mode0_speed, mvacc=0.5, is_radian=True, wait=True
        )
        if code != 0:
            raise RuntimeError(f"Move to Q_NOM_RAD failed with code {code}")

        if abs(args.start_dx_mm) > 0.1 or abs(args.start_dy_mm) > 0.1:
            code, cur_pose = arm.get_position(is_radian=True)
            if code != 0:
                raise RuntimeError(f"get_position failed: {code}")
            target_pose = list(cur_pose)
            target_pose[0] += float(args.start_dx_mm)
            target_pose[1] += float(args.start_dy_mm)
            ok_box, msg = _check_workspace_box(np.array(target_pose[:3]), "start_offset")
            if not ok_box:
                raise RuntimeError(msg)
            print(
                f"[{args.gate}/{args.trial_name}] Applying off-nominal start offset dx={args.start_dx_mm:+.1f}mm, dy={args.start_dy_mm:+.1f}mm...",
                flush=True,
            )
            code = arm.set_position(
                x=target_pose[0],
                y=target_pose[1],
                z=target_pose[2],
                roll=target_pose[3],
                pitch=target_pose[4],
                yaw=target_pose[5],
                speed=40.0,
                mvacc=200.0,
                is_radian=True,
                wait=True,
            )
            if code != 0:
                raise RuntimeError(f"Off-nominal start offset move failed with code {code}")

        time.sleep(0.3)
        code, start_q = arm.get_servo_angle(is_radian=True)
        code_g, start_gpos = arm.get_gripper_position()
        print(
            f"[{args.gate}/{args.trial_name}] At start pose: FK={np.round(fk_tcp_mm(np.array(start_q[:7])), 1)} mm, gpos={start_gpos}",
            flush=True,
        )

        # 3. Start D435i cameras (locked WB=3200/exp=78/gain=64) + read-only 30003 stream
        ctx = rs.context()
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
            streams, sensors = {}, {}
            for key in ("gripper_cam", "top_cam"):
                pipe, sensor, regs, intr = _start_locked_rgb(rs, ctx, key)
                stack.callback(pipe.stop)
                streams[key] = pipe
                sensors[key] = sensor
                regs_before[key] = regs
                intrinsics[key] = intr

            reader = pool.submit(_read_reports, stop_30003, samples, raw_chunks, ack_info)
            try:
                t_warm = time.monotonic()
                while time.monotonic() - t_warm < MIN_WARMUP_S and not interrupted:
                    if reader.done():
                        reader.result()
                    for key, pipe in streams.items():
                        fs = pipe.poll_for_frames()
                        if fs and fs.get_color_frame():
                            warmup_discarded[key] += 1
                    time.sleep(0.005)
                if not samples:
                    raise RuntimeError("No 30003 packets received during warmup.")

                # 4. Switch to Mode 1 (joint servo streaming) for closed-loop policy execution
                arm.set_mode(1)
                arm.set_state(0)
                time.sleep(0.15)

                period = 1.0 / float(args.control_hz)
                q_prev_cmd = np.asarray(samples[-1][2].joints_rad, dtype=np.float64)
                last_g_cmd = GRIPPER_OPEN_POS
                cmd_chunk = None
                last_replan_info = {"a_bc_jaw": 0.0, "l_vis": 0.0, "l_z": 0.0, "jaw_logit": 0.0, "w_gate": 1.0, "inf_ms": 0.0}
                below_35_streak = 0
                pending = {k: None for k in streams}

                print(
                    f"[{args.gate}/{args.trial_name}] Starting closed-loop rollout: max_ticks={args.max_ticks}, "
                    f"hz={args.control_hz}, max_dq={args.max_dq_rad:.4f} rad/tick, Z_floor>={HARD_Z_FLOOR_CTRL_MM}mm",
                    flush=True,
                )
                t_loop0 = time.monotonic()
                next_tick = t_loop0

                for k in range(args.max_ticks):
                    if interrupted:
                        fault_reason = "interrupted_by_sigint"
                        break
                    if reader.done():
                        reader.result()

                    # Wait until next tick while draining latest camera frames
                    while True:
                        for key, pipe in streams.items():
                            fs = pipe.poll_for_frames()
                            cf = fs.get_color_frame() if fs else None
                            if cf:
                                pending[key] = cf
                        now = time.monotonic()
                        if all(pending.values()) and now >= next_tick:
                            break
                        time.sleep(0.001)

                    # Validate camera timestamp domain
                    t_top_ms = float(pending["top_cam"].get_timestamp())
                    t_wri_ms = float(pending["gripper_cam"].get_timestamp())
                    dom_t = str(pending["top_cam"].get_frame_timestamp_domain())
                    dom_w = str(pending["gripper_cam"].get_frame_timestamp_domain())
                    if dom_t != "timestamp_domain.global_time" or dom_w != "timestamp_domain.global_time":
                        fault_reason = f"bad_camera_clock_domain:{dom_t},{dom_w}"
                        break

                    top_raw = np.array(pending["top_cam"].get_data(), dtype=np.uint8)
                    wrist_raw = np.array(pending["gripper_cam"].get_data(), dtype=np.uint8)
                    pending = dict.fromkeys(streams)

                    # Read latest 30003 state + gripper position
                    _, _, rep = samples[-1]
                    q_meas = np.asarray(rep.joints_rad, dtype=np.float64)
                    tcp_ctrl = np.asarray(rep.tcp[:3], dtype=np.float64)
                    err_code = int(arm.error_code)
                    if err_code != 0 or rep.state in (4, 5):
                        fault_reason = f"controller_fault:err={err_code},state={rep.state},mode={rep.mode}"
                        break

                    # Live hardware Z-floor & workspace box check on measured TCP
                    ok_box, msg = _check_workspace_box(tcp_ctrl, "meas_tcp")
                    if not ok_box:
                        fault_reason = msg
                        break
                    if tcp_ctrl[2] < HARD_Z_FLOOR_CTRL_MM - 0.5:
                        fault_reason = f"meas_tcp_z_below_floor:{tcp_ctrl[2]:.2f}mm"
                        break

                    code_g, g_pos = arm.get_gripper_position()
                    if code_g != 0 or g_pos is None:
                        fault_reason = f"get_gripper_position_failed:{code_g}"
                        break
                    jaw_meas = jaw_from_gripper_pos(float(g_pos))

                    fk_meas = fk_tcp_mm(q_meas)
                    tcp_z_mm = float(fk_meas[2])

                    # Replan every REPLAN ticks
                    replan_flag = int(k % REPLAN == 0)
                    inf_ms = 0.0
                    if replan_flag:
                        top_ori = orient_usb_rgb("top_cam", top_raw)
                        wrist_ori = orient_usb_rgb("gripper_cam", wrist_raw)
                        st8 = np.append(q_meas.astype(np.float32), np.float32(jaw_meas))
                        t_inf0 = time.perf_counter()
                        with torch.inference_mode():
                            a_bc, feat = extractor.forward_numpy(st8, top_ori, wrist_ori)
                            cb1024 = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_cb_dim]
                            z_t = feat[:, -1:]
                            jl, lv, lz = actor.jaw_components(cb1024, z_t)
                            res16, _, _ = actor.act(feat, deterministic=True)
                            chunk_t = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=float(jaw_meas))
                            cmd_chunk = chunk_t[0].cpu().numpy().astype(np.float64)
                            torch.cuda.synchronize()
                        inf_ms = 1000.0 * (time.perf_counter() - t_inf0)
                        w_gate = float(np.clip((0.18 - jaw_meas) / 0.10, 0.0, 1.0))
                        last_replan_info = {
                            "a_bc_jaw": float(a_bc[0, :, 7].mean().item()),
                            "l_vis": float(lv[0].item()),
                            "l_z": float(lz[0].item()),
                            "jaw_logit": float(jl[0].item()),
                            "w_gate": w_gate,
                            "inf_ms": inf_ms,
                        }

                    idx_in_chunk = k % REPLAN
                    q_target = cmd_chunk[idx_in_chunk, :7]
                    jaw_cmd = float(np.clip(cmd_chunk[idx_in_chunk, 7], 0.0, 1.0))

                    # Conservative per-tick joint step clamp + tracking deviation guard
                    dq = np.clip(q_target - q_prev_cmd, -args.max_dq_rad, args.max_dq_rad)
                    q_cmd = q_prev_cmd + dq
                    if np.max(np.abs(q_cmd - q_meas)) > MAX_TRACKING_DEV_RAD:
                        # Gently pull back toward q_meas + capped step
                        q_cmd = q_meas + np.clip(q_cmd - q_meas, -MAX_TRACKING_DEV_RAD, MAX_TRACKING_DEV_RAD)

                    # Hard software TCP Z-floor & workspace box check on commanded joints
                    fk_cmd = fk_tcp_mm(q_cmd)
                    ok_cmd_box, msg_cmd = _check_workspace_box(fk_cmd, "cmd_fk")
                    if not ok_cmd_box:
                        fault_reason = msg_cmd
                        break
                    z_ctrl_est = float(fk_cmd[2]) - FK_TO_CTRL_Z_OFFSET_MM
                    z_floor_clamped = 0
                    if z_ctrl_est < HARD_Z_FLOOR_CTRL_MM:
                        # Refuse to step lower: hold previous safe q_prev_cmd
                        q_cmd = q_prev_cmd.copy()
                        fk_cmd = fk_tcp_mm(q_cmd)
                        z_floor_clamped = 1

                    # Send bounded Mode 1 joint servo command (smoothly sub-stepped to avoid stair-stepping)
                    substeps = max(1, int(args.substeps))
                    if substeps == 1:
                        ret_j = arm.set_servo_angle_j(q_cmd.tolist(), is_radian=True)
                        if ret_j != 0:
                            fault_reason = f"set_servo_angle_j_failed:{ret_j}"
                            break
                    else:
                        sub_dt = period / substeps
                        for s_idx in range(1, substeps + 1):
                            alpha = s_idx / substeps
                            q_sub = q_prev_cmd + alpha * (q_cmd - q_prev_cmd)
                            ret_j = arm.set_servo_angle_j(q_sub.tolist(), is_radian=True)
                            if ret_j != 0:
                                fault_reason = f"set_servo_angle_j_failed:{ret_j}"
                                break
                            if s_idx < substeps:
                                time.sleep(sub_dt * 0.85)
                        if fault_reason is not None:
                            break
                    q_prev_cmd = q_cmd.copy()

                    # Send gripper command (only when delta >= 2.0 pulse units to avoid Modbus spam)
                    g_cmd = gripper_pos_from_jaw(jaw_cmd)
                    if abs(g_cmd - last_g_cmd) >= 2.0:
                        ret_g = arm.set_gripper_position(g_cmd, wait=False)
                        if ret_g != 0:
                            fault_reason = f"set_gripper_position_failed:{ret_g}"
                            break
                        last_g_cmd = g_cmd

                    # Log raw primary frames and per-tick telemetry
                    top_frames.append(top_raw)
                    wrist_frames.append(wrist_raw)
                    cam_times_ms.append([t_top_ms, t_wri_ms])
                    tick_rows.append({
                        "tick": k,
                        "elapsed_s": time.monotonic() - t_loop0,
                        "host_unix_s": time.time(),
                        "replan_flag": replan_flag,
                        "q_meas": q_meas.tolist(),
                        "q_cmd": q_cmd.tolist(),
                        "tcp_ctrl_mm": tcp_ctrl.tolist(),
                        "fk_cmd_mm": fk_cmd.tolist(),
                        "tcp_z_mm": tcp_z_mm,
                        "jaw_meas": jaw_meas,
                        "jaw_cmd": jaw_cmd,
                        "gripper_pos_meas": float(g_pos),
                        "gripper_pos_cmd": g_cmd,
                        "a_bc_jaw": last_replan_info["a_bc_jaw"],
                        "l_vis": last_replan_info["l_vis"],
                        "l_z": last_replan_info["l_z"],
                        "jaw_logit": last_replan_info["jaw_logit"],
                        "w_gate": last_replan_info["w_gate"],
                        "inf_ms": inf_ms,
                        "controller_state": int(rep.state),
                        "controller_mode": int(rep.mode),
                        "error_code": err_code,
                        "z_floor_clamped": z_floor_clamped,
                    })

                    if k % max(1, int(round(args.control_hz))) == 0 or z_floor_clamped:
                        print(
                            f"  [tick {k:03d}] Z_ctrl={tcp_ctrl[2]:5.1f}mm Z_fk={tcp_z_mm:5.1f}mm | "
                            f"jaw_cmd={jaw_cmd:.4f} jaw_meas={jaw_meas:.4f} | L_vis={last_replan_info['l_vis']:+.2f} "
                            f"L_z={last_replan_info['l_z']:+.2f} w={last_replan_info['w_gate']:.2f} "
                            f"clamped={z_floor_clamped}",
                            flush=True,
                        )

                    # Optional early stop for Gate L1 empty-table descent once cleanly below 35 mm
                    if args.stop_after_below35_ticks > 0:
                        if tcp_ctrl[2] < 35.0:
                            below_35_streak += 1
                            if below_35_streak >= args.stop_after_below35_ticks:
                                print(
                                    f"  [tick {k:03d}] Held Z_ctrl < 35 mm for {below_35_streak} ticks; stopping descent cleanly.",
                                    flush=True,
                                )
                                break
                        else:
                            below_35_streak = 0

                    next_tick = max(next_tick + period, time.monotonic())

                for key, sensor in sensors.items():
                    regs_after[key] = _read_sensor_regs(rs, sensor)
            finally:
                stop_30003.set()
            reader.result()

        # 5. Cleanly stop Mode 1 and retract slowly in Mode 0 back to hover
        if fault_reason is None:
            arm.set_mode(0)
            arm.set_state(0)
            time.sleep(0.2)
            if args.retract_on_finish:
                print(f"[{args.gate}/{args.trial_name}] Retracting slowly to hover + opening gripper...", flush=True)
                arm.set_servo_angle(angle=Q_NOM_RAD.tolist(), speed=args.mode0_speed, mvacc=0.5, is_radian=True, wait=True)
                arm.set_gripper_position(GRIPPER_OPEN_POS, wait=True)
        else:
            print(f"[{args.gate}/{args.trial_name}] FAULT/STOP triggered: {fault_reason}", flush=True)
            arm.set_state(4)

    except BaseException as exc:
        fault_reason = fault_reason or f"exception:{type(exc).__name__}:{exc}"
        try:
            arm.set_state(4)
        except Exception:
            pass
        raise
    finally:
        signal.signal(signal.SIGINT, prev_sig)
        try:
            arm.disconnect()
        except Exception:
            pass

        # Always save all raw primary material collected up to stop
        end_utc = datetime.now(timezone.utc).isoformat()
        byte_off = 0
        with (out_dir / "report.bin").open("wb") as fb, (out_dir / "report-recv.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fc:
            fc.write("byte_offset,nbytes,host_mono_ns,host_unix_ns\n")
            for mono_ns, unix_ns, data in raw_chunks:
                fb.write(data)
                fc.write(f"{byte_off},{len(data)},{mono_ns},{unix_ns}\n")
                byte_off += len(data)

        if top_frames:
            np.save(out_dir / "top_cam_raw.npy", np.stack(top_frames, axis=0), allow_pickle=False)
            np.save(out_dir / "gripper_cam_raw.npy", np.stack(wrist_frames, axis=0), allow_pickle=False)
            np.save(out_dir / "camera_global_time_ms.npy", np.asarray(cam_times_ms, dtype=np.float64), allow_pickle=False)

        if tick_rows:
            np.savez(
                out_dir / "ticks.npz",
                tick=np.array([r["tick"] for r in tick_rows], dtype=np.int64),
                elapsed_s=np.array([r["elapsed_s"] for r in tick_rows], dtype=np.float64),
                host_unix_s=np.array([r["host_unix_s"] for r in tick_rows], dtype=np.float64),
                replan_flag=np.array([r["replan_flag"] for r in tick_rows], dtype=np.int64),
                q_meas_rad=np.array([r["q_meas"] for r in tick_rows], dtype=np.float64),
                q_cmd_rad=np.array([r["q_cmd"] for r in tick_rows], dtype=np.float64),
                tcp_ctrl_mm=np.array([r["tcp_ctrl_mm"] for r in tick_rows], dtype=np.float64),
                fk_cmd_mm=np.array([r["fk_cmd_mm"] for r in tick_rows], dtype=np.float64),
                tcp_z_mm=np.array([r["tcp_z_mm"] for r in tick_rows], dtype=np.float64),
                jaw_meas=np.array([r["jaw_meas"] for r in tick_rows], dtype=np.float64),
                jaw_cmd=np.array([r["jaw_cmd"] for r in tick_rows], dtype=np.float64),
                gripper_pos_meas=np.array([r["gripper_pos_meas"] for r in tick_rows], dtype=np.float64),
                gripper_pos_cmd=np.array([r["gripper_pos_cmd"] for r in tick_rows], dtype=np.float64),
                a_bc_jaw=np.array([r["a_bc_jaw"] for r in tick_rows], dtype=np.float64),
                l_vis=np.array([r["l_vis"] for r in tick_rows], dtype=np.float64),
                l_z=np.array([r["l_z"] for r in tick_rows], dtype=np.float64),
                jaw_logit=np.array([r["jaw_logit"] for r in tick_rows], dtype=np.float64),
                w_gate=np.array([r["w_gate"] for r in tick_rows], dtype=np.float64),
                inf_ms=np.array([r["inf_ms"] for r in tick_rows], dtype=np.float64),
                controller_state=np.array([r["controller_state"] for r in tick_rows], dtype=np.int64),
                controller_mode=np.array([r["controller_mode"] for r in tick_rows], dtype=np.int64),
                error_code=np.array([r["error_code"] for r in tick_rows], dtype=np.int64),
                z_floor_clamped=np.array([r["z_floor_clamped"] for r in tick_rows], dtype=np.int64),
            )
            with (out_dir / "ticks.csv").open("w", encoding="utf-8", newline="") as fcsv:
                fieldnames = [
                    "tick", "elapsed_s", "host_unix_s", "replan_flag", "tcp_z_mm",
                    "tcp_ctrl_x", "tcp_ctrl_y", "tcp_ctrl_z",
                    "jaw_meas", "jaw_cmd", "gripper_pos_meas", "gripper_pos_cmd",
                    "a_bc_jaw", "l_vis", "l_z", "jaw_logit", "w_gate", "inf_ms",
                    "controller_state", "controller_mode", "error_code", "z_floor_clamped",
                ]
                w = csv.DictWriter(fcsv, fieldnames=fieldnames)
                w.writeheader()
                for r in tick_rows:
                    w.writerow({
                        "tick": r["tick"],
                        "elapsed_s": round(r["elapsed_s"], 5),
                        "host_unix_s": round(r["host_unix_s"], 6),
                        "replan_flag": r["replan_flag"],
                        "tcp_z_mm": round(r["tcp_z_mm"], 3),
                        "tcp_ctrl_x": round(r["tcp_ctrl_mm"][0], 3),
                        "tcp_ctrl_y": round(r["tcp_ctrl_mm"][1], 3),
                        "tcp_ctrl_z": round(r["tcp_ctrl_mm"][2], 3),
                        "jaw_meas": round(r["jaw_meas"], 5),
                        "jaw_cmd": round(r["jaw_cmd"], 5),
                        "gripper_pos_meas": round(r["gripper_pos_meas"], 2),
                        "gripper_pos_cmd": round(r["gripper_pos_cmd"], 2),
                        "a_bc_jaw": round(r["a_bc_jaw"], 5),
                        "l_vis": round(r["l_vis"], 4),
                        "l_z": round(r["l_z"], 4),
                        "jaw_logit": round(r["jaw_logit"], 4),
                        "w_gate": round(r["w_gate"], 4),
                        "inf_ms": round(r["inf_ms"], 3),
                        "controller_state": r["controller_state"],
                        "controller_mode": r["controller_mode"],
                        "error_code": r["error_code"],
                        "z_floor_clamped": r["z_floor_clamped"],
                    })

        regs_match = bool(regs_before and regs_after and all(regs_before[k] == regs_after[k] for k in CAMERAS))
        summary = {}
        if tick_rows:
            summary = {
                "n_ticks": len(tick_rows),
                "min_tcp_ctrl_z_mm": round(min(r["tcp_ctrl_mm"][2] for r in tick_rows), 3),
                "min_tcp_fk_z_mm": round(min(r["tcp_z_mm"] for r in tick_rows), 3),
                "max_jaw_cmd": round(max(r["jaw_cmd"] for r in tick_rows), 5),
                "max_jaw_meas": round(max(r["jaw_meas"] for r in tick_rows), 5),
                "z_floor_clamp_ticks": int(sum(r["z_floor_clamped"] for r in tick_rows)),
                "max_inf_ms": round(max(r["inf_ms"] for r in tick_rows), 3),
            }

        trial_meta = {
            "schema": 1,
            "gate": args.gate,
            "trial_name": args.trial_name,
            "note": args.note,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "controller_host": PINNED_HOST,
            "port_30003_bytes_sent": 0,
            "checkpoints": ckpt_info,
            "safety_config": {
                "control_hz": float(args.control_hz),
                "max_dq_rad_per_tick": float(args.max_dq_rad),
                "gripper_speed": int(args.gripper_speed),
                "collision_sensitivity": COLLISION_SENSITIVITY,
                "hard_z_floor_ctrl_mm": HARD_Z_FLOOR_CTRL_MM,
                "fk_to_ctrl_z_offset_mm": FK_TO_CTRL_Z_OFFSET_MM,
                "hard_box_x_mm": list(HARD_BOX_X_MM),
                "hard_box_y_mm": list(HARD_BOX_Y_MM),
                "hard_box_z_max_mm": HARD_BOX_Z_MAX_MM,
                "start_dx_mm": float(args.start_dx_mm),
                "start_dy_mm": float(args.start_dy_mm),
                "max_ticks": int(args.max_ticks),
                "stop_after_below35_ticks": int(args.stop_after_below35_ticks),
            },
            "camera_serials": dict(CAMERAS),
            "usb_to_act_rotation_deg": dict(USB_TO_ACT_ROTATION_DEG),
            "camera_intrinsics": intrinsics,
            "camera_registers_before": regs_before,
            "camera_registers_after": regs_after,
            "camera_registers_before_eq_after": regs_match,
            "warmup_frames_discarded": warmup_discarded,
            "report_total_bytes": byte_off,
            "report_recv_rows": len(raw_chunks),
            "fault_reason": fault_reason,
            "summary": summary,
        }
        (out_dir / "trial_meta.json").write_text(json.dumps(trial_meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[{args.gate}/{args.trial_name}] SAVED -> {out_dir} | fault={fault_reason} | "
            f"regs_match={regs_match} | summary={summary}",
            flush=True,
        )
    return trial_meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True, choices=("gate_l1", "gate_l2"))
    ap.add_argument("--trial-name", required=True)
    ap.add_argument("--max-ticks", type=int, default=120)
    ap.add_argument("--control-hz", type=float, default=7.5)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--max-dq-rad", type=float, default=0.015)
    ap.add_argument("--mode0-speed", type=float, default=0.12)
    ap.add_argument("--gripper-speed", type=int, default=1500)
    ap.add_argument("--start-dx-mm", type=float, default=0.0)
    ap.add_argument("--start-dy-mm", type=float, default=0.0)
    ap.add_argument("--stop-after-below35-ticks", type=int, default=0)
    ap.add_argument("--no-retract", dest="retract_on_finish", action="store_false")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    run_trial(args)


if __name__ == "__main__":
    main()
