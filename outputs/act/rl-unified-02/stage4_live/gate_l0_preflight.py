"""Stage 4 Gate L0: Read-Only Live Pre-Flight Parity (192.168.1.220:30003 + D435i only; 0 bytes to port 502).

Checks:
  1. Pinned SHA-256 assertions for v5_s43_stage3c_actor.pt and frozen r18pt-30k model.safetensors.
  2. Both D435i cameras lock exposure=78, gain=64, white_balance=3200, auto_exposure=0, auto_wb=0,
     global_time_enabled=1 with read-back before == after, >= 3.0 s warmup discarded, and global_time domain.
  3. Raw 192.168.1.220:30003 report.bin + report-recv.csv recorded via ReadOnlySocket (bytes_sent == 0),
     reconstructed offline via controller_report.load_recording, and verified ||FK_urdf(q1..q7) - TCP_ctrl|| < 1.0 mm.
  4. orient_usb_rgb("gripper_cam", ...) frame orientation parity vs saved p2_cube_absent (layer4 cosine > 0.99,
     plus unrotated negative control).
  5. End-to-end CUDA policy inference latency (< 33 ms per replan).
  6. Read-only static shadow evaluation (pred_jaw, L_vis, L_z, jaw_logit, tcp_z_mm) on captured frames.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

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
from analyze_shadow_audit import fk_batch_mm
from scripts.diagnostics.record_controller_report import (
    DEFAULT_HOST,
    ReadOnlySocket,
    set_ack_frequency,
)
from stage3c_model import load_stage3c_actor
from xarm_twin import host_clock
from xarm_twin.act_cameras import RGB_EXPOSURE, RGB_GAIN, host_clock_domain
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, USB_TO_ACT_ROTATION_DEG, orient_usb_rgb
from xarm_twin.act_report import MAX_PAIR_S
from xarm_twin.controller_report import (
    REALTIME_PORT,
    load_recording,
    parse_packet,
    split_stream,
)

PINNED_STAGE3C_CKPT = STAGE3C_DIR / "v5_s43_stage3c_actor.pt"
PINNED_STAGE3C_SHA256 = "5abeb39ba0f62a2ac29f534a76cda089ccc4fae5a2fe0897843728b513d55a33"
PINNED_R18PT_SHA256_PREFIX = "8f57ba37379fe85d"
PINNED_WB = 3200
MIN_WARMUP_S = 3.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_checkpoints(ckpt_path: Path) -> dict:
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    h_stage3c = sha256_file(ckpt_path)
    assert h_stage3c == PINNED_STAGE3C_SHA256, (
        f"Stage 3c SHA-256 mismatch: got {h_stage3c}, expected {PINNED_STAGE3C_SHA256}"
    )
    meta = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_dir = Path(meta["base_checkpoint"])
    base_weights = base_dir / "model.safetensors"
    assert base_weights.exists(), f"Missing frozen r18pt-30k weights: {base_weights}"
    h_base = sha256_file(base_weights)
    assert h_base.startswith(PINNED_R18PT_SHA256_PREFIX), (
        f"r18pt-30k SHA-256 mismatch: got {h_base}, expected prefix {PINNED_R18PT_SHA256_PREFIX}"
    )
    return {
        "stage3c_path": str(ckpt_path),
        "stage3c_sha256": h_stage3c,
        "stage3c_bytes": ckpt_path.stat().st_size,
        "r18pt_30k_path": str(base_weights),
        "r18pt_30k_sha256": h_base,
        "r18pt_30k_bytes": base_weights.stat().st_size,
        "pass": True,
    }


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


def _start_locked_rgb(rs, ctx, camera: str, white_balance: int = PINNED_WB):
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
            sensor.set_option(rs.option.white_balance, white_balance)
        if sensor.supports(rs.option.global_time_enabled):
            sensor.set_option(rs.option.global_time_enabled, 1)
        regs = _read_sensor_regs(rs, sensor)
        expected = {
            "enable_auto_exposure": 0.0,
            "exposure": float(RGB_EXPOSURE),
            "gain": float(RGB_GAIN),
            "enable_auto_white_balance": 0.0,
            "white_balance": float(white_balance),
            "global_time_enabled": 1.0,
        }
        for k, v in expected.items():
            if regs.get(k) != v:
                raise RuntimeError(f"{camera} register {k}={regs.get(k)} != expected {v} (all={regs})")
        lens = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intrinsics = [float(lens.fx), float(lens.fy), float(lens.ppx), float(lens.ppy)]
    except BaseException:
        pipe.stop()
        raise
    return pipe, sensor, regs, intrinsics


def _read_reports(stop: Event, samples: deque, raw_chunks: list, ack_out: dict):
    assert DEFAULT_HOST == "192.168.1.220", f"Refusing unexpected host {DEFAULT_HOST}"
    assert REALTIME_PORT == 30003, f"Refusing unexpected port {REALTIME_PORT}"
    tail = b""
    with socket.create_connection((DEFAULT_HOST, REALTIME_PORT), timeout=5.0) as conn:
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
                raise ConnectionError("Controller closed 30003 report stream.")
            raw_chunks.append((mono_ns, unix_ns, data))
            packets, tail = split_stream(tail + data)
            for _, pkt in packets:
                samples.append((mono_ns, unix_ns, parse_packet(pkt)))


def capture_readonly(out_dir: Path, duration_s: float, hz: float, warmup_s: float) -> dict:
    import pyrealsense2 as rs

    if warmup_s < MIN_WARMUP_S:
        raise ValueError(f"warmup_s={warmup_s} must be >= {MIN_WARMUP_S}")
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = deque(maxlen=2000)
    raw_chunks = []
    ack_info = {}
    top_frames, wrist_frames = [], []
    step_logs = []
    stop = Event()

    def _handle_sigint(signum, frame):
        stop.set()

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    ctx = rs.context()
    serials = {d.get_info(rs.camera_info.serial_number) for d in ctx.query_devices()}
    missing = set(CAMERAS.values()) - serials
    if missing:
        raise RuntimeError(f"Missing D435i serials: {sorted(missing)} (found {sorted(serials)})")

    start_utc = datetime.now(timezone.utc).isoformat()
    regs_before, regs_after, intrinsics = {}, {}, {}
    warmup_discarded = {k: 0 for k in CAMERAS}

    try:
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
            streams, sensors = {}, {}
            for key in ("gripper_cam", "top_cam"):
                pipe, sensor, regs, intr = _start_locked_rgb(rs, ctx, key, PINNED_WB)
                stack.callback(pipe.stop)
                streams[key] = pipe
                sensors[key] = sensor
                regs_before[key] = regs
                intrinsics[key] = intr

            reader = pool.submit(_read_reports, stop, samples, raw_chunks, ack_info)
            try:
                print(
                    f"[Gate L0] Warming up D435i cameras for {warmup_s:.1f}s (WB={PINNED_WB}, exp={RGB_EXPOSURE}, gain={RGB_GAIN}, bytes_sent=0)...",
                    flush=True,
                )
                t_warm = time.monotonic()
                while time.monotonic() - t_warm < warmup_s and not stop.is_set():
                    if reader.done():
                        reader.result()
                    for key, pipe in streams.items():
                        fs = pipe.poll_for_frames()
                        if fs and fs.get_color_frame():
                            warmup_discarded[key] += 1
                    time.sleep(0.005)

                print(
                    f"[Gate L0] Warmup complete (discarded {warmup_discarded}). Capturing {duration_s:.1f}s at {hz:g} Hz...",
                    flush=True,
                )
                pending = {k: None for k in streams}
                t_start = time.monotonic()
                next_tick = t_start
                period = 1.0 / hz

                while (time.monotonic() - t_start) < duration_s and not stop.is_set():
                    if reader.done():
                        reader.result()
                    for key, pipe in streams.items():
                        fs = pipe.poll_for_frames()
                        cf = fs.get_color_frame() if fs else None
                        if cf:
                            pending[key] = cf
                    now_mono = time.monotonic()
                    if not all(pending.values()) or not samples or now_mono < next_tick:
                        time.sleep(0.002)
                        continue

                    cam_rows = {
                        k: [
                            int(f.get_frame_number()),
                            float(f.get_timestamp()),
                            str(f.get_frame_timestamp_domain()),
                        ]
                        for k, f in pending.items()
                    }
                    domain = host_clock_domain({k: [r] for k, r in cam_rows.items()})
                    if domain != "timestamp_domain.global_time":
                        raise RuntimeError(f"Expected timestamp_domain.global_time, got {domain}")
                    w_ts = cam_rows["gripper_cam"][1] / 1000.0
                    t_ts = cam_rows["top_cam"][1] / 1000.0
                    if abs(w_ts - t_ts) > MAX_PAIR_S:
                        time.sleep(0.002)
                        continue

                    cap_mono_ns = host_clock.mono_ns()
                    cap_unix_ns = host_clock.unix_ns()
                    rep_mono_ns, rep_unix_ns, sample = samples[-1]

                    top_frames.append(np.array(pending["top_cam"].get_data(), dtype=np.uint8))
                    wrist_frames.append(np.array(pending["gripper_cam"].get_data(), dtype=np.uint8))
                    pending = dict.fromkeys(streams)

                    step_logs.append({
                        "step": len(step_logs),
                        "elapsed_s": round(now_mono - t_start, 4),
                        "capture_host_mono_ns": int(cap_mono_ns),
                        "capture_host_unix_ns": int(cap_unix_ns),
                        "report_recv_mono_ns": int(rep_mono_ns),
                        "report_recv_unix_ns": int(rep_unix_ns),
                        "camera_domain": domain,
                        "camera_rows": cam_rows,
                        "camera_pair_skew_ms": round(1000.0 * abs(w_ts - t_ts), 3),
                        "controller_state": int(sample.state),
                        "controller_mode": int(sample.mode),
                        "joints_rad": [float(x) for x in sample.joints_rad],
                        "tcp_mm": [float(x) for x in sample.tcp[:3]],
                    })
                    next_tick = max(next_tick + period, now_mono + 0.001)

                for key, sensor in sensors.items():
                    regs_after[key] = _read_sensor_regs(rs, sensor)
            finally:
                stop.set()
            reader.result()
    finally:
        signal.signal(signal.SIGINT, prev_handler)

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

    top_arr = np.stack(top_frames, axis=0)
    wrist_arr = np.stack(wrist_frames, axis=0)
    np.save(out_dir / "top_cam_raw.npy", top_arr, allow_pickle=False)
    np.save(out_dir / "gripper_cam_raw.npy", wrist_arr, allow_pickle=False)

    regs_match = all(regs_before[k] == regs_after[k] for k in CAMERAS)
    cap_meta = {
        "schema": 1,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "controller_host": DEFAULT_HOST,
        "controller_port": REALTIME_PORT,
        "bytes_sent": 0,
        "port_502_bytes_sent": 0,
        "ack_frequency": ack_info,
        "warmup_s": float(warmup_s),
        "warmup_frames_discarded": warmup_discarded,
        "n_frames": len(step_logs),
        "camera_serials": dict(CAMERAS),
        "usb_to_act_rotation_deg": dict(USB_TO_ACT_ROTATION_DEG),
        "camera_intrinsics": intrinsics,
        "camera_registers_before": regs_before,
        "camera_registers_after": regs_after,
        "camera_registers_before_eq_after": regs_match,
        "report_total_bytes": byte_off,
        "report_recv_rows": len(raw_chunks),
        "steps": step_logs,
    }
    (out_dir / "capture_meta.json").write_text(json.dumps(cap_meta, indent=2) + "\n", encoding="utf-8")
    return cap_meta


@torch.no_grad()
def analyze_capture(
    out_dir: Path,
    cap_meta: dict,
    ckpt_info: dict,
    expected_scene: str,
    bench_iters: int = 50,
) -> dict:
    # 1. Reconstruct q1..q7 and controller TCP XYZ directly from saved raw report.bin
    rec = load_recording(out_dir)
    q_all = rec["joints_rad"]
    tcp_ctrl_all = rec["tcp"][:, :3]
    fk_xyz_all = fk_batch_mm(q_all)
    fk_err_mm = np.linalg.norm(fk_xyz_all - tcp_ctrl_all, axis=1)
    fk_z_err_mm = np.abs(fk_xyz_all[:, 2] - tcp_ctrl_all[:, 2])

    fk_report = {
        "n_packets": int(len(q_all)),
        "packet_length": int(rec["packet_length"]),
        "tail_bytes": int(rec["tail_bytes"]),
        "sample_timing": rec["sample_timing"],
        "controller_states": sorted(int(x) for x in set(rec["state"])),
        "controller_modes": sorted(int(x) for x in set(rec["mode"])),
        "tcp_ctrl_mean_mm": [round(float(x), 3) for x in tcp_ctrl_all.mean(axis=0)],
        "tcp_ctrl_std_mm": [round(float(x), 4) for x in tcp_ctrl_all.std(axis=0)],
        "fk_xyz_mean_mm": [round(float(x), 3) for x in fk_xyz_all.mean(axis=0)],
        "fk_err_l2_median_mm": round(float(np.median(fk_err_mm)), 5),
        "fk_err_l2_max_mm": round(float(np.max(fk_err_mm)), 5),
        "fk_err_z_max_mm": round(float(np.max(fk_z_err_mm)), 5),
        "pass": bool(float(np.max(fk_err_mm)) < 1.0 and len(q_all) > 0),
    }

    # 2. Load Stage 3c actor & frozen r18pt-30k extractor
    extractor, actor, _ = load_stage3c_actor(PINNED_STAGE3C_CKPT, device="cuda")
    z_thresh = float(actor.z_thresh_mm.item())
    z_slope = float(torch.exp(actor.log_z_slope.clamp(min=np.log(0.2), max=np.log(2.5))).item())

    top_raw = np.load(out_dir / "top_cam_raw.npy", allow_pickle=False)
    wrist_raw = np.load(out_dir / "gripper_cam_raw.npy", allow_pickle=False)
    top_ori = np.stack([orient_usb_rgb("top_cam", f) for f in top_raw], axis=0)
    wrist_ori = np.stack([orient_usb_rgb("gripper_cam", f) for f in wrist_raw], axis=0)

    # 3. Orientation parity vs saved p2_cube_absent (layer4 cosine > 0.99 + unrotated negative control)
    ref_top_raw = np.load(SHADOW_DIR / "p2_cube_absent/frames/0000_top_raw.npy", allow_pickle=False)
    ref_wrist_raw = np.load(SHADOW_DIR / "p2_cube_absent/frames/0000_wrist_raw.npy", allow_pickle=False)
    ref_top_ori = orient_usb_rgb("top_cam", ref_top_raw)
    ref_wrist_ori = orient_usb_rgb("gripper_cam", ref_wrist_raw)

    st_dummy = np.zeros(8, dtype=np.float32)
    _, feat_ref = extractor.forward_numpy(st_dummy, ref_top_ori, ref_wrist_ori)
    _, feat_live_ori = extractor.forward_numpy(st_dummy, top_ori[0], wrist_ori[0])
    _, feat_live_unrot = extractor.forward_numpy(st_dummy, top_ori[0], wrist_raw[0])

    # wrist_mean is at [2*512 : 3*512] in arm_feat; [wrist_center, wrist_border] is at [3672 : 4696]
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float(), b.float(), dim=-1).item())

    wm_sl = slice(2 * 512, 3 * 512)
    cb_sl = slice(actor.arm_feat_dim, actor.arm_feat_dim + actor.jaw_cb_dim)
    tm_sl = slice(0, 512)
    orient_report = {
        "reference": "outputs/act/live-shadow-audit-01/p2_cube_absent/frames/0000_wrist_raw.npy",
        "wrist_layer4_mean_cos_oriented": round(_cos(feat_live_ori[:, wm_sl], feat_ref[:, wm_sl]), 6),
        "wrist_layer4_mean_cos_unrotated_neg_ctrl": round(_cos(feat_live_unrot[:, wm_sl], feat_ref[:, wm_sl]), 6),
        "wrist_layer4_cb1024_cos_oriented": round(_cos(feat_live_ori[:, cb_sl], feat_ref[:, cb_sl]), 6),
        "wrist_layer4_cb1024_cos_unrotated_neg_ctrl": round(_cos(feat_live_unrot[:, cb_sl], feat_ref[:, cb_sl]), 6),
        "top_layer4_mean_cos": round(_cos(feat_live_ori[:, tm_sl], feat_ref[:, tm_sl]), 6),
        "oriented_gt_unrotated": bool(
            _cos(feat_live_ori[:, wm_sl], feat_ref[:, wm_sl])
            > _cos(feat_live_unrot[:, wm_sl], feat_ref[:, wm_sl])
        ),
        "pass_cos_gt_099": bool(_cos(feat_live_ori[:, wm_sl], feat_ref[:, wm_sl]) > 0.99),
    }

    # 4. End-to-end CUDA policy inference latency (< 33 ms per replan)
    st0 = np.append(np.asarray(cap_meta["steps"][0]["joints_rad"], dtype=np.float32), 0.0).astype(np.float32)
    with torch.inference_mode():
        for _ in range(10):
            a_bc, feat = extractor.forward_numpy(st0, top_ori[0], wrist_ori[0])
            res16, _, _ = actor.act(feat, deterministic=True)
            _ = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)[0].cpu().numpy()
        torch.cuda.synchronize()
        lat_ms = []
        for i in range(bench_iters):
            idx = i % len(top_ori)
            t0 = time.perf_counter()
            a_bc, feat = extractor.forward_numpy(st0, top_ori[idx], wrist_ori[idx])
            res16, _, _ = actor.act(feat, deterministic=True)
            _ = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)[0].cpu().numpy()
            torch.cuda.synchronize()
            lat_ms.append(1000.0 * (time.perf_counter() - t0))

    latency_report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "iters": bench_iters,
        "median_ms": round(float(np.median(lat_ms)), 3),
        "mean_ms": round(float(np.mean(lat_ms)), 3),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 3),
        "max_ms": round(float(np.max(lat_ms)), 3),
        "pass": bool(float(np.percentile(lat_ms, 95)) < 33.0 and float(np.median(lat_ms)) < 33.0),
    }

    # 5. Read-only static shadow evaluation on all captured frames
    per_frame = []
    with torch.inference_mode():
        for i, step in enumerate(cap_meta["steps"]):
            st = np.append(np.asarray(step["joints_rad"], dtype=np.float32), 0.0).astype(np.float32)
            a_bc, feat = extractor.forward_numpy(st, top_ori[i], wrist_ori[i])
            cb1024 = feat[:, actor.arm_feat_dim : actor.arm_feat_dim + actor.jaw_cb_dim]
            z_t = feat[:, -1:]
            jl, lv, lz = actor.jaw_components(cb1024, z_t)
            res16, _, _ = actor.act(feat, deterministic=True)
            out = apply_residual_to_chunk(a_bc, res16, REPLAN, jaw_meas=0.0)
            # Diagnostic counterfactual at Z=20mm if arm is not yet at grasp height
            feat_z20 = feat.clone()
            feat_z20[:, -1] = 20.0
            res16_z20, _, _ = actor.act(feat_z20, deterministic=True)
            out_z20 = apply_residual_to_chunk(a_bc, res16_z20, REPLAN, jaw_meas=0.0)
            per_frame.append({
                "step": i,
                "tcp_z_mm": round(float(z_t[0, 0].item()), 3),
                "a_bc_jaw_mean": round(float(a_bc[0, :, 7].mean().item()), 5),
                "pred_jaw_mean": round(float(out[0, :, 7].mean().item()), 5),
                "pred_jaw_cf_z20": round(float(out_z20[0, :, 7].mean().item()), 5),
                "l_vis": round(float(lv[0].item()), 4),
                "l_z": round(float(lz[0].item()), 4),
                "jaw_logit": round(float(jl[0].item()), 4),
            })

    pred_jaws = [r["pred_jaw_mean"] for r in per_frame]
    l_vis_vals = [r["l_vis"] for r in per_frame]
    l_z_vals = [r["l_z"] for r in per_frame]
    z_vals = [r["tcp_z_mm"] for r in per_frame]

    shadow_pass = None
    if expected_scene == "empty_grasp":
        shadow_pass = bool(max(pred_jaws) < 0.05 and max(l_vis_vals) < 0.0 and float(np.mean(z_vals)) < 35.0)
    elif expected_scene == "cube_grasp":
        shadow_pass = bool(min(pred_jaws) >= 0.30 and min(l_vis_vals) > 0.0 and float(np.mean(z_vals)) < 35.0)

    shadow_report = {
        "expected_scene": expected_scene,
        "z_thresh_mm": round(z_thresh, 4),
        "z_slope": round(z_slope, 4),
        "n_frames": len(per_frame),
        "tcp_z_mm_mean": round(float(np.mean(z_vals)), 3),
        "pred_jaw_mean": round(float(np.mean(pred_jaws)), 5),
        "pred_jaw_min": round(float(np.min(pred_jaws)), 5),
        "pred_jaw_max": round(float(np.max(pred_jaws)), 5),
        "pred_jaw_cf_z20_mean": round(float(np.mean([r["pred_jaw_cf_z20"] for r in per_frame])), 5),
        "l_vis_mean": round(float(np.mean(l_vis_vals)), 4),
        "l_vis_min": round(float(np.min(l_vis_vals)), 4),
        "l_vis_max": round(float(np.max(l_vis_vals)), 4),
        "l_z_mean": round(float(np.mean(l_z_vals)), 4),
        "jaw_logit_mean": round(float(np.mean([r["jaw_logit"] for r in per_frame])), 4),
        "a_bc_jaw_mean": round(float(np.mean([r["a_bc_jaw_mean"] for r in per_frame])), 5),
        "pass": shadow_pass,
        "frames": per_frame,
    }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(out_dir),
        "port_502_bytes_sent": 0,
        "port_30003_bytes_sent": 0,
        "checkpoints": ckpt_info,
        "camera_registers_before_eq_after": cap_meta["camera_registers_before_eq_after"],
        "camera_registers_before": cap_meta["camera_registers_before"],
        "camera_registers_after": cap_meta["camera_registers_after"],
        "fk_parity": fk_report,
        "orientation_parity": orient_report,
        "inference_latency": latency_report,
        "static_shadow": shadow_report,
    }
    (out_dir / "gate_l0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="probe_initial", help="Subdirectory under stage4_live/gate_l0/")
    ap.add_argument(
        "--scene",
        choices=("probe", "empty_grasp", "cube_grasp"),
        default="probe",
        help="Expected scene for static shadow pass rule.",
    )
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=3.5)
    ap.add_argument("--bench-iters", type=int, default=50)
    args = ap.parse_args()

    ckpt_info = verify_pinned_checkpoints(PINNED_STAGE3C_CKPT)
    print(
        f"[Gate L0] Pinned hashes OK: stage3c={ckpt_info['stage3c_sha256'][:16]}... "
        f"r18pt={ckpt_info['r18pt_30k_sha256'][:16]}...",
        flush=True,
    )

    out_dir = STAGE4_DIR / "gate_l0" / args.name
    cap_meta = capture_readonly(out_dir, args.seconds, args.hz, args.warmup)
    rep = analyze_capture(out_dir, cap_meta, ckpt_info, expected_scene=args.scene, bench_iters=args.bench_iters)

    fk = rep["fk_parity"]
    ori = rep["orientation_parity"]
    lat = rep["inference_latency"]
    sh = rep["static_shadow"]
    print("\n=== GATE L0 SUMMARY ===", flush=True)
    print(f"  Run dir:       {out_dir}", flush=True)
    print(f"  Bytes sent:    port_30003=0, port_502=0", flush=True)
    print(f"  Cam regs lock: before==after -> {rep['camera_registers_before_eq_after']}", flush=True)
    print(
        f"  FK parity:     max_L2={fk['fk_err_l2_max_mm']:.5f} mm (<1.0), max_Z={fk['fk_err_z_max_mm']:.5f} mm | "
        f"TCP={fk['tcp_ctrl_mean_mm']} mm | pkts={fk['n_packets']} | state={fk['controller_states']} mode={fk['controller_modes']} -> {'PASS' if fk['pass'] else 'FAIL'}",
        flush=True,
    )
    print(
        f"  Orientation:   wrist_mean_cos_ori={ori['wrist_layer4_mean_cos_oriented']:.6f} (>0.99) vs "
        f"unrot={ori['wrist_layer4_mean_cos_unrotated_neg_ctrl']:.6f} | "
        f"cb1024_ori={ori['wrist_layer4_cb1024_cos_oriented']:.6f} vs unrot={ori['wrist_layer4_cb1024_cos_unrotated_neg_ctrl']:.6f}",
        flush=True,
    )
    print(
        f"  Latency:       median={lat['median_ms']:.2f} ms, p95={lat['p95_ms']:.2f} ms, max={lat['max_ms']:.2f} ms (<33 ms) on {lat['device']} -> {'PASS' if lat['pass'] else 'FAIL'}",
        flush=True,
    )
    print(
        f"  Shadow ({sh['expected_scene']}): Z={sh['tcp_z_mm_mean']:.2f} mm | pred_jaw={sh['pred_jaw_mean']:.5f} "
        f"(min={sh['pred_jaw_min']:.5f}, max={sh['pred_jaw_max']:.5f}) | L_vis={sh['l_vis_mean']:+.4f} "
        f"| L_z={sh['l_z_mean']:+.4f} | logit={sh['jaw_logit_mean']:+.4f} | cf_z20={sh['pred_jaw_cf_z20_mean']:.5f} | pass={sh['pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
