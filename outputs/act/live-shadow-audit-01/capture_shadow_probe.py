"""Read-only live-bench shadow probe recorder (bytes_sent == 0 enforced at socket).

Captures:
- Native 640x480x3 uint8 RGB8 frames + hardware global_time stamps from both D435i cameras
  (top_cam 134322070512, gripper_cam 250122074608) with exposure, gain, and white balance
  explicitly locked to match the training takes and >= 3.0 s startup warmup discarded.
- Raw 192.168.1.220:30003 stream (`report.bin` + sub-millisecond `report-recv.csv`) via
  ReadOnlySocket (send/sendall/sendto raise; bytes_sent == 0 by construction).
- Never touches 192.168.1.241 or port 502. Never commands the arm.
"""
import argparse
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.record_controller_report import (
    DEFAULT_HOST,
    ReadOnlySocket,
    set_ack_frequency,
)
from xarm_twin import host_clock
from xarm_twin.act_cameras import RGB_EXPOSURE, RGB_GAIN, host_clock_domain
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE
from xarm_twin.act_report import MAX_PAIR_S
from xarm_twin.controller_report import REALTIME_PORT, parse_packet, split_stream

WHITE_BALANCE = 4600
MIN_WARMUP_S = 3.0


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


def _start_locked_rgb(rs, ctx, camera: str, white_balance: int):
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


def record_probe(
    output: Path,
    label: str,
    duration_s: float,
    hz: float,
    warmup_s: float,
    note: str,
    white_balance: int = WHITE_BALANCE,
):
    import pyrealsense2 as rs

    if warmup_s < MIN_WARMUP_S:
        raise ValueError(f"warmup_s={warmup_s} must be >= {MIN_WARMUP_S}")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    output.mkdir(parents=True, exist_ok=False)
    frames_dir = output / "frames"
    frames_dir.mkdir()

    samples = deque(maxlen=1200)
    raw_chunks = []
    ack_info = {}
    logs = []
    stop = Event()
    interrupted = False

    def _handle_sigint(signum, frame):
        nonlocal interrupted
        interrupted = True
        stop.set()

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
    ctx = rs.context()
    start_utc = datetime.now(timezone.utc).isoformat()
    regs_before, regs_after, intrinsics = {}, {}, {}
    warmup_discarded = {k: 0 for k in CAMERAS}

    try:
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
            streams, sensors = {}, {}
            for key in ("gripper_cam", "top_cam"):
                pipe, sensor, regs, intr = _start_locked_rgb(rs, ctx, key, white_balance)
                stack.callback(pipe.stop)
                streams[key] = pipe
                sensors[key] = sensor
                regs_before[key] = regs
                intrinsics[key] = intr

            reader = pool.submit(_read_reports, stop, samples, raw_chunks, ack_info)
            try:
                print(
                    f"[{label}] Warming up cameras for {warmup_s:.1f}s (discarding frames, bytes_sent=0)...",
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
                    f"[{label}] Warmup complete (discarded {warmup_discarded}). Recording {duration_s:.1f}s at {hz:g} Hz...",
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
                        raise RuntimeError(f"Expected global_time, got {domain}")
                    w_ts = cam_rows["gripper_cam"][1] / 1000.0
                    t_ts = cam_rows["top_cam"][1] / 1000.0
                    if abs(w_ts - t_ts) > MAX_PAIR_S:
                        time.sleep(0.002)
                        continue

                    cap_mono_ns = host_clock.mono_ns()
                    cap_unix_ns = host_clock.unix_ns()
                    rep_mono_ns, rep_unix_ns, sample = samples[-1]

                    raw_imgs = {k: np.array(f.get_data(), dtype=np.uint8) for k, f in pending.items()}
                    pending = dict.fromkeys(streams)

                    idx = len(logs)
                    np.save(frames_dir / f"{idx:04d}_top_raw.npy", raw_imgs["top_cam"], allow_pickle=False)
                    np.save(frames_dir / f"{idx:04d}_wrist_raw.npy", raw_imgs["gripper_cam"], allow_pickle=False)

                    logs.append({
                        "step": idx,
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
                        "joints_deg": [round(float(x), 4) for x in np.rad2deg(sample.joints_rad)],
                        "tcp_mm": [round(float(x), 3) for x in sample.tcp[:3]],
                        "tcp_rpy_deg": [round(float(x), 3) for x in np.rad2deg(sample.tcp[3:])],
                    })
                    if idx == 0 or idx % max(1, int(round(hz))) == 0:
                        print(
                            f"  [{label}] step={idx:03d} t={now_mono - t_start:5.2f}s | "
                            f"TCP={np.round(sample.tcp[:3], 1)} mm | skew={1000.0 * abs(w_ts - t_ts):.2f} ms | "
                            f"state={sample.state} mode={sample.mode}",
                            flush=True,
                        )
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
    with (output / "report.bin").open("wb") as fb, (output / "report-recv.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fc:
        fc.write("byte_offset,nbytes,host_mono_ns,host_unix_ns\n")
        for mono_ns, unix_ns, data in raw_chunks:
            fb.write(data)
            fc.write(f"{byte_off},{len(data)},{mono_ns},{unix_ns}\n")
            byte_off += len(data)

    meta = {
        "schema": 1,
        "label": label,
        "note": note,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "interrupted_by_sigint": interrupted,
        "controller_host": DEFAULT_HOST,
        "controller_port": REALTIME_PORT,
        "bytes_sent": 0,
        "ack_frequency": ack_info,
        "host_clock": host_clock.describe(),
        "warmup_s": float(warmup_s),
        "warmup_frames_discarded": warmup_discarded,
        "target_hz": float(hz),
        "duration_s": float(duration_s),
        "n_steps": len(logs),
        "camera_serials": dict(CAMERAS),
        "camera_intrinsics": intrinsics,
        "camera_registers_before": regs_before,
        "camera_registers_after": regs_after,
        "report_total_bytes": byte_off,
        "report_recv_rows": len(raw_chunks),
        "steps": logs,
    }
    (output / "capture_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{label}] DONE: {len(logs)} steps, {byte_off} report bytes, bytes_sent=0 -> {output}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--hz", type=float, default=3.0)
    ap.add_argument("--warmup", type=float, default=3.5)
    ap.add_argument("--note", default="")
    ap.add_argument("--wb", type=int, default=WHITE_BALANCE)
    args = ap.parse_args()
    record_probe(args.output, args.label, args.seconds, args.hz, args.warmup, args.note, white_balance=args.wb)


if __name__ == "__main__":
    main()
