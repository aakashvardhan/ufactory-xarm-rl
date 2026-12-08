"""Read-only bench shadow run for frozen ACT checkpoints (zero bytes sent to arm).

Connects receive-only to 192.168.1.220:30003 via ReadOnlySocket and opens both
RealSense D435i cameras (top_cam 134322070512, gripper_cam 250122074608).
Logs live 3 Hz ACT predictions (saved locally only), raw RGB8 frames, camera
global_time stamps, and controller report packets.
"""
import argparse
import json
import os
import socket
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(JAW_EXP))
os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

from scripts.diagnostics.record_controller_report import DEFAULT_HOST, ReadOnlySocket, set_ack_frequency
from xarm_twin import host_clock
from xarm_twin.act_cameras import _start_rgb, host_clock_domain
from xarm_twin.act_data import CAMERAS, orient_usb_rgb
from xarm_twin.act_report import MAX_PAIR_S
from xarm_twin.controller_report import REALTIME_PORT, parse_packet, split_stream
from evaluate import Policy

DEFAULT_CKPT = ROOT / "outputs/act/jaw-causality-01/fits/baseline-s44/checkpoints/005000/pretrained_model"


def read_reports(stop: Event, samples: deque, raw_chunks: list):
    tail = b""
    with socket.create_connection((DEFAULT_HOST, REALTIME_PORT), timeout=5.0) as conn:
        set_ack_frequency(conn)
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
                raise ConnectionError("Controller closed the 30003 report stream.")
            raw_chunks.append((mono_ns, unix_ns, data))
            packets, tail = split_stream(tail + data)
            for _, pkt in packets:
                samples.append((unix_ns / 1e9, parse_packet(pkt)))


def run_shadow(checkpoint: Path, output: Path, duration_s: float, jaw_closure: float, label: str):
    import pyrealsense2 as rs

    output.mkdir(parents=True, exist_ok=False)
    frames_dir = output / "frames"
    frames_dir.mkdir()
    policy = Policy(checkpoint, masked=False)

    samples = deque(maxlen=600)
    raw_chunks = []
    logs = []
    stop = Event()
    ctx = rs.context()

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as pool:
        streams = {}
        for key in CAMERAS:
            pipe, _, _ = _start_rgb(rs, ctx, key)
            stack.callback(pipe.stop)
            streams[key] = pipe
        reader = pool.submit(read_reports, stop, samples, raw_chunks)
        try:
            pending = {k: None for k in streams}
            t_start = time.monotonic()
            next_tick = t_start + 0.5  # warm-up 0.5s
            while time.monotonic() - t_start < duration_s:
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
                    k: [int(f.get_frame_number()), float(f.get_timestamp()), str(f.get_frame_timestamp_domain())]
                    for k, f in pending.items()
                }
                domain = host_clock_domain({k: [r] for k, r in cam_rows.items()})
                w_ts = cam_rows["gripper_cam"][1] / 1000.0
                t_ts = cam_rows["top_cam"][1] / 1000.0
                now_unix = host_clock.unix_ns() / 1e9
                rep_ts, sample = samples[-1]
                if abs(w_ts - t_ts) > MAX_PAIR_S:
                    time.sleep(0.002)
                    continue

                raw_imgs = {k: np.array(f.get_data(), dtype=np.uint8) for k, f in pending.items()}
                act_imgs = {k: orient_usb_rgb(k, raw_imgs[k]) for k in CAMERAS}
                pending = dict.fromkeys(streams)

                state = np.asarray([*sample.joints_rad, jaw_closure], dtype=np.float32)
                t0 = time.perf_counter()
                chunk = policy.predict(state[None, :], [act_imgs["top_cam"][None, ...], act_imgs["gripper_cam"][None, ...]])[0, :10]
                inf_ms = 1000.0 * (time.perf_counter() - t0)

                idx = len(logs)
                np.save(frames_dir / f"{idx:04d}_top_raw.npy", raw_imgs["top_cam"])
                np.save(frames_dir / f"{idx:04d}_wrist_raw.npy", raw_imgs["gripper_cam"])
                logs.append({
                    "step": idx,
                    "elapsed_s": round(now_mono - t_start, 3),
                    "camera_domain": domain,
                    "camera_rows": cam_rows,
                    "camera_pair_skew_ms": round(1000.0 * abs(w_ts - t_ts), 2),
                    "report_unix_s": rep_ts,
                    "inference_unix_s": now_unix,
                    "input_age_ms": round(1000.0 * (now_unix - min(w_ts, t_ts, rep_ts)), 2),
                    "inference_ms": round(inf_ms, 2),
                    "controller_state": int(sample.state),
                    "controller_mode": int(sample.mode),
                    "joints_deg": [round(float(x), 3) for x in np.rad2deg(sample.joints_rad)],
                    "tcp_mm": [round(float(x), 2) for x in sample.tcp[:3]],
                    "jaw_input": float(jaw_closure),
                    "pred_jaw_chunk_mean": round(float(chunk[:, 7].mean()), 4),
                    "pred_jaw_chunk_max": round(float(chunk[:, 7].max()), 4),
                    "pred_dJ2_10tick_deg": round(float(np.rad2deg(chunk[9, 1] - sample.joints_rad[1])), 3),
                    "pred_joint_delta_mae_deg": round(float(np.rad2deg(np.abs(chunk[:, :7] - sample.joints_rad)).mean()), 3),
                })
                print(
                    f"[{label}] step={idx:03d} t={now_mono-t_start:5.1f}s | jaw_pred={chunk[:,7].mean():+.4f} "
                    f"(max {chunk[:,7].max():+.4f}) | dJ2={np.rad2deg(chunk[9,1]-sample.joints_rad[1]):+5.2f}deg | "
                    f"inf={inf_ms:.1f}ms | tcp={np.round(sample.tcp[:3],1)}",
                    flush=True,
                )
                next_tick = now_mono + (1.0 / 3.0)  # 3 Hz replan cadence
        finally:
            stop.set()
        reader.result()

    # Save raw 30003 stream for full offline audit
    byte_off = 0
    with (output / "report.bin").open("wb") as fb, (output / "report-recv.csv").open("w", encoding="utf-8", newline="") as fc:
        fc.write("byte_offset,nbytes,host_mono_ns,host_unix_ns\n")
        for mono_ns, unix_ns, data in raw_chunks:
            fb.write(data)
            fc.write(f"{byte_off},{len(data)},{mono_ns},{unix_ns}\n")
            byte_off += len(data)

    summary = {
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "controller_host": DEFAULT_HOST,
        "controller_port": REALTIME_PORT,
        "controller_application_bytes_sent": 0,
        "n_steps": len(logs),
        "jaw_input_assumed": float(jaw_closure),
        "mean_pred_jaw": float(np.mean([r["pred_jaw_chunk_mean"] for r in logs])) if logs else None,
        "max_pred_jaw": float(np.max([r["pred_jaw_chunk_max"] for r in logs])) if logs else None,
        "mean_inference_ms": float(np.mean([r["inference_ms"] for r in logs])) if logs else None,
        "logs": logs,
    }
    (output / "shadow_log.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(logs)} shadow steps (bytes_sent=0) to {output / 'shadow_log.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--jaw", type=float, default=0.0)
    ap.add_argument("--label", default="shadow")
    args = ap.parse_args()
    run_shadow(args.checkpoint, args.output, args.seconds, args.jaw, args.label)
