"""Read stationary bench observations and log ACT predictions locally."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from threading import Event
import time

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

from scripts.diagnostics.record_controller_report import DEFAULT_HOST, ReadOnlySocket, set_ack_frequency
from xarm_twin import host_clock
from xarm_twin.act_cameras import _start_rgb, host_clock_domain
from xarm_twin.act_data import CAMERAS, orient_usb_rgb
from xarm_twin.act_report import MAX_PAIR_S
from xarm_twin.act_runtime import Policy
from xarm_twin.controller_report import REALTIME_PORT, parse_packet, split_stream

CHECKPOINT = OUT.parent / "qualification-heldout-01/fit/checkpoints/001000/pretrained_model"


def read_reports(stop, samples):
    tail = b""
    with socket.create_connection((DEFAULT_HOST, REALTIME_PORT), timeout=3) as connection:
        set_ack_frequency(connection)
        report_socket = ReadOnlySocket(connection)
        report_socket.settimeout(0.25)
        while not stop.is_set():
            try:
                data = report_socket.recv(65536)
            except TimeoutError:
                continue
            tick = host_clock.unix_ns() / 1e9
            if not data:
                raise ConnectionError("The controller ended the report stream.")
            packets, tail = split_stream(tail + data)
            for _, packet in packets:
                sample = parse_packet(packet)
                samples.append((tick, sample))
                if sample.state == 1:
                    raise RuntimeError("The controller reported arm motion during the stationary observation.")


def observe(policy, jaw, output):
    import pyrealsense2 as rs

    output.mkdir(exist_ok=False)
    observations, samples = [], deque(maxlen=400)
    jaw_positions = {"open": 0.0, "closed": 1.0}
    closures = jaw_positions if jaw == "unknown" else {jaw: jaw_positions[jaw]}
    stop = Event()
    context = rs.context()
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as executor:
        streams = {}
        for key in CAMERAS:
            pipe, _, _ = _start_rgb(rs, context, key)
            stack.callback(pipe.stop)
            streams[key] = pipe
        reader = executor.submit(read_reports, stop, samples)
        try:
            pending = {key: None for key in streams}
            last_inference = time.monotonic()
            deadline = last_inference + 9
            while len(observations) < 5 and time.monotonic() < deadline:
                if reader.done():
                    reader.result()
                for key, pipe in streams.items():
                    frames = pipe.poll_for_frames()
                    frame = frames.get_color_frame() if frames else None
                    if frame:
                        pending[key] = frame
                if not all(pending.values()) or time.monotonic() < last_inference + 0.4 or not samples:
                    time.sleep(0.002)
                    continue
                camera_rows = {key: [int(frame.get_frame_number()), float(frame.get_timestamp()),
                                     str(frame.get_frame_timestamp_domain())] for key, frame in pending.items()}
                domain = host_clock_domain({key: [row] for key, row in camera_rows.items()})
                wrist_ts, top_ts = (camera_rows[key][1] / 1000 for key in ("gripper_cam", "top_cam"))
                now = host_clock.unix_ns() / 1e9
                report_tick, sample = samples[-1]
                if abs(wrist_ts - top_ts) > MAX_PAIR_S or now - min(wrist_ts, top_ts, report_tick) > 0.2:
                    time.sleep(0.002)
                    continue
                if not np.isfinite(sample.joints_rad).all():
                    raise ValueError("Live report contains a non-finite joint angle.")
                images = {key: orient_usb_rgb(key, np.array(frame.get_data())) for key, frame in pending.items()}
                pending = dict.fromkeys(streams)
                started = time.perf_counter()
                predictions = {}
                for label, closure in closures.items():
                    state = np.asarray([*sample.joints_rad, closure], dtype=np.float32)
                    chunk = policy.predict(state, images)
                    predictions[label] = {"input_state": state.tolist(), "predicted_actions": chunk.tolist()}
                observations.append({"camera_rows": camera_rows, "camera_domain": domain,
                                     "report_receive_unix_s": report_tick, "inference_start_unix_s": now,
                                     "inference_ms": 1000 * (time.perf_counter() - started),
                                     "observed_joints_rad": list(sample.joints_rad), "tcp": list(sample.tcp),
                                     "controller_state": sample.state, "controller_mode": sample.mode,
                                     "predictions": predictions})
                np.savez_compressed(output / f"rgb-{len(observations):02d}.npz", **images)
                print(f"Logged live prediction {len(observations)} of 5", flush=True)
                last_inference = time.monotonic()
        finally:
            stop.set()
        reader.result()
    if len(observations) < 5:
        raise RuntimeError(f"Only {len(observations)} of 5 fresh, synchronized observations were available.")
    with (output / "observation.json").open("x", encoding="utf-8") as stream:
        json.dump({"controller_port": REALTIME_PORT, "controller_application_bytes_sent": 0,
                   "jaw_source": ("unmeasured, predictions at both endpoints" if jaw == "unknown"
                                  else "operator-observed empty endpoint; closure assumed"),
                   "checkpoint": str(CHECKPOINT), "observations": observations}, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jaw", choices=("open", "closed", "unknown"), default="unknown")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observe(Policy(CHECKPOINT, "cuda"), args.jaw, args.output)


if __name__ == "__main__":
    main()
