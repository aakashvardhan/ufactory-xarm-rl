"""Live, read-only fingertip-to-table clearance monitor from the wrist depth stream.

Opens only the wrist RealSense (depth only) and never connects to the arm, Studio or the controller.
The reading is advisory: it warns the operator and cannot stop the arm. Any doubt reports STOP.
A RealSense device serves one process at a time, so close other camera viewers first.

Example:
    python scripts/diagnostics/monitor_clearance.py --until-enter --log logs/clearance.jsonl
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import ACT_CAMERA_OPTICS, CAMERAS
from xarm_twin.clearance import (ClearanceReading, assess, fingertip_in_camera, load_clearance_config)

CAMERA = "gripper_cam"
MAX_ASSESS_HZ = 10
MIN_BEEP_PERIOD_S = 0.5
STALE_S = 0.5
MIN_WIDTH = 20  # narrowest console line; a smaller width never slices from the end
BEEPS = {"warn": (1500, 80), "stop": (2500, 200)}  # Hz, ms
STOPPED = "MONITOR STOPPED - no clearance reading"


def format_line(reading):
    clearance = "--" if reading.clearance_mm is None else f"{reading.clearance_mm:.0f}"
    distance = "--" if reading.camera_distance_mm is None else f"{reading.camera_distance_mm:.0f}"
    line = (f"{reading.status.upper()} clearance {clearance} mm | camera {distance} mm "
            f"| valid {reading.valid_fraction:.0%}")
    return f"{line} | {reading.reason}" if reading.reason else line


def render_line(text, width):
    """``text`` cut to ``width`` and padded to it, so it fully overwrites any earlier line."""
    width = max(MIN_WIDTH, width)
    return text[:width].ljust(width)


def render_status(reading, width):
    """The console status line at ``width``."""
    return render_line(format_line(reading), width)


def console_width():
    return shutil.get_terminal_size().columns - 1  # re-read each time so a resized window is honoured


def beep(status, wait=False):
    """Play the tone off the main thread so a long tone never delays the next assessment; ``wait`` blocks."""
    try:
        import winsound
    except ImportError:
        return
    frequency, duration = BEEPS[status]
    if wait:
        winsound.Beep(frequency, duration)
        return
    threading.Thread(target=winsound.Beep, args=(frequency, duration), daemon=True).start()


def key_reader(until_enter):
    """Return a function giving the operator's exit key, or None. Esc and q always exit."""
    if sys.platform != "win32":
        return lambda: None
    import msvcrt

    def read():
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x1b", "q", "Q") or (until_enter and key == "\r"):
                return key
        return None

    return read


def run(args, config, config_sha):
    sdk = ROOT / "logs" / "camera_sdk"
    if sdk.is_dir():
        sys.path.insert(0, str(sdk))
    import pyrealsense2 as rs

    optics = ACT_CAMERA_OPTICS[CAMERA]
    extrinsic = optics["depth_to_rgb"]
    depth_to_color = (np.asarray(extrinsic["rotation_column_major"], dtype=float).reshape(3, 3, order="F"),
                      np.asarray(extrinsic["translation_m"], dtype=float))
    rotation_deg = optics["usb_to_act_rotation_deg"]
    fingertip = np.atleast_2d(fingertip_in_camera(optics["color_to_gripper_opencv"], config.fingertip_in_gripper_m))
    width, height, fps = args.depth_profile

    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    read_key = key_reader(args.until_enter)
    pipe = rs.pipeline(rs.context())
    rs_config = rs.config()
    rs_config.enable_device(CAMERAS[CAMERA])
    rs_config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    started = crashed = False
    try:
        profile = pipe.start(rs_config)
        started = True
        lens = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        intrinsics = (lens.fx, lens.fy, lens.ppx, lens.ppy)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        print(f"Wrist depth {width}x{height}@{fps}; clearance is the lowest of {len(fingertip)} gripper point(s), "
              f"in camera {np.round(fingertip, 4).tolist()} m. Esc/q/Ctrl+C to stop.", flush=True)
        begin = last_assess = last_beep = last_frame = time.monotonic()
        latest = None
        while True:
            if args.seconds is not None and time.monotonic() - begin >= args.seconds:
                break
            if read_key() is not None:
                break
            ready, frames = pipe.try_wait_for_frames(200)
            now = time.monotonic()
            if ready and frames.get_depth_frame():
                latest, last_frame = frames.get_depth_frame(), now
            if now - last_assess < 1 / MAX_ASSESS_HZ:
                continue
            last_assess = now
            if latest is None or now - last_frame > STALE_S:
                reading = ClearanceReading("stop", None, None, 0.0, "no fresh depth frames")
                number = stamp = None
            else:
                depth = np.asanyarray(latest.get_data()).astype(np.float64) * scale
                reading = assess(depth, intrinsics, depth_to_color, rotation_deg, fingertip, config)
                number, stamp = latest.get_frame_number(), latest.get_timestamp()
            print("\r" + render_status(reading, console_width()), end="", flush=True)
            if reading.status in BEEPS and now - last_beep >= MIN_BEEP_PERIOD_S:
                beep(reading.status)
                last_beep = now
            if log:
                log.write(json.dumps({"host_unix_ns": time.time_ns(), "frame_number": number,
                                      "depth_timestamp_ms": stamp, "status": reading.status,
                                      "clearance_mm": reading.clearance_mm,
                                      "camera_distance_mm": reading.camera_distance_mm,
                                      "valid_fraction": reading.valid_fraction, "reason": reading.reason,
                                      "detail": reading.detail, "points": len(fingertip),
                                      "config_sha256": config_sha}) + "\n")
                log.flush()
    except KeyboardInterrupt:
        pass
    except Exception:
        crashed = True
        raise
    finally:
        # Tell the operator first: releasing a camera that was just lost can itself raise.
        print("\r" + render_line(STOPPED, console_width()), flush=True)  # never leave a stale OK on screen
        if crashed:
            beep("stop", wait=True)
        try:
            if started:
                pipe.stop()
        finally:
            if log:
                log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "assets/calibration/wrist_clearance.json")
    parser.add_argument("--log", type=Path, help="Append one JSON line per assessment.")
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds.")
    parser.add_argument("--until-enter", action="store_true", help="Also stop when Enter is pressed.")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive.")
    config = load_clearance_config(args.config)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    args.depth_profile = tuple(int(value) for value in raw["depth_profile"])
    if len(args.depth_profile) != 3:
        parser.error("depth_profile must be [width, height, fps].")
    run(args, config, hashlib.sha256(args.config.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
