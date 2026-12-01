r"""Analyse one timing take: report rate and gaps, camera clock drift, and the wrist camera's delay behind the arm.

Inputs (offline, no hardware):
  REPORT_DIR   a directory written by record_controller_report.py (report.bin, report-recv.csv)
  CAPTURE_DIR  a directory whose cameras/ subfolder was written by `act_pipeline.py cameras --capture`
               (cameras/capture.json and cameras/<camera>/NNNNNN.npy native RGB frames)
  --tap START END  (twice) a window, in seconds from the report's first packet, around each operator tap

Steps:
  1. Report joint speed = norm of np.gradient(joints, t_sample_unix_s), over every packet. The controller's
     packets can arrive in bursts (several per socket read), so arrival times are up to a burst interval late;
     the sample times are reconstructed from the fixed controller period (controller_report.sample_times).
     Tap windows and --list-speed-peaks count seconds from the first packet's sample time.
  2. Wrist (gripper_cam) image motion = frame_motion on the grey frames. A motion value compares frames k-1 and
     k, so it is placed at the midpoint of their timestamps (timestamp_ms / 1000 in a host-clock domain, the same
     host clock as the report's t_host_unix_s). Placing it at frame k would add half a frame (~17 ms) of delay.
     system_time stamps a frame when it reached the PC; global_time (with the cameras' Windows UVC metadata
     registered) at its capture, on the camera clock mapped to the host clock, so it gives a smaller delay.
  3. estimate_lag(report speed, wrist motion) inside each tap window (the report side is padded by the lag
     search range). A report or camera gap inside the window is an error for that tap, not interpolated over.
  4. fit_clock per camera (device timestamp against host monotonic arrival) and stream_stats on the report.

Writes OUTPUT/timing.json with every number, a flag per threshold, `camera_minus_report_s` (the mean of the two
tap delays; positive means the camera's image of an event is stamped later than the report's packet) and
`passed` (the bench plan's pass rule: both taps estimated, taps agree, no report gap over MAX_MOTION_GAP_MS, and
the sample-time reconstruction found no skipped samples: max_step_ms <= SAMPLE_DISCONTINUITY_MS).
Exit code 0 when passed, 1 otherwise.

Camera clock drift (`cameras.<cam>.drift_ppm`, flag `camera_drift_ok`) is informational and not part of `passed`:
in both host-clock domains the camera's "device" time is already on the host clock (global_time through
librealsense's running device-to-host mapping), so the fit compares two host clocks and cannot fail for a hardware
reason.

To find the tap windows, list the largest joint-speed peaks of the report first (the capture is not read):
  analyze_timing_take.py <report-dir> --list-speed-peaks [N]
prints the N (default 6) largest peaks, at least 0.5 s apart, as seconds from the report's first packet.

Usage: C:\IsaacLab3\.venv\Scripts\python.exe scripts\diagnostics\analyze_timing_take.py <report-dir> <take-dir>
         --tap 3.0 5.0 --tap 70.0 72.0 --output <out-dir>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from xarm_twin.act_cameras import host_clock_domain  # noqa: E402
from xarm_twin.act_data import CAMERAS, image_path  # noqa: E402
from xarm_twin.controller_report import NOMINAL_PERIOD_S, SAMPLE_DISCONTINUITY_MS, load_recording  # noqa: E402
from xarm_twin.stream_sync import (  # noqa: E402
    GAP_FACTOR,
    LAG_SEARCH_S,
    MAX_DRIFT_PPM,
    MAX_INTERPOLATION_GAP_S,
    MAX_MOTION_GAP_MS,
    MAX_TAP_DISAGREEMENT_S,
    MIN_PEAK_CORRELATION,
    MIN_PEAK_RATIO,
    estimate_lag,
    fit_clock,
    frame_motion,
    stream_stats,
)

WRIST = "gripper_cam"
CAMERA_PERIOD_S = 1 / 30
GREY = np.array([0.299, 0.587, 0.114])
DEFAULT_PEAKS = 6  # --list-speed-peaks without N
PEAK_LIST_SEPARATION_S = 0.5  # listed peaks are at least this far apart


def report_speed(report: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Joint speed (rad/s) of every packet at its reconstructed sample time (`t_sample_unix_s`).

    Also returns how many packets shared their socket read with a later packet (burst delivery, informational).
    """
    t = np.asarray(report["t_sample_unix_s"], dtype=np.float64)
    if t.size < 3:
        raise ValueError(f"report has only {t.size} packets")
    speed = np.linalg.norm(np.gradient(np.asarray(report["joints_rad"]), t, axis=0), axis=1)
    arrival = np.asarray(report["t_host_unix_s"], dtype=np.float64)
    return t, speed, int(np.sum(np.diff(arrival) == 0))


def speed_peaks(report: dict, count: int = DEFAULT_PEAKS, separation_s: float = PEAK_LIST_SEPARATION_S) -> list:
    """The `count` largest joint-speed samples at least `separation_s` apart, largest first.

    Returns [(seconds from the report's first packet, speed rad/s)], for choosing `--tap` windows.
    """
    t_speed, speed, _ = report_speed(report)
    t0 = float(t_speed[0])
    chosen: list[int] = []
    for i in np.argsort(speed, kind="stable")[::-1]:
        if all(abs(t_speed[i] - t_speed[j]) >= separation_s for j in chosen):
            chosen.append(int(i))
            if len(chosen) == count:
                break
    return [(float(t_speed[i] - t0), float(speed[i])) for i in chosen]


def grey(path: Path) -> np.ndarray:
    rgb = np.load(path, allow_pickle=False)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"{path} is not an RGB uint8 frame (shape {rgb.shape}, dtype {rgb.dtype})")
    return np.clip(np.rint(rgb @ GREY), 0, 255).astype(np.uint8)


def analyze_tap(window, t0, t_speed, speed, frame_times, cameras_root) -> dict:
    start, end = t0 + window[0], t0 + window[1]
    result = {"window_s": [float(window[0]), float(window[1])]}
    if end <= start:
        return {**result, "error": "tap window END must be after START"}
    pad = LAG_SEARCH_S + 0.05
    near = (t_speed >= start - pad) & (t_speed <= end + pad)
    if near.sum() < 3:
        return {**result, "error": "the report has no samples in this window"}
    window_gap = float(np.diff(t_speed[near]).max())
    if window_gap > MAX_INTERPOLATION_GAP_S:
        return {**result, "error": f"report gap of {window_gap * 1e3:.0f} ms inside the tap window"}
    inside = np.flatnonzero((frame_times >= start) & (frame_times <= end))
    if inside.size < 3:
        return {**result, "error": f"only {inside.size} wrist frames inside the tap window"}
    first = max(int(inside[0]) - 1, 0)  # one frame before the window so every frame in it has a motion value
    index = np.arange(first, int(inside[-1]) + 1)
    times = frame_times[index]
    camera_gap = float(np.diff(times).max())
    if camera_gap > GAP_FACTOR * CAMERA_PERIOD_S:
        return {**result, "error": f"wrist camera gap of {camera_gap * 1e3:.0f} ms inside the tap window"}
    motion = frame_motion(np.stack([grey(image_path(cameras_root, WRIST, int(i))) for i in index]))
    mid = 0.5 * (times[1:] + times[:-1])
    try:
        lag = estimate_lag(t_speed[near], speed[near], mid, motion[1:])
    except ValueError as error:
        return {**result, "frames": int(index.size), "error": str(error)}
    ok = bool(lag["peak_ratio"] >= MIN_PEAK_RATIO)
    if np.isinf(lag["peak_ratio"]):
        lag["peak_ratio"] = "inf"  # no competing peak; keep timing.json strict JSON
    return {**result, "frames": int(index.size), **lag, "peak_ratio_ok": ok,
            "peak_correlation_ok": bool(lag["peak_correlation"] >= MIN_PEAK_CORRELATION)}


def analyze(report_dir: Path, capture_dir: Path, windows: list[list[float]]) -> dict:
    report = load_recording(report_dir)
    t_report = np.asarray(report["t_host_unix_s"], dtype=np.float64)  # arrival times: the stream's health
    if t_report.size < 3:
        raise ValueError(f"report has only {t_report.size} packets")
    t_speed, speed, shared = report_speed(report)  # sample times: when each joint value was true
    t0 = float(t_speed[0])
    report_stats = stream_stats(t_report, NOMINAL_PERIOD_S)
    report_stats.update(packets=int(t_report.size), packets_sharing_a_read=shared, tail_bytes=int(report["tail_bytes"]),
                        first_packet_unix_s=t0, sample_timing=report["sample_timing"])

    cameras_root = Path(capture_dir) / "cameras"
    manifest = json.loads((cameras_root / "capture.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1:
        raise ValueError(f"unsupported capture.json schema {manifest.get('schema')!r}")
    clocks, wrist_times = {}, None
    for camera in CAMERAS:
        rows = manifest["frames"][camera]
        if len(rows) < 3:
            raise ValueError(f"{camera} has only {len(rows)} frames")
        domains = sorted({str(row[2]) for row in rows})
        device = np.array([row[1] for row in rows], dtype=np.float64) / 1000
        host = np.array([row[3] for row in rows], dtype=np.float64)
        fit = fit_clock(device, host)
        clocks[camera] = {**fit, "timestamp_domains": domains,
                          "frame_stats": stream_stats(device, CAMERA_PERIOD_S),
                          "drift_ok": bool(abs(fit["drift_ppm"]) <= MAX_DRIFT_PPM)}
        if camera == WRIST:
            host_clock_domain({WRIST: rows})  # comparable with the report's host unix time, or raises
            wrist_times = device

    taps = [analyze_tap(w, t0, t_speed, speed, wrist_times, cameras_root) for w in windows]
    lags = [tap.get("lag_s") for tap in taps]
    estimated = all(lag is not None for lag in lags)
    disagreement = abs(lags[0] - lags[1]) if estimated else None
    flags = {
        "taps_estimated": estimated,  # both windows gave an unambiguous peak inside +-LAG_SEARCH_S
        "taps_peak_ratio_ok": estimated and all(tap["peak_ratio_ok"] for tap in taps),
        "taps_peak_correlation_ok": estimated and all(tap["peak_correlation_ok"] for tap in taps),
        "taps_agree": bool(estimated and disagreement <= MAX_TAP_DISAGREEMENT_S),
        # Informational: host-clock camera stamps cannot drift for a hardware reason.
        "camera_drift_ok": all(clock["drift_ok"] for clock in clocks.values()),
        "report_max_gap_ok": bool(report_stats["max_gap_ms"] <= MAX_MOTION_GAP_MS),
        # The sample-time reconstruction found no skipped samples, so the report's times can be trusted.
        "report_sample_times_ok": bool(report["sample_timing"]["max_step_ms"] <= SAMPLE_DISCONTINUITY_MS),
        # Informational: every report interval is short enough for joints_at to interpolate across.
        "report_interpolable": bool(report_stats["max_gap_ms"] <= MAX_INTERPOLATION_GAP_S * 1e3),
    }
    passed = (flags["taps_estimated"] and flags["taps_agree"] and flags["report_max_gap_ok"]
              and flags["report_sample_times_ok"])
    return {
        "schema": 1,
        "report_dir": str(report_dir),
        "capture_dir": str(capture_dir),
        "thresholds": {
            "GAP_FACTOR": GAP_FACTOR, "MAX_INTERPOLATION_GAP_S": MAX_INTERPOLATION_GAP_S,
            "LAG_SEARCH_S": LAG_SEARCH_S, "MIN_PEAK_RATIO": MIN_PEAK_RATIO,
            "MIN_PEAK_CORRELATION": MIN_PEAK_CORRELATION,
            "MAX_TAP_DISAGREEMENT_S": MAX_TAP_DISAGREEMENT_S, "MAX_DRIFT_PPM": MAX_DRIFT_PPM,
            "MAX_MOTION_GAP_MS": MAX_MOTION_GAP_MS, "SAMPLE_DISCONTINUITY_MS": SAMPLE_DISCONTINUITY_MS,
        },
        "report": report_stats,
        "cameras": clocks,
        "taps": taps,
        "tap_disagreement_s": disagreement,
        "camera_minus_report_s": float(np.mean(lags)) if estimated else None,
        "flags": flags,
        "pass_rule": "taps_estimated and taps_agree and report_max_gap_ok and report_sample_times_ok",
        "passed": bool(passed),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 1)[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report_dir", metavar="REPORT_DIR", type=Path, help="record_controller_report.py output")
    parser.add_argument("capture_dir", metavar="CAPTURE_DIR", type=Path, nargs="?",
                        help="take directory holding cameras/ (not needed with --list-speed-peaks)")
    parser.add_argument("--tap", nargs=2, type=float, action="append", metavar=("START", "END"),
                        help="window around one tap, seconds from the report's first packet (give it twice)")
    parser.add_argument("--output", type=Path, help="directory for timing.json")
    parser.add_argument("--list-speed-peaks", type=int, nargs="?", const=DEFAULT_PEAKS, default=None, metavar="N",
                        help=f"only load the report, print its N (default {DEFAULT_PEAKS}) largest joint-speed peaks "
                             f"(at least {PEAK_LIST_SEPARATION_S} s apart) in seconds from the first packet, and exit")
    args = parser.parse_args(argv)
    if args.list_speed_peaks is not None:
        if args.list_speed_peaks < 1:
            parser.error("--list-speed-peaks N must be at least 1")
        peaks = speed_peaks(load_recording(args.report_dir), args.list_speed_peaks)
        print(f"{len(peaks)} largest joint-speed peaks, seconds from the report's first packet (largest first):")
        for rank, (t, speed) in enumerate(peaks, start=1):
            print(f"  #{rank} {t:10.3f} s  {speed:8.4f} rad/s")
        return 0
    if args.capture_dir is None or args.output is None or args.tap is None:
        parser.error("CAPTURE_DIR, --output and two --tap windows are required (unless --list-speed-peaks)")
    if len(args.tap) != 2:
        parser.error(f"give exactly two --tap windows, got {len(args.tap)}")
    result = analyze(args.report_dir, args.capture_dir, args.tap)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "timing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"camera_minus_report_s": result["camera_minus_report_s"], "flags": result["flags"],
                      "passed": result["passed"], "timing_json": str(args.output / "timing.json")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
