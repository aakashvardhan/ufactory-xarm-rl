"""Offline alignment of a controller-report recording, a jaw track and independently captured USB frames.

Inputs, all recorded without commanding the arm:
  report_dir  `record_controller_report.py` output (report.bin, report-recv.csv): 7 joints in rad at ~100 Hz.
  cameras     `act_pipeline.py cameras --capture` output, both streams in one host-clock timestamp domain.
  jaw_track   CSV `time_unix_s,gripper_position[,phase]` on the host unix clock. The report has no gripper, so the
              jaw comes from a separate source (named by `jaw_source` and kept in the manifest).

The wrist camera is the timeline: one episode row per wrist frame, paired with the nearest overview frame. The
camera-to-report delay was measured on the wrist camera (`analyze_timing_take.py`, `pool_timing_takes.py`):
`camera_minus_report_s` is positive when the camera stamps an event later than the report, so a frame stamped t
shows the arm the report sampled at t - camera_minus_report_s. Joints are interpolated there
(`stream_sync.joints_at`) on the report's reconstructed sample times (`controller_report.sample_times`), so a
Wi-Fi delivery stall costs nothing; a report whose samples were skipped is refused, as is one too short (under
two envelope windows) for that check to mean anything. Jaw position and phase hold their last reading. Frames
outside the report or the jaw track are trimmed (the used range is recorded); a dropped frame inside the range
is refused.

Row times are nominal (index / FPS), as the episode contract requires; the actual stamps are kept per row in
`frame_time_unix_s`.
"""

import csv
import json
from pathlib import Path
import shutil

import numpy as np

from xarm_twin.act_cameras import frame_times, host_clock_domain, nearest_indices
from xarm_twin.act_data import (
    CAMERAS, FPS, PHASES, UNLABELED, USB_TO_ACT_ROTATION_DEG, EpisodeWriter, gripper_closure, image_path,
    orient_usb_rgb,
)
from xarm_twin.controller_report import ENVELOPE_WINDOW, SAMPLE_DISCONTINUITY_MS, load_recording
from xarm_twin.stream_sync import joints_at

TIMELINE_CAMERA = "gripper_cam"
MAX_PAIR_S = 0.5 / FPS  # the other camera's frame must lie within half a frame of the wrist frame


def _report(report_dir):
    report = load_recording(report_dir)
    timing = report["sample_timing"]
    if len(report["joints_rad"]) < 2 * ENVELOPE_WINDOW:
        raise ValueError(f"The report is too short ({len(report['joints_rad'])} packets) to check for skipped "
                         f"samples; at least {2 * ENVELOPE_WINDOW} are needed.")
    if timing["max_step_ms"] > SAMPLE_DISCONTINUITY_MS:
        raise ValueError(f"The report skipped samples or stalled (envelope step {timing['max_step_ms']:.1f} ms > "
                         f"{SAMPLE_DISCONTINUITY_MS} ms); its sample times cannot be trusted.")
    joints = np.unwrap(report["joints_rad"], axis=0)
    if not np.isfinite(joints).all() or np.any(np.abs(joints) > 2 * np.pi + 1e-5):
        raise ValueError("Joint samples cannot be represented on a continuous xArm branch.")
    return report, joints


def _jaw(jaw_track):
    with Path(jaw_track).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"time_unix_s", "gripper_position"}.issubset(reader.fieldnames or []):
            raise ValueError("The jaw track needs the columns time_unix_s and gripper_position.")
        rows = list(reader)
    times = np.asarray([float(row["time_unix_s"]) for row in rows])
    if len(rows) < 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("The jaw track needs one or more readings in increasing time order.")
    positions = np.asarray([float(row["gripper_position"]) for row in rows])
    phases = np.asarray([row.get("phase") or UNLABELED for row in rows])
    if not np.isin(phases, (*PHASES, UNLABELED)).all():
        raise ValueError(f"Jaw track phases must be one of {(*PHASES, UNLABELED)}.")
    return times, positions, phases


def _frames(cameras):
    capture = json.loads((Path(cameras) / "capture.json").read_text(encoding="utf-8"))
    if capture["schema"] != 1:
        raise ValueError("Unsupported camera capture format.")
    streams = {key: capture["frames"][key] for key in CAMERAS}
    return streams, host_clock_domain(streams)


def ingest(report_dir, cameras, jaw_track, output, *, camera_minus_report_s, open_position, closed_position,
           jaw_source, success):
    if not np.isfinite(camera_minus_report_s):
        raise ValueError("A finite camera-to-report delay is required.")
    if not str(jaw_source).strip():
        raise ValueError("Name the jaw source.")
    report_dir, cameras = Path(report_dir), Path(cameras)
    report, joints = _report(report_dir)
    report_t = report["t_sample_unix_s"]
    jaw_t, jaw_positions, jaw_phases = _jaw(jaw_track)
    streams, domain = _frames(cameras)

    wrist_t = frame_times(streams[TIMELINE_CAMERA])
    shown = wrist_t - camera_minus_report_s
    inside = ((shown >= report_t[0]) & (shown <= report_t[-1]) & (wrist_t >= jaw_t[0]) & (wrist_t <= jaw_t[-1]))
    used = np.flatnonzero(inside)
    if len(used) < 2:
        raise ValueError("Fewer than two wrist frames lie inside both the report and the jaw track.")
    used = np.arange(used[0], used[-1] + 1)
    selected, pair_errors = {TIMELINE_CAMERA: used}, {}
    for key in (TIMELINE_CAMERA, *(key for key in CAMERAS if key != TIMELINE_CAMERA)):
        rows = streams[key]
        if key != TIMELINE_CAMERA:
            times = frame_times(rows)
            selected[key] = nearest_indices(times, wrist_t[used])
            pair_errors[key] = np.abs(times[selected[key]] - wrist_t[used])
        counters = np.asarray([rows[i][0] for i in selected[key]])
        if np.any(np.diff(counters) != 1):
            raise ValueError(f"{key} dropped or repeated frames inside the episode.")
        if key in pair_errors and pair_errors[key].max() > MAX_PAIR_S:
            raise ValueError(f"{key} has no frame within {MAX_PAIR_S * 1e3:.1f} ms of every wrist frame.")

    arm = joints_at(wrist_t[used], report_t, joints, lag_s=camera_minus_report_s)
    held = np.searchsorted(jaw_t, wrist_t[used], side="right") - 1
    closure = gripper_closure(jaw_positions[held], open_position, closed_position)
    if np.any((closure < -0.05) | (closure > 1.05)):
        raise ValueError("Jaw position is outside its calibrated travel.")
    state = np.column_stack((arm, closure.clip(0, 1))).astype(np.float32)

    writer = EpisodeWriter(output, "real")
    for name in ("report.bin", "report-recv.csv"):
        shutil.copyfile(report_dir / name, writer.root / name)
    shutil.copyfile(jaw_track, writer.root / "jaw.csv")
    shutil.copyfile(cameras / "capture.json", writer.root / "camera-capture.json")
    for index, frame in enumerate(used):
        images = {key: orient_usb_rgb(key, np.load(image_path(cameras, key, selected[key][index]), allow_pickle=False))
                  for key in CAMERAS}
        writer.add({
            "time": index / FPS, "state": state[index], "phase": jaw_phases[held[index]],
            "camera_rows": [selected[key][index] for key in CAMERAS],
            "frame_time_unix_s": wrist_t[frame], "jaw_row": held[index],
        }, images)
    span = wrist_t[used[-1]] - wrist_t[used[0]]
    return writer.finish(success, details={
        "arm_source": "controller report (port 30003), read-only",
        "camera_minus_report_s": camera_minus_report_s,
        "timestamp_domain": domain,
        "timeline_camera": TIMELINE_CAMERA,
        "camera_rows_used": {key: [int(selected[key][0]), int(selected[key][-1])] for key in CAMERAS},
        "actual_fps": float((len(used) - 1) / span),
        "max_camera_pair_ms": {key: float(error.max() * 1e3) for key, error in pair_errors.items()},
        "report_sample_timing": report["sample_timing"],
        "report_states": sorted(int(s) for s in set(report["state"])),
        "report_modes": sorted(int(m) for m in set(report["mode"])),
        "jaw_source": jaw_source,
        "gripper_endpoints": [open_position, closed_position],
        "usb_to_act_rotation_deg": USB_TO_ACT_ROTATION_DEG,
    })
