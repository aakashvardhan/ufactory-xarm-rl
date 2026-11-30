"""Offline alignment of a Studio export and independently captured USB frames."""

import csv
import json
from pathlib import Path
import shutil

import numpy as np

from xarm_twin.act_cameras import frame_times, nearest_indices
from xarm_twin.act_data import (
    CAMERAS, FPS, JOINTS, USB_TO_ACT_ROTATION_DEG, EpisodeWriter, continuous_radians,
    gripper_closure, image_path, orient_usb_rgb,
)


def ingest(studio_export, cameras, output, *, open_position, closed_position, clock_offset_s, success):
    """All arm data comes from an operator's Studio export mapped to the stated CSV columns."""
    with Path(studio_export).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {"time_unix_s", "gripper_position", "phase", *(f"{joint}_deg" for joint in JOINTS)}
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"Studio CSV needs the measured columns: {', '.join(sorted(columns))}")
        rows = list(reader)
    if len(rows) < 2 or not np.isfinite(clock_offset_s):
        raise ValueError("Two or more measured samples and a finite clock offset are required.")
    times = np.asarray([float(row["time_unix_s"]) for row in rows]) + clock_offset_s
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 2 / FPS):
        raise ValueError("Studio measured timestamps are unordered or exceed a two-tick gap.")
    state = np.column_stack((
        continuous_radians([[float(row[f"{joint}_deg"]) for joint in JOINTS] for row in rows]),
        gripper_closure([float(row["gripper_position"]) for row in rows], open_position, closed_position),
    ))
    if not np.isfinite(state).all() or np.any((state[:, 7] < -0.05) | (state[:, 7] > 1.05)):
        raise ValueError("Measured gripper position is outside its calibrated travel.")
    state[:, 7] = state[:, 7].clip(0, 1)
    cameras = Path(cameras)
    capture_path = cameras / "capture.json"
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if capture["schema"] != 1:
        raise ValueError("Unsupported camera capture format.")
    streams = capture["frames"]
    start, end = times[[0, -1]]
    timeline = start + np.arange(round((end - start) * FPS) + 1) / FPS
    timeline = timeline[timeline <= end]
    selected, errors = {}, {}
    for key in CAMERAS:
        raw = streams[key]
        clock = {row[2] for row in raw}
        if clock != {"timestamp_domain.system_time"}:
            raise ValueError(f"{key} has no verified host-clock timestamps: {clock}")
        camera_times = frame_times(raw)
        indices = nearest_indices(camera_times, timeline)
        errors[key] = np.abs(camera_times[indices] - timeline)
        counters = np.asarray([raw[i][0] for i in indices])
        if np.any(np.diff(counters) != 1) or np.max(errors[key]) > 1 / FPS:
            raise ValueError(f"{key} cannot be aligned without dropped or repeated frames.")
        selected[key] = indices

    joints = np.column_stack([np.interp(timeline, times, axis) for axis in state.T]).astype(np.float32)
    before = np.searchsorted(times, timeline, side="right") - 1
    writer = EpisodeWriter(output, "real")
    shutil.copyfile(studio_export, writer.root / "studio-measured.csv")
    shutil.copyfile(capture_path, writer.root / "camera-capture.json")
    for index, sample in enumerate(joints):
        frames = {
            key: orient_usb_rgb(key, np.load(image_path(cameras, key, selected[key][index]), allow_pickle=False))
            for key in CAMERAS
        }
        writer.add({
            "time": index / FPS, "state": sample, "phase": rows[before[index]]["phase"],
            "studio_row_before": before[index], "studio_row_after": min(before[index] + 1, len(rows) - 1),
            "camera_rows": [selected[key][index] for key in CAMERAS],
        }, frames)
    return writer.finish(success, details={"studio_clock_offset_s": clock_offset_s,
                                           "gripper_endpoints": [open_position, closed_position],
                                           "usb_to_act_rotation_deg": USB_TO_ACT_ROTATION_DEG,
                                           "max_camera_alignment_ms": {k: float(v.max() * 1e3) for k, v in errors.items()}})
