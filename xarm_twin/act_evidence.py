"""Render reviewable video and numeric traces from a raw episode."""

import csv
import json
from pathlib import Path

import numpy as np

from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, STATE_NAMES, image_path, orient_usb_rgb


def evidence(episode, output):
    import av
    from PIL import Image, ImageDraw

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(episode.audit(), indent=2) + "\n", encoding="utf-8")
    samples = episode.samples
    height, width, _ = IMAGE_SHAPE
    vectors = [key for key in ("requested", "resolved", "state", "cube_pos_m") if key in samples]
    headers = {"requested": [f"requested_{i}" for i in range(8)],
               "resolved": [f"last_resolved_{name}" for name in STATE_NAMES],
               "state": [f"measured_{name}" for name in STATE_NAMES],
               "cube_pos_m": ["cube_x_m", "cube_y_m", "cube_z_m"]}
    with (output / "trace.csv").open("w", newline="", encoding="utf-8") as file, \
            av.open(str(output / "synchronized.mp4"), mode="w") as video:
        writer = csv.writer(file)
        writer.writerow(["t_s", "phase", *(column for key in vectors for column in headers[key])])
        stream = video.add_stream("h264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 2 * width, height, "yuv420p"
        for index in range(episode.count):
            sample_time, phase = samples["time"][index], samples["phase"][index]
            row = [samples[key][index, -1] if key == "resolved" else samples[key][index] for key in vectors]
            writer.writerow([sample_time, phase, *np.concatenate(row)])
            frames = episode.images(index)
            image = Image.fromarray(np.concatenate([frames[key] for key in CAMERAS], axis=1))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 2 * width, 21), fill="black")
            draw.text((7, 4), f"Top    {sample_time:.3f} s    {phase}", fill="white")
            draw.text((width + 7, 4), "Wrist", fill="white")
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


def camera_evidence(capture, output):
    """Render a USB-only reference and map each video frame back to its source rows."""
    import av
    from PIL import Image, ImageDraw

    from xarm_twin.act_cameras import frame_times, nearest_indices

    capture, output = Path(capture), Path(output)
    manifest = json.loads((capture / "capture.json").read_text(encoding="utf-8"))
    overhead, wrist = [frame_times(manifest["frames"][camera]) for camera in CAMERAS]
    if any(manifest["report"][camera]["clock_domains"] != ["timestamp_domain.system_time"] for camera in CAMERAS):
        raise ValueError("Camera evidence requires both RGB streams on the system clock.")
    overlap = np.flatnonzero((overhead >= wrist[0]) & (overhead <= wrist[-1]))
    if len(overlap) < 2:
        raise ValueError("Camera evidence requires overlapping RGB streams.")
    # Pair consecutive frames around the middle so a half-frame tie cannot repeat a wrist frame.
    middle = int(overlap[len(overlap) // 2])
    offset = int(nearest_indices(wrist, overhead[middle])) - middle
    overhead_rows = np.arange(max(0, -offset), min(len(overhead), len(wrist) - offset))
    wrist_rows = overhead_rows + offset
    skew_ms = np.abs(overhead[overhead_rows] - wrist[wrist_rows]) * 1000
    if skew_ms.max() > 1000 / FPS:
        raise ValueError("Paired RGB frames differ by more than one frame period.")
    elapsed = overhead[overhead_rows] - overhead[0]
    height, width, _ = IMAGE_SHAPE
    output.mkdir(parents=True, exist_ok=False)
    dark_frames = np.zeros((len(CAMERAS), len(overhead_rows)), dtype=bool)
    with av.open(str(output / "synchronized.mp4"), mode="w", options={"movflags": "faststart"}) as video:
        stream = video.add_stream("h264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 2 * width, height, "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "19"}
        for index, (top_row, wrist_row, seconds) in enumerate(zip(overhead_rows, wrist_rows, elapsed)):
            frames = []
            for channel, (camera, row) in enumerate(zip(CAMERAS, (top_row, wrist_row), strict=True)):
                raw = np.load(image_path(capture, camera, row), allow_pickle=False)
                dark_frames[channel, index] = raw[::8, ::8].mean() < 12
                frames.append(orient_usb_rgb(camera, raw))
            image = Image.fromarray(np.concatenate(frames, axis=1))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 2 * width, 21), fill="black")
            draw.text((7, 4), f"Overhead    {seconds:.3f} s", fill="white")
            draw.text((width + 7, 4), "Wrist (180 deg)", fill="white")
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)

    dark_intervals_s = {}
    for camera, flags in zip(CAMERAS, dark_frames, strict=True):
        starts = np.flatnonzero(np.diff(flags, prepend=False) & flags)
        ends = np.flatnonzero(np.diff(flags, append=False) & flags)
        dark_intervals_s[camera] = [[float(elapsed[start]), float(elapsed[end])] for start, end in zip(starts, ends)]
    report = {
        "capture_manifest": str(capture / "capture.json"),
        "video_frame_count": len(overhead_rows),
        "video_fps": FPS,
        "overhead_row_for_video_frame_zero": int(overhead_rows[0]),
        "wrist_row_for_video_frame_zero": int(wrist_rows[0]),
        "source_row_stride": 1,
        "wrist_display_rotation_deg": 180,
        "max_camera_skew_ms": float(skew_ms.max()),
        "dark_frame_mean_rgb_cutoff": 12,
        "dark_intervals_s": dark_intervals_s,
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare_replays(reference, replays):
    result = []
    ref = reference.samples
    for replay in replays:
        trial = replay.samples
        count = min(reference.count, replay.count)
        start_error = np.abs(ref["state"][0] - trial["state"][0])
        rows = {
            "episode": str(replay.root),
            "mode": replay.manifest["details"]["action_kind"],
            "success": replay.manifest["success"],
            "compared_samples": count,
            "max_start_joint_error_rad": float(start_error[:7].max()),
            "joint_difference_from_expert_mae_rad": float(np.abs(ref["state"][:count, :7] - trial["state"][:count, :7]).mean()),
            "gripper_difference_from_expert_mae": float(np.abs(ref["state"][:count, 7] - trial["state"][:count, 7]).mean()),
            "max_resolved_joint_step_deg": float(np.rad2deg(np.abs(np.diff(trial["resolved"][1:, :, :7].reshape(-1, 7),
                                                                       axis=0)).max(initial=0))),
        }
        target_error = np.abs(trial["resolved"][1:, -1] - trial["state"][1:])
        rows["joint_tracking_mae_rad"] = float(target_error[:, :7].mean())
        rows["gripper_tracking_mae"] = float(target_error[:, 7].mean())
        settled = np.flatnonzero(trial["released"])
        rows["first_released_s"] = float(trial["time"][settled[0]]) if len(settled) else None
        result.append(rows)
    return result
