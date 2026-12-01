"""capture_cameras against a fake pyrealsense2: a capture that fails its frame check keeps its timestamps."""
import json
import sys
import time
import types

import numpy as np
import pytest

from xarm_twin.act_cameras import capture_cameras
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, image_path

# capture_cameras discards frames for 2 s after it starts its pipelines, then records; the fake wrist camera loses
# one frame 2.5 s in, inside a 1.5 s recording.
SKIP_AT = int(2.5 * FPS)


def fake_realsense(skip_camera=None):
    """A pyrealsense2 stand-in: two cameras streaming 30 fps RGB frames with host-time stamps."""
    rs = types.SimpleNamespace(stream=types.SimpleNamespace(color="color"),
                               format=types.SimpleNamespace(rgb8="rgb8"),
                               camera_info=types.SimpleNamespace(serial_number="serial"))
    image = np.zeros(IMAGE_SHAPE, dtype=np.uint8)

    class Frame:
        def __init__(self, number):
            self.number, self.stamp_ms = number, time.time() * 1000

        def get_frame_number(self):
            return self.number

        def get_timestamp(self):
            return self.stamp_ms

        def get_frame_timestamp_domain(self):
            return "timestamp_domain.system_time"

        def get_data(self):
            return image

    class Frames:
        def __init__(self, frame):
            self.frame = frame

        def get_color_frame(self):
            return self.frame

    class Pipeline:
        def __init__(self, context):
            self.serial, self.number, self.delivered = None, 0, 0

        def start(self, config):
            self.serial = config.serial
            lens = types.SimpleNamespace(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)
            video = types.SimpleNamespace(get_intrinsics=lambda: lens)
            stream = types.SimpleNamespace(as_video_stream_profile=lambda: video)
            return types.SimpleNamespace(get_stream=lambda kind: stream)

        def try_wait_for_frames(self, timeout_ms):
            if self.delivered == 0:
                self.first = time.monotonic()
            due = self.first + (self.delivered + 1) / FPS  # a fixed 30 Hz schedule, whatever the caller's overhead
            time.sleep(max(0.0, due - time.monotonic()))
            self.number += 1
            self.delivered += 1
            if self.serial == CAMERAS.get(skip_camera) and self.delivered == SKIP_AT:
                self.number += 1  # one frame lost inside the camera
            return True, Frames(Frame(self.number))

        def stop(self):
            pass

    class Config:
        def enable_device(self, serial):
            self.serial = serial

        def enable_stream(self, *args):
            pass

    devices = [types.SimpleNamespace(get_info=lambda key, s=s: s) for s in CAMERAS.values()]
    rs.context = lambda: types.SimpleNamespace(query_devices=lambda: devices)
    rs.pipeline = Pipeline
    rs.config = Config
    return rs


def test_a_clean_capture_is_renamed_to_its_destination(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense())
    destination = tmp_path / "cameras"
    report = capture_cameras(1.5, destination)
    assert not list(tmp_path.glob(".cameras-*"))
    manifest = json.loads((destination / "capture.json").read_text(encoding="utf-8"))
    assert manifest["report"] == report
    assert all("error" not in report[camera] and report[camera]["frames"] >= FPS for camera in CAMERAS)


def test_a_capture_with_a_lost_frame_still_raises_but_keeps_its_timestamps(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense(skip_camera="gripper_cam"))
    destination = tmp_path / "cameras"
    with pytest.raises(ValueError, match="Missing, duplicate or unordered"):
        capture_cameras(1.5, destination)
    assert not destination.exists()  # a failed capture is never renamed to look like a valid one
    kept = list(tmp_path.glob(".cameras-*"))
    assert len(kept) == 1
    manifest = json.loads((kept[0] / "capture.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == 1
    assert "Missing, duplicate or unordered" in manifest["report"]["gripper_cam"]["error"]
    assert manifest["report"]["top_cam"]["frames"] == len(manifest["frames"]["top_cam"])
    for camera in CAMERAS:
        rows = manifest["frames"][camera]
        assert len(rows) >= FPS  # every saved frame keeps its counter and timestamps
        assert image_path(kept[0], camera, len(rows) - 1).exists()
        assert not image_path(kept[0], camera, len(rows)).exists()
