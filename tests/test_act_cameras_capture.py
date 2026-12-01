"""capture_cameras against a fake pyrealsense2: a capture that fails its frame check keeps its timestamps."""
import json
import sys
import threading
import time
import types

import numpy as np
import pytest

from xarm_twin.act_cameras import RGB_EXPOSURE, RGB_GAIN, capture_cameras, host_clock_domain
from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, image_path

# capture_cameras discards frames for 2 s after it starts its pipelines, then records; the fake wrist camera loses
# one frame 2.5 s in, inside a 1.5 s recording.
SKIP_AT = int(2.5 * FPS)
# Frames the fake pipeline holds for a late reader. A frame older than that is lost, as librealsense drops frames its
# reader has not collected in time; the count is small, like the pipeline's own queue.
QUEUE_FRAMES = 2


# The D435i colour sensor's exposure steps (units of 100 us), measured 2026-12-01: other requests snap to one of them.
EXPOSURE_STEPS = (39, 78, 156, 312)


def fake_realsense(skip_camera=None, image_shape=IMAGE_SHAPE, domain="timestamp_domain.system_time",
                   exposure_steps=EXPOSURE_STEPS):
    """A pyrealsense2 stand-in: two cameras streaming 30 fps RGB frames with host-time stamps.

    Each camera's colour sensor starts on auto-exposure (exposure 156, gain 64, the device defaults) and snaps an
    exposure request to the nearest of `exposure_steps`. `rs.sensors` maps serial -> sensor and `rs.started` /
    `rs.stopped` list the serials of pipelines started and stopped, for the tests to inspect.

    Each camera produces frame k at k / FPS after its first read, whether or not anyone reads it, and keeps only the
    newest QUEUE_FRAMES for a late reader. Every frame is written into the same buffer, stamped with its counter in
    pixel (0, 0), because librealsense reuses frame memory once the frame is released.
    """
    rs = types.SimpleNamespace(stream=types.SimpleNamespace(color="color"),
                               format=types.SimpleNamespace(rgb8="rgb8"),
                               camera_info=types.SimpleNamespace(serial_number="serial"),
                               option=types.SimpleNamespace(enable_auto_exposure="enable_auto_exposure",
                                                            exposure="exposure", gain="gain"),
                               sensors={}, started=[], stopped=[])

    class ColorSensor:
        def __init__(self):
            self.options = {"enable_auto_exposure": 1.0, "exposure": 156.0, "gain": 64.0}

        def set_option(self, option, value):
            if option == "exposure":
                value = min(exposure_steps, key=lambda step: abs(step - value))
            self.options[option] = float(value)

        def get_option(self, option):
            return self.options[option]

    class Frame:
        def __init__(self, number, stamp_ms, data):
            self.number, self.stamp_ms, self.data = number, stamp_ms, data

        def get_frame_number(self):
            return self.number

        def get_timestamp(self):
            return self.stamp_ms

        def get_frame_timestamp_domain(self):
            return domain

        def get_data(self):
            return self.data

    class Frames:
        def __init__(self, frame):
            self.frame = frame

        def get_color_frame(self):
            return self.frame

    class Pipeline:
        def __init__(self, context):
            self.serial, self.first, self.next = None, None, 1
            self.unix_minus_monotonic = time.time() - time.monotonic()
            self.buffer = np.zeros(image_shape, dtype=np.uint8)

        def start(self, config):
            self.serial = config.serial
            lens = types.SimpleNamespace(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)
            video = types.SimpleNamespace(get_intrinsics=lambda: lens)
            stream = types.SimpleNamespace(as_video_stream_profile=lambda: video)
            sensor = rs.sensors.setdefault(self.serial, ColorSensor())
            device = types.SimpleNamespace(first_color_sensor=lambda: sensor)
            rs.started.append(self.serial)
            return types.SimpleNamespace(get_stream=lambda kind: stream, get_device=lambda: device)

        def try_wait_for_frames(self, timeout_ms):
            if self.first is None:
                self.first = time.monotonic()
            newest = int((time.monotonic() - self.first) * FPS)
            self.next = max(self.next, newest - QUEUE_FRAMES + 1)  # older frames were dropped
            produced = self.first + self.next / FPS
            time.sleep(max(0.0, produced - time.monotonic()))
            number = self.next + (self.serial == CAMERAS.get(skip_camera) and self.next >= SKIP_AT)
            self.next += 1
            self.buffer[0, 0, :2] = number % 256, number // 256
            stamp_ms = (self.unix_minus_monotonic + produced) * 1000
            return True, Frames(Frame(number, stamp_ms, self.buffer))

        def stop(self):
            rs.stopped.append(self.serial)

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


def stall_one_save(monkeypatch, call=10, seconds=0.4):
    """One frame write stalls, as when the disk flushes or a scanner opens the file. Call 10 is inside the
    recording: the 2 s warm-up saves nothing."""
    save, calls = np.save, []

    def stalling_save(*args, **kwargs):
        calls.append(None)
        if len(calls) == call:
            time.sleep(seconds)
        save(*args, **kwargs)

    monkeypatch.setattr(np, "save", stalling_save)


def test_a_stalled_disk_write_loses_no_camera_frames(tmp_path, monkeypatch):
    """Session 01 take 4: both cameras lost ~11 frames at once while the PC wrote ~55 MB/s of frames."""
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense())
    stall_one_save(monkeypatch)
    report = capture_cameras(1.5, tmp_path / "cameras")
    assert [report[camera].get("error") for camera in CAMERAS] == [None, None]


def test_each_saved_image_is_the_frame_it_was_recorded_with(tmp_path, monkeypatch):
    """librealsense reuses a frame's memory once it is released; a write queued behind a stall must not see a later
    frame."""
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense())
    stall_one_save(monkeypatch)
    destination = tmp_path / "cameras"
    capture_cameras(1.5, destination)
    manifest = json.loads((destination / "capture.json").read_text(encoding="utf-8"))
    for camera in CAMERAS:
        counters = [row[0] for row in manifest["frames"][camera]]
        stamped = []
        for index in range(len(counters)):
            pixel = np.load(image_path(destination, camera, index))[0, 0]
            stamped.append(int(pixel[0]) + 256 * int(pixel[1]))
        assert stamped == counters


def test_a_failed_frame_write_fails_the_capture(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense())
    save, calls = np.save, []

    def failing_save(*args, **kwargs):
        calls.append(None)
        if len(calls) == 10:
            raise OSError("No space left on device")
        save(*args, **kwargs)

    monkeypatch.setattr(np, "save", failing_save)
    destination = tmp_path / "cameras"
    with pytest.raises(OSError, match="No space left"):
        capture_cameras(1.5, destination)
    assert not destination.exists()


def test_a_failed_camera_read_leaves_no_writer_running(tmp_path, monkeypatch):
    """A writer thread left waiting would keep the process from exiting after the error."""
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense(image_shape=(480, 640, 4)))
    before = set(threading.enumerate())
    with pytest.raises(ValueError, match="Expected RGB8"):
        capture_cameras(1.5, tmp_path / "cameras")
    assert [thread for thread in threading.enumerate() if thread not in before] == []


SYSTEM, GLOBAL, HARDWARE = ("timestamp_domain.system_time", "timestamp_domain.global_time",
                            "timestamp_domain.hardware_clock")


def rows_in(*domains):
    return [[i, 1000.0 * i, domain, float(i)] for i, domain in enumerate(domains)]


@pytest.mark.parametrize("top, wrist, shared", [
    (rows_in(SYSTEM, SYSTEM), rows_in(SYSTEM, SYSTEM), SYSTEM),  # stamped when the frame reached the PC
    (rows_in(GLOBAL, GLOBAL), rows_in(GLOBAL, GLOBAL), GLOBAL),  # camera clock mapped onto the PC clock
])
def test_both_streams_on_one_host_clock_domain_are_comparable(top, wrist, shared):
    assert host_clock_domain({"top_cam": top, "gripper_cam": wrist}) == shared


@pytest.mark.parametrize("top, wrist", [
    (rows_in(SYSTEM, SYSTEM), rows_in(GLOBAL, GLOBAL)),  # stamped at different points of a frame's life
    (rows_in(GLOBAL, SYSTEM), rows_in(GLOBAL, GLOBAL)),  # metadata lost partway through a stream
    (rows_in(HARDWARE, HARDWARE), rows_in(HARDWARE, HARDWARE)),  # the camera's own clock, not the PC's
    ([], []),
])
def test_streams_not_on_one_host_clock_domain_are_refused(top, wrist):
    with pytest.raises(ValueError, match="host-clock"):
        host_clock_domain({"top_cam": top, "gripper_cam": wrist})


def test_a_capture_on_the_mapped_camera_clock_reports_the_camera_pairing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_realsense(domain=GLOBAL))
    report = capture_cameras(1.5)
    assert report["nearest_camera_timestamp_delta_ms"]["max"] < 1000 / FPS


def test_a_capture_records_on_a_fixed_exposure_and_says_which(tmp_path, monkeypatch):
    """Auto-exposure moves when each image is taken, scene by scene; the capture must hold one exposure."""
    rs = fake_realsense()
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    report = capture_cameras(1.5)
    for camera, serial in CAMERAS.items():
        sensor = rs.sensors[serial]
        assert sensor.get_option("enable_auto_exposure") == 0
        assert sensor.get_option("exposure") == RGB_EXPOSURE
        assert sensor.get_option("gain") == RGB_GAIN
        assert report["profiles"][camera]["colour_sensor"] == {"auto_exposure": False, "exposure": RGB_EXPOSURE,
                                                              "gain": RGB_GAIN}


def test_a_camera_that_does_not_take_the_exposure_refuses_to_record(monkeypatch):
    rs = fake_realsense(exposure_steps=(39, 156))  # the requested step does not exist on this sensor
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    with pytest.raises(RuntimeError, match="exposure"):
        capture_cameras(1.5)
    assert sorted(rs.stopped) == sorted(rs.started)  # no pipeline left streaming
