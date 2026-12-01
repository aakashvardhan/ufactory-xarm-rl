import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from calibration_fixtures import LOW_RES, plane_depth, rotation, transform
from scripts.diagnostics import monitor_clearance as monitor
from scripts.diagnostics.monitor_clearance import render_status
from xarm_twin.clearance import (
    ClearanceConfig, ClearanceReading, assess, depth_to_act_points, fingertip_in_camera, load_clearance_config,
)

IDENTITY = (np.eye(3), np.zeros(3))
CONFIG = ClearanceConfig((0.0, 0.0, 0.172), warn_mm=30.0, stop_mm=15.0, min_valid_fraction=0.3)
FINGERTIP = np.array([0.0, 0.03, 0.126])  # ACT camera frame: 126 mm ahead of the lens, as in the tape photo


def test_tape_pose_reproduces_the_measured_fingertip_clearance():
    reading = assess(plane_depth((0, 0, -1), 0.180), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG)
    assert reading.status == "ok"
    assert reading.camera_distance_mm == pytest.approx(180.0, abs=0.5)
    assert reading.clearance_mm == pytest.approx(54.0, abs=0.5)


def test_tilted_table_is_measured_in_the_rotated_act_frame():
    native = np.array([0.2, 0.1, -1.0]) / np.linalg.norm([0.2, 0.1, -1.0])
    fingertip = np.array([0.02, -0.01, 0.126])
    reading = assess(plane_depth(native, 0.20), LOW_RES, IDENTITY, 180, fingertip, CONFIG)
    act_normal = native * [-1, -1, 1]  # the 180-degree wrist flip, applied once
    assert reading.clearance_mm == pytest.approx((act_normal @ fingertip + 0.20) * 1000, abs=0.5)


@pytest.mark.parametrize("offset, status", [(0.166, "ok"), (0.151, "warn"), (0.136, "stop")])
def test_status_follows_the_fingertip_clearance(offset, status):
    assert assess(plane_depth((0, 0, -1), offset), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG).status == status


def test_missing_depth_is_a_stop():
    reading = assess(np.zeros((240, 424)), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG)
    assert reading.status == "stop" and reading.clearance_mm is None and "depth" in reading.reason
    mostly_invalid = plane_depth((0, 0, -1), 0.180)
    mostly_invalid[:200] = 0.0  # only 1/6 of the view still sees the table
    assert assess(mostly_invalid, LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG).status == "stop"


def test_fingertip_is_expressed_in_the_camera_frame():
    mount = transform(rotation((0, 0, 1), 90), (0.07, 0.0, 0.03))
    np.testing.assert_allclose(fingertip_in_camera(mount, (0.0, 0.0, 0.172)),
                               np.linalg.inv(mount)[:3, :3] @ [0, 0, 0.172] + np.linalg.inv(mount)[:3, 3], atol=1e-12)


def test_clearance_config_rejects_inverted_thresholds(tmp_path):
    path = tmp_path / "clearance.json"
    path.write_text(json.dumps({"fingertip_in_gripper_m": [0, 0, 0.172], "warn_mm": 15, "stop_mm": 30,
                                "min_valid_fraction": 0.3}), encoding="utf-8")
    with pytest.raises(ValueError, match="stop_mm"):
        load_clearance_config(path)


def test_console_line_fully_overwrites_the_previous_one_within_the_width():
    stop = ClearanceReading("stop", None, None, 0.12, "too little valid depth (12% < 30%) " * 4)
    ok = ClearanceReading("ok", 54.0, 180.0, 0.92, "")
    first, second = render_status(stop, 60), render_status(ok, 60)
    assert len(first) == len(second) == 60
    assert first.startswith("STOP clearance -- mm | camera -- mm | valid 12%")
    assert second.startswith("OK clearance 54 mm | camera 180 mm | valid 92%") and second.endswith(" ")
    assert len(render_status(stop, 0)) == len(render_status(stop, -5)) == 20  # a bad width is clamped, never negative-sliced


def test_plane_failure_reason_is_short_and_keeps_the_fit_text_as_detail():
    reading = assess(np.random.default_rng(0).uniform(0.1, 0.9, (240, 424)), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG)
    assert reading.status == "stop" and "plane" in reading.reason and len(reading.reason) < 40
    assert "tabletop" in reading.detail


def test_clearance_is_the_lowest_of_the_configured_gripper_points():
    lower = FINGERTIP + [0.0, 0.0, 0.020]  # 20 mm further along the view axis, toward the table
    reading = assess(plane_depth((0, 0, -1), 0.180), LOW_RES, IDENTITY, 180, np.array([FINGERTIP, lower]), CONFIG)
    assert reading.clearance_mm == pytest.approx(34.0, abs=0.5)
    assert reading.clearance_mm == pytest.approx(
        assess(plane_depth((0, 0, -1), 0.180), LOW_RES, IDENTITY, 180, lower, CONFIG).clearance_mm)
    mount = transform(rotation((0, 0, 1), 90), (0.07, 0.0, 0.03))
    points = fingertip_in_camera(mount, [(0.0, 0.0, 0.172), (0.02, 0.0, 0.18)])
    assert points.shape == (2, 3)
    np.testing.assert_allclose(points[1], fingertip_in_camera(mount, (0.02, 0.0, 0.18)), atol=1e-12)


@pytest.mark.parametrize("points, expected", [([0, 0, 0.172], ((0.0, 0.0, 0.172),)),
                                              ([[0, 0, 0.172], [0.01, 0, 0.18]], ((0.0, 0.0, 0.172), (0.01, 0.0, 0.18)))])
def test_clearance_config_accepts_one_point_or_a_list_of_points(tmp_path, points, expected):
    path = tmp_path / "clearance.json"
    path.write_text(json.dumps({"fingertip_in_gripper_m": points, "warn_mm": 30, "stop_mm": 15,
                                "min_valid_fraction": 0.3}), encoding="utf-8")
    assert load_clearance_config(path).fingertip_in_gripper_m == expected
    path.write_text(json.dumps({"fingertip_in_gripper_m": [[0, 0]], "warn_mm": 30, "stop_mm": 15,
                                "min_valid_fraction": 0.3}), encoding="utf-8")
    with pytest.raises(ValueError, match="fingertip_in_gripper_m"):
        load_clearance_config(path)


def test_the_shipped_clearance_config_keeps_its_single_tcp_point():
    config = load_clearance_config(Path(__file__).resolve().parents[1] / "assets/calibration/wrist_clearance.json")
    assert config.fingertip_in_gripper_m == ((0.0, 0.0, 0.172),)


def test_only_the_two_supported_wrist_rotations_are_accepted():
    with pytest.raises(ValueError, match="rotation_deg"):
        depth_to_act_points(plane_depth((0, 0, -1), 0.180), LOW_RES, IDENTITY, 90)


def monitor_args(tmp_path, seconds):
    return SimpleNamespace(log=tmp_path / "new" / "dir" / "clearance.jsonl", until_enter=False, seconds=seconds,
                           depth_profile=(424, 240, 30))


def test_monitor_always_ends_on_a_stopped_line_and_creates_the_log_directory(tmp_path, monkeypatch, capsys):
    realsense = MagicMock()
    realsense.pipeline.return_value.try_wait_for_frames.return_value = (False, None)
    monkeypatch.setitem(sys.modules, "pyrealsense2", realsense)
    tones = []
    monkeypatch.setattr(monitor, "beep", lambda status, wait=False: tones.append((status, wait)))
    args = monitor_args(tmp_path, seconds=0.05)  # ends before the first assessment
    monitor.run(args, CONFIG, "sha")
    assert args.log.parent.is_dir()
    last = capsys.readouterr().out.rstrip("\n").split("\r")[-1]
    assert last.startswith("MONITOR STOPPED - no clearance reading") and tones == []


def test_monitor_crash_overwrites_the_status_and_sounds_stop_once(tmp_path, monkeypatch, capsys):
    realsense = MagicMock()
    realsense.pipeline.return_value.start.side_effect = RuntimeError("device lost")
    monkeypatch.setitem(sys.modules, "pyrealsense2", realsense)
    tones = []
    monkeypatch.setattr(monitor, "beep", lambda status, wait=False: tones.append((status, wait)))
    with pytest.raises(RuntimeError, match="device lost"):
        monitor.run(monitor_args(tmp_path, seconds=10), CONFIG, "sha")
    last = capsys.readouterr().out.rstrip("\n").split("\r")[-1]
    assert last.startswith("MONITOR STOPPED - no clearance reading")
    assert tones == [("stop", True)]


def test_monitor_still_ends_on_stopped_when_releasing_a_lost_camera_fails(tmp_path, monkeypatch, capsys):
    realsense = MagicMock()
    pipe = realsense.pipeline.return_value
    pipe.try_wait_for_frames.side_effect = RuntimeError("device lost")
    pipe.stop.side_effect = RuntimeError("stop failed")
    monkeypatch.setitem(sys.modules, "pyrealsense2", realsense)
    tones = []
    monkeypatch.setattr(monitor, "beep", lambda status, wait=False: tones.append((status, wait)))
    args = monitor_args(tmp_path, seconds=10)
    with pytest.raises(RuntimeError):
        monitor.run(args, CONFIG, "sha")
    last = capsys.readouterr().out.rstrip("\n").split("\r")[-1]
    assert last.startswith("MONITOR STOPPED - no clearance reading")
    assert tones == [("stop", True)]
    pipe.stop.assert_called_once()
    args.log.write_text("", encoding="utf-8")  # the log handle was closed, so the file is free to rewrite
