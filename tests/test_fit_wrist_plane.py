import pytest

from scripts.diagnostics.fit_wrist_plane import check_same_pose, duplicate_capture_names, load_capture
from test_wrist_plane_capture import write_capture


def test_captures_sharing_a_basename_are_reported(tmp_path):
    train = [tmp_path / "a" / "pose-1", tmp_path / "a" / "pose-2", tmp_path / "b" / "pose-2"]
    heldout = [tmp_path / "a" / "pose-1", tmp_path / "a" / "pose-3"]
    assert duplicate_capture_names(train + heldout) == ["pose-1", "pose-2"]
    assert duplicate_capture_names(train[:2] + heldout[1:]) == []


def test_capture_must_hold_one_pose_across_the_rgb_and_rgbd_windows():
    rgbd = {"joints_deg": [10.0] * 7, "tcp_mm_deg": [500, 0, 300, 180, 0, 0], "stationary_samples": 3}
    check_same_pose({"joints_deg": [10] * 7, "tcp_mm_deg": [500.0, 0, 300, 180, 0, 0], "state": "Normal"}, rgbd)
    with pytest.raises(ValueError, match="moved between the RGB and RGB-D captures"):
        check_same_pose({"joints_deg": [10.0] * 6 + [10.1], "tcp_mm_deg": rgbd["tcp_mm_deg"]}, rgbd)
    with pytest.raises(ValueError, match="moved between the RGB and RGB-D captures"):
        check_same_pose({"joints_deg": rgbd["joints_deg"], "tcp_mm_deg": [501, 0, 300, 180, 0, 0]}, rgbd)


def test_capture_load_failures_name_the_capture(tmp_path):
    capture, controller = write_capture(tmp_path, moving=True)
    with pytest.raises(ValueError, match="not stationary") as error:
        load_capture(capture, controller, {}, heldout=False)
    assert str(error.value).startswith(f"{capture}: ")
