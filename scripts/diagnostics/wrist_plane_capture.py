"""Load a stationary RGB-D capture and measure the table plane in the wrist camera's ACT frame."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.fit_camera_mounts import Capture, studio_mount
from xarm_twin.act_data import CAMERAS


@dataclass
class RgbdPose:
    studio: dict
    probes: dict[str, dict]
    rgbd_root: Path
    started_at_utc: str


@dataclass
class PlaneObservation:
    """Plane n·p + o = 0 in the ACT camera frame: unit n toward the camera, o the camera's distance."""

    normal: np.ndarray
    distance_m: float
    check_rms_mm: float
    samples: int


def load_rgbd_pose(capture: Path, controller_path: Path) -> RgbdPose:
    rgbd_root = capture / "rgbd"
    inventory = json.loads((rgbd_root / "cameras.json").read_text(encoding="utf-8"))
    probes = {camera["info"]["serial_number"]: camera["frame_probe"] for camera in inventory["cameras"]}
    _, studio = studio_mount(capture / "studio-pose.jsonl", controller_path, probes)
    return RgbdPose(studio, probes, rgbd_root, inventory["started_at_utc"])


def table_plane_observation(rgbd_root: Path, probe: dict) -> PlaneObservation:
    try:
        capture = Capture(rgbd_root, CAMERAS["gripper_cam"], probe, "gripper_cam")
        residual = capture.check_points @ capture.normal + capture.distance
        if not len(residual):
            raise ValueError("no check points near the plane")
    except ValueError as error:
        raise ValueError(f"No usable tabletop plane in the wrist depth ({error})") from error
    return PlaneObservation(capture.normal, float(capture.distance), float(np.sqrt(np.mean(residual**2)) * 1000),
                            len(residual))
