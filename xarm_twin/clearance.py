"""Fingertip-to-table clearance from the wrist depth stream.

Advisory only: this module reads depth and reports a status. It cannot stop the arm.
Any doubt (too little valid depth, no plane found) is reported as ``stop``.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from xarm_twin.plane_fit import fit_plane

MIN_DEPTH_M = 0.08
MAX_DEPTH_M = 1.0
STRIDE = 4  # keep every STRIDE-th pixel in each direction


@dataclass(frozen=True)
class ClearanceConfig:
    fingertip_in_gripper_m: tuple[float, float, float]
    warn_mm: float
    stop_mm: float
    min_valid_fraction: float


@dataclass
class ClearanceReading:
    status: str  # "ok" | "warn" | "stop"
    clearance_mm: float | None
    camera_distance_mm: float | None
    valid_fraction: float
    reason: str
    detail: str = ""  # full diagnostic text for logs; never shown on the console


def load_clearance_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ("fingertip_in_gripper_m", "warn_mm", "stop_mm", "min_valid_fraction"):
        if field not in data:
            raise ValueError(f"Clearance config {path} is missing '{field}'.")
    fingertip = tuple(float(value) for value in data["fingertip_in_gripper_m"])
    if len(fingertip) != 3:
        raise ValueError("fingertip_in_gripper_m must have three values.")
    warn_mm, stop_mm = float(data["warn_mm"]), float(data["stop_mm"])
    if not 0 < stop_mm < warn_mm:
        raise ValueError(f"Clearance config needs 0 < stop_mm < warn_mm, got stop_mm={stop_mm}, warn_mm={warn_mm}.")
    fraction = float(data["min_valid_fraction"])
    if not 0 < fraction <= 1:
        raise ValueError(f"min_valid_fraction must be in (0, 1], got {fraction}.")
    return ClearanceConfig(fingertip, warn_mm, stop_mm, fraction)


def fingertip_in_camera(gripper_from_camera, fingertip_in_gripper):
    """The fingertip in the ACT camera frame: inv(gripper_from_camera) applied to the point."""
    point = np.append(np.asarray(fingertip_in_gripper, dtype=float), 1.0)
    return (np.linalg.inv(np.asarray(gripper_from_camera, dtype=float)) @ point)[:3]


def depth_to_act_points(depth_m, intrinsics, depth_to_color, rotation_deg):
    """Subsampled in-range depth as points in the colour frame, flipped once into the ACT view."""
    fx, fy, ppx, ppy = intrinsics
    rows, cols = np.indices(depth_m.shape)
    z = depth_m[::STRIDE, ::STRIDE]
    keep = (z >= MIN_DEPTH_M) & (z <= MAX_DEPTH_M)
    z = z[keep]
    u, v = cols[::STRIDE, ::STRIDE][keep], rows[::STRIDE, ::STRIDE][keep]
    native = np.column_stack(((u - ppx) / fx * z, (v - ppy) / fy * z, z))
    rotation, translation = depth_to_color
    points = native @ np.asarray(rotation, dtype=float).T + np.asarray(translation, dtype=float)
    if rotation_deg == 180:
        points[:, :2] *= -1
    return points


def assess(depth_m, intrinsics, depth_to_color, rotation_deg, fingertip_camera, config):
    depth_m = np.asarray(depth_m, dtype=float)
    valid_fraction = float(np.mean((depth_m >= MIN_DEPTH_M) & (depth_m <= MAX_DEPTH_M)))
    if valid_fraction < config.min_valid_fraction:
        return ClearanceReading("stop", None, None, valid_fraction,
                                f"too little valid depth ({valid_fraction:.0%} < {config.min_valid_fraction:.0%})")
    points = depth_to_act_points(depth_m, intrinsics, depth_to_color, rotation_deg)
    try:
        normal, offset = fit_plane(points)
    except ValueError as error:
        return ClearanceReading("stop", None, None, valid_fraction, "no table plane found", str(error))
    clearance_mm = float((normal @ np.asarray(fingertip_camera, dtype=float) + offset) * 1000)
    status = "stop" if clearance_mm <= config.stop_mm else "warn" if clearance_mm <= config.warn_mm else "ok"
    return ClearanceReading(status, clearance_mm, float(offset * 1000), valid_fraction, "")
