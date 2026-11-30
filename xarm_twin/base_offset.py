"""Base in-plane offset (x, y, yaw) from tabletop texture landmarks, with the wrist mount held fixed.

The table plane cannot see the robot base's x, y or yaw, so a bench XY <-> wrist pixel pairing is used.
The offset is reported, never applied.
"""
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from xarm_twin.wrist_calibration import bench_from_base_lab, levenberg_marquardt, project

MIN_LANDMARKS = 12


@dataclass
class LandmarkSet:
    """Tabletop landmarks (bench z = 0) and where the wrist ACT view saw them."""
    bench_xy: np.ndarray  # (K, 2) metres
    px: np.ndarray  # (K, 2) pixels


@dataclass
class BaseOffset:
    dx_mm: float
    dy_mm: float
    dyaw_deg: float
    rms_px: float
    points: int


def offset_base(dx_mm, dy_mm, dyaw_deg):
    """``translate(dx, dy, 0) @ bench_from_base_lab() @ Rz(dyaw)``: a yaw about J1, then a bench-frame shift."""
    shift = np.eye(4)
    shift[:2, 3] = np.array([dx_mm, dy_mm]) / 1000
    yaw = np.radians(dyaw_deg)
    spin = np.eye(4)
    spin[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return shift @ bench_from_base_lab() @ spin


def project_landmarks(bench_from_base, base_from_gripper, gripper_from_camera, matrix, bench_xy):
    """Pixels (K, 2) of bench points ``[x, y, 0]`` seen by the wrist camera."""
    bench_xy = np.asarray(bench_xy, dtype=float).reshape(-1, 2)
    points = np.column_stack((bench_xy, np.zeros(len(bench_xy))))
    return project(matrix, bench_from_base @ base_from_gripper @ gripper_from_camera, points)


def fit_base_offset(views: Sequence[tuple], gripper_from_camera, matrix) -> BaseOffset:
    """Fit ``(dx_mm, dy_mm, dyaw_deg)`` from ``(base_from_gripper, LandmarkSet)`` views."""
    total = sum(len(marks.bench_xy) for _, marks in views)
    if total < MIN_LANDMARKS:
        raise ValueError(f"Need at least {MIN_LANDMARKS} landmarks in total; got {total}.")

    def residuals(x):
        base = offset_base(*x)
        return np.concatenate([(project_landmarks(base, pose, gripper_from_camera, matrix, marks.bench_xy)
                                - np.asarray(marks.px, dtype=float)).ravel() for pose, marks in views])

    x, _ = levenberg_marquardt(residuals, np.zeros(3))
    pixel_error = residuals(x).reshape(-1, 2)
    rms = np.sqrt(np.mean(np.sum(pixel_error ** 2, axis=1)))
    return BaseOffset(float(x[0]), float(x[1]), float(x[2]), float(rms), int(total))
