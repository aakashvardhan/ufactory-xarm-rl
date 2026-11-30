"""Wrist camera mount (``gripper_from_camera``) from the table plane seen by wrist depth at stationary poses.

A plane ``(n, o)`` means ``n . p + o = 0`` with ``n`` a unit normal on the camera's side, so ``o > 0`` is the
camera's distance when the plane is expressed in the camera frame. The table is a fixed plane in the robot base
frame; each view gives its normal and distance in the camera frame. Transforms are 4x4 ``<to>_from_<from>`` in metres.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from xarm_twin.wrist_calibration import (
    bench_from_base_lab, central_jacobian, levenberg_marquardt, pose_matrix, pose_vector,
)

MIN_VIEWS = 6
MIN_TILT_SPREAD_DEG = 8.0
MIN_LEAN_SPREAD_DEG = 3.0  # constant leans put the normals on a cone: mount and table offset become collinear
ANGLE_WEIGHT_M = 0.6  # inverse-noise weight on angular residuals (rad -> m): 0.5 mm distance / 0.05 deg normal ~ 0.57 m


@dataclass
class PlaneView:
    name: str
    base_from_gripper: np.ndarray
    normal_camera: np.ndarray | None  # None: plane unavailable (held-out views only)
    distance_m: float | None
    studio_sample: dict = field(default_factory=dict)


@dataclass
class PlaneFit:
    gripper_from_camera: np.ndarray
    plane: tuple
    residuals: dict
    tilt_spread_deg: float
    lean_spread_deg: float
    translation_sigma_mm: float  # 1-sigma of the mount translation (norm of the three std devs); a report, not a gate
    offset_sigma_mm: float  # 1-sigma of the table offset


def table_plane_lab():
    """Bench z = 0 in the robot base frame of ``bench_from_base_lab()``."""
    bench_from_base = bench_from_base_lab()
    up = np.array([0.0, 0.0, 1.0])
    return bench_from_base[:3, :3].T @ up, float(up @ bench_from_base[:3, 3])


def predict_plane(base_from_gripper, gripper_from_camera, plane):
    """The base-frame ``plane`` as (unit normal, distance) in the camera frame."""
    normal, offset = np.asarray(plane[0], dtype=float), float(plane[1])
    camera = base_from_gripper @ gripper_from_camera
    return camera[:3, :3].T @ normal, float(normal @ camera[:3, 3] + offset)


def normal_angle_deg(a, b):
    """Angle in degrees between two unit normals."""
    return float(np.degrees(np.arccos(np.clip(np.asarray(a, dtype=float) @ np.asarray(b, dtype=float), -1, 1))))


def plane_residual(view, gripper_from_camera, plane):
    """Normal angle (deg) and signed predicted - measured distance (mm) of ``view`` under a mount and base-frame plane."""
    normal_pred, distance_pred = predict_plane(view.base_from_gripper, gripper_from_camera, plane)
    measured = np.asarray(view.normal_camera, dtype=float)
    return {"angle_deg": normal_angle_deg(normal_pred, measured / np.linalg.norm(measured)),
            "distance_mm": float((distance_pred - float(view.distance_m)) * 1000)}


def _gripper_normals(views, normal):
    return np.array([view.base_from_gripper[:3, :3].T @ normal for view in views])


def _normal_spread_deg(views, index):
    normal, _ = table_plane_lab()
    a = _gripper_normals(views, normal)
    if len(a) <= index:
        return 0.0
    singular = np.linalg.svd(a - a.mean(axis=0), compute_uv=False)
    return float(np.degrees(singular[index] / np.sqrt(len(a))))


def tilt_spread_deg(views):
    """Spread of the lab table normal across the gripper frames; near zero for rolls about the normal only."""
    return _normal_spread_deg(views, 1)


def lean_spread_deg(views):
    """Third singular value of the same normals; near zero when every view leans by about the same angle."""
    return _normal_spread_deg(views, 2)


def _sigmas(residuals, x):
    """1-sigma of the mount translation (mm, norm of the three) and of the table offset (mm) at the LM solution.

    ``x`` is the mount pose vector (rotation 0:3, translation 3:6), the table tilt (6:8) and the offset (8).
    """
    jac = central_jacobian(residuals, x)
    r = residuals(x)
    rms2 = float(r @ r) / max(1, len(r) - len(x))
    normal = jac.T @ jac
    if np.linalg.matrix_rank(normal) < len(x):
        return float("inf"), float("inf")
    std = np.sqrt(np.abs(np.diag(np.linalg.inv(normal) * rms2)))
    return float(np.linalg.norm(std[3:6]) * 1000), float(std[8] * 1000)


def _tilted(normal_lab, tilt):
    return cv2.Rodrigues(np.array([tilt[0], tilt[1], 0.0]))[0] @ normal_lab


def solve_plane_hand_eye(views):
    """Closed-form rotation and translation, then LM over the mount, the table tilt and its offset."""
    used = [view for view in views if view.normal_camera is not None and view.distance_m is not None]
    if len(used) < MIN_VIEWS:
        raise ValueError(f"Plane hand-eye needs at least {MIN_VIEWS} views with a table plane; got {len(used)}.")
    spread = tilt_spread_deg(used)
    if spread < MIN_TILT_SPREAD_DEG:
        raise ValueError(f"Views lack tilt diversity: spread {spread:.2f} deg < {MIN_TILT_SPREAD_DEG} deg; "
                         "tilt the wrist toward several directions, not only roll or translate it.")
    lean = lean_spread_deg(used)
    if lean < MIN_LEAN_SPREAD_DEG:
        raise ValueError(f"Views lack lean diversity: spread {lean:.2f} deg < {MIN_LEAN_SPREAD_DEG} deg; "
                         "mix small and large wrist leans (e.g. 15 and 45 deg), not one lean angle in every direction.")

    normal_lab, _ = table_plane_lab()
    measured = np.array([np.asarray(view.normal_camera, dtype=float) for view in used])
    measured /= np.linalg.norm(measured, axis=1, keepdims=True)
    distances = np.array([float(view.distance_m) for view in used])
    positions = np.array([view.base_from_gripper[:3, 3] for view in used])

    # 1. Rotation: Kabsch on camera-frame normals onto gripper-frame normals.
    a = _gripper_normals(used, normal_lab)
    u, _, vt = np.linalg.svd(measured.T @ a)
    fix = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    initial = np.eye(4)
    initial[:3, :3] = vt.T @ fix @ u.T

    # 2. Translation and offset: (n^T R_i) t + o = d_i - n . p_i.
    design = np.column_stack((a, np.ones(len(used))))
    solution = np.linalg.lstsq(design, distances - positions @ normal_lab, rcond=None)[0]
    initial[:3, 3] = solution[:3]

    # 3. Refinement: mount (6), table tilt about base x and y (2), offset (1).
    def residuals(x):
        mount, normal = pose_matrix(x[:6]), _tilted(normal_lab, x[6:8])
        out = []
        for view, normal_meas, distance_meas in zip(used, measured, distances, strict=True):
            normal_pred, distance_pred = predict_plane(view.base_from_gripper, mount, (normal, x[8]))
            out.extend((normal_pred - normal_meas) * ANGLE_WEIGHT_M)
            out.append(distance_pred - distance_meas)
        return np.asarray(out)

    x, _ = levenberg_marquardt(residuals, np.concatenate((pose_vector(initial), [0.0, 0.0, solution[3]])))
    mount, plane = pose_matrix(x[:6]), (_tilted(normal_lab, x[6:8]), float(x[8]))

    translation_sigma_mm, offset_sigma_mm = _sigmas(residuals, x)

    report = {view.name: plane_residual(view, mount, plane) for view in used}
    return PlaneFit(mount, plane, report, spread, lean, translation_sigma_mm, offset_sigma_mm)
