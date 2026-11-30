"""Shared geometry for calibrating the wrist camera mount: flange pose, projection, scoring and a small LM solver.

Transforms are 4x4 numpy arrays named ``<to>_from_<from>`` in metres. Studio TCP poses are
``[x, y, z mm, roll, pitch, yaw deg]`` with R = Rz @ Ry @ Rx in the robot base frame.
"""

import cv2
import numpy as np

from xarm_twin import cameras, lab
from xarm_twin.act_data import act_camera_intrinsics


def base_from_gripper(tcp_mm_deg, controller_status):
    """Flange pose in the robot base frame from a Studio TCP pose and the controller's translation-only TCP offset."""
    offset = np.asarray(controller_status["xarm_tcp_offset"])
    if np.any(controller_status["xarm_world_offset"]) or np.any(offset[3:]):
        raise ValueError("Studio pose comparison requires zero world offset and a translation-only TCP offset.")
    tcp = np.asarray(tcp_mm_deg)
    rx, ry, rz = (cv2.Rodrigues(angle * axis)[0] for angle, axis in zip(np.radians(tcp[3:]), np.eye(3), strict=True))
    rotation = rz @ ry @ rx
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = (tcp[:3] - rotation @ offset[:3]) / 1000
    return pose


def bench_from_base_lab():
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(cameras.quat_matrix(lab.ROBOT_QUAT))
    pose[:3, 3] = lab.ROBOT_POS
    return pose


def bench_from_gripper(tcp_mm_deg, controller_status):
    return bench_from_base_lab() @ base_from_gripper(tcp_mm_deg, controller_status)


def act_matrix(camera):
    fx, fy, cx, cy = act_camera_intrinsics(camera)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def project(matrix, frame_from_camera, points):
    """Pixels (N, 2) of ``points`` (N, 3) given in the frame that ``frame_from_camera`` maps the camera into."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    camera = (points - frame_from_camera[:3, 3]) @ frame_from_camera[:3, :3]
    if np.any(camera[:, 2] <= 0):
        raise ValueError("Some points lie behind the camera.")
    pixels = camera @ matrix.T
    return pixels[:, :2] / pixels[:, 2:]


def pose_delta(a, b):
    """Translation (mm) and rotation (deg) of ``inv(a) @ b``."""
    delta = np.linalg.inv(a) @ b
    angle = np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0])
    return float(np.linalg.norm(delta[:3, 3]) * 1000), float(np.degrees(angle))


def pose_vector(pose):
    return np.concatenate((cv2.Rodrigues(pose[:3, :3])[0].ravel(), pose[:3, 3]))


def pose_matrix(vector):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.asarray(vector[:3], dtype=float))[0]
    pose[:3, 3] = vector[3:]
    return pose


def score_pixels(predicted, observed):
    """Pixel error statistics; the median shifts are signed ``observed - predicted``."""
    predicted, observed = np.asarray(predicted, dtype=float), np.asarray(observed, dtype=float)
    shift = observed - predicted
    error = np.linalg.norm(shift, axis=1)
    return {"points": len(error), "span_xy_px": np.ptp(predicted, axis=0).tolist(),
            "median_px": float(np.median(error)), "p90_px": float(np.percentile(error, 90)),
            "max_px": float(error.max()), "median_dx_px": float(np.median(shift[:, 0])),
            "median_dy_px": float(np.median(shift[:, 1]))}


def central_jacobian(residuals, x):
    """Central-difference Jacobian (step 1e-6) of ``residuals`` at ``x``; the one ``levenberg_marquardt`` uses."""
    return np.column_stack([(residuals(x + e) - residuals(x - e)) / 2e-6 for e in np.eye(len(x)) * 1e-6])


def levenberg_marquardt(residuals, x, iterations=200):
    r = residuals(x); cost = r @ r; damping = 1e-3
    for _ in range(iterations):
        jac = central_jacobian(residuals, x)
        normal = jac.T @ jac
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)), -jac.T @ r)
        trial = residuals(x + step)
        if trial @ trial < cost:
            x, r, cost, damping = x + step, trial, trial @ trial, damping / 10
            if np.linalg.norm(step) < 1e-10:
                break
        else:
            damping *= 10
    return x, cost
