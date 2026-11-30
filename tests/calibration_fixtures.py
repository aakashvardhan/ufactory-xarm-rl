import json
from pathlib import Path

import cv2
import numpy as np

from xarm_twin.act_data import ACT_CAMERA_OPTICS
from xarm_twin.wrist_calibration import act_matrix

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = json.loads((ROOT / "assets/calibration/hardware/20261113T223406Z/controller.json")
                        .read_text(encoding="utf-8"))["status"]
EXISTING = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
K = act_matrix("gripper_cam")


def rotation(axis, deg):
    axis = np.asarray(axis, dtype=float)
    return cv2.Rodrigues(np.radians(deg) * axis / np.linalg.norm(axis))[0]


def transform(rot=np.eye(3), pos=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, pos
    return pose


def look_at(eye, target, up=(1.0, 0.0, 0.0)):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, up); x /= np.linalg.norm(x)
    return transform(np.column_stack((x, np.cross(z, x), z)), eye)


def perturb(pose, mm, deg):
    return pose @ transform(rotation((0.6, 0.8, 0.0), deg), np.array([0.6, 0.0, 0.8]) * mm / 1000)


from xarm_twin.plane_hand_eye import PlaneView, predict_plane, table_plane_lab
from xarm_twin.wrist_calibration import bench_from_base_lab


def synthetic_plane_views(truth, plane=None, bench_from_base=None, count=12, tilt=True,
                          normal_noise_deg=0.0, distance_noise_mm=0.0, seed=0, leans_deg=None):
    """Wrist views around the cube area; tilted 15/45 deg (or ``leans_deg``) toward 12 azimuths, or rolled only."""
    plane = table_plane_lab() if plane is None else plane
    bench_from_base = bench_from_base_lab() if bench_from_base is None else bench_from_base
    if leans_deg is None:
        leans_deg = [15 + 30 * (index % 2) for index in range(count)]
    leans_deg = np.broadcast_to(np.asarray(leans_deg, dtype=float), (count,))
    rng = np.random.default_rng(seed)
    views = []
    for index in range(count):
        azimuth = np.radians(30 * index)
        lean = np.radians(leans_deg[index]) if tilt else 0.0
        eye = np.array([0.43 + 0.08 * np.cos(azimuth), 0.15 + 0.08 * np.sin(azimuth), 0.30 + 0.01 * index])
        forward = np.array([np.sin(lean) * np.cos(azimuth), np.sin(lean) * np.sin(azimuth), -np.cos(lean)])
        camera = look_at(eye, eye + forward)
        if not tilt:
            camera[:3, :3] = camera[:3, :3] @ rotation((0, 0, 1), 40 * index)  # roll about the vertical only
        base_from_gripper = np.linalg.inv(bench_from_base) @ camera @ np.linalg.inv(truth)
        normal, distance = predict_plane(base_from_gripper, truth, plane)
        noisy = rotation(rng.normal(size=3), normal_noise_deg) @ normal if normal_noise_deg else normal
        views.append(PlaneView(f"view-{index:02d}", base_from_gripper, noisy,
                               distance + rng.normal(0, distance_noise_mm / 1000)))
    return views


from xarm_twin.base_offset import LandmarkSet, project_landmarks


def synthetic_landmarks(views, truth, bench_from_base, count=10, seed=0):
    """Wood-grain landmarks near the cube area, observed exactly; keyed by view name."""
    rng = np.random.default_rng(seed)
    marks = {}
    for view in views:
        bench_xy = np.array([0.43, 0.15]) + rng.uniform(-0.08, 0.08, (count, 2))
        marks[view.name] = LandmarkSet(bench_xy, project_landmarks(bench_from_base, view.base_from_gripper, truth, K, bench_xy))
    return marks


LOW_RES = (210.0, 210.0, 212.0, 120.0)  # 424x240 depth intrinsics: fx, fy, ppx, ppy


def plane_depth(normal_native, offset, intrinsics=LOW_RES, shape=(240, 424)):
    """Metric depth of the plane normal·p + offset = 0 seen by an unrotated depth camera."""
    fx, fy, ppx, ppy = intrinsics
    normal = np.asarray(normal_native, float) / np.linalg.norm(normal_native)
    rows, cols = np.indices(shape)
    rays = np.stack(((cols - ppx) / fx, (rows - ppy) / fy, np.ones(shape)), -1)
    return -offset / (rays @ normal)
