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
