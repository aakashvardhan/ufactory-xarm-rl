"""Simulator-free checks: the package imports without Isaac Lab loaded and registers its gym ids."""
import os
import sys

import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import xarm_twin  # noqa: E402,F401

LIFT_TASKS = ("XArm7-PickPlace-v0", "XArm7-PickPlace-IK-v0")
LAB_TASKS = ("XArm7-LabPlace-v0", "XArm7-LabPlace-IK-v0", "XArm7-LabPlace-Cameras-v0")
TASKS = LIFT_TASKS + LAB_TASKS


def test_tasks_registered():
    for task in TASKS:
        assert task in gym.registry, task


def test_entry_points_name_this_package():
    for tasks, module in ((LIFT_TASKS, "lift"), (LAB_TASKS, "lab")):
        for task in tasks:
            assert gym.registry[task].kwargs["env_cfg_entry_point"].startswith(f"xarm_twin.tasks.{module}.env_cfg:")


def test_lab_layout_is_isaac_free():
    # build_scene.py and the camera configs share these modules; they must load without Kit.
    from xarm_twin import cameras, lab

    assert lab.CUBE_POS is not None and lab.BOWL_POS is not None
    rx, ry = lab.to_robot_frame(lab.CUBE_POS[:2])
    assert 0.4 < rx < 0.75 and abs(ry) < 0.4  # cube within the xArm7's reach, in front of the base
    fwd_z = -cameras.quat_matrix(cameras.OVERHEAD_QUAT)[2][2]
    assert fwd_z < -0.5  # the overhead camera looks down
    fx, fy, cx, cy = cameras.OVERHEAD_LENS.intrinsics()
    assert abs(fx - cameras.OVERHEAD_LENS.fx / 2) < 1e-6 and 0 < cx < cameras.WIDTH and 0 < cy < cameras.HEIGHT


def test_import_does_not_load_isaaclab():
    # Kit must be launched before any isaaclab module is imported, so registration has to stay lazy.
    assert not any(m == "isaaclab" or m.startswith("isaaclab.") for m in sys.modules)
