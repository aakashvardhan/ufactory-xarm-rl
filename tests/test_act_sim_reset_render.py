"""Frame 0 of an Isaac ACT playback must show the reset pose, not the pose the scene was created in.

Measured in Isaac Lab 3 (outputs/act/lift-diagnosis-01/frame0_probe.json): after env.reset() the joint state written to
PhysX reaches the renderer only after a physics step. Extra renders and forced sensor updates leave the RGB at the
creation pose (mean abs error ~10 grey levels against a correct frame). One physics step fixes it, but without a hold
target that step moved the arm 1.5 deg. The fake below models exactly those two behaviours.
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xarm_twin.reset_render import settle_render_after_reset

CREATION_POSE = torch.zeros(1, 8)
RESET_POSE = torch.tensor([[0.05, 0.59, -0.16, 1.77, 0.0, 1.18, -0.03, 0.0]])


class FakeSim:
    """Renderer updates only on a physics step; a step moves joints to the actuator target plus any drift."""

    def __init__(self, robot, drift=0.0):
        self.robot, self.drift, self.rendered_pose = robot, drift, CREATION_POSE.clone()

    def step(self, render=True):
        self.robot.data.joint_pos.torch = self.robot.target.clone() + self.drift
        if render:
            self.rendered_pose = self.robot.data.joint_pos.torch.clone()

    def render(self):
        pass  # Measured: rendering alone does not pick up the reset joint state.


def fake_env(drift=0.0):
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=RESET_POSE.clone())),
                            target=torch.zeros(1, 8))  # A step without a hold target pulls the arm to zero.
    robot.actuators = SimpleNamespace(target_command=SimpleNamespace(
        set_position_index=lambda value: setattr(robot, "target", value.clone())))
    sim = FakeSim(robot, drift)
    scene = {"robot": robot}
    Scene = type("Scene", (), {"__getitem__": lambda self, key: scene[key],
                               "write_data_to_sim": lambda self: None,
                               "update": lambda self, dt: None})
    return SimpleNamespace(sim=sim, physics_dt=1 / 120, scene=Scene()), robot, sim


def test_settling_shows_the_reset_pose_to_the_cameras():
    env, _, sim = fake_env()
    settle_render_after_reset(env)
    torch.testing.assert_close(sim.rendered_pose, RESET_POSE)


def test_settling_holds_the_arm_at_the_reset_pose():
    env, robot, _ = fake_env()
    settle_render_after_reset(env)
    torch.testing.assert_close(robot.data.joint_pos.torch, RESET_POSE)


def shade(pose):
    """Grey level a fake camera renders for an arm pose, so a stale frame is visible in the saved image."""
    return int(round(float(pose.abs().sum()) * 100)) % 256


def capture_env():
    import numpy as np

    from xarm_twin.act_data import IMAGE_SHAPE
    from xarm_twin.act_sim import CAMERA_ENTITIES

    env, robot, sim = fake_env()
    robot.find_joints = lambda names, preserve_order: (list(range(8)), list(names))
    still = lambda pos: SimpleNamespace(data=SimpleNamespace(  # noqa: E731
        root_pos_w=SimpleNamespace(torch=torch.tensor([pos])),
        root_quat_w=SimpleNamespace(torch=torch.tensor([[1.0, 0.0, 0.0, 0.0]]))))

    def camera():
        frame = lambda: torch.full((1, *IMAGE_SHAPE[:2], 4), shade(sim.rendered_pose), dtype=torch.uint8)  # noqa: E731
        return type("Camera", (), {"data": property(lambda self: SimpleNamespace(
            output={"rgb": SimpleNamespace(torch=frame())}))})()

    entities = {"robot": robot, "object": still([0.1, 0.2, 0.029]), "bowl": still([0.1, -0.08, 0.0]),
                "ee_frame": SimpleNamespace(data=SimpleNamespace(target_pos_w=SimpleNamespace(
                    torch=torch.tensor([[[0.4, 0.0, 0.3]]])))),
                **{name: camera() for name in CAMERA_ENTITIES.values()}}
    env.scene = type("Scene", (), {"__getitem__": lambda self, key: entities[key],
                                   "write_data_to_sim": lambda self: None, "update": lambda self, dt: None,
                                   "env_origins": torch.zeros(1, 3)})()
    env.cfg = SimpleNamespace(decimation=4)
    return env, np


def check_first_recorded_frame(destination):
    """Runs in a child process: act_sim imports isaaclab, which must never load in the test session."""
    from xarm_twin.act_data import CAMERAS, image_path
    from xarm_twin.act_sim import Capture

    env, np = capture_env()
    capture = Capture(SimpleNamespace(), env)
    capture.begin(Path(destination))
    for camera in CAMERAS:
        first = np.load(image_path(capture.writer.root, camera, 0))
        assert first[0, 0, 0] == shade(RESET_POSE), f"{camera} frame 0 shows the creation pose"


def test_the_first_recorded_frame_shows_the_reset_pose(tmp_path):
    tests = Path(__file__).resolve().parent
    code = (f"import sys; sys.path[:0] = [{str(tests.parent)!r}, {str(tests)!r}]; "
            f"import test_act_sim_reset_render as t; t.check_first_recorded_frame({str(tmp_path / 'episode')!r})")
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True,
                         cwd=tests.parent)
    assert run.returncode == 0, run.stderr[-2000:]


def test_settling_refuses_an_arm_that_moves_during_the_step():
    env, _, _ = fake_env(drift=0.01)  # 0.57 deg: the frame would no longer show the reset pose.
    with pytest.raises(RuntimeError, match="moved"):
        settle_render_after_reset(env)
