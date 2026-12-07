"""Isaac Lab 30 Hz ACT recording and absolute-target playback."""

import numpy as np
import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_tasks.utils.presets import set_isaac_rtx_global_settings

from xarm_twin import cameras, lab
from xarm_twin.act_data import (
    ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, CAMERAS, FPS, IMAGE_SHAPE, PHASES, STATE_NAMES,
    EpisodeWriter, act_camera_intrinsics,
)
from xarm_twin.assets import GRIPPER_CLOSED, GRIPPER_OPEN
from xarm_twin.reset_render import settle_render_after_reset
from xarm_twin.sensors import lens_cfg
from xarm_twin.tasks.lab.env_cfg import BOWL_INNER_HALF_WIDTH, LIFT_HEIGHT, LabCameraSceneCfg, XArm7LabPlaceIKEnvCfg

CAMERA_ENTITIES = dict(zip(CAMERAS, ("overhead_cam", "wrist_cam"), strict=True))
SIM_JOINTS = [*STATE_NAMES[:7], "drive_joint"]
GRIPPER_TRAVEL = GRIPPER_CLOSED - GRIPPER_OPEN
RTX_TRANSMISSION_BOUNCES = 8


def rgb_views(env):
    return {
        key: env.scene[entity].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        for key, entity in CAMERA_ENTITIES.items()
    }


def normalized_state(value):
    state = value.detach().cpu().numpy().copy()
    state[-1] = np.clip((state[-1] - GRIPPER_OPEN) / GRIPPER_TRAVEL, 0.0, 1.0)
    return state


def absolute_action(target, device):
    if np.shape(target) != (8,) or not np.isfinite(target).all():
        raise ValueError("Expected one finite eight-value joint target.")
    if np.any(np.abs(target[:7]) > 2 * np.pi):
        raise ValueError("Predicted joint target exceeds the xArm joint rotation envelope.")
    target = torch.tensor(target, dtype=torch.float32, device=device).unsqueeze(0)
    target[0, 7] = target[0, 7].clamp(0.0, 1.0) * GRIPPER_TRAVEL + GRIPPER_OPEN
    return target


class Capture(RecorderTerm):
    """Capture each state after sensors update, before Isaac auto-resets a terminal step."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env.act_capture = self
        self.writer = None
        self.targets = []

    def begin(self, path, *, image_format="npy"):
        self.writer = EpisodeWriter(path, "sim", image_format=image_format)
        self.robot = self._env.scene["robot"]
        self.joints, _ = self.robot.find_joints(SIM_JOINTS, preserve_order=True)
        self.request = np.zeros(8, dtype=np.float32)
        self.phase = PHASES[0]
        self.targets.clear()
        settle_render_after_reset(self._env)
        self._sample()

    def before_action(self, action, phase):
        self.request = action[0].detach().cpu().numpy().copy()
        self.phase = phase
        self.targets.clear()

    def record_post_physics_decimation_step(self):
        if self.writer is not None:
            target = self.robot.data.joint_pos_target.torch[0, self.joints]
            self.targets.append(normalized_state(target))
        return None, None

    def record_post_step(self):
        if self.writer is not None:
            self._sample()
        return None, None

    def _sample(self):
        u = self._env
        cube = u.scene["object"].data
        bowl = u.scene["bowl"].data
        tcp = u.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        rel, _ = subtract_frame_transforms(bowl.root_pos_w.torch, bowl.root_quat_w.torch, cube.root_pos_w.torch)
        released = (
            (rel[0, :2].abs().max() < BOWL_INNER_HALF_WIDTH)
            & (rel[0, 2] > 0)
            & (rel[0, 2] < lab.BOWL_H)
            & ((cube.root_pos_w.torch - tcp).norm() > 0.06)
        )
        state = normalized_state(self.robot.data.joint_pos.torch[0, self.joints])
        if self.targets and len(self.targets) != u.cfg.decimation:
            raise RuntimeError("Expected one resolved joint target per physics substep.")
        resolved = np.asarray(self.targets) if self.targets else np.repeat(state[None, :], u.cfg.decimation, axis=0)
        self.writer.add({
            "time": len(self.writer.samples) / FPS, "state": state, "phase": self.phase,
            "requested": self.request, "resolved": resolved,
            "cube_pos_m": cube.root_pos_w.torch[0].cpu().numpy().copy(),
            "cube_quat_xyzw": cube.root_quat_w.torch[0].cpu().numpy().copy(),
            "released": bool(released),
            "lifted": bool(cube.root_pos_w.torch[0, 2] - u.scene.env_origins[0, 2] > LIFT_HEIGHT),
        }, rgb_views(u))

    def finish(self, terminated, seed, action_kind, start_joints):
        samples = self.writer.samples
        settled = len(samples) > FPS and all(sample["released"] for sample in samples[-(FPS + 1):])
        success = not terminated and any(sample["lifted"] for sample in samples) and settled
        self.writer.finish(success, details={"seed": seed, "action_kind": action_kind,
                                             "early_termination": terminated, "settled": settled,
                                             "start_joint_degrees": start_joints,
                                             "camera_calibration": ACT_CAMERA_CALIBRATION,
                                             "rtx_transmission_bounces": RTX_TRANSMISSION_BOUNCES,
                                             "camera_intrinsics": {key: act_camera_intrinsics(key) for key in CAMERAS}})
        self.writer = None
        return success


@configclass
class CaptureCfg(RecorderManagerBaseCfg):
    capture = RecorderTermCfg(class_type=Capture)
    dataset_export_mode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset = False


@configclass
class ActSimCfg(XArm7LabPlaceIKEnvCfg):
    scene: LabCameraSceneCfg = LabCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.seed = 42
        self.decimation = 4
        self.sim.dt = 1 / (FPS * self.decimation)
        self.sim.render_interval = self.decimation
        self.num_rerenders_on_reset = 2
        self.events.reset_object_position = None
        self.events.reset_bowl_position = None
        self.events.cube_material = None
        self.events.cube_mass = None
        self.events.bowl_mass = None
        height, width, _ = IMAGE_SHAPE
        for key, entity in CAMERA_ENTITIES.items():
            cfg = getattr(self.scene, entity)
            set_isaac_rtx_global_settings(cfg.renderer_cfg, enable_translucency=True, max_bounces=RTX_TRANSMISSION_BOUNCES)
            lens = cameras.Lens(CAMERAS[key], *act_camera_intrinsics(key), calibrated_size=(width, height))
            parent = "bench" if key == "top_cam" else "gripper"
            pos, quat = cameras.opencv_to_usd(ACT_CAMERA_OPTICS[key][f"color_to_{parent}_opencv"])
            setattr(self.scene, entity, cfg.replace(width=width, height=height, data_types=["rgb"],
                                                    offset=cfg.offset.replace(pos=pos, rot=cameras.xyzw(quat)),
                                                    spawn=lens_cfg(lens, width, height)))

    def use_absolute_joints(self):
        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot", joint_names=SIM_JOINTS, preserve_order=True, use_default_offset=False
        )
        self.actions.gripper_action = None
