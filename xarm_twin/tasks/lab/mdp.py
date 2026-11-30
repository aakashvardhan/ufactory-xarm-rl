"""MDP terms for the lab task: put cube A into bowl B."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import FrameTransformer


def bowl_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bowl_cfg: SceneEntityCfg = SceneEntityCfg("bowl"),
) -> torch.Tensor:
    """Position of the bowl's underside centre in the robot's root frame."""
    robot: RigidObject = env.scene[robot_cfg.name]
    bowl: RigidObject = env.scene[bowl_cfg.name]
    pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, bowl.data.root_pos_w.torch[:, :3]
    )
    return pos_b


def _object_in_bowl_frame(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg, bowl_cfg: SceneEntityCfg) -> torch.Tensor:
    obj: RigidObject = env.scene[object_cfg.name]
    bowl: RigidObject = env.scene[bowl_cfg.name]
    rel, _ = subtract_frame_transforms(bowl.data.root_pos_w.torch, bowl.data.root_quat_w.torch, obj.data.root_pos_w.torch)
    return rel


def object_above_bowl(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    carry_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    bowl_cfg: SceneEntityCfg = SceneEntityCfg("bowl"),
) -> torch.Tensor:
    """Tanh reward for carrying the lifted object to `carry_height` above the bowl's underside centre."""
    obj: RigidObject = env.scene[object_cfg.name]
    bowl: RigidObject = env.scene[bowl_cfg.name]
    target = bowl.data.root_pos_w.torch[:, :3].clone()
    target[:, 2] += carry_height
    object_pos = obj.data.root_pos_w.torch[:, :3]
    distance = torch.linalg.norm(object_pos - target, dim=1)
    lifted = (object_pos[:, 2] - env.scene.env_origins[:, 2]) > minimal_height
    return lifted.float() * (1 - torch.tanh(distance / std))


class object_in_bowl(ManagerTermBase):
    """1 while the object's centre is inside the bowl's cavity, optionally only once the gripper has let go.

    Inside: within `half_width` of the bowl axis (bowl frame, x and y) and between the bowl floor and rim.
    Released: the TCP is at least `release_distance` from the object's centre. With `log_success`, the
    fraction of episodes that end with the object in the bowl and released goes to ``Metrics/success_rate``.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._last = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor):
        # Rewards reset after the scene has been reset, so report the state stored at the final step.
        if self.cfg.params.get("log_success"):
            self._env.extras.setdefault("log", {})["Metrics/success_rate"] = self._last[env_ids].float().mean().item()
        self._last[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        half_width: float,
        rim_height: float,
        release_distance: float | None = None,
        log_success: bool = False,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        bowl_cfg: SceneEntityCfg = SceneEntityCfg("bowl"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ) -> torch.Tensor:
        rel = _object_in_bowl_frame(env, object_cfg, bowl_cfg)
        inside = (rel[:, :2].abs().amax(dim=1) < half_width) & (rel[:, 2] > 0.0) & (rel[:, 2] < rim_height)
        if release_distance is not None:
            ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
            obj: RigidObject = env.scene[object_cfg.name]
            tcp = ee_frame.data.target_pos_w.torch[..., 0, :]
            inside &= torch.linalg.norm(obj.data.root_pos_w.torch[:, :3] - tcp, dim=1) > release_distance
        self._last[:] = inside
        return inside.float()
