"""XArm7-LabPlace-v0: pick cube A off the lab bench and put it in bowl B, laid out as on the real bench.

Every environment origin is the bench frame of xarm_twin/lab.py (bench top at z = 0). The robot stands on its
mounting plate at the base pose of the active arm (192.168.1.220), the 5.2 cm paper cube and the food bowl
start at their scanned positions (assets/calibration/tabletop_scan.json), and contacts use the bench, paper
and bowl materials of assets/usd. Observations are positions in the robot base frame, the frame the real
controller reports in.

The scanned poses are good to about a centimetre, the base pose is not surveyed, and masses and friction are
estimates, so resets and startup events randomise around them.
"""
import math
import os

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.lift import mdp

from xarm_twin import lab
from xarm_twin.assets import ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, TCP_OFFSET, XARM7_CFG
from xarm_twin.cameras import xyzw
from xarm_twin.sensors import overhead_camera_cfg, wrist_camera_cfg

from . import mdp as lab_mdp

# Bowl cavity, in the bowl frame (origin at the centre of its underside). The collision floor is 4 mm thick and
# the inner walls sit about 6 cm from the axis, so a cube centre within 4 cm of the axis is inside the bowl.
BOWL_INNER_HALF_WIDTH = 0.04
CARRY_HEIGHT = lab.BOWL_H + lab.CUBE_EDGE / 2 + 0.04  # cube centre 4 cm above the rim while carrying
LIFT_HEIGHT = 0.04  # cube centre above the bench top that counts as lifted (it rests at 0.026)


def _box(size, centre, color, material):
    return AssetBaseCfg.InitialStateCfg(pos=centre), sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=material[0], dynamic_friction=material[1], restitution=material[2]
        ),
    )


_TABLE_STATE, _TABLE_SPAWN = _box(
    lab.BENCH_SIZE,
    (lab.BENCH_X0 + lab.BENCH_SIZE[0] / 2, lab.BENCH_Y0 + lab.BENCH_SIZE[1] / 2, -lab.BENCH_SIZE[2] / 2),
    (0.82, 0.66, 0.42),
    lab.WOOD,
)
_PLATE_STATE, _PLATE_SPAWN = _box(lab.PLATE, (lab.ROBOT_X, lab.ROBOT_Y, lab.PLATE[2] / 2), (0.75, 0.76, 0.78), lab.ALUMINIUM)


@configclass
class LabSceneCfg(InteractiveSceneCfg):
    """Bench top, mounting plate, robot, cube and bowl. Plain boxes for the bench: cheap enough for thousands of
    environments. LabCameraSceneCfg swaps in the full photo-detailed bench for rendering."""

    robot = XARM7_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=XARM7_CFG.init_state.replace(pos=lab.ROBOT_POS, rot=xyzw(lab.ROBOT_QUAT)),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(lab.USD_DIR, "paper_cube.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=lab.CUBE_POS),
    )
    bowl = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bowl",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(lab.USD_DIR, "food_bowl.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=lab.BOWL_POS),
    )
    table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table", init_state=_TABLE_STATE, spawn=_TABLE_SPAWN)
    plate = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/MountA", init_state=_PLATE_STATE, spawn=_PLATE_SPAWN)
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -lab.BENCH_HEIGHT)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/world",
        debug_vis=False,
        visualizer_cfg=FRAME_MARKER_CFG.replace(prim_path="/Visuals/FrameTransformer"),
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/gripper/xarm_gripper_base_link",
                name="end_effector",
                offset=OffsetCfg(pos=(0.0, 0.0, TCP_OFFSET)),
            ),
        ],
    )


@configclass
class LabCameraSceneCfg(LabSceneCfg):
    """The photo-detailed lab bench (lab_bench.usd: textured bench, room, stand) with both D435i cameras."""

    table = None
    plate = None
    plane = None
    light = None
    bench = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Bench", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(lab.USD_DIR, "lab_bench.usd"))
    )
    lights = AssetBaseCfg(
        prim_path="/World/Lights", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(lab.USD_DIR, "lab_lights.usd"))
    )
    overhead_cam: CameraCfg = overhead_camera_cfg("{ENV_REGEX_NS}/OverheadCamera")
    wrist_cam: CameraCfg = wrist_camera_cfg("{ENV_REGEX_NS}/Robot")


@configclass
class ActionsCfg:
    arm_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[ARM_JOINTS], scale=0.5, use_default_offset=True)
    # Only the drive joint is commanded; the five linkage joints follow through PhysX mimic joints.
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["drive_joint"],
        open_command_expr={"drive_joint": GRIPPER_OPEN},
        close_command_expr={"drive_joint": GRIPPER_CLOSED},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        bowl_position = ObsTerm(func=lab_mdp.bowl_position_in_robot_root_frame)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    # startup: physical properties that are estimates, not measurements
    cube_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": (0.7 * lab.PAPER[0], 1.3 * lab.PAPER[0]),
            "dynamic_friction_range": (0.7 * lab.PAPER[1], 1.3 * lab.PAPER[1]),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    cube_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("object"), "mass_distribution_params": (0.8, 1.2), "operation": "scale"},
    )
    bowl_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("bowl"), "mass_distribution_params": (0.8, 1.2), "operation": "scale"},
    )

    # reset: scanned object positions are good to about a centimetre
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "yaw": (-math.pi / 12, math.pi / 12)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    reset_bowl_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "yaw": (-0.1, 0.1)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("bowl"),
        },
    )


@configclass
class RewardsCfg:
    # Ordering of the per-step maxima: hovering over the bowl (1 + 15 + 16 + 5 = 37) < cube in the bowl, still
    # held (40 + 1) < cube in the bowl and released (40 + 20), so placing and letting go always pays more.
    reaching_object = RewTerm(func=mdp.object_ee_distance, params={"std": 0.1}, weight=1.0)
    lifting_object = RewTerm(func=mdp.object_is_lifted, params={"minimal_height": LIFT_HEIGHT}, weight=15.0)
    carrying_to_bowl = RewTerm(
        func=lab_mdp.object_above_bowl,
        params={"std": 0.3, "minimal_height": LIFT_HEIGHT, "carry_height": CARRY_HEIGHT},
        weight=16.0,
    )
    carrying_to_bowl_fine = RewTerm(
        func=lab_mdp.object_above_bowl,
        params={"std": 0.05, "minimal_height": LIFT_HEIGHT, "carry_height": CARRY_HEIGHT},
        weight=5.0,
    )
    in_bowl = RewTerm(
        func=lab_mdp.object_in_bowl, params={"half_width": BOWL_INNER_HALF_WIDTH, "rim_height": lab.BOWL_H}, weight=40.0
    )
    released_in_bowl = RewTerm(
        func=lab_mdp.object_in_bowl,
        params={
            "half_width": BOWL_INNER_HALF_WIDTH,
            "rim_height": lab.BOWL_H,
            "release_distance": 0.06,
            "log_success": True,
        },
        weight=20.0,
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    )
    bowl_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("bowl")}
    )


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000}
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-1, "num_steps": 10000}
    )


@configclass
class XArm7LabPlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: LabSceneCfg = LabSceneCfg(num_envs=2048, env_spacing=2.5)  # 2048: 16 GB laptop GPU
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 8.0
        self.sim.dt = 0.01  # 100 Hz physics, 50 Hz policy
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
            friction_correlation_distance=0.00625,
        )

    def play_mode(self):
        # Applied by `isaaclab play` (scripts/play.py) unless --train_env_cfg is passed.
        super().play_mode()
        self.scene.num_envs = 16


@configclass
class XArm7LabPlaceIKEnvCfg(XArm7LabPlaceEnvCfg):
    """Absolute TCP pose (robot base frame) + binary gripper, for scripted experts and reachability checks."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=[ARM_JOINTS],
            body_name="xarm_gripper_base_link",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, TCP_OFFSET)),
        )


@configclass
class XArm7LabPlaceCamerasEnvCfg(XArm7LabPlaceEnvCfg):
    """Same task on the photo-detailed bench with the overhead and wrist D435i cameras (run with --enable_cameras).

    The policy still observes state; images are in env.scene["overhead_cam"] / ["wrist_cam"] for recording
    demonstrations and comparing with the real cameras.
    """

    scene: LabCameraSceneCfg = LabCameraSceneCfg(num_envs=4, env_spacing=5.0)  # room is about 4.1 x 3.1 m

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 4
