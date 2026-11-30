from isaaclab.utils import configclass

from xarm_twin.tasks.lift.agents import XArm7PickPlacePPORunnerCfg


@configclass
class XArm7LabPlacePPORunnerCfg(XArm7PickPlacePPORunnerCfg):
    max_iterations = 3000  # longer horizon than lift-to-goal: reach, grasp, carry, place, release
    experiment_name = "xarm7_lab_place"
