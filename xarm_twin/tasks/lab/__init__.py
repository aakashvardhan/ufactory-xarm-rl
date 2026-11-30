import gymnasium as gym

gym.register(
    id="XArm7-LabPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:XArm7LabPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:XArm7LabPlacePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="XArm7-LabPlace-IK-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:XArm7LabPlaceIKEnvCfg"},
    disable_env_checker=True,
)

gym.register(
    id="XArm7-LabPlace-Cameras-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:XArm7LabPlaceCamerasEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:XArm7LabPlacePPORunnerCfg",
    },
    disable_env_checker=True,
)
