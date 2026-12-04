"""Make the first camera frame after an Isaac Lab reset show the reset pose. No isaaclab imports (loads before Kit)."""

RESET_SETTLE_TOLERANCE_RAD = 1e-3


def settle_render_after_reset(env):
    """Show the cameras the reset pose. After env.reset() the renderer keeps the scene's creation pose until a physics
    step runs (outputs/act/lift-diagnosis-01/frame0_probe.json), so take one held step and check the arm stayed put."""
    robot = env.scene["robot"]
    hold = robot.data.joint_pos.torch.clone()
    robot.actuators.target_command.set_position_index(value=hold)
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    moved = float((robot.data.joint_pos.torch - hold).abs().max())
    if moved > RESET_SETTLE_TOLERANCE_RAD:
        raise RuntimeError(f"The arm moved {moved:.5f} rad while settling the reset render.")
