"""Isaac Lab camera configs for the two D435i cameras. Imports Isaac Lab: import only after Kit has started.

Geometry and lenses come from xarm_twin/cameras.py. Each camera renders with its own calibrated pixel
intrinsics (fx, fy, cx, cy) through the OpenCV pinhole model, which the RTX renderer honours; plain USD
aperture offsets would be ignored and the principal point would sit at the image centre.
"""
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

from xarm_twin import cameras as cams


def lens_cfg(lens: cams.Lens, width=cams.WIDTH, height=cams.HEIGHT) -> sim_utils.PinholeCameraCfg:
    fx, fy, cx, cy = lens.intrinsics(width, height)
    h_aperture, v_aperture = lens.apertures(width, height)
    return sim_utils.PinholeCameraCfg(
        focal_length=cams.FOCAL_LENGTH,
        horizontal_aperture=h_aperture,
        vertical_aperture=v_aperture,
        clipping_range=cams.CLIPPING_RANGE,
        distortion=sim_utils.OpenCvPinholeDistortionCfg(
            fx=fx, fy=fy, cx=cx, cy=cy, image_size=(width, height), apply_lens_distortion=False
        ),
    )


def wrist_camera_cfg(robot_prim_path: str, **kwargs) -> CameraCfg:
    """Wrist D435i on the gripper base link of the robot at `robot_prim_path`. Pose is an estimate."""
    return CameraCfg(
        prim_path=f"{robot_prim_path}/{cams.WRIST_PARENT}/wrist_cam",
        width=cams.WIDTH,
        height=cams.HEIGHT,
        data_types=list(cams.DATA_TYPES),
        spawn=lens_cfg(cams.WRIST_LENS),
        offset=CameraCfg.OffsetCfg(pos=cams.WRIST_POS, rot=cams.xyzw(cams.WRIST_QUAT), convention="opengl"),
        **kwargs,
    )


def overhead_camera_cfg(prim_path: str, **kwargs) -> CameraCfg:
    """Overhead D435i at its scanned pose. `prim_path`'s parent must sit at the bench frame."""
    return CameraCfg(
        prim_path=prim_path,
        width=cams.WIDTH,
        height=cams.HEIGHT,
        data_types=list(cams.DATA_TYPES),
        spawn=lens_cfg(cams.OVERHEAD_LENS),
        offset=CameraCfg.OffsetCfg(pos=cams.OVERHEAD_POS, rot=cams.xyzw(cams.OVERHEAD_QUAT), convention="opengl"),
        **kwargs,
    )
