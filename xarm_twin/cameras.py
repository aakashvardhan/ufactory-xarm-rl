"""Depth cameras of the lab-bench scene: one source for scripts/build_scene.py and the Isaac Lab configs.

Pure Python, no Isaac imports.

Overhead camera (D435i 134322070512): pose and intrinsics come from the RGB-D table registration in
assets/calibration/tabletop_scan.json, so a rescan updates the scene. Wrist camera (D435i 250122074608):
factory colour intrinsics from the 2026-11-13 hardware record; its pose on the gripper is still an estimate
(no hand-eye calibration yet). Serial-to-role assignment is inferred, not operator-confirmed.

Quaternions are (w, x, y, z), the order USD's Gf.Quatd takes, in the USD camera convention: the camera
looks along its -Z axis and +Y is image up. Isaac Lab 3 takes (x, y, z, w): pass xyzw(q) to
CameraCfg.OffsetCfg with convention="opengl".
"""
import math
from dataclasses import dataclass

from xarm_twin.lab import SCAN

# Rendered image size: the real colour stream (1280 x 720) at half resolution. Depth is rendered through the
# colour lens, like the real camera's depth stream aligned to colour.
WIDTH, HEIGHT = 640, 360
FOCAL_LENGTH = 1.93  # mm; only sets the USD aperture scale, the pixel intrinsics below set the projection
CLIPPING_RANGE = (0.02, 10.0)
DATA_TYPES = ["rgb", "distance_to_image_plane"]
BODY_SIZE = (0.090, 0.025, 0.025)  # D435 housing; long side along the image's horizontal axis
BODY_BEHIND = 0.015  # the housing centre sits this far behind the lens, so the camera never sees it


@dataclass(frozen=True)
class Lens:
    """Pinhole colour intrinsics of one physical camera, in pixels at `calibrated_size`. No distortion:
    RealSense reports zero coefficients for the colour stream."""

    serial: str
    fx: float
    fy: float
    cx: float
    cy: float
    calibrated_size: tuple = (1280, 720)

    def intrinsics(self, width=WIDTH, height=HEIGHT):
        """(fx, fy, cx, cy) for a render of `width` x `height`, pixel centres at integer coordinates."""
        sx, sy = width / self.calibrated_size[0], height / self.calibrated_size[1]
        return self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5

    def apertures(self, width=WIDTH, height=HEIGHT, focal_length=FOCAL_LENGTH):
        """USD (horizontal, vertical) aperture in mm matching fx, fy at `focal_length`."""
        fx, fy, _, _ = self.intrinsics(width, height)
        return width * focal_length / fx, height * focal_length / fy


def xyzw(q):
    """(w, x, y, z) -> (x, y, z, w), the order Isaac Lab 3 uses."""
    return (q[1], q[2], q[3], q[0])


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def matrix_quat(m):
    """(w, x, y, z) of a 3x3 rotation matrix given as rows."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        q = (s / 4, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2 * math.sqrt(1 + m[0][0] - m[1][1] - m[2][2])
        q = ((m[2][1] - m[1][2]) / s, s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = 2 * math.sqrt(1 + m[1][1] - m[0][0] - m[2][2])
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s)
    else:
        s = 2 * math.sqrt(1 + m[2][2] - m[0][0] - m[1][1])
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4)
    return q


def quat_matrix(q):
    """3x3 rotation matrix (rows) of a (w, x, y, z) quaternion."""
    w, x, y, z = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def look_quat(direction, up):
    """(w, x, y, z) of a camera looking along `direction` with image-up as close to `up` as possible."""
    z = tuple(-c for c in _unit(direction))
    x = _unit(_cross(up, z))
    y = _cross(z, x)
    return matrix_quat(((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2])))


def opencv_to_usd(transform):
    """Camera-to-world 4x4 (rows) in the OpenCV convention (+Z forward, +Y down) -> USD position, (w, x, y, z)."""
    r = [row[:3] for row in transform[:3]]
    # Flip the camera's Y and Z axes: USD cameras look along -Z with +Y up.
    usd = [[r[i][0], -r[i][1], -r[i][2]] for i in range(3)]
    return tuple(transform[i][3] for i in range(3)), matrix_quat(usd)


# ---- wrist camera -----------------------------------------------------------------------------------
# In the frame of the gripper base link (z runs along the fingers, the fingers open along y). It sits beside
# the gripper body and looks along the fingers, tilted 15 degrees toward them. Image-up points back toward
# the gripper body (-x). Pose is an estimate; replace it with a hand-eye calibration.
WRIST_LENS = Lens("250122074608", fx=912.1670532226562, fy=912.5372314453125, cx=621.57275390625, cy=376.2362060546875)
WRIST_PARENT = "gripper/xarm_gripper_base_link"  # below the robot's root prim
WRIST_POS = (0.070, 0.0, 0.030)
WRIST_TILT = math.radians(15.0)
WRIST_QUAT = look_quat((-math.sin(WRIST_TILT), 0.0, math.cos(WRIST_TILT)), (-1.0, 0.0, 0.0))

# ---- overhead camera --------------------------------------------------------------------------------
# Tarion TKA01-L desk-mount stand. Clamp and robot share the +X long edge; the clamp is 56 cm from the
# photo-reference J1 at X = 0.583 m (measured). The stand only places scenery: the camera pose below is
# what renders, and it is the measured one.
BASE_TO_CAMERA_MOUNT = 0.560
STAND_BASE_XY = (0.774, math.sqrt(BASE_TO_CAMERA_MOUNT**2 - (0.774 - 0.583) ** 2))

if SCAN is None:
    raise FileNotFoundError("assets/calibration/tabletop_scan.json is required for the overhead camera pose")
_scan_lens = SCAN["camera_intrinsics"]
OVERHEAD_LENS = Lens(SCAN["camera_serial"], _scan_lens["fx"], _scan_lens["fy"], _scan_lens["ppx"], _scan_lens["ppy"],
                     (_scan_lens["width"], _scan_lens["height"]))
# Colour optical centre in the bench frame, from the table-plane and table-edge registration. The plane fit
# residual is 1.7 mm; absolute accuracy is centimetre scale (see the scan's "limitations").
OVERHEAD_POS, OVERHEAD_QUAT = opencv_to_usd(SCAN["camera_to_table_transform"])
