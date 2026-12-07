"""Lab-bench layout shared by scripts/build_scene.py and the Isaac Lab tasks. Pure Python, no Isaac imports.

Frame (the "bench frame"): origin at the previous J1 centre on the bench top (z = 0), +X across the bench toward
the robot's mounting edge, +Y along the long edge, +Z up. The tasks put each environment origin here.

Measured: table plan (0.924 x 1.831 m), J1-to-short-edge distance, cube edge. Everything marked "estimate" is
not measured; see README "Modelling notes". A/B positions come from the overhead RGB-D scan.
"""
import json
import math
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
USD_DIR = os.path.join(ROOT, "assets", "usd")
SCAN_PATH = os.path.join(ROOT, "assets", "calibration", "tabletop_scan.json")

# ---- bench and robot mount (m) -------------------------------------------------------------------
BENCH_SIZE = (0.924, 1.831, 0.044)  # measured width/length; thickness estimated
BASE_TO_SHORT_EDGE = 0.221  # J1 centre to left short edge, confirmed
BENCH_X0, BENCH_Y0 = -0.12, -BASE_TO_SHORT_EDGE  # bench corner; long-edge offset estimated
BENCH_HEIGHT = 0.76  # floor to bench top, estimate
PLATE = (0.20, 0.20, 0.010)  # robot mounting plate, estimate

# Active arm 192.168.1.220. The requested placement was (0.701, 0) m at yaw 180 deg (robot facing inward). The pose
# below is fitted instead: the real overhead image of the arm at recorded joints (scripts/diagnostics/
# compare_overhead.py, 5 mm / 1 deg grid) puts the base at +3.0 cm x, -2.0 cm y, -4 deg yaw from the request, and the
# TCP the real arm lowered into bowl B then lands 1.0 cm from B's scanned centre (2.9 cm at the requested pose).
# Not surveyed: a TCP-touch survey of the bench corners would replace it.
ROBOT_X_REQUESTED = 0.701
ROBOT_X = 0.731
ROBOT_Y = -0.020
ROBOT_Z = PLATE[2]
ROBOT_YAW_DEG = 176.0
ROBOT_POS = (ROBOT_X, ROBOT_Y, ROBOT_Z)
ROBOT_QUAT = (math.cos(math.radians(ROBOT_YAW_DEG) / 2), 0.0, 0.0, math.sin(math.radians(ROBOT_YAW_DEG) / 2))  # w,x,y,z

# ---- objects (m, kg) ----------------------------------------------------------------------------
CUBE_EDGE = 0.058  # measured 2026-11-30 with a ruler: 58 +/- 2 mm on all sides (replaces an earlier 52 mm)
CUBE_MASS = 0.050  # estimate
BOWL_RIM, BOWL_BASE, BOWL_H = 0.150, 0.125, 0.065  # outer widths and height, estimate
BOWL_WALL, BOWL_RIM_RADIUS = 0.002, 0.020
BOWL_MASS = 0.045  # estimate
BOWL_FLOOR = 0.004  # thickness of the bowl's collision floor in food_bowl.usd

# ---- contact (static friction, dynamic friction, restitution); all estimates ---------------------
WOOD = (0.50, 0.40, 0.05)
ALUMINIUM = (0.40, 0.35, 0.05)
PAPER = (0.60, 0.50, 0.05)
BOWL_PLASTIC = (0.35, 0.30, 0.10)

SCAN = None
if os.path.isfile(SCAN_PATH):
    with open(SCAN_PATH, encoding="utf-8") as _f:
        SCAN = json.load(_f)

FIXTURES_PATH = os.path.join(ROOT, "assets", "calibration", "fixture_positions.json")
FIXTURES = None
if os.path.isfile(FIXTURES_PATH):
    with open(FIXTURES_PATH, encoding="utf-8") as _f:
        FIXTURES = json.load(_f)


def resting_positions(scan, fixtures):
    """A (cube) and B (bowl) resting positions in the bench frame. Measured fixture positions, when present, replace
    the 2026-11-12 overhead scan, which no longer matches the demonstration setup."""
    if fixtures:
        cube_xy, bowl_xy = fixtures["cube_xy_m"], fixtures["bowl_xy_m"]
    elif scan:
        cube_xy, bowl_xy = scan["object_xy_m"]["cube"], scan["object_xy_m"]["bowl"]
    else:
        return None, None
    return (*cube_xy, CUBE_EDGE / 2), (*bowl_xy, 0.0)


CUBE_POS, BOWL_POS = resting_positions(SCAN, FIXTURES)


def to_robot_frame(xy):
    """Bench-frame XY -> the robot base frame the controller reports TCP poses in."""
    yaw = math.radians(ROBOT_YAW_DEG)
    dx, dy = xy[0] - ROBOT_X, xy[1] - ROBOT_Y
    return (math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy)
