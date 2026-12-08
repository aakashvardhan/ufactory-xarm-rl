"""Cube A and bowl B resting positions from the recorded wrist camera of the demonstration episodes. Offline.

Camera pose per frame: bench <- robot base (lab.ROBOT_*) <- controller-measured TCP (30003 report, the sample matching
the episode state) <- TCP offset <- wrist mount (ACT camera calibration). Validated against Isaac's read-back camera
pose at the start pose: 1.9 mm, 0.16 deg. RGB only (these captures have no depth): pixels are back-projected onto
known heights (cube top 58 mm, bowl rim 65 mm, both from lab.py).

Cube: start frame (arm still 0-1 s). The bluish-white paper top is segmented, back-projected onto z = cube top, and
the 58 mm square is fitted along the blob's principal axes. Where the extent exceeds 58 mm (a visible side face), the
edge farther from the camera is kept.
Bowl: post-retreat still frame. Outer rim edges found on scanlines (table saturation vs plastic), back-projected
onto z = rim height. Centre across = midpoint of left/right edges. Centre along = near edge minus half the rim width.

  C:/IsaacLab3/.venv/Scripts/python.exe measure.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path.insert(0, str(REPO))
from xarm_twin import lab  # noqa: E402
from xarm_twin.act_data import ACT_CAMERA_OPTICS, RawEpisode  # noqa: E402
from xarm_twin.assets import TCP_OFFSET  # noqa: E402
from xarm_twin.controller_report import load_recording  # noqa: E402

ACT = REPO / "outputs/act"
EPISODES = [ACT / "studio-jaw-pilot-01/episode"] + [ACT / f"qualification-e2e-01/episode-{i:02d}" for i in range(2, 11)]
AUDIT = json.loads((ACT / "qualification-live-isaac-01/diagnosis/start-refreshed/pose-audit.json").read_text())
K = np.array(AUDIT["simulated_cameras"]["gripper_cam"]["intrinsics_px"])
COLOR_TO_GRIPPER = np.array(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


YAW = math.radians(lab.ROBOT_YAW_DEG)
RB = np.array([[math.cos(YAW), -math.sin(YAW), 0], [math.sin(YAW), math.cos(YAW), 0], [0, 0, 1]])
BASE = np.array([lab.ROBOT_X, lab.ROBOT_Y, lab.ROBOT_Z])


def camera_to_bench(tcp):
    t = np.eye(4)
    t[:3, :3] = RB @ rpy(*tcp[3:])
    t[:3, 3] = BASE + RB @ (np.asarray(tcp[:3]) / 1000)
    t[:3, 3] -= t[:3, 2] * TCP_OFFSET
    return t @ COLOR_TO_GRIPPER


def backproject(cam, uv, z):
    rays = (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T)
    d = cam[:3, :3] @ rays
    s = (z - cam[2, 3]) / d[2]
    return (cam[:3, 3:4] + s * d).T


def report_tcp(ep, index):
    report = load_recording(ep)
    state = RawEpisode(ep).samples["state"][index, :7]
    i = int(np.argmin(np.abs(report["joints_rad"] - state).max(1)))
    return report["tcp"][i], float(np.degrees(np.abs(report["joints_rad"][i] - state).max()))


def largest_blob(mask, seed_box):
    from scipy import ndimage
    labels, n = ndimage.label(mask)
    x0, y0, x1, y1 = seed_box
    ids, counts = np.unique(labels[y0:y1, x0:x1], return_counts=True)
    keep = [(c, i) for i, c in zip(ids, counts) if i != 0]
    if not keep:
        return None
    return labels == max(keep)[1]


def cube(ep):
    index = 15  # 0.5 s, arm still since t = 0
    img = RawEpisode(ep).images(index)["gripper_cam"].astype(int)
    paper = (img[..., 2] > img[..., 0] + 40) & (img[..., 2] > img[..., 1] + 15)
    blob = largest_blob(paper, (150, 0, 420, 250))  # cube region at the shared start pose
    tcp, err = report_tcp(ep, index)
    cam = camera_to_bench(tcp)
    v, u = np.nonzero(blob)
    pts = backproject(cam, np.c_[u, v], lab.CUBE_EDGE)[:, :2]
    c = pts.mean(0)
    w, vec = np.linalg.eigh(np.cov((pts - c).T))
    axes = vec.T  # principal axes of the visible paper
    cam_xy = cam[:2, 3]
    centre = c.copy()
    extents = []
    for a in axes:
        p = (pts - c) @ a
        lo, hi = np.percentile(p, [0.5, 99.5])
        extents.append(hi - lo)
        if hi - lo > lab.CUBE_EDGE:  # a side face is visible: keep the edge farther from the camera
            far_is_hi = ((cam_xy - c) @ a) < 0
            mid = hi - lab.CUBE_EDGE / 2 if far_is_hi else lo + lab.CUBE_EDGE / 2
        else:
            mid = (lo + hi) / 2
        centre = centre + mid * a  # p is measured from c along a
    yaw = math.degrees(math.atan2(axes[0][1], axes[0][0])) % 90
    return {"xy_m": centre.tolist(), "yaw_deg_mod90": yaw, "extents_mm": [1000 * e for e in extents],
            "pixels": int(blob.sum()), "report_match_deg": err}


def bowl(ep):
    e = RawEpisode(ep)
    s = e.samples["state"]
    v = np.r_[0, np.degrees(np.abs(np.diff(s[:, :7], axis=0))).max(1)]
    index = int(len(s) - 1 - np.argmax(v[::-1] > 0.01) + 15)  # 0.5 s into the final still segment
    index = min(index, len(s) - 1)
    img = e.images(index)["gripper_cam"].astype(float)
    hi, lo = img.max(-1), img.min(-1)
    sat = (hi - lo) / np.maximum(hi, 1)
    table = sat > 0.22  # wood is saturated yellow, the clear plastic bowl and paper are not
    from scipy import ndimage
    table = ndimage.binary_opening(table, iterations=2)
    left, right, near = [], [], []
    for y in range(60, 220, 10):  # rows through the bowl, below the cube
        row = ~table[y]
        xs = np.nonzero(row[:600])[0]
        runs = np.split(xs, np.nonzero(np.diff(xs) > 3)[0] + 1)
        run = max(runs, key=len)
        if len(run) > 250:
            left.append((run[0], y)); right.append((run[-1], y))
    for x in range(120, 420, 15):
        col = ~table[:, x]
        ys = np.nonzero(col[:400])[0]
        runs = np.split(ys, np.nonzero(np.diff(ys) > 3)[0] + 1)
        run = runs[0] if runs and runs[0][0] < 5 else None
        if run is not None and len(run) > 100:
            near.append((x, run[-1]))
    tcp, err = report_tcp(ep, index)
    cam = camera_to_bench(tcp)
    z = lab.BOWL_H
    L, R, N = (backproject(cam, np.asarray(p, float), z)[:, :2] for p in (left, right, near))
    across = (R.mean(0) - L.mean(0))
    width = float(np.linalg.norm(across))
    ax = across / width
    # the near edge's outward direction: perpendicular to `across`, pointing from the bowl toward the camera footprint
    nrm = np.array([-ax[1], ax[0]])
    mid_lr = (R.mean(0) + L.mean(0)) / 2
    near_pt = N.mean(0)
    if (near_pt - mid_lr) @ nrm < 0:
        nrm = -nrm
    centre_along = (near_pt - mid_lr) @ nrm - lab.BOWL_RIM / 2
    centre = mid_lr + centre_along * nrm
    near_line = float(np.ptp((N - near_pt) @ nrm))
    return {"xy_m": centre.tolist(), "rim_width_left_right_mm": 1000 * width,
            "yaw_deg_mod90": math.degrees(math.atan2(ax[1], ax[0])) % 90,
            "edge_points": {"left": len(left), "right": len(right), "near": len(near)},
            "near_edge_straightness_mm": 1000 * near_line, "frame": index, "report_match_deg": err,
            "_pixels": {"left": left, "right": right, "near": near}}


def main():
    rows = []
    for ep in EPISODES:
        rows.append({"episode": str(ep.relative_to(ACT)), "cube": cube(ep), "bowl": bowl(ep)})
    cubes = np.array([r["cube"]["xy_m"] for r in rows])
    bowls = np.array([r["bowl"]["xy_m"] for r in rows])
    result = {
        "method": __doc__.strip().splitlines()[0],
        "camera": "gripper_cam 250122074608, ACT view; pose from 30003 controller TCP + lab.ROBOT_* + wrist mount",
        "cube_xy_m": cubes.mean(0).tolist(), "cube_spread_mm": (1000 * cubes.std(0)).tolist(),
        "bowl_xy_m": bowls.mean(0).tolist(), "bowl_spread_mm": (1000 * bowls.std(0)).tolist(),
        "cube_yaw_deg_mod90": float(np.median([r["cube"]["yaw_deg_mod90"] for r in rows])),
        "bowl_yaw_deg_mod90": float(np.median([r["bowl"]["yaw_deg_mod90"] for r in rows])),
        "previous_scan_xy_m": {"cube": list(lab.CUBE_POS[:2]), "bowl": list(lab.BOWL_POS[:2])},
        "episodes": [{**r, "bowl": {k: v for k, v in r["bowl"].items() if k != "_pixels"}} for r in rows],
    }
    (OUT / "measurement.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=1, default=float))
    for r in rows:
        print(r["episode"], np.round(r["cube"]["xy_m"], 4), [round(e) for e in r["cube"]["extents_mm"]],
              np.round(r["bowl"]["xy_m"], 4), round(r["bowl"]["rim_width_left_right_mm"]), r["bowl"]["edge_points"])
    np.save(OUT / "bowl_pixels_pilot.npy", np.array(rows[0]["bowl"]["_pixels"], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
