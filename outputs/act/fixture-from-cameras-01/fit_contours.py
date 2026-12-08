"""Fit cube A's top square and bowl B's outer rim to edges in the recorded wrist frames. Offline, RGB only.

Camera pose per frame from measure.camera_to_bench (30003 controller TCP + lab.ROBOT_* + wrist mount; matches Isaac's
read-back to 1.9 mm / 0.16 deg). A model outline at a known height (cube top 58 mm, 58 mm square; bowl rim 65 mm,
150 mm rounded square, both from lab.py) is projected into the image. Its x, y and yaw are searched to maximise the
mean edge strength (smoothed Sobel magnitude) along the in-frame part of the outline. Cube: start frame (arm still).
Bowl: post-retreat still frame, where three rim sides are visible. All 10 demo episodes are fitted independently.

  C:/IsaacLab3/.venv/Scripts/python.exe fit_contours.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parents[2]))
import measure as m  # noqa: E402
from xarm_twin import lab  # noqa: E402
from xarm_twin.act_data import RawEpisode  # noqa: E402


def outline(xy, yaw_deg, half, corner, z, n=240):
    """Rounded square of half-width `half` and corner radius `corner`, centred at xy, at height z."""
    s = half - corner
    pts = []
    for k, (cx, cy) in enumerate(((s, s), (-s, s), (-s, -s), (s, -s))):
        a0 = k * math.pi / 2
        for t in np.linspace(a0, a0 + math.pi / 2, n // 8):
            pts.append((cx + corner * math.cos(t), cy + corner * math.sin(t)))
        nx, ny = ((-s, s), (-s, -s), (s, -s), (s, s))[k]
        for t in np.linspace(0, 1, n // 8)[1:-1]:  # straight side to the next corner
            ex, ey = cx + corner * math.cos(a0 + math.pi / 2), cy + corner * math.sin(a0 + math.pi / 2)
            fx, fy = nx + corner * math.cos(a0 + math.pi / 2), ny + corner * math.sin(a0 + math.pi / 2)
            pts.append((ex + t * (fx - ex), ey + t * (fy - ey)))
    p = np.array(pts)
    a = math.radians(yaw_deg)
    p = p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + xy
    return np.c_[p, np.full(len(p), z)]


def project(cam, P):
    q = (np.linalg.inv(cam) @ np.c_[P, np.ones(len(P))].T)[:3]
    uv = m.K @ q
    return (uv[:2] / uv[2]).T


def edge_map(img):
    g = ndimage.gaussian_filter(img.astype(float).mean(-1), 1.5)
    return np.hypot(ndimage.sobel(g, 1), ndimage.sobel(g, 0))


def score(edges, cam, P, min_inside):
    uv = project(cam, P)
    h, w = edges.shape
    ok = (uv[:, 0] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < h - 2)
    if ok.sum() < min_inside:
        return -1.0
    vals = ndimage.map_coordinates(edges, [uv[ok, 1], uv[ok, 0]], order=1)
    return float(vals.mean())


def fit(edges, cam, init, half, corner, z, span_m, yaw_span, min_inside):
    best = (-1.0, None)
    for step, yaw_step, span, yspan in ((0.004, 3.0, span_m, yaw_span), (0.001, 0.5, 0.006, 4.0),
                                         (0.00025, 0.1, 0.0015, 0.8)):
        cx, cy, cyaw = init if best[1] is None else best[1]
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                for yaw in np.arange(cyaw - yspan, cyaw + yspan + 1e-9, yaw_step):
                    s = score(edges, cam, outline((cx + dx, cy + dy), yaw, half, corner, z), min_inside)
                    if s > best[0]:
                        best = (s, (cx + dx, cy + dy, yaw))
    return best


def final_still_index(states):
    v = np.r_[0, np.degrees(np.abs(np.diff(states[:, :7], axis=0))).max(1)]
    last_move = len(states) - 1 - int(np.argmax(v[::-1] > 0.01))
    return min(last_move + 15, len(states) - 1)


def main():
    rows = []
    for ep in m.EPISODES:
        e = RawEpisode(ep)
        # cube: start frame
        i0 = 15
        tcp, err0 = m.report_tcp(ep, i0)
        cam0 = m.camera_to_bench(tcp)
        s_cube, (cx, cy, cyaw) = fit(edge_map(e.images(i0)["gripper_cam"]), cam0, (0.10, 0.085, 0.0),
                                     lab.CUBE_EDGE / 2, 0.003, lab.CUBE_EDGE, 0.04, 45.0, 150)
        # bowl: post-retreat still frame
        i1 = final_still_index(e.samples["state"])
        tcp, err1 = m.report_tcp(ep, i1)
        cam1 = m.camera_to_bench(tcp)
        s_bowl, (bx, by, byaw) = fit(edge_map(e.images(i1)["gripper_cam"]), cam1, (*lab.BOWL_POS[:2], 0.0),
                                     lab.BOWL_RIM / 2, lab.BOWL_RIM_RADIUS, lab.BOWL_H, 0.06, 15.0, 120)
        rows.append({"episode": str(ep.relative_to(m.ACT)),
                     "cube": {"xy_m": [cx, cy], "yaw_deg": cyaw % 90, "edge_score": s_cube, "frame": i0,
                              "report_match_deg": err0},
                     "bowl": {"xy_m": [bx, by], "yaw_deg": byaw, "edge_score": s_bowl, "frame": i1,
                              "report_match_deg": err1}})
        print(rows[-1]["episode"], np.round([cx, cy, cyaw % 90, s_cube], 4), np.round([bx, by, byaw, s_bowl], 4),
              flush=True)
    cubes = np.array([r["cube"]["xy_m"] for r in rows])
    bowls = np.array([r["bowl"]["xy_m"] for r in rows])
    result = {
        "method": __doc__.strip().splitlines()[0],
        "cube_xy_m": np.median(cubes, 0).tolist(), "cube_spread_mm": (1000 * cubes.std(0)).tolist(),
        "cube_yaw_deg": float(np.median([r["cube"]["yaw_deg"] for r in rows])),
        "bowl_xy_m": np.median(bowls, 0).tolist(), "bowl_spread_mm": (1000 * bowls.std(0)).tolist(),
        "bowl_yaw_deg": float(np.median([r["bowl"]["yaw_deg"] for r in rows])),
        "previous_scan_xy_m": {"cube": list(lab.CUBE_POS[:2]), "bowl": list(lab.BOWL_POS[:2])},
        "episodes": rows,
    }
    (OUT / "contour-fit.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
