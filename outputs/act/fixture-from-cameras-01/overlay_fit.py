"""Draw the fitted cube square and bowl rim, and the bowl edge points, on the pilot's wrist frames."""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent; sys.path.insert(0, str(OUT)); sys.path.insert(0, str(OUT.parents[2]))
import measure as m
from xarm_twin import lab
from xarm_twin.act_data import RawEpisode
res = json.loads((OUT / "measurement.json").read_text())
ep = m.EPISODES[0]; E = RawEpisode(ep)
def square(xy, half, yaw_deg, z, r=0.0, n=80):
    t = np.linspace(0, 2 * np.pi, n); a = math.radians(yaw_deg)
    # superellipse-ish rounded square
    p = np.c_[np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.15, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.15] * half
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q = p @ R.T + xy
    return np.c_[q, np.full(len(q), z)]
def proj(cam, P):
    q = (np.linalg.inv(cam) @ np.c_[P, np.ones(len(P))].T)[:3]; uv = m.K @ q; return (uv[:2] / uv[2]).T
bowl_ep = res["episodes"][0]["bowl"]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for k, (idx, title) in enumerate(((15, "start (cube fit)"), (bowl_ep["frame"], "post-retreat (bowl fit)"))):
    tcp, _ = m.report_tcp(ep, idx); cam = m.camera_to_bench(tcp)
    ax[k].imshow(E.images(idx)["gripper_cam"]); ax[k].set_xlim(0, 640); ax[k].set_ylim(480, 0); ax[k].axis("off")
    cy = res["episodes"][0]["cube"]
    for xy, col, lab_ in ((cy["xy_m"], "lime", "cube fit (camera)"), (res["previous_scan_xy_m"]["cube"], "red", "old scan cube")):
        uv = proj(cam, square(np.array(xy), lab.CUBE_EDGE / 2, cy["yaw_deg_mod90"], lab.CUBE_EDGE)); ax[k].plot(uv[:, 0], uv[:, 1], color=col, lw=1.5, label=lab_)
    uv = proj(cam, square(np.array(bowl_ep["xy_m"]), lab.BOWL_RIM / 2, bowl_ep["yaw_deg_mod90"], lab.BOWL_H)); ax[k].plot(uv[:, 0], uv[:, 1], "c", lw=1.5, label="bowl fit (camera)")
    uv = proj(cam, square(np.array(res["previous_scan_xy_m"]["bowl"]), lab.BOWL_RIM / 2, 0, lab.BOWL_H)); ax[k].plot(uv[:, 0], uv[:, 1], "m--", lw=1, label="old scan bowl")
    ax[k].set_title(title, fontsize=9)
px = np.load(OUT / "bowl_pixels_pilot.npy", allow_pickle=True).item()
for key, c in (("left", "y"), ("right", "y"), ("near", "orange")):
    p = np.array(px[key]); ax[1].plot(p[:, 0], p[:, 1], "o", color=c, ms=4)
ax[0].legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(OUT / "fit-overlay.png", dpi=100)
