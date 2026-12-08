"""Evidence figures: matched-view overlay and synchronized jaw / cube-height trace. Offline.

  C:/IsaacLab3/.venv/Scripts/python.exe make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path.insert(0, str(REPO))
from xarm_twin import lab  # noqa: E402
from xarm_twin.act_data import RawEpisode  # noqa: E402

ACT = REPO / "outputs/act"
REAL = RawEpisode(ACT / "studio-jaw-pilot-01/episode")
A = RawEpisode(OUT / "A-fixed-scene/replay")
B = RawEpisode(OUT / "B-cube-at-grasp/replay") if (OUT / "B-cube-at-grasp/replay").exists() else None
POLICY = RawEpisode(ACT / "qualification-live-isaac-01/isaac-105s/policy")
AUDIT = json.loads((ACT / "qualification-live-isaac-01/diagnosis/start-refreshed/pose-audit.json").read_text())


def cam(key):
    c = AUDIT["simulated_cameras"][key]
    return np.array(c["intrinsics_px"]), np.array(c["color_to_bench_opencv"])


def project(key, pts, cam_from=None):
    K, T = cam(key) if cam_from is None else cam_from
    q = (np.linalg.inv(T) @ np.c_[pts, np.ones(len(pts))].T)[:3]
    uv = K @ q
    return (uv[:2] / uv[2]).T


def cube_corners(xy, edge=lab.CUBE_EDGE):
    h = edge / 2
    return np.array([[xy[0] + sx * h, xy[1] + sy * h, z] for z in (0, edge) for sx, sy in
                     ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def draw_box(ax, uv, color, label):
    for ring in (uv[:4], uv[4:]):
        r = np.vstack([ring, ring[:1]])
        ax.plot(r[:, 0], r[:, 1], "-", color=color, lw=1.6)
    for i in range(4):
        ax.plot(*np.c_[uv[i], uv[i + 4]], "-", color=color, lw=1.6)
    ax.text(*uv[4:].mean(0) + [8, -8], label, color=color, fontsize=8, weight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))


def overlay():
    grasp_tcp = np.array(json.loads((OUT / "A-fixed-scene/summary.json").read_text())["tcp_at_source_grasp_m"])
    scan_xy, grasp_xy = np.array(lab.CUBE_POS[:2]), grasp_tcp[:2]
    real0 = REAL.images(1)
    a0 = A.images(1)  # frame 0 of every Isaac playback is a stale default-pose render (check-replayA-frames.png)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for row, key in enumerate(("top_cam", "gripper_cam")):
        for col, (title, img) in enumerate((("REAL RealSense RGB8, pilot frame 1", real0[key]),
                                            ("ISAAC replay A frame 1 (arm still; err <0.01 deg)", a0[key]))):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_title(f"{title}\n{key}", fontsize=9)
            ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")
            draw_box(ax, project(key, cube_corners(scan_xy)), "red", "Isaac cube (11-12 scan)")
            draw_box(ax, project(key, cube_corners(grasp_xy)), "lime", "demo grasp location")
    fig.suptitle("Start pose, matched joints. Red = where Isaac puts cube A. Green = where every demonstration "
                 "closed on it\n(controller TCP at grasp, 163 mm away). Projections use the Isaac camera matrices "
                 "read back at this pose.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "overlay-start.png", dpi=110)
    plt.close(fig)


def trace():
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    t_real = REAL.samples["time"] - REAL.samples["time"][0]
    rA = np.load(OUT / "A-fixed-scene/trace.npz")
    ax = axes[0]
    ax.plot(t_real, REAL.samples["state"][:, 7], "k", lw=2, label="pilot jaw, MEASURED encoder (850 open / -4 closed)")
    ax.plot(rA["time"], rA["sim_jaw"], "r--", lw=1, label="Isaac replay A jaw (tracks measured trace)")
    tp = np.arange(POLICY.count) / 30
    ax.plot(tp, POLICY.samples["state"][:, 7], "b", lw=1.5, label="ACT 1000-step rollout: measured sim jaw")
    ax.plot(tp, POLICY.samples["requested"][:, 7] / 0.85, "c:", lw=1, label="ACT predicted jaw (request)")
    if B:
        rB = np.load(OUT / "B-cube-at-grasp/trace.npz")
        ax.plot(rB["time"], rB["sim_jaw"], "g--", lw=1, label="Isaac replay B jaw (cube at grasp spot)")
    ax.set_ylabel("closure [0 open, 1 closed]"); ax.legend(fontsize=7, loc="upper right"); ax.set_ylim(-0.05, 1)
    ax = axes[1]
    ax.plot(rA["time"], 1000 * (rA["cube"][:, 2] - rA["cube"][0, 2]), "r", label="cube rise, replay A (fixed scene)")
    if B:
        ax.plot(rB["time"], 1000 * (rB["cube"][:, 2] - rB["cube"][0, 2]), "g", label="cube rise, replay B (cube at grasp)")
    ax.plot(tp, 1000 * (POLICY.samples["cube_pos_m"][:, 2] - POLICY.samples["cube_pos_m"][0, 2]), "b",
            label="cube rise, ACT rollout")
    C = OUT / "C-policy-cube-at-grasp/policy"
    if C.exists():
        PC = RawEpisode(C)
        tc = np.arange(PC.count) / 30
        ax.plot(tc, 1000 * (PC.samples["cube_pos_m"][:, 2] - PC.samples["cube_pos_m"][0, 2]), "m",
                label="cube rise, ACT rollout C (cube at grasp spot)")
        axes[0].plot(tc, PC.samples["state"][:, 7], "m", lw=1.2, label="ACT rollout C jaw (cube at grasp spot)")
        axes[0].legend(fontsize=7, loc="upper right")
        axes[2].plot(tc, np.degrees(PC.samples["state"][:, 1]), "m", lw=1, label="J2, ACT rollout C")
    ax.set_ylabel("cube height change [mm]"); ax.legend(fontsize=7)
    ax = axes[2]
    d = lambda s: np.degrees(s[:, 1])  # noqa: E731
    ax.plot(t_real, d(REAL.samples["state"]), "k", label="J2, pilot (measured)")
    ax.plot(tp, d(POLICY.samples["state"]), "b", label="J2, ACT rollout")
    ax.plot(t_real, np.degrees(REAL.samples["state"][:, 5]), "k:", label="J6, pilot")
    ax.plot(tp, np.degrees(POLICY.samples["state"][:, 5]), "b:", label="J6, ACT rollout")
    ax.axvline(1 / 30, color="m", lw=1)
    ax.text(1.5, 15, "first divergence t=0.03 s (J6 -1.3 deg; ref still)", color="m", fontsize=8)
    ax.set_ylabel("deg"); ax.set_xlabel("time from episode start [s] (30 Hz ticks)"); ax.legend(fontsize=7, ncol=2)
    for a in axes:
        a.set_xlim(0, 100); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "trace-jaw-cube.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    overlay()
    trace()
