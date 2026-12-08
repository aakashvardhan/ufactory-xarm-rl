"""Cube A and bowl B positions from visually picked wrist-camera landmarks (as tabletop_scan.json picked A and B).

Pilot episode (studio-jaw-pilot-01), ACT-view wrist frames, picked on the gridded crops in this folder (±4 px):
  frame 15 (start, arm still): cube A top-face corners. The bottom and right bands are side faces facing the camera.
  frame 2819 (post-retreat, arm still): bowl B outer rim, left / right / near edges (far edge out of frame).
Camera pose from measure.camera_to_bench (30003 TCP + lab.ROBOT_* + wrist mount). Back-projection heights from
lab.py: cube top 58 mm, rim 65 mm. Checks: fitted cube edge lengths vs the ruler-measured 58 mm; rim width vs the
150 mm estimate. Other episodes: mean absolute image difference to the pilot at the same frames.

  C:/IsaacLab3/.venv/Scripts/python.exe annotate.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parents[2]))
import fit_contours as f  # noqa: E402
import measure as m  # noqa: E402
from xarm_twin import lab  # noqa: E402
from xarm_twin.act_data import RawEpisode  # noqa: E402

CUBE_FRAME, BOWL_FRAME = 15, 2819
CUBE_CORNERS_PX = [(204, 38), (345, 31), (351, 166), (209, 170)]  # TL, TR, BR, BL in the image
RIM_PX = {"left": [(50, 60), (50, 120), (52, 180)], "right": [(486, 60), (487, 120), (484, 200)],
          "near": [(150, 252), (270, 258), (400, 255)]}


def main():
    pilot = m.EPISODES[0]
    tcp, err_c = m.report_tcp(pilot, CUBE_FRAME)
    corners = m.backproject(m.camera_to_bench(tcp), np.array(CUBE_CORNERS_PX, float), lab.CUBE_EDGE)[:, :2]
    cube_xy = corners.mean(0)
    edges = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
    d = corners[1] - corners[0]
    cube_yaw = math.degrees(math.atan2(d[1], d[0]))

    tcp, err_b = m.report_tcp(pilot, BOWL_FRAME)
    cam = m.camera_to_bench(tcp)
    side = {k: m.backproject(cam, np.array(v, float), lab.BOWL_H)[:, :2] for k, v in RIM_PX.items()}
    L, R, N = side["left"].mean(0), side["right"].mean(0), side["near"].mean(0)
    across = R - L
    width = float(np.linalg.norm(across))
    ax = across / width
    nrm = np.array([-ax[1], ax[0]])
    mid = (L + R) / 2
    if (N - mid) @ nrm < 0:
        nrm = -nrm
    bowl_xy = mid + ((N - mid) @ nrm - lab.BOWL_RIM / 2) * nrm
    bowl_yaw = math.degrees(math.atan2(ax[1], ax[0]))
    # what the near edge alone implies if the true rim width equals the measured left-right width
    bowl_xy_measured_width = mid + ((N - mid) @ nrm - width / 2) * nrm

    same = []
    for ep in m.EPISODES[1:]:
        e = RawEpisode(ep)
        row = {"episode": str(ep.relative_to(m.ACT))}
        for key, idx_pilot, idx in (("cube_start", CUBE_FRAME, CUBE_FRAME),
                                    ("bowl_final", BOWL_FRAME, f.final_still_index(e.samples["state"]))):
            a = RawEpisode(pilot).images(idx_pilot)["gripper_cam"].astype(int)
            b = e.images(idx)["gripper_cam"].astype(int)
            tcp_a, _ = m.report_tcp(pilot, idx_pilot)
            tcp_b, _ = m.report_tcp(ep, idx)
            row[key] = {"image_mae": float(np.abs(a - b).mean()),
                        "tcp_diff_mm": float(np.linalg.norm(np.asarray(tcp_a[:3]) - np.asarray(tcp_b[:3])))}
        same.append(row)

    grasp_tcp_bench = (0.11437547470024548, 0.08146070568871668)  # lift-diagnosis-01/A-fixed-scene/summary.json
    result = {
        "method": __doc__.strip().splitlines()[0],
        "cube": {"xy_m": cube_xy.tolist(), "yaw_deg": cube_yaw, "edge_lengths_mm": (1000 * edges).tolist(),
                 "pixels": CUBE_CORNERS_PX, "frame": CUBE_FRAME, "report_match_deg": err_c,
                 "offset_from_controller_grasp_tcp_mm": (1000 * (cube_xy - grasp_tcp_bench)).tolist()},
        "bowl": {"xy_m": bowl_xy.tolist(), "yaw_deg": bowl_yaw, "rim_width_measured_mm": 1000 * width,
                 "xy_if_rim_width_is_measured_m": bowl_xy_measured_width.tolist(),
                 "pixels": RIM_PX, "frame": BOWL_FRAME, "report_match_deg": err_b},
        "previous_scan_xy_m": {"cube": list(lab.CUBE_POS[:2]), "bowl": list(lab.BOWL_POS[:2])},
        "other_episodes_vs_pilot": same,
    }
    (OUT / "fixture-positions.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "other_episodes_vs_pilot"}, indent=1))
    print("image MAE vs pilot (cube start, bowl final):",
          [(round(r["cube_start"]["image_mae"], 1), round(r["bowl_final"]["image_mae"], 1)) for r in same])
    print("TCP diff mm:", [(round(r["cube_start"]["tcp_diff_mm"], 2), round(r["bowl_final"]["tcp_diff_mm"], 2)) for r in same])


if __name__ == "__main__":
    main()
