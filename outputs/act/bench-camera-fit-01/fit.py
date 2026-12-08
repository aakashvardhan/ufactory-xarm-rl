"""Fit a candidate Isaac scene from recorded tabletop color and measured poses."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.fit_camera_mounts import (
    descriptor_matches, historical_reference, pixels_to_plane, project_2d, texture_map,
)
from xarm_twin import lab
from xarm_twin.act_data import ACT_CAMERA_OPTICS, RawEpisode, act_camera_intrinsics
from xarm_twin.controller_report import load_recording
from xarm_twin.wrist_calibration import bench_from_gripper, pose_delta, project, score_pixels

SETUP = ROOT / "outputs/mvp-friday/20261202-200941/qualification/candidate-001/setup-camera-check-01"
ACT = OUT.parent


def matrix(lens):
    fx, fy, cx, cy = lens
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def write_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def solve(points, pixels, lens, prior):
    inverse = np.linalg.inv(prior)
    ok, rot, pos = cv2.solvePnP(points, pixels, lens, None, cv2.Rodrigues(inverse[:3, :3])[0],
                                inverse[:3, 3].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("Unable to fit the camera pose.")
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3], world_to_camera[:3, 3] = cv2.Rodrigues(rot)[0], pos.ravel()
    return np.linalg.inv(world_to_camera)


def correspondences(reference, image, mask, initial):
    target = texture_map(image, mask, initial)
    a, b, matches = descriptor_matches(reference, target)
    if len(matches) < 8:
        return None
    xy = project_2d(np.linalg.inv(reference[2]), [a[m.queryIdx].pt for m in matches])
    pixels = project_2d(np.linalg.inv(target[2] @ initial), [b[m.trainIdx].pt for m in matches])
    _, good = cv2.findHomography(xy, pixels, cv2.RANSAC, 3, maxIters=10000, confidence=0.999)
    if good is None or good.sum() < 8:
        return None
    good = good.ravel().astype(bool)
    return np.c_[xy[good], np.zeros(good.sum())], pixels[good]


def sample_tcp(raw_report, episode, index):
    target_time = episode.samples["frame_time_unix_s"][index] - episode.manifest["details"]["camera_minus_report_s"]
    report_index = int(np.argmin(np.abs(raw_report["t_sample_unix_s"] - target_time)))
    tcp = raw_report["tcp"][report_index].copy()
    tcp[3:] = np.rad2deg(tcp[3:])
    return tcp


def summary_metrics(prior, candidate, points, pixels, lens):
    return {"baseline": score_pixels(project(lens, prior, points), pixels),
            "candidate": score_pixels(project(lens, candidate, points), pixels)}


def main():
    cv2.setRNGSeed(42)
    historical_rgb, historical_mask, historical_projection, _ = historical_reference()
    old_map = texture_map(historical_rgb, historical_mask, historical_projection)
    setup = read_rgb(SETUP / "134322070512_rgb.png")
    episode = RawEpisode(ACT / "qualification-e2e-01/episode-09")
    profiles = json.loads((episode.root / "camera-capture.json").read_text())["report"]["profiles"]
    top_lens, wrist_lens = (matrix(act_camera_intrinsics(key)) for key in ("top_cam", "gripper_cam"))
    for key in profiles:
        np.testing.assert_allclose(profiles[key]["intrinsics"], tuple(ACT_CAMERA_OPTICS[key]["rgb_native"]["intrinsics"][k]
                                                                    for k in ("fx", "fy", "ppx", "ppy")), atol=0.01)
    top_prior = np.asarray(ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"])
    wrist_prior = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[53, 400], [217, 157], [620, 172], [638, 475], [89, 475]])], 1)
    world, pixels = correspondences(old_map, setup, mask.astype(bool), pixels_to_plane(top_lens, top_prior))
    order = np.argsort(world[:, 0] + 0.2 * world[:, 1])
    test = order[::4]
    train = np.setdiff1d(order, test)
    top = solve(world[train], pixels[train], top_lens, top_prior)
    top_report = summary_metrics(top_prior, top, world[test], pixels[test], top_lens)
    print("overhead", len(world), top_report, flush=True)
    projection = pixels_to_plane(top_lens, top)
    current_map = texture_map(setup, mask.astype(bool), projection)

    base_status = {"xarm_tcp_offset": [0, 0, 172, 0, 0, 0], "xarm_world_offset": [0] * 6}
    raw = load_recording(ROOT / "outputs/mvp-friday/20261202-200941/qualification-009/controller-report")
    views = []
    for index in (*range(0, 1310, 85), 1335, 1710, 1940, 2170, 2450, 2730):
        tcp = sample_tcp(raw, episode, index)
        bench_pose = bench_from_gripper(tcp, base_status)
        frame = episode.images(index)["gripper_cam"]
        valid = np.zeros((480, 640), dtype=bool)
        valid[145:455, 30:610] = True
        try:
            pair = correspondences(current_map, frame, valid, pixels_to_plane(wrist_lens, bench_pose @ wrist_prior))
        except ValueError:
            continue
        if pair is None:
            continue
        xy, uv = pair
        in_gripper = (xy - bench_pose[:3, 3]) @ bench_pose[:3, :3]
        views.append((index, in_gripper, uv))
        print("wrist frame", index, len(uv), flush=True)

    tests = {row[0] for row in views[::4]}
    if any(row[0] == 1335 for row in views):
        tests.add(1335)
    training = [row for row in views if row[0] not in tests]
    wrist = wrist_prior
    wrist_report = {}
    if len(training) >= 3 and len(tests) >= 2:
        x = np.concatenate([row[1] for row in training])
        y = np.concatenate([row[2] for row in training])
        wrist = solve(x, y, wrist_lens, wrist_prior)
        wrist_report = {str(index): summary_metrics(wrist_prior, wrist, points, observed, wrist_lens)
                        for index, points, observed in views}
    print("wrist fit", wrist_report, flush=True)

    fixture_pixels = {"cube": (362, 115), "bowl": (253, 57)}
    placements = {}
    for key, height in (("cube", lab.CUBE_EDGE), ("bowl", 0.005)):
        raised_camera = top.copy()
        raised_camera[2, 3] -= height
        xy = project_2d(pixels_to_plane(top_lens, raised_camera), [fixture_pixels[key]])[0]
        placements[key] = [*xy.tolist(), lab.CUBE_EDGE / 2 if key == "cube" else 0.0]
    # Top face leading edge of the paper cube, picked from the original setup frame.
    cube_plane = top.copy()
    cube_plane[2, 3] -= lab.CUBE_EDGE
    edge = project_2d(pixels_to_plane(top_lens, cube_plane), [(349, 79), (391, 105)])
    cube_yaw = float(np.degrees(np.arctan2(*(edge[1] - edge[0])[::-1])))

    scale = 1100
    tile = np.array([[scale, 0, -lab.BENCH_X0 * scale], [0, -scale, (lab.BENCH_Y0 + lab.BENCH_SIZE[1]) * scale],
                     [0, 0, 1.]])
    image_size = tuple(round(n * scale) for n in lab.BENCH_SIZE[:2])
    wood = cv2.warpPerspective(setup, tile @ projection, image_size)
    wood_mask = cv2.warpPerspective((mask * 255), tile @ projection, image_size, flags=cv2.INTER_NEAREST)
    wood_mask = cv2.GaussianBlur(cv2.erode(wood_mask, np.ones((15, 15), np.uint8)), (13, 13), 3)
    write_rgb(OUT / "bench-camera-texture.png", wood)
    cv2.imwrite(str(OUT / "bench-camera-mask.png"), wood_mask)
    report = {"camera_profiles": profiles, "overhead": top.tolist(), "wrist_candidate": wrist.tolist(),
              "overhead_heldout": top_report, "overhead_inliers": len(world), "wrist_scores": wrist_report,
              "wrist_heldout_frames": sorted(tests), "wrist_mount_delta_mm_deg": pose_delta(wrist_prior, wrist),
              "overhead_delta_mm_deg": pose_delta(top_prior, top), "placements": placements,
              "placement_pixels": fixture_pixels, "cube_yaw_degrees": cube_yaw,
              "capture": str(SETUP), "rasterized_texture_pixels_per_meter": scale}
    (OUT / "candidate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(placements, flush=True)


if __name__ == "__main__":
    main()
