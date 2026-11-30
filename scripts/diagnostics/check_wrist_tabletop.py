"""Check predicted wrist camera geometry against measured tabletop texture."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.fit_camera_mounts import (
    Capture, descriptor_matches, historical_reference, intrinsic_matrix, pixels_to_plane, project_2d, texture_map,
)
from xarm_twin import cameras, lab
from xarm_twin.act_data import ACT_CAMERA_OPTICS, CAMERAS, act_camera_intrinsics


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rgb(path):
    rgb = cv2.imread(str(path))
    if rgb is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def studio_prediction(studio_sample, controller):
    offset = np.asarray(controller["xarm_tcp_offset"])
    if np.any(controller["xarm_world_offset"]) or np.any(offset[3:]):
        raise ValueError("Studio pose comparison requires zero world offset and a translation-only TCP offset.")
    tcp = np.asarray(studio_sample["tcp_mm_deg"])
    rx, ry, rz = (cv2.Rodrigues(angle * axis)[0] for angle, axis in zip(np.radians(tcp[3:]), np.eye(3), strict=True))
    rotation = rz @ ry @ rx
    base = np.asarray(cameras.quat_matrix(lab.ROBOT_QUAT))
    flange = np.eye(4)
    flange[:3, :3] = base @ rotation
    flange[:3, 3] = np.asarray(lab.ROBOT_POS) + base @ ((tcp[:3] - rotation @ offset[:3]) / 1000)
    return flange @ np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])


def references(archive, parked_top):
    """Build bench references from the surveyed scan and the archived overhead RGB-D."""
    serial = CAMERAS["top_cam"]
    inventory = read_json(archive / "cameras.json")
    probe = next(row["frame_probe"] for row in inventory["cameras"] if row["info"]["serial_number"] == serial)
    top = Capture(archive, serial, probe, "top_cam")
    overhead_pose = np.asarray(ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"])
    top_projection = pixels_to_plane(top.matrix, overhead_pose)
    result = {"survey_rgbd": historical_reference()[:3],
              "calibrated_overhead_rgbd": (top.rgb, top.mask, top_projection)}
    if parked_top:
        rgb = read_rgb(parked_top)
        result["parked_overhead_rgb"] = rgb, np.ones(rgb.shape[:2], dtype=bool), top_projection
    return result


def tabletop_matches(reference, rgb, projection):
    # Both captured views show a clear tabletop below the cube, bowl, and gripper.
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[150:460, 20:620] = True
    target = texture_map(rgb, mask, projection)
    keypoints_a, keypoints_b, matches = descriptor_matches(reference, target)
    if len(matches) < 8:
        return len(matches), None, None
    bench_xy = project_2d(np.linalg.inv(reference[2]), [keypoints_a[m.queryIdx].pt for m in matches])
    observed_px = project_2d(np.linalg.inv(target[2] @ projection), [keypoints_b[m.trainIdx].pt for m in matches])
    return len(matches), bench_xy, observed_px


def testing_cells(bench_xy, width_m):
    """Keep neighbouring landmarks on the same side of the split."""
    cells = np.floor(bench_xy / width_m).astype(int)
    return ((cells[:, 0] + 3 * cells[:, 1]) % 4) == 0


def fit_on_training(bench_xy, observed_px, heldout, threshold):
    """Fit a separate homography to reject bad image matches."""
    if heldout.sum() < 4 or (~heldout).sum() < 8:
        return None
    homography, _ = cv2.findHomography(bench_xy[~heldout], observed_px[~heldout], cv2.RANSAC, threshold,
                                       maxIters=10000, confidence=0.999)
    if homography is None:
        return None
    return np.linalg.norm(project_2d(homography, bench_xy) - observed_px, axis=1)


def normalised_gray(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    band = smooth - cv2.GaussianBlur(smooth, (0, 0), 10)
    strength = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), 10) + 1.5)
    return (np.clip(band / strength, -3, 3) * 36 + 128).astype(np.uint8)


def flow_matches(reference, real, projection, cell_width):
    """Find close-up landmarks by tracking in a nominally rectified reference image."""
    rgb, mask, reference_projection = reference
    height, width = real.shape[:2]
    warp = np.linalg.solve(projection, reference_projection)
    expected = normalised_gray(cv2.warpPerspective(rgb, warp, (width, height)))
    actual = normalised_gray(real)
    valid = cv2.warpPerspective(mask.astype(np.uint8) * 255, warp, (width, height), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((17, 17), dtype=np.uint8))
    valid[:150] = valid[450:] = valid[:, :30] = valid[:, -30:] = 0
    features = cv2.goodFeaturesToTrack(expected, 300, 0.008, 12, mask=valid)
    if features is None:
        return None
    predicted = features.reshape(-1, 2)
    bench = project_2d(projection, predicted)
    split = testing_cells(bench, cell_width)
    optical_flow = dict(winSize=(39, 39), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    best = None
    # Select the search initialization with the most geometrically consistent training points.
    for dx, dy in product(range(-100, 101, 20), repeat=2):
        target, forward, _ = cv2.calcOpticalFlowPyrLK(expected, actual, features, features + np.float32([dx, dy]),
                                                    **optical_flow)
        back, backward, _ = cv2.calcOpticalFlowPyrLK(actual, expected, target, features.copy(), **optical_flow)
        observed = target.reshape(-1, 2)
        good = ((forward.ravel() > 0) & (backward.ravel() > 0)
                & (np.linalg.norm(back.reshape(-1, 2) - predicted, axis=1) < 1.0)
                & (observed[:, 1] > 145) & (observed[:, 1] < 470)
                & (observed[:, 0] > 8) & (observed[:, 0] < width - 8))
        error = fit_on_training(bench[good], observed[good], split[good], 3.5)
        if error is not None:
            train_count = int(np.sum((error <= 3.5) & ~split[good]))
            if best is None or train_count > best[0]:
                best = train_count, bench[good], observed[good], split[good], error
    return best


def score(predicted, observed):
    delta = observed - predicted
    distance = np.linalg.norm(delta, axis=1)
    return {"median_px": float(np.median(distance)), "p90_px": float(np.percentile(distance, 90)),
            "median_observed_minus_predicted_xy_px": np.median(delta, axis=0).tolist()}


def draw_matches(real, observed, predicted):
    overlay = cv2.cvtColor(real, cv2.COLOR_RGB2BGR)
    for target, expected in zip(observed, predicted, strict=True):
        target, expected = tuple(np.rint(target).astype(int)), tuple(np.rint(expected).astype(int))
        cv2.arrowedLine(overlay, expected, target, (245, 211, 70), 1, cv2.LINE_AA, tipLength=0.2)
        cv2.circle(overlay, expected, 3, (245, 211, 70), 1, cv2.LINE_AA)
        cv2.circle(overlay, target, 2, (32, 202, 255), -1, cv2.LINE_AA)
    return overlay


def evaluate(pose, archive, controller, output, parked_top=None):
    pose_report = read_json(pose / "pose-audit.json")
    real = read_rgb(pose / "gripper_cam-real-usb.png")
    sim = pose_report["simulated_cameras"]["gripper_cam"]
    sim_projection = pixels_to_plane(np.asarray(sim["intrinsics_px"]), np.asarray(sim["color_to_bench_opencv"]))
    studio_projection = pixels_to_plane(intrinsic_matrix(*act_camera_intrinsics("gripper_cam")),
                                        studio_prediction(pose_report["studio_sample"], controller))
    output.mkdir(parents=True, exist_ok=False)
    report = {"pose_audit": str(pose / "pose-audit.json"), "references": {}}
    for key, reference in references(archive, parked_top).items():
        count, bench_xy, observed = tabletop_matches(texture_map(*reference), real, studio_projection)
        result = {"mutual_candidates": count}
        report["references"][key] = result
        method, threshold, cell_width = "rectified SIFT", 3.0, 0.04
        homography_error = None
        if bench_xy is not None:
            heldout = testing_cells(bench_xy, cell_width)
            homography_error = fit_on_training(bench_xy, observed, heldout, threshold)
        if homography_error is None or (homography_error[heldout] <= threshold).sum() < 4 or (
                homography_error[~heldout] <= threshold).sum() < 8:
            # The close-up covers a smaller physical area and needs a finer spatial split.
            method, threshold, cell_width = "forward/backward optical flow", 3.5, 0.02
            tracked = flow_matches(reference, real, sim_projection, cell_width)
            if tracked is None:
                result["status"] = "Insufficient spatially verified matches."
                continue
            _, bench_xy, observed, heldout, homography_error = tracked
        inliers = homography_error <= threshold
        test = inliers & heldout
        if (inliers & ~heldout).sum() < 8 or test.sum() < 4:
            result.update({"status": "Insufficient spatially verified matches.", "method": method,
                           "training_inliers": int((inliers & ~heldout).sum()), "heldout_inliers": int(test.sum())})
            continue
        sim_px = project_2d(np.linalg.inv(sim_projection), bench_xy)
        studio_px = project_2d(np.linalg.inv(studio_projection), bench_xy)
        result.update({"status": "scored", "method": method, "spatial_split_cell_m": cell_width,
                       "verified_matches": int(inliers.sum()), "heldout_matches": int(test.sum()),
                       "verified_image_span_xy_px": np.ptp(observed[inliers], axis=0).tolist(),
                       "heldout_image_span_xy_px": np.ptp(observed[test], axis=0).tolist(),
                       "heldout_homography_median_px": float(np.median(homography_error[test])),
                       "isaac_lab": score(sim_px[test], observed[test]),
                       "studio_tcp_with_existing_mount": score(studio_px[test], observed[test]),
                       "isaac_lab_minus_studio_prediction": score(studio_px[test], sim_px[test])})
        with (output / f"{key}-landmarks.csv").open("w", newline="", encoding="utf-8") as file:
            rows = csv.writer(file)
            rows.writerow(["bench_x_m", "bench_y_m", "observed_x_px", "observed_y_px", "sim_x_px", "sim_y_px",
                           "studio_x_px", "studio_y_px", "heldout", "inlier", "homography_error_px"])
            rows.writerows(zip(*bench_xy.T, *observed.T, *sim_px.T, *studio_px.T, heldout, inliers, homography_error))
        cv2.imwrite(str(output / f"{key}-overlay.png"), draw_matches(real, observed[test], sim_px[test]))
    (output / "tabletop-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path, help="Matched render with a pose-audit.json file.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT / "outputs/act/camera-optics/real")
    parser.add_argument("--controller", type=Path, default=ROOT / "assets/calibration/hardware/20261113T223406Z/controller.json")
    parser.add_argument("--parked-top", type=Path, help="Overhead reference with the arm clear of the tabletop patch.")
    args = parser.parse_args()
    evaluate(args.pose, args.archive, read_json(args.controller)["status"], args.output, args.parked_top)
