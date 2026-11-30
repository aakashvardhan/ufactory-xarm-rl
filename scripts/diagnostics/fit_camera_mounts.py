"""Fit ACT camera poses from native stereo depth and shared tabletop features."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin import cameras, lab
from xarm_twin.act_data import CAMERAS, USB_TO_ACT_ROTATION_DEG, orient_usb_rgb

MIN_DEPTH_M = 0.20
MAX_DEPTH_M = 1.30
PIXELS_PER_M = 850


def intrinsic_matrix(fx, fy, ppx, ppy):
    return np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]], dtype=float)


def rays(shape, matrix):
    rows, cols = np.indices(shape)
    return np.stack((cols, rows, np.ones_like(cols)), -1) @ np.linalg.inv(matrix).T


def median_depth(samples, scale):
    return np.ma.median(np.ma.masked_equal(samples, 0), axis=0).filled(0) * scale


def fit_plane(points):
    """Use the dominant near surface and refine its normal by least squares."""
    cloud = points[::5]
    rng = np.random.default_rng(42)
    best = np.full(len(cloud), False)
    for a, b, c in rng.integers(0, len(cloud), size=(350, 3)):
        normal = np.cross(cloud[b] - cloud[a], cloud[c] - cloud[a])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        offset = -cloud[a] @ normal
        inlier = np.abs(cloud @ normal + offset) < 0.009
        if inlier.sum() > best.sum():
            best = inlier
    if best.sum() < 0.35 * len(cloud):
        raise ValueError("No dominant tabletop plane in the native depth capture.")
    inliers = cloud[best]
    center = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - center, full_matrices=False)
    normal = vt[-1]
    offset = -normal @ center
    if offset < 0:
        normal, offset = -normal, -offset
    return normal, offset


class Capture:
    """Native stereo depth reprojected through the device's measured RGB extrinsics."""

    def __init__(self, root, serial, probe, role):
        profiles = probe["active_profiles"]
        self.color, self.depth = profiles["stream.color"], profiles["stream.depth"]
        self.rotation = USB_TO_ACT_ROTATION_DEG[role]
        for stream in (self.color, self.depth):
            if any(stream["intrinsics"]["coeffs"]):
                raise ValueError("This audit requires zero-distortion streams; preserve the device model.")
        color_lens = self.color["intrinsics"]
        cx, cy = color_lens["ppx"], color_lens["ppy"]
        if self.rotation == 180:
            cx, cy = self.color["width"] - 1 - cx, self.color["height"] - 1 - cy
        self.matrix = intrinsic_matrix(color_lens["fx"], color_lens["fy"], cx, cy)
        depth_lens = self.depth["intrinsics"]
        sdk_extrinsic = probe["depth_to_color_extrinsics"]
        cv_rotation = np.asarray(sdk_extrinsic["rotation_column_major"]).reshape(3, 3, order="F")
        cv_translation = np.asarray(sdk_extrinsic["translation_m"])
        self.depth_to_color = sdk_extrinsic
        self.scale = probe["depth_scale_m"]
        with np.load(root / probe["raw_rgbd_samples"], allow_pickle=False) as raw:
            self.rgb = orient_usb_rgb(role, raw["rgb"][len(raw["rgb"]) // 2])
            shape = raw["depth_z16"].shape[1:]
            matrix = intrinsic_matrix(*(depth_lens[k] for k in ("fx", "fy", "ppx", "ppy")))
            direction = rays(shape, matrix)
            clouds = []
            for subset in (raw["depth_z16"][::2], raw["depth_z16"][1::2]):
                depth = median_depth(subset, self.scale)
                region = np.zeros(depth.shape, dtype=bool)
                region[depth.shape[0] // 8:-depth.shape[0] // 8, depth.shape[1] // 8:-depth.shape[1] // 8] = True
                mask = region & (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)
                points = (direction[mask] * depth[mask, None]) @ cv_rotation.T + cv_translation
                if self.rotation == 180:
                    points[:, :2] *= -1
                clouds.append(points)
            aligned = median_depth(raw["aligned_depth_z16"][::2], self.scale)
            self.aligned_depth = aligned[::-1, ::-1] if self.rotation == 180 else aligned
        self.normal, self.distance = fit_plane(clouds[0])
        self.check_points = clouds[1][np.abs(clouds[1] @ self.normal + self.distance) < 0.012]
        points = rays(self.aligned_depth.shape, self.matrix) * self.aligned_depth[..., None]
        self.mask = (self.aligned_depth > 0) & (np.abs(points @ self.normal + self.distance) < 0.022)
        self.role, self.serial = role, serial

    def local_plane(self):
        u = np.array([1., 0., 0.]) - self.normal[0] * self.normal
        u /= np.linalg.norm(u)
        local = np.eye(4)
        local[:3, :3] = (u, np.cross(self.normal, u), self.normal)
        local[2, 3] = self.distance
        return local

    def profile(self):
        return {
            "serial": self.serial, "rgb_native": self.color, "depth_native": self.depth,
            "depth_scale_m": self.scale, "depth_to_rgb": self.depth_to_color, "usb_to_act_rotation_deg": self.rotation,
        }


def pixels_to_plane(matrix, camera_to_plane):
    ox, oy, oz = camera_to_plane[:3, 3]
    scale = np.array([[-oz, 0, ox], [0, -oz, oy], [0, 0, 1.]])
    return scale @ camera_to_plane[:3, :3] @ np.linalg.inv(matrix)


def project_2d(transform, positions):
    return cv2.perspectiveTransform(np.asarray(positions, dtype=np.float64).reshape(-1, 1, 2), transform)[:, 0, :]


def texture_map(rgb, mask, project):
    gy, gx = np.nonzero(mask)
    xy = project_2d(project, np.column_stack((gx[::29], gy[::29])))
    lower = xy.min(axis=0)
    size = np.ceil((xy.max(axis=0) - lower) * PIXELS_PER_M).astype(int) + 3
    if np.any(size > 2500) or np.any(size < 50):
        raise ValueError(f"Unusable tabletop texture map bounds: {size}.")
    scale = np.array([[PIXELS_PER_M, 0, -lower[0] * PIXELS_PER_M],
                      [0, PIXELS_PER_M, -lower[1] * PIXELS_PER_M], [0, 0, 1.]])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warp = cv2.warpPerspective(gray, scale @ project, tuple(size))
    valid = cv2.warpPerspective(mask.astype(np.uint8) * 255, scale @ project, tuple(size), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    normal = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(warp)
    return normal, valid, scale


def descriptor_matches(left, right):
    sift = cv2.SIFT_create(nfeatures=6500, contrastThreshold=0.012)
    a, da = sift.detectAndCompute(*left[:2])
    b, db = sift.detectAndCompute(*right[:2])
    if da is None or db is None or min(len(da), len(db)) < 2:
        raise ValueError("Insufficient tabletop features for registration.")
    matcher = cv2.BFMatcher()
    better = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(db, da, k=2) if m.distance < 0.80 * n.distance}
    pairs = [m for m, n in matcher.knnMatch(da, db, k=2)
             if m.distance < 0.80 * n.distance and better.get(m.trainIdx) == m.queryIdx]
    return a, b, pairs


def rigid_planar(reference, moving):
    """Return a rigid, metric transfer between two independently fitted depth planes."""
    src = moving - moving.mean(axis=0)
    dst = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(src.T @ dst)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        raise ValueError("Planar fit attempted to reflect the bench.")
    transform = np.eye(4)
    transform[:2, :2] = rot
    transform[:2, 3] = reference.mean(axis=0) - rot @ moving.mean(axis=0)
    return transform


def fit_mount(reference_rgb, reference_mask, reference_projection, capture, output):
    local = capture.local_plane()
    projection = pixels_to_plane(capture.matrix, local)
    left = texture_map(reference_rgb, reference_mask, reference_projection)
    right = texture_map(capture.rgb, capture.mask, projection)
    a, b, pairs = descriptor_matches(left, right)
    p = project_2d(np.linalg.inv(left[2]), [a[m.queryIdx].pt for m in pairs])
    q = project_2d(np.linalg.inv(right[2]), [b[m.trainIdx].pt for m in pairs])
    if len(p) < 15:
        raise ValueError(f"Only {len(p)} mutual tabletop matches for {capture.role}.")
    test = (np.floor(p / 0.10).astype(int).sum(axis=1) % 4) == 0
    if test.sum() < 5 or (~test).sum() < 10:
        raise ValueError(f"Insufficient spatially held-out features for {capture.role}.")
    affine, good = cv2.estimateAffinePartial2D(q[~test], p[~test], ransacReprojThreshold=0.010, maxIters=4000)
    if affine is None or int(good.sum()) < 10:
        raise ValueError(f"No robust tabletop registration for {capture.role}.")
    scale = np.linalg.norm(affine[:, 0])
    if abs(scale - 1) > 0.07:
        raise ValueError(f"{capture.role} meter scale disagrees with the reference by {abs(scale - 1):.1%}.")
    training = np.flatnonzero(~test)[good.ravel().astype(bool)]
    fit = rigid_planar(p[training], q[training]) @ local
    observed = project_2d(np.linalg.inv(projection), q[test])
    reference = p[test]
    residual = reprojection_errors(fit, capture.matrix, reference, observed)
    if np.count_nonzero(residual < 8) < 5 or np.median(residual) > 8:
        raise ValueError(f"Held-out tabletop registration failed for {capture.role}: {np.median(residual):.2f} px median.")
    matches = cv2.drawMatches(left[0], a, right[0], b, pairs, None, matchesMask=np.isin(np.arange(len(p)), training).astype(int).tolist(),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(output / f"{capture.role}-tabletop-matches.png"), matches)
    report = {"mutual_matches": len(p), "training_matches": len(training), "heldout_matches": int(test.sum()),
              "diagnostic_affine_scale": float(scale), "heldout_median_px": float(np.median(residual)),
              "heldout_within_8px": int(np.count_nonzero(residual < 8))}
    return fit, report, reference, observed


def reprojection_errors(pose, matrix, bench_xy, observed_pixels):
    predicted = project_2d(np.linalg.inv(pixels_to_plane(matrix, pose)), bench_xy)
    return np.linalg.norm(predicted - observed_pixels, axis=1)


def depth_residuals(capture, pose):
    z = capture.check_points @ pose[2, :3] + pose[2, 3]
    return {"samples": len(z), "median_mm": float(1000 * np.median(z)),
            "median_absolute_mm": float(1000 * np.median(abs(z))),
            "p90_absolute_mm": float(1000 * np.percentile(abs(z), 90))}


def historical_reference():
    scan = lab.SCAN
    rgb = cv2.cvtColor(cv2.imread(str(ROOT / scan["rgb_capture"])), cv2.COLOR_BGR2RGB)
    width, height = cameras.WIDTH, cameras.HEIGHT
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    with np.load(ROOT / scan["raw_capture"], allow_pickle=False) as raw:
        depth = np.ma.masked_where(raw["valid_count"] == 0, raw["depth_m"]).reshape(height, 2, width, 2).mean((1, 3)).filled(0)
    matrix = intrinsic_matrix(*cameras.OVERHEAD_LENS.intrinsics())
    pose = np.asarray(scan["camera_to_table_transform"])
    world_rays = rays(depth.shape, matrix) @ pose[:3, :3].T
    world_points = world_rays * depth[..., None] + pose[:3, 3]
    x, y, z = np.moveaxis(world_points, -1, 0)
    mask = (depth > 0) & (np.abs(z) < 0.016) & (x > lab.BENCH_X0) & (x < lab.BENCH_X0 + lab.BENCH_SIZE[0]) \
        & (y > lab.BENCH_Y0) & (y < lab.BENCH_Y0 + lab.BENCH_SIZE[1])
    return rgb, mask, pixels_to_plane(matrix, pose), pose


def studio_mount(studio_path, controller_path, probes):
    poses = [json.loads(line) for line in studio_path.read_text(encoding="utf-8-sig").splitlines() if line]
    times = [pose["host_unix_ms"] for pose in poses]
    capture_times = [frame["host_unix_ns"] / 1e6 for probe in probes.values() for frame in probe["frames"]]
    first, last = min(capture_times), max(capture_times)
    before = [pose for pose in poses if pose["host_unix_ms"] <= first]
    after = [pose for pose in poses if pose["host_unix_ms"] >= last]
    if not before or not after or first - before[-1]["host_unix_ms"] > 1000 or after[0]["host_unix_ms"] - last > 1000:
        raise ValueError("Studio pose samples must bracket the USB captures within one second.")
    window = [pose for pose in poses if before[-1]["host_unix_ms"] <= pose["host_unix_ms"] <= after[0]["host_unix_ms"]]
    if np.any(np.diff(times) < 0) or any(np.ptp([pose[key] for pose in window], axis=0).any()
                                        for key in ("joints_deg", "tcp_mm_deg")):
        raise ValueError("The Studio pose was not stationary during camera calibration.")
    status = json.loads(controller_path.read_text(encoding="utf-8"))["status"]
    tcp_offset = np.asarray(status["xarm_tcp_offset"])
    if np.any(status["xarm_world_offset"]) or np.any(tcp_offset[3:]):
        raise ValueError("This calibration requires zero world offsets and a translation-only TCP.")
    pose = before[-1]
    angles = np.radians(pose["tcp_mm_deg"][3:])
    rx, ry, rz = (cv2.Rodrigues(angle * axis)[0] for angle, axis in zip(angles, np.eye(3), strict=True))
    rotation = rz @ ry @ rx
    robot_base = np.asarray(cameras.quat_matrix(lab.ROBOT_QUAT))
    mount = np.eye(4)
    mount[:3, :3] = robot_base @ rotation
    mount[:3, 3] = np.asarray(lab.ROBOT_POS) + robot_base @ ((np.asarray(pose["tcp_mm_deg"][:3])
                                                            - rotation @ tcp_offset[:3]) / 1000)
    return mount, {"joints_deg": pose["joints_deg"], "tcp_mm_deg": pose["tcp_mm_deg"],
                   "stationary_samples": len(window), "capture_window_s": (last - first) / 1000}


def analyze(capture_root, output, studio_path=None, controller_path=None):
    inventory = json.loads((capture_root / "cameras.json").read_text(encoding="utf-8"))
    probes = {camera["info"]["serial_number"]: camera["frame_probe"] for camera in inventory["cameras"]}
    caps = {role: Capture(capture_root, serial, probes[serial], role) for role, serial in CAMERAS.items()}
    output.mkdir(parents=True, exist_ok=True)
    old_rgb, old_mask, old_projection, old_pose = historical_reference()
    top = caps["top_cam"]
    top_pose, top_score, ref, observed = fit_mount(old_rgb, old_mask, old_projection, top, output)
    top_score["old_heldout_median_px"] = float(np.median(reprojection_errors(old_pose, top.matrix, ref, observed)))
    top_score["depth_old"] = depth_residuals(top, old_pose)
    top_score["depth_fitted"] = depth_residuals(top, top_pose)
    result = {
        "schema_version": 1,
        "captured_at_utc": inventory["started_at_utc"],
        "top_cam": {**caps["top_cam"].profile(), "color_to_bench_opencv": top_pose.tolist(), "fit": top_score},
        "gripper_cam": caps["gripper_cam"].profile(),
    }
    wrist = caps["gripper_cam"]
    try:
        wrist_pose, score, ref, observed = fit_mount(top.rgb, top.mask, pixels_to_plane(top.matrix, top_pose), wrist, output)
    except ValueError as error:
        result["gripper_cam"]["fit_error"] = str(error)
    else:
        score["depth_fitted"] = depth_residuals(wrist, wrist_pose)
        result["gripper_cam"].update(color_to_bench_opencv=wrist_pose.tolist(), fit=score)
        if studio_path:
            mount, capture_pose = studio_mount(studio_path, controller_path, probes)
            old = np.eye(4)
            old[:3, :3] = np.asarray(cameras.quat_matrix(cameras.WRIST_QUAT)) @ np.diag([1, -1, -1])
            old[:3, 3] = cameras.WRIST_POS
            new = np.linalg.inv(mount) @ wrist_pose
            score["old_heldout_median_px"] = float(np.median(reprojection_errors(mount @ old, wrist.matrix, ref, observed)))
            score["depth_old"] = depth_residuals(wrist, mount @ old)
            score["mount_delta_mm"] = float(1000 * np.linalg.norm(old[:3, 3] - new[:3, 3]))
            score["mount_delta_deg"] = float(np.degrees(np.linalg.norm(cv2.Rodrigues(old[:3, :3].T @ new[:3, :3])[0])))
            result["gripper_cam"]["color_to_gripper_opencv"] = new.tolist()
            result["studio_pose"] = capture_pose
    (output / "mount-fit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({role: result[role].get("fit", result[role].get("fit_error")) for role in CAMERAS}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--studio-poses", type=Path)
    parser.add_argument("--controller-config", type=Path)
    args = parser.parse_args()
    if bool(args.studio_poses) != bool(args.controller_config):
        parser.error("Pass --studio-poses and --controller-config together to fit the wrist mount.")
    analyze(args.capture, args.output, args.studio_poses, args.controller_config)
