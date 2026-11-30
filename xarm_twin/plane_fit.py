"""Dominant-plane fit shared by the camera calibration and the clearance monitor."""

import numpy as np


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
