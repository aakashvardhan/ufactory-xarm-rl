"""Fit the wrist mount using manually identified cube landmarks in raw RGB."""

import json

import cv2
import numpy as np

from fit import ACT, OUT, ROOT, ACT_CAMERA_OPTICS, RawEpisode, act_camera_intrinsics, bench_from_gripper
from fit import load_recording, matrix, pose_delta, project_2d, pixels_to_plane, sample_tcp, solve, summary_metrics
from xarm_twin import lab

# Landmark order is the ink apex, two legs, and crossbar ends, then the four top corners clockwise.
OVERHEAD = [(371, 100), (349, 112), (364, 122), (356, 108), (367, 114),
            (358, 80), (396, 109), (365, 142), (329, 113)]
WRIST = {
    0: [(272, 140), (296, 68), (246, 78), (289, 96), (252, 103),
        (350, 166), (211, 175), (198, 40), (331, 23)],
    925: [(263, 142), (287, 66), (235, 77), (280, 95), (242, 101),
          (345, 170), (194, 178), (184, 33), (326, 17)],
    1010: [(246, 145), (274, 59), (214, 69), (267, 84), (222, 94),
           (337, 176), (169, 186), (155, 22), (318, 5)],
    1095: [(223, 131), (257, 32), (188, 45), (249, 60), (198, 73),
           (331, 166), (133, 175)],
}


def main():
    candidate = json.loads((OUT / "candidate.json").read_text())
    top = np.array(candidate["overhead"])
    top[2, 3] -= lab.CUBE_EDGE
    xy = project_2d(pixels_to_plane(matrix(act_camera_intrinsics("top_cam")), top), OVERHEAD)
    world = np.c_[xy, np.full(len(xy), lab.CUBE_EDGE)]
    ep = RawEpisode(ACT / "qualification-e2e-01/episode-09")
    raw = load_recording(ROOT / "outputs/mvp-friday/20261202-200941/qualification-009/controller-report")
    status = {"xarm_tcp_offset": [0, 0, 172, 0, 0, 0], "xarm_world_offset": [0] * 6}
    rows = {}
    for index, pixels in WRIST.items():
        flange = bench_from_gripper(sample_tcp(raw, ep, index), status)
        rows[index] = (world[:len(pixels)] - flange[:3, 3]) @ flange[:3, :3], np.array(pixels, dtype=float)
    chosen = [0, 1010]
    prior = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
    lens = matrix(act_camera_intrinsics("gripper_cam"))
    points = np.concatenate([rows[index][0] for index in chosen])
    pixels = np.concatenate([rows[index][1] for index in chosen])
    proposal = solve(points, pixels, lens, prior)
    metrics = {str(index): summary_metrics(prior, proposal, *values, lens) for index, values in rows.items()}
    candidate.update({"wrist_candidate": proposal.tolist(), "wrist_training_frames": chosen,
                      "wrist_heldout_frames": [925, 1095], "wrist_scores": metrics,
                      "wrist_mount_delta_mm_deg": pose_delta(prior, proposal),
                      "wrist_landmark_method": "Manually picked ink and cube corners with controller-reported poses."})
    material_frame = 925
    material_pose = bench_from_gripper(sample_tcp(raw, ep, material_frame), status) @ proposal
    candidate["wrist_material_frame"] = material_frame
    candidate["wrist_material_projection"] = pixels_to_plane(lens, material_pose).tolist()
    # The paper B is off-centre. Use the visible outer rim for placement, using the modeled rim height.
    rim_pixels = [(184, 45), (193, 65), (207, 78), (224, 91), (248, 108), (267, 116), (289, 100),
                  (307, 77), (325, 52), (332, 35), (319, 17), (304, 3), (204, 13), (190, 31)]
    rim_camera = np.array(candidate["overhead"])
    rim_camera[2, 3] -= lab.BOWL_H
    rim_xy = project_2d(pixels_to_plane(matrix(act_camera_intrinsics("top_cam")), rim_camera), rim_pixels)
    bowl_xy, rim_widths, angle = cv2.minAreaRect(rim_xy.astype(np.float32))
    candidate["bowl_pose_fit"] = {"rim_pixels": rim_pixels, "assumed_rim_height_m": lab.BOWL_H,
                                  "observed_rim_widths_m": rim_widths, "yaw_deg": (angle + 45) % 90 - 45,
                                  "initial_placement_from_label": candidate["placements"]["bowl"]}
    candidate["placements"]["bowl"] = [*bowl_xy, 0.0]
    (OUT / "scene-candidate.json").write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n")
    print("wrist mount delta mm/deg", candidate["wrist_mount_delta_mm_deg"])
    for index, metric in metrics.items():
        print(index, "median baseline/candidate pixels", metric["baseline"]["median_px"], metric["candidate"]["median_px"])


if __name__ == "__main__":
    main()
