"""Render and measure the 105-second Isaac rehearsal."""

import json
from pathlib import Path
import sys

import av
import numpy as np
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))

from xarm_twin.act_data import RawEpisode
from xarm_twin.act_evidence import evidence


def main():
    episode = RawEpisode(OUT / "isaac-105s/policy")
    review = OUT / "isaac-105s-review"
    evidence(episode, review)
    with av.open(str(review / "synchronized.mp4")) as video:
        decoded_frames = sum(1 for _ in video.decode(video=0))
    if decoded_frames != episode.count:
        raise ValueError("Review video frame count differs from the raw episode.")

    real_path = OUT.parent / "qualification-e2e-01/dataset/train/data/chunk-000/file-000.parquet"
    reference = pq.read_table(real_path, columns=["timestamp", "observation.state"],
                              filters=[("episode_index", "=", 8)])
    real_state = np.array(reference["observation.state"].to_pylist())
    real_time = np.array(reference["timestamp"].to_pylist())
    # Find the beginning of the recorded close using the same 0.10 closure-change threshold as the timing check.
    grasp = np.flatnonzero(real_state[:, 7] - real_state[0, 7] > 0.10)[0]

    samples = episode.samples
    joints = samples["state"][:, :7]
    cube = samples["cube_pos_m"]
    time = samples["time"]
    grasp_error = np.rad2deg(np.abs(joints - real_state[grasp, :7])).mean(axis=1)
    closest = int(grasp_error.argmin())
    until_8s = time <= 8.0
    first_10pct_jaw = np.flatnonzero(samples["state"][:, 7] > 0.10)
    summary = {
        "simulated_seconds": float(time[-1]),
        "verified_video_frames": decoded_frames,
        "task_success": episode.manifest["success"],
        "lifted": bool(samples["lifted"].any()),
        "released": bool(samples["released"].any()),
        "settled": episode.manifest["details"]["settled"],
        "max_cube_rise_mm": float(1000 * (cube[:, 2].max() - cube[0, 2])),
        "max_cube_translation_mm": float(1000 * np.linalg.norm(cube - cube[0], axis=1).max()),
        "max_joint_motion_from_start_deg": float(np.rad2deg(np.abs(joints - joints[0])).max()),
        "max_sim_jaw_closure_fraction": float(samples["state"][:, 7].max()),
        "first_sim_jaw_closure_above_10pct_s": float(time[first_10pct_jaw[0]]) if len(first_10pct_jaw) else None,
        "qualification_009_estimated_grasp_start_s": float(real_time[grasp]),
        "closest_sim_to_recorded_grasp_s": float(time[closest]),
        "closest_sim_to_recorded_grasp_mean_joint_error_deg": float(grasp_error[closest]),
        "closest_sim_to_recorded_grasp_first_8s_mean_joint_error_deg": float(grasp_error[until_8s].min()),
    }
    with (review / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
