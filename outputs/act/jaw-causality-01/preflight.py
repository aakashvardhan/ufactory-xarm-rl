"""Check the actual training parquet and variant data plumbing without using the GPU."""
import json
import os
from pathlib import Path
from tempfile import gettempdir

import numpy as np

from raw_audit import CAMERAS, OUT
from train import DATASET, setup_raw, setup_trim


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_DATASETS_CACHE=str(Path(gettempdir()) / "xhf"))
    import pyarrow.parquet as pq
    from lerobot.datasets.dataset_reader import DatasetReader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts import lerobot_train

    table = pq.read_table(next((DATASET / "data").rglob("*.parquet")))
    state, action = (np.asarray(table[k].to_pylist()) for k in ("observation.state", "action"))
    episode = np.asarray(table["episode_index"])
    same_episode = episode[1:] == episode[:-1]
    np.testing.assert_array_equal(action[:-1][same_episode], state[1:][same_episode])
    dataset = LeRobotDataset("local/xarm7-act_train", root=DATASET, video_backend="pyav", return_uint8=True)
    indices = (0, len(dataset) // 2, len(dataset) - 1)
    decoded = [dataset[i] for i in indices]
    original = DatasetReader._query_videos
    try:
        setup_raw()
        raw = [dataset[i] for i in indices]
    finally:
        DatasetReader._query_videos = original
    errors = []
    for i, a, b in zip(indices, raw, decoded, strict=True):
        for key in ("observation.state", "action"):
            np.testing.assert_array_equal(a[key], b[key])
        errors.append({"row": i, **{camera: float(np.abs(
            a[f"observation.images.{camera}"].numpy().astype(float) -
            b[f"observation.images.{camera}"].numpy()).mean()) for camera in CAMERAS}})
    assert all(0 < error[camera] <= 12 for error in errors for camera in CAMERAS), errors
    setup_trim(lerobot_train, OUT / "audit")
    trimmed = lerobot_train.EpisodeAwareSampler(dataset.meta.episodes["dataset_from_index"],
                                                dataset.meta.episodes["dataset_to_index"], seed=42, shuffle=True)
    sampled = list(trimmed)
    assert len(sampled) == len(set(sampled)) == len(trimmed) < len(dataset)
    output = {"training_rows": len(dataset), "episodes": dataset.num_episodes,
              "verified_action_is_next_state_intra_episode_rows": int(same_episode.sum()),
              "next_step_hold_within_5_percent": float((abs(action[:, 7] - state[:, 7]) <= .05).mean()),
              "raw_rgb8_vs_mp4_mae_per_pixel": errors,
              "trimmed_anchors": len(dataset) - len(trimmed)}
    (OUT / "preflight.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
