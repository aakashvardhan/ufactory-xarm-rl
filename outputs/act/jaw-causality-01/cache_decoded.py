"""Cache exactly the PyAV RGB24 decoder output to avoid repeated H.264 seeks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import gettempdir

import numpy as np

from raw_audit import CAMERAS, OUT
from train import DATASET


def video_path(view):
    directory = DATASET / "videos" / f"observation.images.{view}"
    path, = directory.rglob("*.mp4")
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(directory):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_DATASETS_CACHE=str(Path(gettempdir()) / "xhf"))
    import av
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    directory.mkdir(exist_ok=True, parents=True)
    manifest = directory / "verified.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        for view in CAMERAS:
            array = np.load(directory / f"{view}.npy", mmap_mode="r")
            if digest(video_path(view)) != recorded[view]["video_sha256"] or len(array) != recorded[view]["frames"]:
                raise ValueError(f"Existing decoded cache differs at {view}. Choose a fresh cache directory.")
        print("Reusing the verified decoded-video cache.", flush=True)
        return
    dataset = LeRobotDataset("local/xarm7-act_train", root=DATASET, video_backend="pyav", return_uint8=True)
    checks = set(np.random.default_rng(20261204).integers(0, len(dataset), 64))
    for start, stop in zip(dataset.meta.episodes["dataset_from_index"],
                           dataset.meta.episodes["dataset_to_index"], strict=True):
        checks.update((start, start + 1, stop - 2, stop - 1))
    result = {}
    for view in CAMERAS:
        path = video_path(view)
        container = av.open(str(path))
        stream = container.streams.video[0]
        mmap = np.lib.format.open_memmap(directory / f"{view}.npy", mode="w+", dtype=np.uint8,
                                         shape=(stream.frames, stream.height, stream.width, 3))
        for index, frame in enumerate(container.decode(stream)):
            if round(frame.time * 30) != index:
                raise ValueError(f"Non-contiguous PTS at {view} frame {index}")
            mmap[index] = frame.to_ndarray(format="rgb24")
        if index + 1 != len(mmap):
            raise ValueError(f"Incomplete decode of {view}")
        mmap.flush()
        for idx in sorted(checks):
            item = dataset[idx]
            remove_prefix = item["timestamp"].item()
            ep = dataset.meta.episodes[item["episode_index"].item()]
            frame_idx = round(30 * (remove_prefix + ep[f"videos/observation.images.{view}/from_timestamp"]))
            np.testing.assert_array_equal(mmap[frame_idx],
                                          item[f"observation.images.{view}"].permute(1, 2, 0).numpy())
        result[view] = {"video_sha256": digest(path), "frames": len(mmap),
                        "exact_checks_against_pyav_dataset_reader": len(checks)}
        print(view, result[view], flush=True)
        del mmap
        container.close()
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")


def use(directory):
    import torch
    from lerobot.datasets.dataset_reader import DatasetReader

    manifest = json.loads((directory / "verified.json").read_text(encoding="utf-8"))
    frames = {}
    for view in CAMERAS:
        if digest(video_path(view)) != manifest[view]["video_sha256"]:
            raise ValueError(f"Cached pixels come from a different video for {view}")
        frames[view] = np.load(directory / f"{view}.npy", mmap_mode="r")

    def query_videos(reader, query_timestamps, ep_idx):
        ep = reader._meta.episodes[ep_idx]
        result = {}
        for key, timestamps in query_timestamps.items():
            view = key.rsplit(".", 1)[-1]
            offset = ep[f"videos/{key}/from_timestamp"]
            indices = [round(30 * (offset + t)) for t in timestamps]
            rgb = torch.from_numpy(frames[view][indices]).permute(0, 3, 1, 2).squeeze(0)
            result[key] = rgb if reader._return_uint8 else rgb.float().div_(255)
        return result

    DatasetReader._query_videos = query_videos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=OUT / "decoded-video-cache")
    args = parser.parse_args()
    prepare(args.directory)
