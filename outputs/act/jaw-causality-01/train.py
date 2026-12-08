"""Run one ACT fit with exactly one controlled change to the saved recipe."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import gettempdir

import numpy as np

from raw_audit import ACT, OUT, ROOT, rgb, trial_paths

DATASET = ACT / "qualification-heldout-01/dataset/train"
VARIANTS = ("baseline", "mask-jaw", "imagenet", "raw-rgb8", "trim-still")
HISTORIC = ACT / "qualification-heldout-02/fit/checkpoints/005000/pretrained_model"


def mask_jaw(batch):
    # Apply after normalization to both the policy encoder and the training VAE.
    batch = dict(batch)
    state = batch["observation.state"].clone()
    state[..., -1] = 0
    batch["observation.state"] = state
    return batch


def setup_raw():
    import torch
    from lerobot.datasets.dataset_reader import DatasetReader

    # Use the immutable camera-row mapping recorded at export so only the pixels
    # change. The independent raw audit reconstructs a separate time alignment.
    paths = [trial_paths(n)[2] for n in (0, *range(2, 9))]
    episodes = [ACT / "studio-jaw-pilot-01/episode",
                *(ACT / f"qualification-e2e-01/episode-{n:02d}" for n in range(2, 9))]
    maps = [np.load(path / "samples.npz", allow_pickle=False)["camera_rows"] for path in episodes]
    assert sum(len(mapping) - 1 for mapping in maps) == 22986

    def query_videos(reader, query_timestamps, ep_idx):
        result = {}
        for key, timestamps in query_timestamps.items():
            view = key.rsplit(".", 1)[-1]
            column = ("top_cam", "gripper_cam").index(view)
            stack = np.stack([rgb(paths[ep_idx], view, maps[ep_idx][round(t * 30), column])
                              for t in timestamps])
            frames = torch.from_numpy(stack).permute(0, 3, 1, 2)
            result[key] = frames.squeeze(0) if reader._return_uint8 else frames.squeeze(0).float().div_(255)
        return result

    DatasetReader._query_videos = query_videos


def setup_trim(trainer, audit):
    original = trainer.EpisodeAwareSampler

    class StationaryAnchorSampler(original):
        def __init__(self, from_index, to_index, **kwargs):
            super().__init__(from_index, to_index, **kwargs)
            excluded = set()
            # Preserve contiguous action chunks and sample only one in five
            # redundant anchors on stationary plateaus. Keep anchors close to
            # motion boundaries and any impending change within a replan.
            episodes = [ACT / "studio-jaw-pilot-01/episode",
                        *(ACT / f"qualification-e2e-01/episode-{n:02d}" for n in range(2, 9))]
            for n, root, begin, end in zip((0, *range(2, 9)), episodes, from_index, to_index, strict=True):
                timing = np.load(audit / f"trial-{n:02d}.npz")["motion_t"]
                saved = np.load(root / "samples.npz", allow_pickle=False)
                times = saved["frame_time_unix_s"][:end - begin]
                still = ~(((times[:, None] >= timing[:, 0] - .5) &
                           (times[:, None] <= timing[:, 1] + .5)).any(axis=1))
                static = still.copy()
                current = saved["state"][:len(still)]
                for k in range(1, 11):
                    future = np.minimum(np.arange(len(still)) + k, len(still) - 1)
                    static &= still[future]
                    delta = np.abs(current[future] - current)
                    static &= (delta[:, 7] < .02) & (delta[:, :7].max(axis=1) < np.deg2rad(.1))
                excluded.update(begin + np.flatnonzero(static & (np.arange(len(static)) % 5 != 0)))
            indices = self.indices
            self.kept = [i for i in indices if i not in excluded]
            self._num_frames = len(self.kept)
            print(f"Excluded {len(indices) - len(self.kept)} stationary anchors", flush=True)

        def _frame_index(self, position):
            if hasattr(self, "kept"):
                return self.kept[position]
            return super()._frame_index(position)

    trainer.EpisodeAwareSampler = StationaryAnchorSampler


def run(variant, seed, destination, steps, decoded_cache, resume_from):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled",
                      HF_DATASETS_CACHE=str(Path(gettempdir()) / "xhf"), HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from lerobot.policies.act.modeling_act import ACT
    from lerobot.scripts import lerobot_train

    def offline_miss(*args, **kwargs):
        raise RuntimeError("ImageNet checkpoint cache miss in offline experiment")

    torch.hub.download_url_to_file = offline_miss
    if variant == "mask-jaw":
        forward = ACT.forward

        def masked_forward(self, batch):
            return forward(self, mask_jaw(batch))

        ACT.forward = masked_forward
    elif variant == "raw-rgb8":
        setup_raw()
    elif variant == "trim-still":
        setup_trim(lerobot_train, OUT / "audit")
    if decoded_cache is not None and variant != "raw-rgb8":
        from cache_decoded import use
        use(decoded_cache)
    destination = destination.resolve()
    destination.parent.mkdir(exist_ok=True, parents=True)
    config = [
        "--dataset.repo_id=local/xarm7-act_train", f"--dataset.root={DATASET}",
        "--dataset.video_backend=pyav", "--dataset.use_imagenet_stats=false",
        "--policy.type=act", "--policy.device=cuda", "--policy.push_to_hub=false",
        "--policy.chunk_size=100", "--policy.n_action_steps=100",
        "--wandb.enable=false", "--num_workers=0", "--batch_size=8",
        f"--seed={seed}", f"--steps={steps}", f"--save_freq={min(steps, 1000)}",
        "--log_freq=100", f"--output_dir={destination}",
        "--policy.pretrained_backbone_weights=" +
        ("ResNet18_Weights.IMAGENET1K_V1" if variant == "imagenet" else "null"),
    ]
    receipt = destination.with_suffix(".experiment.json")
    if resume_from is not None:
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if (saved["variant"], saved["seed"], saved["training_steps"]) != (variant, seed, steps):
            raise ValueError("Resume changes an experimental variable")
        resume_from = resume_from.resolve(strict=True)
        if resume_from.parents[3] != destination:
            raise ValueError("Resume checkpoint must belong to the target fit")
        config = [f"--config_path={resume_from}", "--resume=true"]
        receipt = destination.with_suffix(f".resume-{resume_from.parents[1].name}.json")
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump({"variant": variant, "training_steps": steps, "seed": seed,
                   "decoded_cache": str(decoded_cache) if decoded_cache is not None else None,
                   "arguments": config}, stream, indent=2)
    sys.argv[1:] = config
    lerobot_train.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--decoded-cache", type=Path)
    parser.add_argument("--resume-from", type=Path, help="The train_config.json of a saved step in this fit.")
    args = parser.parse_args()
    run(args.variant, args.seed, args.destination, args.steps, args.decoded_cache, args.resume_from)
