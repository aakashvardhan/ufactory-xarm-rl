"""Train compact ACT baseline, mask-jaw, or sim+real co-training policies with exact real-share sampling.

Supports:
  - --variant baseline | mask-jaw  (mask-jaw zeroes normalized jaw index 7, preserving domain_flag at index 8)
  - --real-share <float in (0, 1)> (weighted per-frame sampling over sim vs real frames from act-dataset.json)
  - Offline execution (HF_HUB_OFFLINE=1, WANDB_MODE=disabled)
"""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import gettempdir

import numpy as np


def make_mask_jaw_fn(jaw_index: int = 7):
    def mask_jaw(batch):
        batch = dict(batch)
        state = batch["observation.state"].clone()
        state[..., jaw_index] = 0.0
        batch["observation.state"] = state
        return batch

    return mask_jaw


def install_real_share_sampler(lerobot_train_mod, dataset_meta: dict, real_share: float, seed: int):
    """Patch lerobot_train to use WeightedRandomSampler hitting exact per-batch real_share."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    total = int(dataset_meta["total_frames"])
    sim_frames = int(dataset_meta["sim_frames"])
    real_frames = int(dataset_meta["real_frames"])
    if sim_frames == 0 or real_frames == 0:
        raise ValueError(f"real_share requires both sim ({sim_frames}) and real ({real_frames}) frames.")

    weights = np.zeros(total, dtype=np.float64)
    w_real = real_share / real_frames
    w_sim = (1.0 - real_share) / sim_frames
    for ep in dataset_meta["episodes"]:
        w = w_real if ep["source"] == "real" else w_sim
        weights[ep["from_index"] : ep["to_index"]] = w
    assert np.isclose(weights.sum(), 1.0, atol=1e-6), f"Weights sum {weights.sum()} != 1.0"

    orig_dl = torch.utils.data.DataLoader

    class RealShareDataLoader(orig_dl):
        def __init__(self, dataset, *args, **kwargs):
            if len(dataset) == total and "batch_sampler" not in kwargs:
                gen = torch.Generator()
                gen.manual_seed(seed)
                kwargs["sampler"] = WeightedRandomSampler(
                    weights=torch.as_tensor(weights, dtype=torch.double),
                    num_samples=total,
                    replacement=True,
                    generator=gen,
                )
                kwargs["shuffle"] = False
                print(
                    f"[RealShareSampler] Installed WeightedRandomSampler: real_share={real_share:.3f} "
                    f"(sim={sim_frames}, real={real_frames}, total={total})",
                    flush=True,
                )
            super().__init__(dataset, *args, **kwargs)

    lerobot_train_mod.torch.utils.data.DataLoader = RealShareDataLoader


def install_raw_frame_reader(dataset_meta: dict):
    """Patch LeRobot DatasetReader._query_videos to read untouched raw episode frames directly (no H.264 seeks)."""
    import torch
    from lerobot.datasets.dataset_reader import DatasetReader

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from PIL import Image
    from xarm_twin.act_data import RawEpisode, image_path

    ep_objs = [RawEpisode(Path(ep["path"])) for ep in dataset_meta["episodes"]]

    def _load_one(ep, view: str, idx: int) -> np.ndarray:
        p = image_path(ep.root, view, idx, ep.image_format)
        if ep.image_format == "png":
            with Image.open(p) as im:
                return np.asarray(im, dtype=np.uint8)
        return np.load(p, allow_pickle=False)

    def query_videos(reader, query_timestamps, ep_idx):
        ep = ep_objs[ep_idx]
        result = {}
        for key, timestamps in query_timestamps.items():
            view = key.rsplit(".", 1)[-1]
            stack = np.stack([_load_one(ep, view, int(round(t * 30))) for t in timestamps])
            frames = torch.from_numpy(stack).permute(0, 3, 1, 2)
            result[key] = frames.squeeze(0) if reader._return_uint8 else frames.squeeze(0).float().div_(255.0)
        return result

    DatasetReader._query_videos = query_videos
    print(f"[RawFrameReader] Patched DatasetReader._query_videos for {len(ep_objs)} raw episodes.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="Dataset directory containing train/ and act-dataset.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--variant", choices=("baseline", "mask-jaw"), default="baseline")
    ap.add_argument("--real-share", type=float, default=None, help="Target real fraction per batch (e.g. 0.05, 0.15, 0.30).")
    ap.add_argument("--raw-frames", action="store_true", help="Read untouched raw episode frames directly (faster, lossless).")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        WANDB_MODE="disabled",
        HF_DATASETS_CACHE=str(Path(gettempdir()) / "xhf"),
        HF_HUB_DISABLE_TELEMETRY="1",
    )

    meta = json.loads((args.dataset / "act-dataset.json").read_text(encoding="utf-8"))

    import torch
    from lerobot.policies.act.modeling_act import ACT
    from lerobot.scripts import lerobot_train

    if args.variant == "mask-jaw":
        orig_forward = ACT.forward
        mask_fn = make_mask_jaw_fn(jaw_index=7)

        def masked_forward(self, batch):
            return orig_forward(self, mask_fn(batch))

        ACT.forward = masked_forward
        print("[train_pilot] Installed mask-jaw hook at state index 7.", flush=True)

    if args.real_share is not None:
        if not (0.0 < args.real_share < 1.0):
            raise ValueError(f"real_share must be in (0, 1), got {args.real_share}")
        install_real_share_sampler(lerobot_train, meta, args.real_share, args.seed)

    if args.raw_frames:
        install_raw_frame_reader(meta)

    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "lerobot_train",
        f"--dataset.repo_id={meta['repo_id']}",
        f"--dataset.root={(args.dataset / 'train').resolve()}",
        "--dataset.video_backend=pyav",
        "--dataset.use_imagenet_stats=false",
        "--policy.type=act",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        "--policy.chunk_size=100",
        "--policy.n_action_steps=100",
        "--policy.pretrained_backbone_weights=null",
        "--wandb.enable=false",
        f"--seed={args.seed}",
        "--num_workers=0",
        f"--batch_size={args.batch_size}",
        f"--steps={args.steps}",
        f"--save_freq={args.steps}",
        f"--output_dir={dest}",
    ]
    sys.argv = argv
    lerobot_train.main()
    # Save exact training metadata
    run_meta = {
        "dataset": str(args.dataset.resolve()),
        "variant": args.variant,
        "real_share": args.real_share,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "domain_flag": meta.get("domain_flag", False),
        "n_sim_episodes": meta.get("n_sim_episodes", 0),
        "n_real_episodes": meta.get("n_real_episodes", 0),
    }
    (dest / "pilot_train_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
