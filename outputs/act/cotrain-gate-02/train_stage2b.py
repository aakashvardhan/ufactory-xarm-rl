"""Train ACT (mask-jaw at state index 7) with locally cached ImageNet-pretrained ResNet-18 (IMAGENET1K_V1).

Supports:
  - --variant baseline | mask-jaw
  - --pretrained-weights ResNet18_Weights.IMAGENET1K_V1 (or null)
  - --use-imagenet-stats (default: True when pretrained weights are used)
  - --save-freq (e.g. 10000 for 10k / 20k / 30k checkpoints)
  - --real-share <float in (0, 1)> for Stage 3b co-training
  - --raw-frames lossless frame reader (reads untouched PNG/NPY frames directly)
"""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import gettempdir

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GATE1_DIR))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--variant", choices=("baseline", "mask-jaw"), default="mask-jaw")
    ap.add_argument("--pretrained-weights", default="ResNet18_Weights.IMAGENET1K_V1",
                    help="Backbone weights string (e.g. ResNet18_Weights.IMAGENET1K_V1 or null).")
    ap.add_argument("--use-imagenet-stats", choices=("true", "false"), default="true")
    ap.add_argument("--real-share", type=float, default=None)
    ap.add_argument("--raw-frames", action="store_true")
    ap.add_argument("--ram-cache", action="store_true",
                    help="Cache decoded uint8 raw frames in RAM after first read (fast for <=12 GB trimmed datasets).")
    ap.add_argument("--use-amp", choices=("true", "false"), default="true")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--save-freq", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb-enable", action="store_true")
    ap.add_argument("--wandb-project", default="xarm7-act-cotrain")
    ap.add_argument("--job-name", default=None)
    args = ap.parse_args()

    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_DATASETS_CACHE=str(Path(gettempdir()) / "xhf"),
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    if not args.wandb_enable:
        os.environ["WANDB_MODE"] = "disabled"

    meta = json.loads((args.dataset / "act-dataset.json").read_text(encoding="utf-8"))

    from lerobot.policies.act.modeling_act import ACT
    from lerobot.scripts import lerobot_train
    from train_pilot import install_raw_frame_reader, install_real_share_sampler, make_mask_jaw_fn

    if args.variant == "mask-jaw":
        orig_forward = ACT.forward
        mask_fn = make_mask_jaw_fn(jaw_index=7)

        def masked_forward(self, batch):
            return orig_forward(self, mask_fn(batch))

        ACT.forward = masked_forward
        print("[train_stage2b] Installed mask-jaw hook at state index 7.", flush=True)

    if args.real_share is not None:
        if not (0.0 < args.real_share < 1.0):
            raise ValueError(f"real_share must be in (0, 1), got {args.real_share}")
        install_real_share_sampler(lerobot_train, meta, args.real_share, args.seed)

    if args.raw_frames:
        if args.ram_cache:
            import torch
            from lerobot.datasets.dataset_reader import DatasetReader
            from PIL import Image
            from xarm_twin.act_data import RawEpisode, image_path

            ep_objs = [RawEpisode(Path(ep["path"])) for ep in meta["episodes"]]
            cache = {}
            max_cached = 16000  # ~14.7 GB uint8 cap

            def _load_cached(ep_idx: int, view: str, idx: int) -> np.ndarray:
                k = (ep_idx, view, idx)
                arr = cache.get(k)
                if arr is not None:
                    return arr
                ep = ep_objs[ep_idx]
                p = image_path(ep.root, view, idx, ep.image_format)
                if ep.image_format == "png":
                    with Image.open(p) as im:
                        arr = np.asarray(im, dtype=np.uint8)
                else:
                    arr = np.load(p, allow_pickle=False)
                if len(cache) < max_cached:
                    cache[k] = arr
                return arr

            def query_videos_cached(reader, query_timestamps, ep_idx):
                result = {}
                for key, timestamps in query_timestamps.items():
                    view = key.rsplit(".", 1)[-1]
                    stack = np.stack([_load_cached(ep_idx, view, int(round(t * 30))) for t in timestamps])
                    frames = torch.from_numpy(stack).permute(0, 3, 1, 2)
                    result[key] = frames.squeeze(0) if reader._return_uint8 else frames.squeeze(0).float().div_(255.0)
                return result

            DatasetReader._query_videos = query_videos_cached
            print(f"[RawFrameReader+RAM] Patched for {len(ep_objs)} raw eps (cap={max_cached} imgs).", flush=True)
        else:
            install_raw_frame_reader(meta)

    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "lerobot_train",
        f"--dataset.repo_id={meta['repo_id']}",
        f"--dataset.root={(args.dataset / 'train').resolve()}",
        "--dataset.video_backend=pyav",
        f"--dataset.use_imagenet_stats={args.use_imagenet_stats}",
        "--policy.type=act",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--policy.use_amp={args.use_amp}",
        "--policy.chunk_size=100",
        "--policy.n_action_steps=100",
        f"--policy.pretrained_backbone_weights={args.pretrained_weights}",
        f"--wandb.enable={'true' if args.wandb_enable else 'false'}",
        f"--wandb.project={args.wandb_project}",
        f"--job_name={args.job_name or dest.name}",
        f"--seed={args.seed}",
        "--num_workers=0",
        f"--batch_size={args.batch_size}",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        f"--output_dir={dest}",
    ]
    sys.argv = argv
    lerobot_train.main()

    run_meta = {
        "dataset": str(args.dataset.resolve()),
        "variant": args.variant,
        "pretrained_weights": args.pretrained_weights,
        "use_imagenet_stats": args.use_imagenet_stats == "true",
        "real_share": args.real_share,
        "steps": args.steps,
        "save_freq": args.save_freq,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "domain_flag": meta.get("domain_flag", False),
        "trim_sim_tail": meta.get("trim_sim_tail", False),
        "n_sim_episodes": meta.get("n_sim_episodes", 0),
        "n_real_episodes": meta.get("n_real_episodes", 0),
        "sim_frames": meta.get("sim_frames", 0),
        "real_frames": meta.get("real_frames", 0),
    }
    (dest / "stage2b_train_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
