"""Export tail-trimmed sim-only or sim+real co-training LeRobot datasets from raw episodes.

Trims the idle retreat tail of successful pick-and-place sim episodes via
xarm_twin.act_data.settled_prefix_stop(released, lifted) so hover/descend/grasp
dominate the gradient budget.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import (
    CAMERAS, FPS, IMAGE_SHAPE, STATE_NAMES, TASK, RawEpisode, settled_prefix_stop,
)

REAL_EPISODES_8 = [
    ROOT / "outputs/act/studio-jaw-pilot-01/episode",
    *(ROOT / f"outputs/act/qualification-e2e-01/episode-{n:02d}" for n in range(2, 9)),
]


def export_trimmed(
    output: Path,
    sim_dirs: list[Path],
    real_dirs: list[Path],
    *,
    extra_sim_neg_dirs: list[Path] = (),
    lead: int = 1,
    domain_flag: bool = False,
    trim_sim_tail: bool = True,
    repo_id: str = "local/xarm7-stage2b-trimmed",
):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    episodes = []
    for p in sim_dirs:
        ep = RawEpisode(p)
        if not ep.manifest["success"]:
            continue
        stop = settled_prefix_stop(ep.samples["released"], ep.samples["lifted"]) if trim_sim_tail else None
        episodes.append(("sim", ep, stop))
    for p in extra_sim_neg_dirs:
        ep = RawEpisode(p)
        episodes.append(("sim", ep, None))
    for p in real_dirs:
        ep = RawEpisode(p)
        if not ep.manifest["success"]:
            continue
        episodes.append(("real", ep, None))

    if not episodes:
        raise ValueError("No episodes found to export.")

    state_names = [*STATE_NAMES, "domain_flag"] if domain_flag else list(STATE_NAMES)
    action_names = list(STATE_NAMES)
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "action": {"dtype": "float32", "shape": (len(action_names),), "names": action_names},
    }
    camera_feat = {"dtype": "video", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    features.update({f"observation.images.{key}": camera_feat for key in CAMERAS})

    train_root = output / "train"
    output.mkdir(parents=True, exist_ok=False)
    writer = LeRobotDataset.create(
        repo_id,
        FPS,
        features,
        root=train_root,
        robot_type="xarm7",
        video_backend="pyav",
        encoder_threads=4,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, g=30),
    )

    ep_records = []
    frame_offset = 0
    for ep_idx, (src, ep, stop) in enumerate(episodes):
        states, targets = ep.aligned(lead, stop=stop)
        flag_val = 1.0 if src == "real" else 0.0
        n_rows = len(states)
        for row in range(n_rows):
            st = states[row].astype(np.float32)
            if domain_flag:
                st = np.concatenate([st, np.array([flag_val], dtype=np.float32)])
            frame = {
                "task": TASK,
                "observation.state": st,
                "action": targets[row].astype(np.float32),
            }
            for key, img in ep.images(row).items():
                frame[f"observation.images.{key}"] = img
            writer.add_frame(frame)
        writer.save_episode(parallel_encoding=False)
        ep_records.append({
            "dataset_episode": ep_idx,
            "source": src,
            "domain_flag": flag_val if domain_flag else None,
            "path": str(ep.root.resolve()),
            "raw_frames": ep.count,
            "export_stop_raw_frame": int(stop) if stop is not None else ep.count,
            "trimmed_raw_frames": ep.count - (int(stop) if stop is not None else ep.count),
            "from_index": frame_offset,
            "to_index": frame_offset + n_rows,
            "frames": n_rows,
        })
        frame_offset += n_rows
        if (ep_idx + 1) % 10 == 0 or ep_idx + 1 == len(episodes):
            print(f"  Exported {ep_idx + 1}/{len(episodes)} episodes ({frame_offset} frames total)", flush=True)

    writer.finalize()

    meta = {
        "repo_id": repo_id,
        "lead": lead,
        "domain_flag": domain_flag,
        "trim_sim_tail": trim_sim_tail,
        "state_names": state_names,
        "action_names": action_names,
        "n_sim_episodes": sum(1 for r in ep_records if r["source"] == "sim"),
        "n_real_episodes": sum(1 for r in ep_records if r["source"] == "real"),
        "sim_frames": sum(r["frames"] for r in ep_records if r["source"] == "sim"),
        "real_frames": sum(r["frames"] for r in ep_records if r["source"] == "real"),
        "total_frames": frame_offset,
        "episodes": ep_records,
    }
    (output / "act-dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE export -> {output} | sim={meta['n_sim_episodes']} eps ({meta['sim_frames']} f), "
        f"real={meta['n_real_episodes']} eps ({meta['real_frames']} f), domain_flag={domain_flag}, "
        f"trim_sim_tail={trim_sim_tail}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--sim-glob-root", type=Path, action="append", default=[])
    ap.add_argument("--extra-sim-neg-root", type=Path, action="append", default=[])
    ap.add_argument("--include-real-8", action="store_true")
    ap.add_argument("--domain-flag", action="store_true")
    ap.add_argument("--no-trim-sim-tail", action="store_true")
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--repo-id", default="local/xarm7-stage2b-trimmed")
    args = ap.parse_args()

    sim_dirs = []
    for root in args.sim_glob_root:
        for ep_dir in sorted(root.glob("episode-*")):
            if (ep_dir / "manifest.json").exists():
                m = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
                if m.get("success"):
                    sim_dirs.append(ep_dir)

    extra_neg_dirs = []
    for root in args.extra_sim_neg_root:
        for ep_dir in sorted(root.glob("episode-*")):
            if (ep_dir / "manifest.json").exists():
                extra_neg_dirs.append(ep_dir)

    real_dirs = list(REAL_EPISODES_8) if args.include_real_8 else []
    export_trimmed(
        args.output,
        sim_dirs,
        real_dirs,
        extra_sim_neg_dirs=extra_neg_dirs,
        lead=args.lead,
        domain_flag=args.domain_flag,
        trim_sim_tail=not args.no_trim_sim_tail,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    main()
