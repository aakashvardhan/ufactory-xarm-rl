"""Bridge raw episodes to LeRobot and score the same checkpoint against a hold baseline."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, CAMERAS, FPS, IMAGE_SHAPE, STATE_NAMES, TASK, settled_prefix_stop

REPO_ID = "local/xarm7-act"


def export_dataset(output, episodes, *, lead, pilot, trim_settled_tail=False):
    if len({episode.root.resolve() for episode in episodes}) != len(episodes):
        raise ValueError("Each raw episode may appear only once.")
    if any(not ep.manifest["success"] or ep.manifest["details"].get("action_kind", "ik") != "ik" for ep in episodes):
        raise ValueError("Export requires successful demonstrations, with successful IK for simulation.")
    sources = {source: [ep for ep in episodes if ep.manifest["source"] == source] for source in ("sim", "real")}
    if not pilot and any(len(group) != 8 for group in sources.values()):
        raise ValueError("Mixed training requires eight successful episodes from each source.")
    if not pilot and any(ep.manifest["details"].get("camera_calibration") != ACT_CAMERA_CALIBRATION for ep in sources["sim"]):
        raise ValueError("Record the mixed training demonstrations with the current ACT camera calibration.")
    if trim_settled_tail and (not pilot or sources["real"]):
        raise ValueError("Measured settled-tail trimming is available for simulation-only pilots.")
    stops = {
        ep.root: settled_prefix_stop(ep.samples["released"], ep.samples["lifted"])
        for ep in episodes
    } if trim_settled_tail else {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    splits = {"train": episodes} if pilot else {
        "train": [ep for group in sources.values() for ep in group[:-1]],
        "validation": [group[-1] for group in sources.values()],
    }
    report = {
        name: _export_split(output / name, group, lead, [stops.get(ep.root) for ep in group])
        for name, group in splits.items()
    }
    manifest = {"pilot": pilot, "lead": lead, "splits": report}
    (output / "act-dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _export_split(root, episodes, lead, stops):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    vector = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)}
    camera = {"dtype": "video", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
    features = {"observation.state": vector, "action": vector}
    features.update({f"observation.images.{key}": camera for key in CAMERAS})
    writer = LeRobotDataset.create(
        REPO_ID, FPS, features, root=root, robot_type="xarm7", video_backend="pyav", encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, g=30),
    )
    for episode, stop in zip(episodes, stops, strict=True):
        states, targets = episode.aligned(lead, stop=stop)
        for row, (state, target) in enumerate(zip(states, targets, strict=True)):
            frame = {"task": TASK, "observation.state": state.astype(np.float32), "action": target.astype(np.float32)}
            frame.update({f"observation.images.{key}": image for key, image in episode.images(row).items()})
            writer.add_frame(frame)
        writer.save_episode(parallel_encoding=False)
    writer.finalize()
    return audit_split(root, episodes, lead, stops)


def audit_split(root, episodes, lead, stops=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    stops = [None] * len(episodes) if stops is None else stops
    offsets = [0]
    for episode, stop in zip(episodes, stops, strict=True):
        offsets.append(offsets[-1] + len(episode.aligned(lead, stop=stop)[0]))
    dataset = LeRobotDataset(REPO_ID, root=root, video_backend="pyav", return_uint8=True)
    if len(dataset) != offsets[-1] or dataset.num_episodes != len(episodes):
        raise ValueError("Reloaded dataset has an incorrect frame or episode count.")
    audit = []
    for ep_index, (episode, stop) in enumerate(zip(episodes, stops, strict=True)):
        record = episode.audit(lead, stop=stop)
        states, targets = episode.aligned(lead, stop=stop)
        sample_indices = {0, len(states) - 1, *(s["observation"] for s in record["checkpoints"])}
        image_errors = []
        for index in sorted(sample_indices):
            row = dataset[offsets[ep_index] + index]
            if int(row["episode_index"]) != ep_index or abs(float(row["timestamp"]) - index / FPS) > 1e-5:
                raise ValueError("Exported sample has the wrong episode or timestamp.")
            np.testing.assert_allclose(row["observation.state"], states[index], atol=1e-6, rtol=0)
            np.testing.assert_allclose(row["action"], targets[index], atol=1e-6, rtol=0)
            originals = episode.images(index)
            for key in CAMERAS:
                decoded = row[f"observation.images.{key}"].permute(1, 2, 0).numpy()
                mae = np.abs(decoded.astype(np.float32) - originals[key]).mean()
                if mae > 12:
                    raise ValueError(f"Decoded {key} differs from its raw frame (MAE {mae:.2f}).")
                image_errors.append(float(mae))
        audit.append({"episode": str(episode.root.resolve()), "dataset_episode": ep_index,
                      "max_decoded_rgb_mae": max(image_errors), **record})
    return audit


def train(dataset, output, *, smoke, steps, batch_size):
    info = json.loads((Path(dataset) / "act-dataset.json").read_text(encoding="utf-8"))
    if info["pilot"] and not smoke:
        raise ValueError("A pilot dataset can only be used for an ACT smoke test.")
    if steps < 1 or batch_size < 1:
        raise ValueError("Training steps and batch size must be positive.")
    command = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={REPO_ID}", f"--dataset.root={Path(dataset) / 'train'}",
        "--dataset.video_backend=pyav", "--dataset.use_imagenet_stats=false", "--policy.type=act",
        "--policy.device=cuda", "--policy.push_to_hub=false", "--policy.chunk_size=100",
        "--policy.n_action_steps=100", "--wandb.enable=false", "--seed=42", "--num_workers=0",
        f"--batch_size={batch_size}", f"--steps={steps}", f"--save_freq={steps}", f"--output_dir={output}",
    ]
    if smoke:
        command.append("--policy.pretrained_backbone_weights=null")
    subprocess.run(command, check=True)


def score_episodes(checkpoint, episodes, lead, stride, stops=None):
    from xarm_twin.act_runtime import REPLAN_STEPS, Policy

    if stride < 1:
        raise ValueError("Scoring stride must be positive.")
    stops = [None] * len(episodes) if stops is None else stops
    policy = Policy(checkpoint, "cuda")
    results = defaultdict(list)
    for episode, stop in zip(episodes, stops, strict=True):
        states, target = episode.aligned(lead, stop=stop)
        for index in range(0, len(target) - REPLAN_STEPS + 1, stride):
            predicted = policy.predict(states[index], episode.images(index))
            truth = target[index:index + REPLAN_STEPS]
            hold = np.broadcast_to(states[index], truth.shape)
            for offset, (act_error, hold_error) in enumerate(zip(abs(predicted - truth), abs(hold - truth), strict=True)):
                phase = str(episode.samples["phase"][index + offset + 1])
                results[(episode.manifest["source"], phase)].append(
                    (act_error[:7].mean(), hold_error[:7].mean(), act_error[7], hold_error[7])
                )
    if not results:
        raise ValueError("No complete ten-action windows in the evaluation episodes.")
    return [{"source": source, "phase": phase, "targets": len(errors),
             **dict(zip(("act_joint_mae_rad", "hold_joint_mae_rad", "act_gripper_mae", "hold_gripper_mae"),
                        np.asarray(errors, dtype=float).mean(0).tolist(), strict=True))}
            for (source, phase), errors in sorted(results.items())]
