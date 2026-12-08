"""Offline ACT fit and held-out replay on the saved ten-recording pilot."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PILOT = OUT.parent / "qualification-e2e-01"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_DATASETS_CACHE"] = str(Path(gettempdir()) / "xhf")
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import RawEpisode
from xarm_twin.act_lerobot import REPO_ID
from xarm_twin.act_runtime import Policy, REPLAN_STEPS

TRAIN_IDS = list(range(8))
TEST_IDS = [8, 9]
STEPS = 1000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare():
    from lerobot.datasets.dataset_tools import split_dataset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    source = LeRobotDataset(REPO_ID, root=PILOT / "dataset/train", video_backend="pyav")
    assert source.num_episodes == 10
    train = split_dataset(source, {"train": TRAIN_IDS}, output_dir=OUT / "dataset")["train"]
    assert train.num_episodes == len(TRAIN_IDS)
    for feature in ("observation.state", "action"):
        np.testing.assert_array_equal(train.meta.stats[feature]["count"], [len(train)])
    return {"repo_id": train.repo_id, "root": str(train.root), "frames": len(train)}


def train(dataset):
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
               f"--dataset.repo_id={dataset['repo_id']}", f"--dataset.root={dataset['root']}",
               "--dataset.video_backend=pyav", "--dataset.use_imagenet_stats=false", "--policy.type=act",
               "--policy.device=cuda", "--policy.push_to_hub=false", "--policy.chunk_size=100",
               "--policy.n_action_steps=100", "--wandb.enable=false", "--seed=42", "--num_workers=0",
               "--policy.pretrained_backbone_weights=null", f"--steps={STEPS}", "--save_freq=500",
               "--log_freq=100", "--batch_size=2", f"--output_dir={OUT / 'fit'}"]
    with (OUT / "train.log").open("x", encoding="utf-8") as log:
        print(subprocess.list2cmdline(command), file=log, flush=True)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def errors(prediction, hold, truth):
    model, baseline = abs(prediction - truth), abs(hold - truth)
    return np.column_stack((model[:, :7].mean(axis=1), baseline[:, :7].mean(axis=1),
                            model[:, 7], baseline[:, 7]))


def report_rows(values, groups):
    names = ("act_joint_mae_rad", "hold_joint_mae_rad", "act_gripper_mae", "hold_gripper_mae")
    return {name: {"targets": int(mask.sum()), **dict(zip(names, values[mask].mean(axis=0).tolist(), strict=True))}
            for name, mask in groups.items() if mask.any()}


def evaluate(checkpoint, episode):
    state, actions = episode.aligned(1)
    values = []
    arm_moving = []
    jaw_moving = []
    for index in range(0, len(actions) - REPLAN_STEPS + 1, REPLAN_STEPS):
        truth = actions[index:index + REPLAN_STEPS]
        hold = state[index]
        prediction = checkpoint.predict(hold, episode.images(index))
        values.append(errors(prediction, hold, truth))
        delta = abs(truth - hold)
        arm_moving.extend(delta[:, :7].max(axis=1) >= np.deg2rad(0.25))
        jaw_moving.extend(delta[:, 7] >= 0.02)
    values = np.concatenate(values)
    arm_moving, jaw_moving = np.array(arm_moving), np.array(jaw_moving)
    return report_rows(values, {"all": np.ones(len(values), dtype=bool), "arm_moving": arm_moving,
                               "arm_near_stationary": ~arm_moving, "estimated_jaw_moving": jaw_moving})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Score the saved checkpoints and print the results.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    inputs = read_json(PILOT / "inputs.json")
    assert [inputs[index]["source_trial"] for index in TEST_IDS] == ["qualification-009", "qualification-010"]
    if not args.evaluate:
        dataset = prepare()
        write_json(OUT / "split.json", {"dataset": dataset, "training_indices": TRAIN_IDS,
                                        "heldout_indices": TEST_IDS, "training": [inputs[i] for i in TRAIN_IDS],
                                        "heldout": [inputs[i] for i in TEST_IDS]})
        print(f"Training on {dataset['frames']} frames from eight recordings", flush=True)
        train(dataset)
    scores = {}
    for step in (500, STEPS):
        print(f"Scoring the {step}-step checkpoint", flush=True)
        policy = Policy(OUT / f"fit/checkpoints/{step:06d}/pretrained_model", "cuda")
        scores[str(step)] = {inputs[i]["source_trial"]: evaluate(policy, RawEpisode(inputs[i]["episode"]))
                             for i in TEST_IDS}
        del policy
    if args.evaluate:
        print("\nJoint error during motion (degrees, lower is better)")
        for step, results in scores.items():
            print(f"\n{step}-step checkpoint:")
            for trial, groups in results.items():
                moving = groups["arm_moving"]
                act = np.rad2deg(moving["act_joint_mae_rad"])
                hold = np.rad2deg(moving["hold_joint_mae_rad"])
                print(f"  {trial}: ACT {act:.2f}, hold position {hold:.2f} ({moving['targets']} moving targets)")
        return
    write_json(OUT / "evaluation.json", {"stride": REPLAN_STEPS, "actions_per_observation": REPLAN_STEPS,
                                          "arm_motion_threshold_deg": 0.25, "estimated_jaw_threshold": 0.02,
                                          "scope": "Recorded inputs, no actuation. Fixed setup and estimated held-out jaw labels.",
                                          "checkpoints": scores})


if __name__ == "__main__":
    main()
