"""Run ACT in the pinned LeRobot environment while Isaac Lab uses its own Python."""

import os
from pathlib import Path
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np

from xarm_twin.act_data import CAMERAS, IMAGE_SHAPE, STATE_NAMES, TASK, check_image

REPLAN_STEPS = 10
STATE_BYTES = len(STATE_NAMES) * np.dtype(np.float32).itemsize
IMAGE_BYTES = int(np.prod(IMAGE_SHAPE))


class Policy:
    def __init__(self, checkpoint, device):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        checkpoint = str(Path(checkpoint).resolve(strict=True))
        self.device = torch.device(device)
        # The backbone is already in the checkpoint. Loading should not download ImageNet weights.
        config = ACTPolicy.config_class.from_pretrained(checkpoint)
        config.pretrained_backbone_weights = None
        self.model = ACTPolicy.from_pretrained(checkpoint, config=config).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": device}}
        )

    def predict(self, state, images):
        import torch
        from lerobot.policies.utils import prepare_observation_for_inference

        observation = {"observation.state": np.asarray(state, dtype=np.float32).copy()}
        for key, image in images.items():
            observation[f"observation.images.{key}"] = image.copy()
        batch = prepare_observation_for_inference(observation, self.device, TASK, "xarm7")
        with torch.inference_mode():
            actions = self.model.predict_action_chunk(self.pre(batch))[:, :REPLAN_STEPS]
            chunk = self.post(actions)[0].cpu().numpy()
        if chunk.shape != (REPLAN_STEPS, len(STATE_NAMES)) or not np.isfinite(chunk).all():
            raise ValueError("ACT returned a malformed action chunk.")
        return chunk.astype(np.float32)


class PolicyClient:
    """Fixed-size binary pipes carrying one observation and one ten-action chunk."""

    def __init__(self, python, root, checkpoint):
        self.command = [str(Path(python).resolve(strict=True)), "-m", __name__, str(Path(checkpoint).resolve(strict=True))]
        self.root = root

    def __enter__(self):
        env = dict(os.environ)
        env.pop("PYTHONHOME", None)
        env["PYTHONUNBUFFERED"] = "1"
        self.worker = subprocess.Popen(
            self.command, cwd=self.root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        return self

    def predict(self, state, images):
        for camera in CAMERAS:
            check_image(images[camera])
        self.worker.stdin.write(np.asarray(state, dtype=np.float32).tobytes())
        for camera in CAMERAS:
            self.worker.stdin.write(images[camera].tobytes())
        self.worker.stdin.flush()
        result = self.worker.stdout.read(STATE_BYTES * REPLAN_STEPS)
        if len(result) != STATE_BYTES * REPLAN_STEPS:
            raise RuntimeError("ACT inference exited without a complete action chunk.")
        return np.frombuffer(result, np.float32).reshape(REPLAN_STEPS, len(STATE_NAMES))

    def __exit__(self, *exc):
        self.worker.stdin.close()
        self.worker.stdout.close()
        try:
            self.worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()


def worker(checkpoint):
    output = sys.stdout.buffer
    source = sys.stdin.buffer
    with redirect_stdout(sys.stderr):
        policy = Policy(checkpoint, "cuda")
        while state := source.read(STATE_BYTES):
            if len(state) != STATE_BYTES:
                raise ValueError("Truncated ACT state input.")
            images = {}
            for key in CAMERAS:
                image = source.read(IMAGE_BYTES)
                if len(image) != IMAGE_BYTES:
                    raise ValueError("Truncated ACT image input.")
                images[key] = np.frombuffer(image, dtype=np.uint8).reshape(IMAGE_SHAPE)
            chunk = policy.predict(np.frombuffer(state, dtype=np.float32), images)
            output.write(chunk.tobytes())
            output.flush()


if __name__ == "__main__":
    worker(sys.argv[1])
