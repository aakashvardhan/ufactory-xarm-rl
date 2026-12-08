"""Minimal stdin/stdout binary ACT policy worker for Isaac Lab closed-loop gates.

Supports:
  - 8-dim state (q1..q7, jaw) OR 9-dim state (q1..q7, jaw, domain_flag)
  - --masked-jaw (zeroes normalized jaw at index 7, preserving domain_flag at index 8)
  - Protocol:
      int32 step (< 0 resets chunk history; >= 0 runs inference on 8x float32 state + 2x 480x640x3 uint8 RGB)
      returns REPLAN x 8 float32 actions (10 x 8 x 4 = 320 bytes).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import CAMERAS, IMAGE_SHAPE

REPLAN = 10
IMG_BYTES = int(np.prod(IMAGE_SHAPE))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--masked-jaw", action="store_true")
    ap.add_argument("--domain-flag", type=float, default=None,
                    help="If set (e.g. 0.0 for sim), append this scalar to the 8-dim state -> 9-dim.")
    args = ap.parse_args()

    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt = str(args.checkpoint.resolve(strict=True))
    config = ACTPolicy.config_class.from_pretrained(ckpt)
    config.pretrained_backbone_weights = None
    model = ACTPolicy.from_pretrained(ckpt, config=config).to("cuda").eval()
    pre, post = make_pre_post_processors(
        config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}}
    )

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        hdr = stdin.read(4)
        if not hdr or len(hdr) < 4:
            break
        step = int.from_bytes(hdr, "little", signed=True)
        if step < 0:
            continue
        s_buf = stdin.read(8 * 4)
        if len(s_buf) != 8 * 4:
            break
        state = np.frombuffer(s_buf, dtype="<f4").copy()
        if args.domain_flag is not None:
            state = np.concatenate([state, np.array([args.domain_flag], dtype="<f4")])
        batch = {"observation.state": torch.as_tensor(state[None, :], dtype=torch.float32)}
        for cam in CAMERAS:
            ibuf = stdin.read(IMG_BYTES)
            if len(ibuf) != IMG_BYTES:
                return
            arr = np.frombuffer(ibuf, dtype=np.uint8).reshape(IMAGE_SHAPE).copy()
            batch[f"observation.images.{cam}"] = (
                torch.from_numpy(arr[None, ...]).permute(0, 3, 1, 2).float() / 255.0
            )
        with torch.inference_mode():
            pp = pre(batch)
            if args.masked_jaw:
                pp = dict(pp)
                st = pp["observation.state"].clone()
                st[..., 7] = 0.0
                pp["observation.state"] = st
            out = post(model.predict_action_chunk(pp))[0, :REPLAN].cpu().numpy().astype("<f4")
        stdout.write(out.tobytes())
        stdout.flush()


if __name__ == "__main__":
    main()
