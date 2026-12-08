"""Drop-in binary stdin/stdout policy worker for eval_sim_gates_v2.py using an ACT+RL residual checkpoint (.pt).

Speaks the exact same protocol as outputs/act/cotrain-gate-01/policy_worker_gate.py:
  - int32 step (< 0 resets; >= 0 reads 8x float32 state + 2x 480x640x3 uint8 RGB)
  - writes REPLAN x 8 float32 actions (10 x 8 x 4 = 320 bytes).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RL_DIR))

from xarm_twin.act_data import CAMERAS, IMAGE_SHAPE
from act_rl_policy import REPLAN, apply_residual_to_chunk, load_rl_actor

IMG_BYTES = int(np.prod(IMAGE_SHAPE))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--masked-jaw", action="store_true")
    ap.add_argument("--domain-flag", type=float, default=None)
    args = ap.parse_args()

    import torch

    extractor, actor, _ = load_rl_actor(args.checkpoint, device="cuda")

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
        imgs = {}
        for cam in CAMERAS:
            ibuf = stdin.read(IMG_BYTES)
            if len(ibuf) != IMG_BYTES:
                return
            imgs[cam] = np.frombuffer(ibuf, dtype=np.uint8).reshape(IMAGE_SHAPE).copy()

        with torch.inference_mode():
            a_bc, feat = extractor.forward_numpy(state, imgs["top_cam"], imgs["gripper_cam"])
            res16, _, _ = actor.act(feat, deterministic=True)
            chunk = apply_residual_to_chunk(a_bc, res16, REPLAN)[0].cpu().numpy().astype("<f4")
        stdout.write(chunk.tobytes())
        stdout.flush()


if __name__ == "__main__":
    main()
