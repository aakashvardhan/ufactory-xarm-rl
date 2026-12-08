"""Binary stdin/stdout policy worker supporting 2x2 factorial head-swap (arm_net x jaw_head)
and returning per-tick (a_bc_jaw, dg_jaw) alongside the 10x8 executed action chunk.

Protocol:
  - int32 step (< 0 resets; >= 0 reads 8x float32 state + 2x 480x640x3 uint8 RGB)
  - writes:
      chunk (10x8 float32 = 320 bytes)
      a_bc_jaw (10 float32 = 40 bytes)
      dg_jaw (10 float32 = 40 bytes)
    Total = 400 bytes per query.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
PILOT_DIR = ROOT / "outputs/act/rl-pilot-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PILOT_DIR))

from xarm_twin.act_data import CAMERAS, IMAGE_SHAPE
from act_rl_policy import REPLAN, apply_residual_to_chunk, expand_residual_16_to_chunk, load_rl_actor

IMG_BYTES = int(np.prod(IMAGE_SHAPE))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rl_checkpoint", type=Path)
    ap.add_argument("--arm-mode", choices=["base", "rl"], required=True)
    ap.add_argument("--jaw-mode", choices=["base", "rl"], required=True)
    args = ap.parse_args()

    import torch

    extractor, actor, _ = load_rl_actor(args.rl_checkpoint, device="cuda")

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
            res16 = res16.clone()
            if args.arm_mode == "base":
                res16[:, :7] = 0.0
                res16[:, 8:15] = 0.0
            if args.jaw_mode == "base":
                res16[:, 7] = 0.0
                res16[:, 15] = 0.0
            res_chunk = expand_residual_16_to_chunk(res16, REPLAN)
            chunk = apply_residual_to_chunk(a_bc, res16, REPLAN)[0].cpu().numpy().astype("<f4")
            a_bc_jaw = a_bc[0, :, 7].cpu().numpy().astype("<f4")
            dg_jaw = res_chunk[0, :, 7].cpu().numpy().astype("<f4")

        stdout.write(chunk.tobytes())
        stdout.write(a_bc_jaw.tobytes())
        stdout.write(dg_jaw.tobytes())
        stdout.flush()


if __name__ == "__main__":
    main()
