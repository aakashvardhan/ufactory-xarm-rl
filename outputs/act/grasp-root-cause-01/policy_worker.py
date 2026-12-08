"""Subprocess ACT policy worker supporting standard inference and exact visual-residual computation."""
import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(JAW_EXP))
from evaluate import Policy, REPLAN
from raw_audit import CAMERAS, rgb, trial_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    args = ap.parse_args()

    # Pre-load pilot trial-00 camera index map for real RGB8 lookup (diagnostic rescue & reverse-injection residual)
    with np.load(JAW_EXP / "audit/trial-00.npz") as f:
        pilot_cam_rows = f["camera_rows"].copy()
    pilot_cam_dir = trial_paths(0)[2]

    def load_real_pair(step: int):
        idx = min(max(int(step), 0), len(pilot_cam_rows) - 1)
        return [
            rgb(pilot_cam_dir, view, int(pilot_cam_rows[idx, vi]))[None, ...]
            for vi, view in enumerate(CAMERAS)
        ]

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        model = Policy(args.checkpoint, masked=False)
        while code := inp.read(4):
            mode = int.from_bytes(code, "little", signed=True)
            if mode == -1:
                continue  # reset signal (stateless chunking)
            step = int.from_bytes(inp.read(4), "little", signed=True)
            state = np.frombuffer(inp.read(32), dtype="<f4").copy()
            sim_imgs = [
                np.frombuffer(inp.read(480 * 640 * 3), dtype=np.uint8).copy().reshape(1, 480, 640, 3)
                for _ in CAMERAS
            ]
            if mode == 0:
                # Unchanged: predict on live Isaac images
                chunk = model.predict(state[None, :], sim_imgs)[0, :REPLAN]
            elif mode == 1:
                # Sham: lossless uint8 copy/round-trip of live Isaac images (no visual fix)
                sham_imgs = [np.frombuffer(im.tobytes(), dtype=np.uint8).reshape(im.shape).copy() for im in sim_imgs]
                chunk = model.predict(state[None, :], sham_imgs)[0, :REPLAN]
            elif mode == 2:
                # Diagnostic rescue: substitute time-aligned native real pilot RGB8 frames
                real_imgs = load_real_pair(step)
                chunk = model.predict(state[None, :], real_imgs)[0, :REPLAN]
            elif mode == 3:
                # Exact visual-error residual: pi(x_t, S+S) - pi(x_t, R+R)
                real_imgs = load_real_pair(step)
                p_sim = model.predict(state[None, :], sim_imgs)[0, :REPLAN]
                p_real = model.predict(state[None, :], real_imgs)[0, :REPLAN]
                chunk = p_sim - p_real
            else:
                raise ValueError(f"Unknown mode: {mode}")
            out.write(chunk.astype("<f4").tobytes())
            out.flush()


if __name__ == "__main__":
    main()
