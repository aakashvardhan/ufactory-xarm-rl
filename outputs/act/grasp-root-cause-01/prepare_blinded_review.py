"""Build a randomized blinded frame-review packet (no branch labels, no tick numbers, no trace overlays)
from raw Isaac RGB8 .npy frames for independent visual verification of geometric cube entry."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(2026120499)
    # Sample key frames across positive_control, unchanged, rescue_real_rgb (s42), reverse_inject (s42)
    # spanning before entry, at/after entry, and non-entry trajectories.
    candidates = [
        ("branches-s42", "positive_control", 1170),
        ("branches-s42", "positive_control", 1230),
        ("branches-s42", "positive_control", 1260),
        ("branches-s42", "positive_control", 1320),
        ("branches-s42", "positive_control", 1380),
        ("branches-s42", "rescue_real_rgb", 1170),
        ("branches-s42", "rescue_real_rgb", 1230),
        ("branches-s42", "rescue_real_rgb", 1260),
        ("branches-s42", "rescue_real_rgb", 1350),
        ("branches-s42", "unchanged", 60),
        ("branches-s42", "unchanged", 1350),
        ("branches-s42", "reverse_inject", 1320),
    ]
    order = rng.permutation(len(candidates))
    blind_dir = OUT / "blinded_review"
    blind_dir.mkdir(parents=True, exist_ok=True)
    key = []

    for idx, ci in enumerate(order):
        sdir, bname, tick = candidates[int(ci)]
        fdir = OUT / sdir / bname / "frames"
        top = np.load(fdir / f"tick_{tick:04d}_top.npy")
        wri = np.load(fdir / f"tick_{tick:04d}_wrist.npy")
        tr = np.load(OUT / sdir / bname / "trace.npy")
        between = bool(tr[tick, 5] > 0.5)
        blind_id = f"BLIND-{idx + 1:02d}"
        # Side-by-side raw RGB8 composite (overhead left, wrist right), zero text/labels
        combo = np.concatenate([top, wri], axis=1)
        Image.fromarray(combo).save(blind_dir / f"{blind_id}.png")
        key.append({
            "blind_id": blind_id,
            "seed_dir": sdir,
            "branch": bname,
            "tick": tick,
            "trace_between_fingers": between,
            "tcp_z_mm": round(float(tr[tick, 13] * 1000.0), 1),
            "cube_dist_mm": round(float(np.linalg.norm(tr[tick, 11:14] - tr[tick, 8:11]) * 1000.0), 1),
        })

    (blind_dir / "blinded_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(key)} blinded review PNGs to {blind_dir} (key hidden in blinded_key.json)")


if __name__ == "__main__":
    main()
