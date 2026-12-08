"""Review the calibrated ACT rollout and compare it with the earlier run."""

import hashlib
import json
from pathlib import Path
import sys

import av
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from xarm_twin.act_data import RawEpisode
from xarm_twin.act_evidence import evidence


def main():
    run = OUT / "isaac-act-105s"
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for path, expected in manifest["sha256"].items():
        resolved = ROOT / path
        if hashlib.sha256(resolved.read_bytes()).hexdigest() != expected:
            raise ValueError(f"A run input changed since launch: {resolved}")
    episode = RawEpisode(run / "policy")
    review = OUT / "isaac-act-105s-review"
    evidence(episode, review)
    with av.open(str(review / "synchronized.mp4")) as stream:
        frames = sum(1 for _ in stream.decode(video=0))
    if frames != episode.count:
        raise ValueError("The replay video is missing frames.")

    samples = episode.samples
    cubes = samples["cube_pos_m"]
    scene = json.loads(Path(manifest["scene"]).read_text(encoding="utf-8"))
    np.testing.assert_allclose(cubes[0], scene["placements"]["cube"], atol=0.001, rtol=0)
    np.testing.assert_allclose(samples["state"][0, :7], np.deg2rad(manifest["start_joints_deg"]), atol=1e-5, rtol=0)
    closure = samples["state"][:, 7]
    closing = np.flatnonzero(closure > 0.10)
    baseline_path = OUT.parent / "qualification-live-isaac-01/isaac-105s-review/summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    summary = {"simulated_seconds": float(samples["time"][-1]), "decoded_frames": frames,
               "success": episode.manifest["success"], "lifted": bool(samples["lifted"].any()),
               "released": bool(samples["released"].any()), "settled": episode.manifest["details"]["settled"],
               "early_termination": episode.manifest["details"]["early_termination"],
               "max_cube_rise_mm": float(1000 * (cubes[:, 2].max() - cubes[0, 2])),
               "max_cube_displacement_mm": float(1000 * np.linalg.norm(cubes - cubes[0], axis=1).max()),
               "first_jaw_closure_above_10pct_s": float(samples["time"][closing[0]]) if closing.size else None,
               "peak_jaw_closure": float(closure.max()),
               "baseline_first_jaw_closure_above_10pct_s": baseline["first_sim_jaw_closure_above_10pct_s"],
               "baseline_peak_jaw_closure": baseline["max_sim_jaw_closure_fraction"],
               "baseline_lifted": baseline["lifted"], "baseline_summary": str(baseline_path),
               "run_manifest": str(run / "run.json")}
    with (review / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
