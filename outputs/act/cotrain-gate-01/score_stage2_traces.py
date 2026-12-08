"""Offline reproduction script: score all Stage 2 raw trace.npy files via independent_scorer.py."""
import json
import sys
from pathlib import Path

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parents[2]
sys.path.insert(0, str(ROOT / "outputs/act/grasp-root-cause-01"))
from independent_scorer import score_raw_trace

POSES = [
    (0.0, 0.0, 0),
    (+3.5, 0.0, 0),
    (-3.5, 0.0, 0),
    (0.0, +3.5, 0),
    (0.0, -3.5, 0),
    (+4.0, +3.0, +20),
    (-4.0, -3.0, -20),
    (+3.0, -4.0, -25),
    (-3.0, +4.0, +25),
    (+4.5, -2.0, +15),
]


def main():
    trace_root = GATE_DIR / "sim_gate_traces"
    out = {}
    for mdir in sorted(trace_root.iterdir()):
        if not mdir.is_dir():
            continue
        print(f"\n=== {mdir.name} ===")
        trials = []
        for i, tp in enumerate(sorted(mdir.glob("*.npy"))):
            sc = score_raw_trace(tp)
            dx, dy, dyaw = POSES[i]
            sc["pose_cm_deg"] = [dx, dy, dyaw]
            trials.append(sc)
            print(
                f"  pose {i:02d} ({dx:+4.1f},{dy:+4.1f} cm, {dyaw:+3d} deg): "
                f"min_d={sc['min_tcp_to_cube_mm']:5.1f}mm  maxZ={sc['max_cube_z_mm']:5.1f}mm  "
                f"entry={str(sc['geometric_entry_tick']):4s}  cmd={str(sc['first_close_request_tick']):3s}  "
                f"F={str(sc['first_finger_force_tick']):4s}  lift={str(sc['first_lift_20mm_tick']):4s}  "
                f"settled={sc['settled_1s_in_bowl']}"
            )
        out[mdir.name] = {
            "n_poses": len(trials),
            "settled": sum(1 for t in trials if t["settled_1s_in_bowl"]),
            "close_follows_entry": sum(1 for t in trials if t["close_follows_entry"]),
            "force_before_lift": sum(1 for t in trials if t["force_before_lift"]),
            "full_gate_pass": sum(1 for t in trials if t["proposed_grasp_timing_gate_pass"] and t["settled_1s_in_bowl"]),
            "trials": trials,
        }
    (GATE_DIR / "stage2_trace_scores.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
