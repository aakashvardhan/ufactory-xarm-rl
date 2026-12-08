"""Which input moves the 1000-step ACT prediction? Matched arm states, image source varied. Offline, no hardware.

State is always the REAL pilot state at the tick (measured joints + measured jaw). Image banks:
  real  : original RealSense RGB8 frames of the pilot
  A     : Isaac replay of the pilot, repo's fixed scene (cube at the 2026-11-12 scan spot) -> original geometry
  B     : same replay, cube moved to the demonstrated grasp location (counterfactual)   -> corrected geometry
A vs B : geometry varied, materials fixed (both synthetic). B vs real : materials varied, geometry ~fixed.
Single-view swaps (real top + B wrist, B top + real wrist) localise the larger difference.

  .venv/Scripts/python.exe attribute.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
sys.path.insert(0, str(REPO))
os.environ["HF_HUB_OFFLINE"] = "1"
from xarm_twin.act_data import RawEpisode  # noqa: E402
from xarm_twin.act_runtime import Policy, REPLAN_STEPS  # noqa: E402

ACT = REPO / "outputs/act"
CHECKPOINT = Path(sys.argv[1]) if len(sys.argv) > 1 else ACT / "qualification-heldout-01/fit/checkpoints/001000/pretrained_model"
RESULT = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "attribution.json"
TICKS = {"start": 1, "dwell_1s": 30, "excursion_10s": 300, "return_30s": 900, "approach_40s": 1200,
         "pregrasp_46.3s": 1390, "closing_47s": 1410, "closed_49s": 1470, "pre_lift_52s": 1560, "lift_56s": 1680}


def main():
    real = RawEpisode(ACT / "studio-jaw-pilot-01/episode")
    banks = {"real": real, "A": RawEpisode(OUT / "A-fixed-scene/replay"), "B": RawEpisode(OUT / "B-cube-at-grasp/replay")}
    model = Policy(CHECKPOINT, "cuda")
    s = real.samples["state"]
    rows = []
    for name, i in TICKS.items():
        future = s[i + 1:i + 1 + REPLAN_STEPS]
        img = {k: b.images(i) for k, b in banks.items()}
        combos = {"real": img["real"], "A": img["A"], "B": img["B"],
                  "real_top+B_wrist": {"top_cam": img["real"]["top_cam"], "gripper_cam": img["B"]["gripper_cam"]},
                  "B_top+real_wrist": {"top_cam": img["B"]["top_cam"], "gripper_cam": img["real"]["gripper_cam"]}}
        row = {"tick": name, "frame": i, "real_jaw": float(s[i, 7]),
               "label_jaw_mean": float(future[:, 7].mean()),
               "replay_joint_err_deg": {k: float(np.degrees(np.abs(banks[k].samples["state"][i, :7] - s[i, :7])).max())
                                        for k in ("A", "B")},
               "hold_joint_mae_deg": float(np.degrees(np.abs(future[:, :7] - s[i, :7])).mean())}
        for label, images in combos.items():
            chunk = model.predict(s[i], images)
            row[label] = {"jaw_mean": float(chunk[:, 7].mean()),
                          "joint_mae_deg": float(np.degrees(np.abs(chunk[:, :7] - future[:, :7])).mean()),
                          "step_deg": float(np.degrees(np.abs(chunk[-1, :7] - s[i, :7])).max())}
        # state-only sensitivity: same real images, jaw input forced open / forced to 0.41
        for jaw in (0.0, 0.41):
            st = s[i].copy(); st[7] = jaw
            chunk = model.predict(st, img["real"])
            row[f"real_jaw_in={jaw}"] = {"jaw_mean": float(chunk[:, 7].mean()),
                                         "joint_mae_deg": float(np.degrees(np.abs(chunk[:, :7] - future[:, :7])).mean())}
        rows.append(row)
        print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()})
                          for k, v in row.items()}), flush=True)
    RESULT.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
