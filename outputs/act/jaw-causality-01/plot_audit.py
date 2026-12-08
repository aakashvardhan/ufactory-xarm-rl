"""Build the audit figure from the independent measured and scored records."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raw_audit import OUT, read_json


def plot(output):
    data = read_json(OUT / "audit/ambiguity.json")["scopes"]
    groups = ["all", "near close", "near release", "still", "still after retreat"]
    names = ["All observations", "Within 1 s of close", "Within 1 s of release",
             "Arm still", "Still after retreat"]
    labels = [data[group]["10"] for group in groups]
    persistence = [100 * row["hold_jaw_within_42_7_pulses"] for row in labels]
    conflict = [100 * row["near_different_jaw_delta"] / row["near_matches"] for row in labels]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(9.2, 10), layout="constrained")
    y = np.arange(len(names))
    a.barh(y - .18, persistence, height=.32, color="#226f7a", label="Hold-jaw within 42.7 pulses")
    a.barh(y + .18, conflict, height=.32, color="#b8573c", label="Matched pair disagrees by >42.7 pulses")
    a.set(yticks=y, yticklabels=names, xlim=(0, 105), xlabel="Percentage at +10 camera ticks")
    a.invert_yaxis()
    a.legend(loc="lower right", frameon=False, bbox_to_anchor=(1, 1.02), ncols=2, fontsize=9)
    for axis, number, name in [(b, 0, "Pilot encoder"), (c, 9, "Held-out 009 transferred label")]:
        reference = read_json(OUT / "reference-verified/reference.json")["trials"][str(number)]
        start, stop = reference["gripper_command_windows_s"]["close_300"]
        trace = np.loadtxt(OUT / f"baseline-s42-recorded.trial-{number:02d}.csv", delimiter=",", skiprows=1)
        t, prediction, program, label = trace.T
        axis.axvspan(0, stop - start, color="#dde9ed", label="Blockly command window")
        axis.step(t - start, 850 - 854 * program, where="post", color="#2d3743", linestyle="--", label="Blockly target")
        axis.plot(t - start, 850 - 854 * prediction, color="#b8573c", label="ACT seed 42")
        axis.step(t - start, 850 - 854 * label, where="post", color="#226f7a", label=name)
        axis.set(xlim=(-1.1, 3.1), ylim=(265, 895), ylabel="Jaw pulses",
                 title="Measured pilot" if number == 0 else "Held-out 009",
                 xlabel="Seconds from the end of Blockly descent")
        axis.legend(loc="lower left", frameon=False, ncols=2, fontsize=8)
    for axis in (a, b, c):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=.18)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=OUT / "ambiguity-and-jaw-timing.png")
    plot(parser.parse_args().output)
