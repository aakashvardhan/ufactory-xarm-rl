"""Run one offline ACT pipeline check using the saved qualification evidence."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from xarm_twin.controller_report import load_recording

BASE = ROOT / "outputs/mvp-friday/20261202-200941"
OUT = Path(__file__).resolve().parent
PILOT = ROOT / "outputs/act/studio-jaw-pilot-01"
CALIBRATION = ROOT / "outputs/act/studio-jaw-calibration-01"
SOURCE = ("estimated jaw: measured pilot trace transferred between matching Blockly "
          "arm-motion boundaries; offline pipeline check only")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def timing(path):
    r = load_recording(path)
    t, state = r["t_sample_unix_s"], r["state"]
    starts = np.flatnonzero((state[:-1] != 1) & (state[1:] == 1)) + 1
    stops = np.flatnonzero((state[:-1] == 1) & (state[1:] == 2)) + 1
    if len(starts) != 8 or len(stops) != 8 or not np.all(starts < stops):
        raise ValueError(f"Expected eight completed motion segments in {path}")
    tcp = np.column_stack((r["tcp"][:, :3], np.rad2deg(r["tcp"][:, 3:])))
    return np.column_stack((t[starts], t[stops])).ravel(), tcp[stops]


def run(label, *args):
    log = OUT / f"{label}.log"
    with log.open("x", encoding="utf-8") as f:
        print(f"Running {label}", flush=True)
        command = [sys.executable, str(ROOT / "scripts/act_pipeline.py"), *map(str, args)]
        f.write(subprocess.list2cmdline(command) + "\n")
        f.flush()
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f"Finished {label}", flush=True)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_CACHE"] = str(Path(gettempdir()) / "xhf")
    qualification = read_json(BASE / "qualification-result.json")
    records = [r for r in qualification["attempts_in_order"] if r["outcome"] == "success"]
    if len(records) != 9:
        raise ValueError("Expected nine complete qualification recordings.")
    endpoints = read_json(CALIBRATION / "jaw-endpoints.json")
    alignment = read_json(CALIBRATION / "camera-report-timing.json")
    if not alignment["passed"]:
        raise ValueError("Camera timing calibration must pass.")
    source_t, source_tcp = timing(PILOT / "controller-report")
    with (PILOT / "jaw-ingest-window.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jaw_t = np.array([float(r["time_unix_s"]) for r in rows])
    jaw = np.array([float(r["gripper_position"]) for r in rows])
    valid = (jaw_t >= source_t[0] - .8) & (jaw_t <= source_t[-1] + 4.1)
    jaw_t, jaw = jaw_t[valid], jaw[valid]
    source_knots = np.r_[source_t[0] - 1, source_t, source_t[-1] + 4.2]
    episodes = [PILOT / "episode"]
    inputs = [{"episode": str(episodes[0]), "gripper": "measured"}]
    for i, record in enumerate(records, start=2):
        trial = BASE / record["id"]
        observed = read_json(trial / "start-observation.json")
        if (observed["program_sha256"], observed["settings_sha256"]) != (
            qualification["program_sha256"], qualification["settings_sha256"]
        ):
            raise ValueError(f"Different program or settings in {trial}")
        report = trial / observed.get("controller_recording", "controller-report")
        cameras = trial / observed.get("camera_recording", "cameras")
        target_t, target_tcp = timing(report)
        np.testing.assert_allclose(target_tcp, source_tcp, atol=.2, rtol=0)
        target_knots = np.r_[target_t[0]-1, target_t, target_t[-1]+4.2]
        mapped = np.interp(jaw_t, source_knots, target_knots)
        if not np.all(np.diff(mapped) > 0):
            raise ValueError(f"Transferred jaw time is non-monotonic for {trial}")
        track = OUT / f"jaw-estimate-{i:02d}.csv"
        with track.open("x", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_unix_s", "gripper_position"])
            w.writerows(zip(mapped, jaw, strict=True))
        ep = OUT / f"episode-{i:02d}"
        run(f"ingest-{i:02d}", "ingest-report", report, cameras, track, ep,
            "--camera-minus-report-s", alignment["camera_minus_report_s"],
            "--open-position", endpoints["open_position"],
            "--closed-position", endpoints["closed_position"],
            "--jaw-source", SOURCE, "--verified-success")
        episodes.append(ep)
        inputs.append({"episode": str(ep), "source_trial": record["id"], "gripper": SOURCE,
                       "source_jaw_track": str(PILOT / "jaw-ingest-window.csv"),
                       "source_time_knots": source_knots.tolist(), "target_time_knots": target_knots.tolist()})
    (OUT / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    run("export", "export", OUT / "dataset", *episodes, "--pilot", "--lead", 1)
    run("dataset-audit", "audit-dataset", OUT / "dataset", "--report", OUT / "dataset-audit.json")
    run("train", "train", OUT / "dataset", OUT / "smoke", "--smoke", "--steps", 20, "--batch-size", 2)
    run("inference", "evaluate-heldout", OUT / "smoke/checkpoints/last/pretrained_model",
        OUT / "dataset", "--smoke", "--stride", 360, "--report", OUT / "inference.json")
    dataset_report = read_json(OUT / "dataset-audit.json")
    result = read_json(OUT / "inference.json")
    if len(dataset_report["train"]) != 10 or not result["results"]:
        raise ValueError("The pilot did not complete all ten recorded inputs.")
    summary = {"status": "offline_e2e_passed", "episodes": 10, "measured_gripper_episodes": 1,
               "estimated_gripper_episodes": 9, "excluded_original_attempts": ["qualification-001"],
               "exported_rows": sum(r["exportable_frames"] for r in dataset_report["train"]),
               "training_steps": 20, "inference": result, "physical_policy_tested": False}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
