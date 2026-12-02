# CLAUDE.md: xArm7 ACT pick-and-place

**Start with [ACT_HANDOFF.md](ACT_HANDOFF.md).** It holds the finish line, the verified evidence and the stage-by-stage
checklist. The earlier, longer CLAUDE.md (2026-11-29) predated the ACT code and is obsolete. Do not revive its claims.
Those include "no ACT code", the Studio-websocket recorder as the joint source, and 640×360 sim cameras.

## Where things are

| Topic | File |
|---|---|
| Goal, evidence, checklist | `ACT_HANDOFF.md` |
| Current bench plan (read-only report, timing, depth, wrist calibration) | `docs/superpowers/plans/2026-11-30-bench-session-measure-first.md` |
| What happened at the bench, with every number | `outputs/act/real-reference/session-01/notes.md` (`outputs/` is git-ignored) |
| Commands and environment | `README.md` |
| ACT pipeline CLI | `scripts/act_pipeline.py` (cameras, ingest-studio, ingest-report, audit, export, train, evaluate-heldout, evidence) |

## Environment

- Tests: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`. They never start the simulator or
  touch hardware.
- Pipeline and bench scripts: `.venv\Scripts\python.exe` (LeRobot). Renders and sim: `C:\IsaacLab3\.venv\Scripts\python.exe`.
- Set `$env:PYTHONUTF8 = '1'`. For the cameras, set `$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path`.
- Quaternions are (x,y,z,w) in Isaac Lab 3 and (w,x,y,z) in USD.

## Hardware rules

- **Never command either arm without asking.** Arms are at 192.168.1.220 (the active one) and .241 (never touched). The PC
  is .50 and reaches the arm over Wi-Fi.
- The only approved connection is a **read-only** client on `.220:30003` (lab sign-off 2026-11-30). The recorder never
  sends bytes. Port 502 is the command channel and needs separate approval, even for a read query.
- The operator moves the arm by hand in Studio Manual Mode.

## State on 2026-12-02 (check the handoff and the notes for anything newer)

- Real joints come from the 30003 report at 99.4 Hz. Its packets are 135 bytes; the parser reads the first 87.
  `xarm_twin/controller_report.py` rebuilds the sample times.
- Both D435i cameras stamp frames with `global_time` at a fixed exposure. The camera image is stamped
  **−30.8 ms** relative to the report (SD 12 ms). The two-tap pass rule was never met, and the user stopped further timing takes.
- `ingest-report` turns a report, a jaw track and a camera capture into an episode (PR #1, branch `ingest-report`).
- Open decisions belong to the user. They are:
  - the **jaw source**: the report has no gripper value;
  - the **live control path** for the final trial;
  - whether sim demos stay in the dataset, which decides whether the wrist calibration (session 01, steps 3–6) is needed.

## Git

Stage files by explicit path. `outputs/` is ignored and holds the raw evidence, so never delete it. Commit only when asked.
