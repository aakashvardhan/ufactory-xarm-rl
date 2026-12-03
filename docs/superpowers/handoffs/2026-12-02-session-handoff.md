# Session handoff, 2026-12-02 (Claude Code → next agent)

Read in this order: this file, `CLAUDE.md`, `ACT_HANDOFF.md`, then
`docs/superpowers/specs/2026-12-02-act-sim-real-cotraining-design.md` (the current, **unapproved** design).
Bench evidence and every number from today: `outputs/act/real-reference/session-01/notes.md` (`outputs/` is
git-ignored; never delete it).

## Ground rules (from the user and the repo)
- **Never command either xArm without asking.** Arms: 192.168.1.220 (active), .241 (never touched). Only approved
  connection: read-only client on `.220:30003` (sends zero bytes). Port 502 = command channel, needs separate approval.
  The human operator moves the arm (Studio Manual Mode hand-guiding or Studio's own jog buttons).
- Do not press Studio "Initial Position" for recovery without the user: it drives the arm on its own path.
- Commit or push only when the user asks; stage by explicit path; commit messages end with the co-author line the
  user's tooling asks for. The user has been committing straight to `main` and pushing.
- Tests: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q` (160 pass). Pipeline/bench scripts:
  `.venv\Scripts\python.exe` with `PYTHONUTF8=1` and, for cameras, `PYTHONPATH=logs/camera_sdk`.
- The user prefers plain, short, step-by-step instructions at the bench ("dumb it down"), with exact Studio values.

## What was done today (in order)
1. **Audit.** Old `CLAUDE.md` was obsolete; `ACT_HANDOFF.md` is the real plan. Real joints come from the controller's
   30003 report at ~99.4 Hz (135-byte packets; parser reads the first 87). Camera stamps `global_time`, fixed exposure;
   pooled camera-minus-report delay −30.8 ms (session-01 timing takes).
2. **`ingest-report`** (`xarm_twin/act_report.py`, `scripts/act_pipeline.py ingest-report`, tests
   `tests/test_act_report.py`): report + jaw track CSV + camera capture → raw episode. Merged via PR #1 (`b540910`).
3. **`CLAUDE.md` rewritten** to point at the handoff (`e9a9565`).
4. **Bench session 01, Step 3 (depth & clearance)**, see notes:
   - Tape readings were unreliable; user decided: **reference = controller TCP z** (no tape).
   - Wrist D435i depth slope 0.953 → **on-chip calibration written** (`scripts/diagnostics/onchip_calibration.py`,
     commit `7d7c174`; backup table `session-01/onchip-01/backup.bin`, restore with
     `onchip_calibration.py apply 250122074608 <backup.bin>`) → slope **0.9953, PASS**.
   - Clearance monitor: static and covered-lens PASS; descent test **FAIL** — reads ~6–7 mm high with the tool
     vertical (WARN fired at ~22 mm real), bias grows with tilt → wrist mount estimate is off.
5. **Step 4–5 (wrist table-plane calibration):** 12 views (`view-01..10`, `view-11b`, `view-12`), held-out
   `held-parked-2` (pre-grasp skipped). `fit_wrist_plane` kept the **existing** mount; checks: leave-one-out FAIL,
   bootstrap FAIL (6.7 mm / 2.0°), depth scale PASS, cube agreement not run → **promote: False**, calibration unchanged.
   Per-view plane-normal noise ≈ 0.4° makes the table-plane method unable to meet the 0.3° limits; next is ChArUco
   (`docs/superpowers/plans/2026-11-30-wrist-charuco-calibration.md`). Pixel scoring for `held-parked-2` was not run
   (needs `render_studio_pose.py` + `check_wrist_tabletop.py`).
6. **Arm events:** Studio "Stop(5)" sometimes persisted after jogging (cleared by toggling Manual Mode on);
   **C23 joint-limit error** when leaving Manual Mode with J4 at 224.9° (limit 225°), cleared in Studio. **Arm left in
   Manual Mode, Normal, at TCP ≈ (671, −137, 251), J4 ≈ 215°, in a wound-up posture (J3 ≈ −279°, J5 ≈ −241°).**
   Check joints before any automatic motion.
7. **Two ~1 h report recordings** (`report-calibration`, `report-calibration-2`) both fail `sample_times_ok`
   (short takes pass). Not investigated; matters before `ingest-report` on long real takes.
8. **cuRobo** checked: GPU motion generation, Linux-only as documented, xArm7 not bundled, its "Robot Pose
   Calibration" is a synthetic Franka demo — not useful for the current blockers.
9. **BPC paper** (arXiv 2609.30134) read; added as a training-free baseline in `ACT_HANDOFF.md` §4b (`8b34796`), then
   pointed at the authors' code `madang6/bpc` (sim adapters only, Linux Docker + CUDA, `action_ridge` retrieval
   included, **no license → do not copy its code**) (`ac99425`).
10. **ACT direction (brainstorming, design not yet approved):**
    - Earlier "failed lift" policies were trained 2 and 160 steps on one episode — untrained, not overfit.
    - User wants: keep ACT; fix the failed lift and OOD; meter **records only**; meter approach **B**;
      sim's role = **data collection + pick-and-place rehearsal before deploying to the physical arm**.
    - Literature read (3 co-training papers, see the design doc) → proposal: ~500 sim + ~20 real, joint co-training
      with tuned real share (≈ 2–15%), sim/real flag in ACT state, wider sim randomisation, compressed frames.
    - Effort estimate given: ~2 weeks calendar (≈ 2.5 days code, 4–5 overnight GPU runs, 1–2 bench days).
    - The user asked to write it up for handover **before approving**. Next step: get approval of the design's
      "My calls" list, then write an implementation plan (superpowers:writing-plans) and build.

## Open decisions for the user
1. Approve the co-training design and its "my calls" (sim count, real share sweep, domain flag, randomisation ranges,
   storage format, held-out counts, meter parameters).
2. **Jaw source** for real demos (Studio display value / read-only gripper query on port 502 with approval / jaw
   opening from the wrist image). Blocks real demos.
3. **Live command path** to the arm for the final trial (Studio-only vs SDK on 502). Blocks physical ACT trials.
4. Whether to run the ChArUco wrist calibration now (papers say camera alignment matters; current sim/real wrist gap
   ≈ 75–95 px near the grasp).

## Uncommitted work at handoff
- `docs/superpowers/specs/2026-12-02-act-sim-real-cotraining-design.md` (new)
- `docs/superpowers/handoffs/2026-12-02-session-handoff.md` (this file)
- `AGENTS.md` (pointer for Codex)
- `My-Skills-on-Claude/` (user's own folder, unrelated; leave it)
`main` == `origin/main` at `ac99425` otherwise.

## Useful commands
```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
# read-only arm report (2 s), sends nothing
.venv\Scripts\python.exe scripts\diagnostics\record_controller_report.py 192.168.1.220 <new-dir> --seconds 2
# stationary capture of Studio pose + both cameras (+ depth)
node scripts\diagnostics\capture_studio_pose.cjs <new-dir> --rgbd
# sim expert episodes with cameras
C:\IsaacLab3\.venv\Scripts\python.exe scripts\lab_place_expert.py --record-root <dir> --episodes <n>
# ACT pipeline
.venv\Scripts\python.exe scripts\act_pipeline.py {cameras,ingest-studio,ingest-report,audit,export,audit-dataset,train,evaluate-heldout,evidence,compare-replays} ...
```
