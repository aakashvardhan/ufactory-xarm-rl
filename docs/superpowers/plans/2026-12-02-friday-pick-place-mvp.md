# Friday xArm7 pick-and-place MVP: proposed bench plan

> Execution workflow: after the user selects the MVP scope, use `superpowers:executing-plans` to work through these checkboxes with the operator. This is a plan for existing Studio capabilities and recording tools; no product code is required for the recommended route.

**Goal:** Demonstrate repeatable physical cube-A-to-bowl-B placement by Friday, December 4, 2026.

**Architecture:** A single saved Studio Blockly program commands taught motions and gripper events on the active xArm7. Fixed fixture placement and a documented reset make repeated trials comparable. Existing USB capture and optional read-only controller reports provide evidence independently of the motion program.

**Tech stack:** Installed UFACTORY Studio, existing xArm7 and gripper, two D435i cameras, PowerShell, repository `.venv` and existing recording/evidence CLI.

**Design:** [Friday MVP design](../specs/2026-12-02-friday-pick-place-mvp-design.md).

**Status:** Proposed route pending the user's answer about whether Friday requires physical ACT. No arm commands, training or simulator runs were executed while writing this plan. A taught physical routine would complete this alternative MVP only if that scope is accepted.

## Scope and working budget

Budget approximately 8-12 operator-attended hours across Wednesday/Thursday and one hour of Friday rehearsal. The time windows are planning assumptions. Establish the actual presentation time and bench access at execution start; schedule the freeze Thursday before leaving. If Friday is a morning presentation, finish the dress rehearsal Thursday as well.

| Deadline | Required artifact |
| --- | --- |
| Wednesday Dec 2, end of bench session | One full recorded automatic cycle; saved native project |
| Thursday Dec 3, first bench block | At least 9 successes in 10 consecutive attempts, last 3 successful, unchanged program/settings |
| Thursday before leaving, nominally 18:00 Pacific | Fresh-import reproduction; frozen program, setup and evidence bundle |
| Friday Dec 4, 60 minutes before presentation | Three successful consecutive rehearsals and working backup video |

The physical sequence is: **start/open -> approach A -> descend -> close -> lift -> carry -> lower at B -> open -> retreat/end**. An operator resets the cube and start conditions between runs. One Run action starts each full automatic trial.

## Global constraints

- Use the active `.220` bench only. Operator carries out motions in Studio; obtain explicit user approval before any agent-issued robot or gripper command. The report client remains receive-only on `.220:30003`; no port 502 or `.241` access is part of this plan.
- Preserve existing changes, original programs and all `outputs/` evidence. No commits or pushes are included.
- All motion targets and tool settings come from this bench's validated teaching session, not sample manuals, simulator poses or stale recordings. Never use Initial Position as an assumed reset path.
- Keep the installed software/firmware and physical camera mounts stable during qualification. No new learning, calibration or perception subsystem is a dependency of this route.
- Publish the observed control source accurately: `studio_blockly`. ACT in simulation, if shown, has its own checkpoint, result and label.

## Review focus

| Failure condition | Check that owns it |
| --- | --- |
| Wound-up current posture or a hazardous path between valid endpoints | Task 1 current-state check and Task 2 full-path dry run |
| Jaw commands run before a motion finishes, or a cube slips during transfer | Task 2 waited phase transitions and visible grasp/lift validation |
| Stop/fault leaves the program or start state inconsistent | Task 2 controlled stop/recovery exercise and Task 3 fresh-attempt restart |
| Imported project has different effective offsets, speed or tool configuration | Task 4 settings comparison and new physical reproduction trial |
| Missing camera evidence or cherry-picked successes | Task 3 chronological trial log, including all started attempts |

These are physical acceptance checks, not synthetic unit tests. Documentation-only planning does not require running the simulator or the software test suite.

## Files and responsibilities

Planning deliverables are this file and the linked design. Execution writes a **new** `outputs/mvp-friday/<timestamp>/` bundle with the structure and field definitions in the design. No existing source file needs modification.

The native program export is the runnable source of truth. `waypoints.csv` is its readable numeric inventory; generated Python, if Studio offers it, is supporting evidence, not a new SDK execution path. `setup/settings.json` is the immutable effective-settings snapshot hashed as `settings_sha256`. The top-level README is the operator runbook. `trials.csv` links each attempt to the frozen inputs and recordings.

### Task 1: Establish the reproducible setup — Wednesday, 60-90 minutes

**Inputs:** Current bench, Studio, the design and existing hardware/session notes.
**Outputs:** Setup photos, verified tool settings, fixture reset references, documented current/start poses, and the session directory.

- [ ] Settle the pending MVP scope. If the user requires physical ACT, do not execute this taught route as a substitute; use the branch at the end of this plan.
- [ ] Check installed Studio version, selected end effector and available joint/cartesian/gripper blocks and native export/import. Verify these on the installed version before relying on online manual capabilities.
- [ ] With the operator, inspect the current seven joint angles, errors, tool assembly and cable route. Establish a usable start posture and a validated route to reach it. Record all seven angles without wrapping them onto a different joint branch.
- [ ] Verify the actual assembled wrist TCP, payload/COM and mounting settings. Record the basis of verification and effective values; the archived 0.82 kg gripper preset alone does not verify the camera-equipped assembly.
- [ ] Mark A position and cube yaw, the bowl footprint and a fixed bench reference. Photograph placement with a ruler; record actual dimensions and reset tolerances observed during teaching. Use a removable corner locator or outline for resetting the cube; remove any jig that interferes with the jaws before motion.
- [ ] Confirm the operator stop and establish where the operator stands. Record how a stopped trial is abandoned and how the arm returns to the verified start before a fresh run.
- [ ] Create the session bundle and record the source revision/dirty paths with Appendix A. Record Studio, controller, gripper and camera versions/identities in `manifest.json`.

**Pass:** Installed functions are available; setup and start/reset conditions are recorded; an operator can place the same cube and bowl again without estimating their positions from the old scene model.

### Task 2: Teach and validate one complete cycle — Wednesday, 2-3 hours

**Inputs:** Task 1 setup and current start pose.
**Outputs:** One native project export, numeric waypoint inventory, effective-settings snapshot, and a recorded full automatic placement.

- [ ] Create one new Studio project, e.g. `mvp_cube_to_bowl_v01`, without overwriting archived programs. Set one execution per Run, with explicit motion and jaw-completion waits at phase boundaries and no blending through grasp/release.
- [ ] Teach the start, above-A approach, grasp, vertical lift, clearance transfer, release and retreat poses from the physical bench. Save all seven joint values and TCP values, the motion type and units for each move.
- [ ] Teach the actual jaw open and grasp settings for this cube. Record command units, speed and any supported force setting. Do not assume the archived slider value is an encoder reading or jaw width in millimetres.
- [ ] Single-step a clear-space dry run with the operator, then a close-to-object approach. Validate the complete swept path, grasp alignment, wrist/cable clearance and the bowl retreat. Record the exact speed/acceleration/blend values that pass; no guessed universal motion values are supplied here.
- [ ] During a clear-space dry run, exercise the operator stop, confirm motion ceases, inspect the resulting state and rehearse the documented controlled return to start. Begin the next trial from the first block; never resume midway without state verification.
- [ ] With the cube present, verify a completed close before lift, actual cube lift before transfer, actual release before retreat, and no rim contact. Correct only the failing phase and repeat that phase's check.
- [ ] Run one complete operator-supervised automatic cycle with Appendix B capture. Record any intervention as an interrupted attempt. Review the video for the success criterion.
- [ ] Save/download the native project. Preserve its original extension and bytes. Record effective controller settings and in-program overrides in `setup/settings.json`; export the native settings file as well if the installed Studio supports it. Finish `waypoints.csv` and hash both the native project and settings snapshot.

**Pass:** One start action completes a successful cycle with no operator jaw/motion assistance, and the exported artifacts identify the actual motion settings. If no full cycle works after three hours of teaching, identify the failing phase and simplify its physical route before doing any optional work.

### Task 3: Qualify repeatability — Thursday, 2-3 hours

**Inputs:** One candidate program/settings pair from Task 2.
**Outputs:** All-attempt trial log and a ten-attempt qualification block.

- [ ] Freeze a candidate program and `setup/settings.json`; record their hashes. Use a new trial directory for every attempt, including development retakes.
- [ ] Before each trial, reset A/cube yaw, B, jaws and actual start posture using the runbook. Record setup deviations. No uncontrolled direct return motion is part of the reset.
- [ ] Capture, start the program once, let it finish under supervision, and retain at least two seconds of settled-cube video after retreat. Appendix B supplies exact recorder commands.
- [ ] Log every started attempt in chronological order with its program/settings hashes and observed phases. An intervention is `interrupted`; missing required evidence is `evidence_incomplete` and does not count as a qualified success. Preserve partial capture directories.
- [ ] After acquisition has stopped, render and review each take with Appendix C. Confirm actual lift and at least one settled second with the gripper clear. Do not use a program's “finished” state as a placement-success label.
- [ ] Evaluate ten consecutive attempts on the same candidate: require at least nine successes and the final three successful. Failed and interrupted attempts remain in that block. A program/settings correction starts a new qualification block; it never erases the earlier attempts.

**Pass:** Qualification target met with a traceable unchanged program/settings pair. Reaching 9/10 demonstrates this fixed setup's observed results only; do not present it as unseen-position generalization.

### Task 4: Reproduce and freeze — Thursday, 1-2 hours

**Inputs:** Qualified candidate, native exports, setup inventory and all-attempt evidence.
**Outputs:** Fresh-import success, final README, checksums and a selected backup video.

- [ ] Write `README.md` as numbered bench actions: restore fixtures/settings/program, verify current/start pose, start/stop capture, Run once, check outcome, reset. Include the controlled recovery procedure and a photo for each fixture/start reference.
- [ ] Download/export once more and compute Appendix D hashes. Keep a backup of the qualified source project before import; import into a separate project rather than overwriting it.
- [ ] In a fresh Studio session, import the saved project and restore settings using that README. Compare effective controller values and Blockly overrides to `setup/settings.json`, including tool/base offsets and speeds. Studio preview alone is not this check.
- [ ] Prefer another operator to follow the runbook. If unavailable, the author performs a fresh-session reproduction and records that limitation. Run and record one successful physical cycle with the imported program.
- [ ] Verify the imported program is equivalent to the qualified artifact. If Studio rewrites bytes on export, preserve both exports and document/compare their motion/tool fields; do not assume equal program names mean equal content. An unexplained functional difference requires requalification.
- [ ] Select an uncut successful video and verify it plays from disk. Finish `manifest.json`, `trials.csv`, `waypoints.csv`, `settings.json` and the checksums; make all README evidence paths resolve within the bundle.
- [ ] Freeze the passing version before leaving Thursday. Any functional change after freeze creates a new version and repeats qualification. Keep the last passing version available.

**Pass:** A fresh import physically works from the written procedure, effective settings match, and the backup video and per-trial results open correctly.

### Task 5: Rehearse and present — Friday, one hour

**Inputs:** Frozen Thursday bundle and the unchanged bench.
**Outputs:** Three rehearsal results and the live demonstration.

- [ ] Verify fixtures, start, tool and program hashes/settings match the frozen bundle. Check the chosen video plays before the audience arrives.
- [ ] Run three consecutive full cycles with the normal reset between them. Keep Friday attempt records too.
- [ ] Present the live automatic pick/place. Explain the current capability as a fixed-position programmed routine with a repeatable setup. Show the source project, reset references and observed trial results if asked.
- [ ] If live execution is unavailable or a rehearsal fails, show the saved uncut successful video and actual trial history, accurately labeled as recorded evidence. This fallback supports the presentation; it does not satisfy a requirement for a successful live cycle.

## Follow-on: Evaluate displaced-cube pickup

Start this block after the fixed-layout qualification. Record it in a separate session under
`outputs/mvp-friday/displaced-cube/<timestamp>/` so a displaced-cube attempt cannot change the fixed-layout score.
If a move is interrupted, log it and follow the bench recovery procedure before starting another attempt.

- [ ] **Set up the test.** Keep bowl B, the camera mounts, the lighting, and the robot's start posture fixed.
  Use five conditions: the original cube pose as a control, plus small left, right, forward, and back offsets.
  Measure and record each offset in millimeters from the original mark in the robot base frame. Choose the
  distances after the bench operator confirms clearance for the gripper, cable, and full path. Keep cube yaw
  fixed during the translation test. Run a separate rotation block at the original X/Y if testing yaw.
- [ ] **Run three attempts per condition.** Shuffle the condition order before starting and save it. Restore the
  recorded start posture and the scheduled cube position and yaw before each attempt. Record both cameras and
  the receive-only controller report. Retain failures and interruptions in order, with a fixture reference image
  and the exact Blockly export or policy checkpoint for each condition.
- [ ] **Score grasp and placement separately.** Count a pickup when the cube fully clears the table and stays
  in the gripper for at least one second without intervention. Count a placement when the gripper has cleared
  B and the cube stays settled inside for at least one second. Record the first failed stage as missed grasp,
  failed lift, slip during transfer, or failed release/placement. Record interruptions and missing evidence
  explicitly. Report pickup and placement counts per condition, including all started attempts.
- [ ] **Build a matched sim reference.** For each cleared offset, use a separately taught Blockly target for
  supervised feasibility trials. Replay the recorded start, cube pose and arm trajectory in Isaac. Compare
  both camera views and phase timing before tuning simulated contact. Keep commanded jaw values distinct from
  measured jaw feedback. A trial without a validated jaw trace can still serve as replay and vision evidence.
- [ ] **Reserve poses for ACT evaluation.** Assign entire pose conditions or sessions to training, validation,
  or held-out testing before using them to fit calibration, tune simulation, or train. Treat separately taught
  targets as demonstration collection. To test adaptation, evaluate ACT from the held-out poses without
  changing waypoints or nudging the cube, first in Isaac. A physical ACT evaluation requires the verified,
  explicitly approved live control path in [ACT_HANDOFF.md](../../../ACT_HANDOFF.md).

The initial block is 15 attempts. Save the ordered test matrix, per-attempt evidence and outcomes, and a
per-condition summary alongside the run. Use the measured offsets as an initial sim generation range after
the matched replay checks above. Keep the [ACT co-training design](../specs/2026-12-02-act-sim-real-cotraining-design.md)
as a separate decision before starting training.

## Appendix A: Create a fresh session and record software context

Run from the repository root in an ordinary PowerShell terminal. These commands prepare evidence directories only; they do not connect to hardware.

```powershell
$mvpRepo = (Get-Location).Path
$mvpAct = Join-Path $mvpRepo '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path 'logs/camera_sdk').Path
$mvpSession = Join-Path $mvpRepo ('outputs/mvp-friday/' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $mvpSession -ErrorAction Stop
New-Item -ItemType Directory -Path (Join-Path $mvpSession 'setup'),(Join-Path $mvpSession 'program') -ErrorAction Stop
git rev-parse HEAD | Set-Content -LiteralPath (Join-Path $mvpSession 'source-revision.txt')
git status --short | Set-Content -LiteralPath (Join-Path $mvpSession 'source-status.txt')
Get-PSDrive -Name C | Select-Object Name,Used,Free
```

Both raw RGB streams consume approximately **3.3 GB per recorded minute** with the existing uncompressed format. Allow about 100 GB for ten up-to-two-minute trials plus setup/retakes; adjust to the measured cycle duration and available space before qualification. Retain failed recordings. Record the exact session path for use in other terminals.

## Appendix B: Capture one physical trial

Use a real interactive console for `--operator-stop`; the implementation requires a TTY. Close RealSense Viewer and other camera consumers first. Do not leave an independent probe running during capture.

```powershell
$mvpTrial = Join-Path $mvpSession 'trial-001'
New-Item -ItemType Directory -Path $mvpTrial -ErrorAction Stop
& $mvpAct scripts/act_pipeline.py cameras --seconds 120 --operator-start --operator-stop --capture (Join-Path $mvpTrial 'cameras') --report (Join-Path $mvpTrial 'camera-report.jsonl')
```

Wait for “Both USB cameras are ready.” Press Enter when the Studio operator is ready; recording begins after the script's two-second delay. Allow that delay plus a short stationary view before the operator clicks Run. After retreat and at least two seconds of the settled cube, press Enter in the capture console. Check the recorder exits successfully. If it reaches 120 seconds before the end, the evidence is incomplete; choose a measured longer cap for a new attempt. Recorder stop/timeout does not stop the robot.

Optional controller recording runs in a **second terminal**, using the exact same absolute trial directory:

```powershell
# Set this to the real absolute path printed/created in the first terminal.
$mvpTrial = 'C:\REPLACE_WITH_ACTUAL_SESSION_PATH\trial-001'
if (-not (Test-Path -LiteralPath $mvpTrial -PathType Container)) { throw 'Set the actual trial path first.' }
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe scripts/diagnostics/record_controller_report.py 192.168.1.220 (Join-Path $mvpTrial 'controller-report') --seconds 180
```

Start the optional report before pressing Enter to start the cameras. Stop it with Ctrl+C after the camera capture ends. Review `summary.json`: require `bytes_sent=0`; record its end reason and `sample_times_ok` without relabeling failed timing as measured alignment. This short per-trial trace is diagnostic evidence only. Camera/report alignment and jaw feedback are not required to run the Studio MVP.

For each new attempt change `trial-001` to a never-used trial ID in both terminals. On camera errors, preserve the hidden sibling directory printed by the recorder (e.g. `.cameras-...`) and its report; do not rename it to imply success.

## Appendix C: Produce and inspect evidence after capture

Run in the capture terminal, after the recorder has exited and the robot is stationary:

```powershell
& $mvpAct scripts/act_pipeline.py camera-evidence (Join-Path $mvpTrial 'cameras') (Join-Path $mvpTrial 'review')
Get-Content -LiteralPath (Join-Path $mvpTrial 'review/audit.json')
```

Expected: a new `review/synchronized.mp4` and `review/audit.json`. Open the MP4 in the normal player and inspect lift, release, retreat and the settled interval. `audit.json` maps displayed frames to raw rows and describes camera skew; it does not classify manipulation success. Record those outcome timestamps in `outcome.md`. Failed captures that cannot render remain in the log as evidence-incomplete.

## Appendix D: Hash the frozen inputs

After exporting the actual native project under `program/` and completing `setup/settings.json`:

```powershell
Get-ChildItem -LiteralPath (Join-Path $mvpSession 'program') -File -Recurse | Get-FileHash -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $mvpSession 'program-sha256.json')
Get-FileHash -LiteralPath (Join-Path $mvpSession 'setup/settings.json') -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $mvpSession 'settings-sha256.json')
```

Copy the native entry-project hash and the settings hash to each corresponding trial row. Include subordinate program files if the entry project calls them. Keep hash inventories outside the directories they inventory. Record the native export's exact filename in the README; do not invent a `.xml` or `.json` extension.

## If physical ACT is mandatory

The recommended taught routine is a separate candidate, not completion of the original ACT objective. Before changing that branch into a Friday execution plan, test four facts in order: (1) one real episode with a valid jaw source passes ingestion/export/reload, (2) a measured training run yields a useful checkpoint against the held-out hold-state baseline, (3) that checkpoint succeeds closed-loop in sim, and (4) a user-approved physical live dispatch/feedback path passes a controlled check. A saved playback and read-only inference do not satisfy (4).

The repository's 8-sim/8-real exporter restriction remains in force. Neither `--pilot` nor a long `--smoke` run is a replacement for an independently evaluated dataset/checkpoint. Do not promise physical ACT completion by Friday from the existing smoke runs. If the user selects this requirement, write a focused branch plan around the verified data/control path and its measured runtime; retain the Studio option only as an explicitly accepted presentation fallback.

## Plan review record

Planning checked the three recorder/evidence CLI help commands successfully without opening hardware. A fresh Superpowers builder review identified the effective-settings digest, Stop/recovery validation and operator-availability assumptions; the design and tasks above address them. Bench execution and qualification remain future work. No software/runtime changes are proposed here.
