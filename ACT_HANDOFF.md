# xArm 7 ACT pick-and-place handoff

## Finish line

Deliver one end-to-end ACT demo on the UFACTORY xArm 7 for the fixed cube A to bowl B setup. Use the existing Isaac Lab twin and LeRobot pipeline, 16 successful demonstrations across the two sources, and one final checkpoint. Count a trial as successful when the gripper has cleared the bowl and the cube remains settled inside it for at least one second. Save the outcome of every trial, including interrupted and failed ones. The task has no deadline.

Work on one raw episode at a time until it can be traced through capture, export, and replay. Make the smallest change that resolves a demonstrated failure. Run camera probes between takes and keep encoding, plotting, and dataset audits outside acquisition and control. Set inference cadence, chunk execution, and command shaping from measured observation-to-command latency and the bench operating envelope.

Use the visible controls and built-in exports of [the existing UFACTORY Studio session](http://192.168.1.220:18333/control?lang=en&channel=prod) as the arm interface. The two USB cameras are approved separately. The lab operator handles hand-guiding and manual jaw control. The final physical trial requires live ACT decisions through a verified Studio path. This file is the current handoff. [CLAUDE.md](CLAUDE.md) predates the ACT implementation and contains obsolete proposals for controller access.

## Resume from the existing evidence

| Item | Verified state and starting files |
| --- | --- |
| Physical reference | Take 02 completed the task. It contains about 57 s of two-camera RGB at about 30 fps, with paired frames within 11 ms. The settled cube is visible from 51 s. Take 01 was incomplete. See [capture manifest](outputs/act/real-reference/capture-02/capture.json), [trial review](outputs/act/real-reference/take-02-evidence/review.md), and [synchronized video](outputs/act/real-reference/take-02-evidence/synchronized.mp4). |
| Studio trajectory | The last Recording view listed `pick` (11 s) and `demo_traj` (14 s). Take 02 remains a visual reference. An alignable native measured trajectory and jaw feedback for that take are unverified. [Recording view](outputs/act/real-reference/studio-take-02-recordings.png) |
| Matched pose | Parked and pre-grasp captures contain stationary seven-joint readouts, two RGB streams, and recorded Studio TCP values. The pre-grasp RGB pair was about 2 ms apart. The displayed jaw value `300` has unverified encoder semantics. [Parked pose](outputs/act/real-reference/pregrasp-capture-20261129-202937/live-pose-audit.json), [pre-grasp pose](outputs/act/real-reference/pregrasp-confirmed-20261129-203245/live-pose-audit.json) |
| Geometry issue | The pre-grasp tabletop is 75–95 px lower in real wrist images than predicted, close to the cube edge's 76 px shift. Parked tabletop error is 20–26 px. Isaac and Studio TCP projections with the same nominal mount differ by 7–9 px at pre-grasp. A per-pose mount correction does poorly at the other pose. Start with an independently measured target and multi-pose geometry. [Overlay, audit, reproduction](outputs/act/real-reference/wrist-tabletop-registration.md) |
| Camera profiles | Overhead `134322070512`, wrist `250122074608`. Both use 640×480 RGB8 at 30 fps with zero reported RGB distortion for the recorded profile. Preserve native orientation. Apply the wrist 180° rotation exactly once in the ACT-derived view and use the rotated principal point. Isaac currently uses eight transmission bounces for the bowl. [Calibration JSON](assets/calibration/act_camera_optics.json), [camera renderer](xarm_twin/act_sim.py) |
| Simulation | The existing camera-enabled IK expert succeeded with 241 raw frames and 240 exported rows. Earlier ACT runs exercised training and inference but failed to lift the cube closed-loop. A smoke checkpoint provides a software check. [Successful sim episode](outputs/act/camera-optics/production-pilot/episode-0000), [sim evidence](outputs/act/camera-optics/production-pilot-evidence/audit.json) |
| Bench state | C22 was cleared before both recent stationary captures, when Studio showed Normal in Manual Mode. Confirm the current bench state at the session. The archived `0.82 kg` setting is the gripper preset. Verify actual mounting, payload and center of gravity for the full wrist assembly before hand-guiding. [Hardware record](assets/calibration/hardware/20261113T223406Z/VERIFICATION.md) |

Work from the current workspace and preserve unrelated changes. Several working scripts and calibration files are untracked and `outputs/` contains ignored evidence. If using another checkout or machine, explicitly transfer the source files and the relevant raw captures before trusting a status summary. Record source revision and dirty files in the run manifest. Keep original captures, controller exports, and calibration versions intact.

## 1. Establish a measured wrist projection

- [ ] Generate or identify a ChArUco board with a documented OpenCV dictionary, square count, marker size, corner indexing, and unique orientation. Print at actual size on a flat backing. Measure total span across several squares on both axes and record measured pitch, board thickness, and bench-frame location and orientation from fixed bench references. Save the board image, measurements, and a placement photo. Keep the board fixed across captures.
- [ ] Start with one stationary parked view. Use [capture_studio_pose.cjs](scripts/diagnostics/capture_studio_pose.cjs) for Studio readouts and native RGB. Save detector output as corner ID, pixel, confidence or status, camera serial, source frame number, and capture time. Verify enough well-spread corners are visible in both images, including at the close working distance. If the wrist preset only sees a portion of the board, use the individually indexed corners in that portion. Leave the gripper as-is for all calibration captures.
- [ ] Record four stationary poses total with varied wrist orientations and heights. Retain the actual seven joint angles, Studio TCP pose, raw screenshots and rows, and USB manifests. Reserve a full pre-grasp pose before fitting. Repeat a troublesome pose from another approach only if needed to distinguish repeatability, bracket motion, or cable pull. Use [render_studio_pose.py](scripts/diagnostics/render_studio_pose.py) to read the actual Isaac camera matrices at those measured joints. A stationary browser readout validates pose stability and is appropriate for this step.
- [ ] Solve the board and overhead-to-bench pose with calibrated intrinsics and the surveyed board. Fit one rigid wrist-to-gripper transform across the three training poses using the pose composition `bench_from_gripper(q) @ gripper_from_camera`. Use joint and TCP conventions from [fit_camera_mounts.py](scripts/diagnostics/fit_camera_mounts.py). Compare observed corners with predictions from the Studio TCP and Isaac link transforms. Keep base-to-bench parameters anchored by independent measurements. With only planar observations and a narrow motion range, wrist and base corrections can trade off. Inspect per-pose residual vectors and verify transform direction, units, TCP offset and rotation, joint zeros, and wrist image orientation before changing camera or base parameters.
- [ ] Score both the existing and fitted projection on the held-out pose. Report point count, pixel coverage, median, p90, maximum, and signed horizontal and vertical shifts with an overlay. Aim initially for a held-out median under 5 px. Carry the old calibration forward if the fit only improves the training poses. If needed, identify which term remains ambiguous and take the one additional measurement that resolves it. Retain the selected calibration JSON and raw inputs.
- [ ] Remove the board and rerender the saved parked and pre-grasp poses, using `--fixed-cube` for geometry checks. Inspect static tabletop points, cube and bowl locations, and the visible arm/gripper. The original dynamic pre-grasp render moved the cube about 40 mm, so use a separate contact-enabled replay to judge actual grasping. If the board and table align while the cube remains offset, measure cube dimensions, placement and yaw, then check the rendered mesh against them. Match image exposure or material appearance only after the geometric residual is understood.

```powershell
$root = 'outputs/act'
$real = Join-Path $root 'real-reference'
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$act = '.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
node scripts/diagnostics/capture_studio_pose.cjs (Join-Path $real 'board-pose-01')
& $isaac scripts/diagnostics/render_studio_pose.py (Join-Path $real 'board-pose-01') (Join-Path $real 'board-pose-01-render') --fixed-cube
```

The ChArUco detector and multi-pose fit are implementation tasks. Adapt the existing calibrated camera readback and projection code. Keep the stationarity and camera timestamp checks from the existing capture helper. The rendering command shows the simulated bench at that pose and supplies the matrices for projecting measured board coordinates.

## 2. Establish the Studio data and live control paths early

These are the two remaining hardware dependencies. Check them in parallel with offline geometry work wherever the operator and cameras are available.

- [ ] **Data path.** Through visible Studio Recording and its supported exports, inspect one original artifact from a new short test recording. Preserve it byte-for-byte. Identify which fields are measured, which are requests, each unit, the actual timestamp source and cadence, joint order, any dropped samples, and whether jaw encoder position is present. A Studio display reading, program waypoint, or jaw slider value has command or display provenance until corroborated as measured feedback. The archived joint-status series ran about 1.9 Hz and the gripper sample was separate. Both are useful static references.
- [ ] **Timing.** Record each original device counter and timestamp, host receipt time, and Studio clock basis. Use a visible event shared by camera and state traces, such as a brief operator-directed arm motion with clear pauses, to measure offset and validate it near both ends. Report drift, p50/p95/max skew, sample gaps, and duplicate-frame counts. Preserve both original clocks and the derived mapping. When an export lacks absolute time, document the physical synchronization evidence and uncertainty. Interpolation is limited by the measured source cadence and gaps.
- [ ] **Live path.** Verify a supported Studio mechanism that can consume fresh ACT position targets before the corresponding feedback is read, while reporting accepted targets and measured state. First verify the route and stop behavior with a read-only or offline bench exercise. If Studio offers no permitted live route, save the exact tested capability and the missing function. Ask the user for an explicit interface decision if needed. Continue independent simulation and geometry work. A prerecorded Studio replay can validate a trajectory, while the final live trial requires fresh observations to affect subsequent targets.
- [ ] Collect the first full operator-led take in Manual Mode with the agreed jaw-control method. If hand-guiding cannot complete the task, use supervised Studio waypoints from a verified path and preserve the source as waypoint playback. Keep each take's original export, both raw camera streams, setup and start pose, phase/event annotations, and outcomes together. Where Studio lacks an allowed stream, preserve a camera-only take as visual evidence and mark the real training or live-control dependency explicitly.

The existing `ingest-studio` command consumes a derived CSV with `time_unix_s`, `joint1_deg` through `joint7_deg`, `gripper_position`, and `phase`. The ingestion code currently requires measured rows to be ordered and no more than two 30 Hz ticks apart. Validate the actual stream before changing that contract. Retain native joint degrees and gripper units. Measure and record the real jaw endpoints for the mapping into closure `[0,1]` when collecting manipulation data. A displayed jaw setting can supply the nominal opening for a render.

```powershell
& $act scripts/act_pipeline.py cameras --seconds 120 --operator-start --operator-stop --capture "$real/new-take-01/cameras" --report "$real/new-take-01/camera-report.jsonl"
& $act scripts/act_pipeline.py camera-evidence "$real/new-take-01/cameras" "$real/new-take-01/review"
# Set these from the verified Studio export and sync measurements.
& $act scripts/act_pipeline.py ingest-studio $verifiedCsv "$real/new-take-01/cameras" "$root/final/real-00" --open-position $jawOpen --closed-position $jawClosed --clock-offset-s $studioClockOffset --verified-success
```

## 3. Walk one episode through the full data path

- [ ] Record one camera-enabled sim expert episode after selecting the calibration. Use the measured parked start pose as a reference and inspect the approach, carry, and retreat against take 02. The present simulated retreat lifts and holds over B. Add the real post-release clearance waypoint if the evidence calls for it and rerun one expert episode with contacts enabled. Preserve native sim telemetries as `samples.npz`, raw RGB, and `episode.json`. Each tick needs the measured 7+1 state, expert request, resolved substep targets, cube pose, phase, and termination event.
- [ ] Run request replay (`--label-lead 0`) and next measured state replay (`--label-lead 1`) from the same start state. Compare phase errors, joint and gripper tracking, lift, release and clearance. Evaluate lead 2 or 3 only when the trace shows a timing issue. Fix the lead using these pilots. The target for observation `t` at lead `k` is the measured state at `t+k` in the same episode. Check that held-out phase scoring also uses that target index if the selected lead differs from 1.
- [ ] Export one episode from each available source through the pilot entry point. Reload with LeRobot and trace rows at start, grasp, release, retreat and last exportable sample back to raw robot rows and both raw image rows. Verify 30 Hz timestamps, joint radians and unwrapped continuity, normalized jaw direction, camera serial/key and single rotation, valid episode endpoints, and decoded RGB. Inspect actual grasp and release transitions against both the jaws in video and the feedback samples. Preserve any truncated or failed take with its reason.
- [ ] Inspect actual instruction-to-action latency, dropped frame gaps, video alignment and playback visually before the batch. Keep camera and software integrity checks running between takes and use the lightweight timestamp and frame checks inside acquisition. Stop the independent USB probe while the take recorder owns the streams.

```powershell
$sim = "$root/final/sim-pilot/episode-0000"
& $isaac scripts/lab_place_expert.py --start-joints $parkedDegreesJson --record-root "$root/final/sim-pilot"
& $act scripts/act_pipeline.py audit $sim --lead 1 --report "$root/final/sim-pilot-audit.json"
& $isaac scripts/lab_place_expert.py --replay $sim --label-lead 0 --record-root "$root/final/label-replays"
& $isaac scripts/lab_place_expert.py --replay $sim --label-lead 1 --record-root "$root/final/label-replays"
& $act scripts/act_pipeline.py compare-replays $sim "$root/final/label-replays/replay-0" "$root/final/label-replays/replay-1" --report "$root/final/label-replay-comparison.json"
& $act scripts/act_pipeline.py export "$root/final/pilot-dataset" $sim --lead 1 --pilot
.\scripts\verify_act.ps1 -Episode $sim -Dataset "$root/final/pilot-dataset" -ProbeCameras -CameraSeconds 15 -Repeat 3 -Reports "$root/final/preflight"
```

`$parkedDegreesJson` is a JSON array of seven verified starting angles in Studio joint order, in degrees. Use a fresh output path for each replay and export. `-Repeat 0` continues monitoring between runs when requested. Camera timing from USB uses system-time timestamps and independent device frame counters. Record host receipt time separately rather than treating it as the exposure time.

## 4. Collect the set and train one final checkpoint

- [ ] Collect eight successful measured episodes from each source, including qualifying pilots captured under the selected setup, for 16 total. Record every unsuccessful attempt separately. The current mixed exporter expects eight per source and holds out the last episode supplied from each source. Choose the held-out episode IDs before training. Use the same board-validated coordinates, starting pose envelope and physical cube/bowl setup. Keep the visual take 02 linked as reference evidence.
- [ ] Review phase duration and startup/settled dwell for differences between the operator and sim. Preserve raw lengths. Only change export windows or sampling if the pilot shows stale frames or idle rows dominating useful movement, and record the exact source ranges. Compare state and image normalization statistics back to the training split and processor artifacts. Reopen validation as separate episodes throughout the experiment.
- [ ] Use the pinned sibling LeRobot checkout and [README environment commands](README.md#export-and-test-act). Preserve the local dependency revisions, GPU, seed, `act-dataset.json`, training config and exact command. Existing code trains ACT with 100-action chunks, then executes ten predicted actions per replan. Keep that baseline unless measured inference or closed-loop phase evidence calls for a change. Identify the one final `pretrained_model` directory, including its preprocessor and postprocessor, and record a deterministic checksum inventory.
- [ ] Score the same checkpoint against a hold-current-state baseline on the held-out sim and real episodes. Report 7-joint MAE in radians, normalized jaw MAE, sample counts, representative grasp/lift/release/retreat traces, and which phases have poor coverage. Treat validation as an evaluation set. If the policy stalls or misses pickup, inspect RGB, normalization and action timing at the failing phase before changing model settings. Document any reruns and which checkpoint is final.

```powershell
# $simEpisodes and $realEpisodes are ordered lists of eight raw episode directories. Put the held-out episode last in each list.
$episodes = @($simEpisodes) + @($realEpisodes)
& $act scripts/act_pipeline.py export "$root/final/dataset" @episodes --lead $validatedLead
& $act scripts/act_pipeline.py audit-dataset "$root/final/dataset" --report "$root/final/dataset-audit.json"
& $act scripts/act_pipeline.py train "$root/final/dataset" "$root/final/training" --steps 5000 --batch-size 8
$checkpoint = "$root/final/training/checkpoints/last/pretrained_model"
& $act scripts/act_pipeline.py evaluate-heldout $checkpoint "$root/final/dataset" --report "$root/final/heldout.json"
```

### 4b. Training-free baseline: Behavior Predictive Control (added 2026-12-02)

Start this only after the first real episodes exist and pass the section 3 trace. It is a baseline next to ACT, not a replacement, and it does not change the finish line.

Behavior Predictive Control ([arXiv 2609.30134](https://arxiv.org/abs/2609.30134), Stanford, v2 2026-11-25) builds each action from the stored demonstrations at run time. It retrieves the demo windows whose recent observation–action history best matches the live one, blends their next actions with weights that reconstruct that history, and adds a closed-form residual correction. On a UFactory xArm6 with wrist and external cameras plus proprioception and 16×16 raw pixels, it fitted in 30–120 s on an RTX 4090 and scored 36/40, 38/40 and 34/40 against π0.5's 39/40, 40/40 and 8/40. Every action traces back to the demos that produced it.

- [ ] Adapt the authors' code, [madang6/bpc](https://github.com/madang6/bpc) (checked 2026-12-02: last push 2026-11-19, about 19k lines of Python plus CUDA extensions). It ships adapters only for RoboSuite/MimicGen, Adroit and DexArt, runs through Linux Docker images with NVIDIA GPUs, and has no hardware or xArm adapter and no raw-pixel config. It does include the `action_ridge` retrieval the paper used on hardware. **The repository has no license file**, so do not copy its code into this repo or redistribute it until the authors grant a license. Use it as an external dependency or reference, or implement the three components from the paper (action-ridge retrieval, regularized affine continuation, random-Fourier-feature residual), and record the exact settings and the upstream commit.
- [ ] Read the same raw episodes as ACT (`RawEpisode`: 30 Hz 7+1 state, both RGB frames, label lead). Use the same held-out episode IDs and the same lead.
- [ ] Score it with `evaluate-heldout`'s metrics (7-joint MAE in radians, normalized jaw MAE, per-phase errors) against ACT and the hold-current-state baseline.
- [ ] Use its retrieval weights to inspect failures: which demos it follows where ACT fails to lift the cube.
- [ ] Before any closed-loop sim or bench trial, apply the same read-only and approval rules as for ACT (section 5).

Expect weakness where the robot leaves the demonstrated states: the bank cannot supply recovery actions it never saw, and the paper reports low success on some tasks (Nut 12%, Pen 24%).

## 5. Evaluate the same checkpoint closed-loop

1. **Isaac Lab.** Start at the recorded bench pose with the selected camera calibration and new raw feedback each replan. Save the trial manifest, synchronized video, and predicted, resolved and measured vectors by tick. Inspect physical success as well as final task flags. The existing `evidence` command generates the sim review artifacts.
2. **Read-only bench.** Use the same checkpoint and exactly the real input preprocessing. Run inference with real observations through the verified read path while the operator moves through the task or holds stationary for the portion under test. Record source camera and feedback timestamps, input age, inference latency, resulting target chunks, requested replan cadence and missed ticks. Identify any transform differences, joint wraps and jaw polarity before enabling dispatch. Record write count as zero for the read-only trial.
3. **Supervised live trial.** Obtain bench approval with the lab operator and a verified Studio command and feedback path. Confirm the intended controller mode and measured start pose, the configured controller protections and effective joint limits, and the operator stop. Start with the same checkpoint and calibration. Log raw observations and, for every dispatch, the predicted target, the target Studio accepted or rejected, a timestamp or sequence ID, and the measured feedback including gripper. Distinguish acknowledgement from actual joint motion. Use the measured controller behavior and observation age to decide any handling of missed ticks. Save the full outcome including whether the cube lifted, entered B, settled and remained there after retreat.

```powershell
& $isaac scripts/lab_place_expert.py --policy $checkpoint --lerobot-python $act --start-joints $parkedDegreesJson --record-root "$root/final/sim-eval-01"
& $act scripts/act_pipeline.py evidence "$root/final/sim-eval-01/policy" "$root/final/sim-eval-01-review"
```

The physical read-only and live entry points still need implementation if the approved Studio route supports them. Deliver exact commands for whatever is verified. If the route is absent, show the recorded Studio evidence and finish the independent deliverables. Mark physical execution blocked with the specific missing function or access decision. Keep smoke runs, visual demonstrations, read-only inference, prerecorded replay, and live ACT outcomes distinguishable in the trial log.

## 6. Hand back a bundle a labmate can verify

- [ ] Put a short index in `outputs/act/final/` with a run manifest, calibration selection and held-out corner report, original source file locations and checksums, exact PowerShell commands, dataset and split audit, held-out phase scores, and final checkpoint inventory.
- [ ] Include synchronized video and a per-trial trace for simulation, bench read-only, and live evaluation as applicable. Align every plotted row to raw camera IDs, measured-state IDs, phase and action timestamps. Include a machine-readable trial table with attempt ID, source, checkpoint, calibration, achieved phases, success, error or interruption, and evidence links.
- [ ] Verify from the normal entry points before reporting completion. Rerender and reload the evidence, check every promised file exists, and verify trial outcomes from video and traces. The final handoff needs an actual successful live ACT placement and the saved evidence above. A current dependency can block that outcome, and should name exactly what can be tested or completed independently.
