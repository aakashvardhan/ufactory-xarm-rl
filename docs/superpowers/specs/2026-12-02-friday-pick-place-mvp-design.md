# Friday xArm7 pick-and-place MVP: proposed design

Date: 2026-12-02. Target: Friday, 2026-12-04, America/Los_Angeles.
Status: proposed alternative; planning only. The user requested a reproducible Friday MVP plan. The scope question (whether physical ACT control is required) is pending. A taught Studio routine is the recommended assumption, not a user-approved replacement for ACT.

## Intent

Demonstrate the existing physical xArm7 picking the existing cube at A, carrying it to bowl B, releasing it, and retreating. Prioritize a repeatable, saved demonstration within the available bench sessions. Keep the larger ACT co-training design as a separate follow-on.

## Approaches

| Approach | What the audience sees | Friday tradeoff |
| --- | --- | --- |
| **Recommended: taught Studio Blockly routine** | Operator starts one saved program; the arm and gripper complete a cycle automatically; operator resets the cube between cycles | Smallest new scope; requires fixed placement and validated physical waypoints; demonstrates programmed automation |
| Physical ACT | Live camera observations drive the trained policy's subsequent arm and gripper targets | Fits the original learned-control objective; dataset, jaw source, useful checkpoint and live dispatch remain separate unverified dependencies |
| Studio routine plus ACT in Isaac | Physical programmed pick-and-place, followed by a separately labeled learned-policy sim rollout if available | Preserves a learning demonstration without making the physical deliverable depend on it; optional work starts only after physical repeatability passes |

The recommendation is an engineering judgment based on the current repository evidence, not a guarantee. If physical ACT is mandatory, do not silently count the taught routine as completion; revise the scope using the outstanding user answer.

## Goals and acceptance

- One arm: the existing active xArm7 at `192.168.1.220` with its current gripper. No second-arm coordination.
- Fixed cube position and yaw, fixed bowl, fixed tool configuration and a documented start posture. Manual fixture reset between trials is expected.
- One operator start per trial; no hand-guiding, jogging or manual jaw operation after the automated cycle starts. An intervention makes that attempt interrupted.
- Success: cube visibly leaves the table, travels with the gripper, is released inside B, and remains settled for at least one second after the gripper has cleared the bowl.
- Thursday qualification: at least 9 successful placements in 10 consecutive recorded attempts on the same program and settings, with the last 3 all successful. This is a practical readiness check, not a statistical reliability claim.
- Friday target: 3 consecutive successful live cycles after the documented reset procedure.
- Reproduction: restore the exported program and settings in a fresh session using only the runbook and complete one successful cycle on this same bench. Prefer a second operator when available; record whether the reproduction was by the author or an independent operator. Reopening/importing a project alone does not prove motion repeatability.
- Preserve every attempt, including stopped and failed attempts, with the program version used and the physical outcome.

These numerical acceptance targets are proposed engineering defaults. Changes to the program or motion settings restart the Thursday qualification block.

## Existing evidence and limits

- `outputs/act/real-reference/take-02-evidence/review.md` establishes a successful **hand-guided** physical placement. It does not establish a saved automated routine or a replayable measured trajectory.
- `scripts/act_pipeline.py` already supports two-camera capture and `camera-evidence`. Their `--help` interfaces were checked during planning; cameras were not opened.
- `scripts/diagnostics/record_controller_report.py` already records read-only state on port 30003. Its summary includes `bytes_sent`, `sample_times_ok` and the end reason. A valid visual demonstration does not require ingesting these reports into a training dataset.
- Existing ACT export requires exactly eight successful sim and eight successful real episodes for normal training. Pilot export is smoke-only. Real-only training is not an existing supported shortcut.
- No physical ACT deployment entry point has been verified. The earlier 2- and 160-step checkpoints do not establish useful learned control.
- The last saved bench state is a wound-up posture near a joint limit; inspect the current posture and establish a new start with the operator. Archived grasp coordinates and simulated poses are references, not executable physical targets.

## Architecture

Use a single native Studio Blockly project with explicitly taught physical motion targets and gripper commands. Validate one continuous path in the installed Studio version. Save both the native program and the exact settings needed to run it.

Before teaching, the bench operator verifies actual tool TCP, complete camera-equipped wrist payload/COM and mounting configuration against the current assembly; the old gripper-only preset is not that verification. Before the first full automatic cycle, validate the operator Stop behavior during a clear-space dry run and document recovery to the start. After a stop or fault, inspect the actual arm state and restart a fresh trial from the verified start; never resume the middle of the program blindly. All automatic cycles remain operator-supervised.

Sequence:

```text
documented start, jaws open
  -> approach above A -> descend to grasp -> close jaws
  -> lift vertically -> transfer through taught clearance pose(s)
  -> lower at B -> open jaws -> retreat clear -> end and hold
operator resets cube and verifies the documented start for the next trial
```

Use completion waits at phase boundaries. Avoid blending across grasp/release/retreat transitions. Record the installed version's literal speed, acceleration, wait and blend fields. Do not infer a collision-free path from endpoints alone. All seven joints, intermediate motion, fingers and wrist cables must be considered in the physical dry run.

Start and end may be different validated poses. If so, save a separate, validated return-to-start procedure. Never issue an arbitrary direct return or rely on Studio Initial Position as a reset. If both can safely be the same pose, prefer that to simplify reproduction.

Teach the actual jaw open/grasp settings for this cube and installed gripper. A saved command value is a command setting, not measured jaw feedback. MVP video establishes grasp and release outcomes; a jaw-feedback ingestion pipeline is unnecessary for this route.

Record both USB cameras as evidence. Optionally record one short controller report per trial in a separate terminal. Keep video encoding and report analysis after acquisition. A camera failure is an evidence failure; it does not trigger a new robot action. Do not make a new recorder or dashboard a dependency.

## Reproducible bundle

Use a new directory under `outputs/mvp-friday/`. Keep native downloads byte-for-byte.

```text
<session>/
  README.md                  exact setup, restore, start, reset and stop instructions
  manifest.json              date, versions, source revision and dirty-file list
  setup/                     placement photos, object/fixture dimensions, settings screenshots
    settings.json            immutable snapshot of effective settings for this program version
  program/                   native export, optional generated Python, SHA-256 inventories
  waypoints.csv              labels, all 7 joint angles, TCP pose, per-move settings
  trials.csv                 every attempt and evidence path, including failures
  trial-001/
    cameras/                 existing raw capture format
    camera-report.jsonl
    controller-report/       optional read-only recording
    review/                  synchronized.mp4 and audit.json, generated after capture
    outcome.md               outcome and timestamped visual evidence
```

`waypoints.csv` records `label,j1_deg,...,j7_deg,x_mm,y_mm,z_mm,roll_deg,pitch_deg,yaw_deg,motion_type,speed,speed_unit,acceleration,acceleration_unit,wait,blend,gripper_command,gripper_units,dwell_s`. Use the exact values from the validated program; never execute a row with missing motion or tool settings.

`trials.csv` records `trial_id,started_utc,program_sha256,settings_sha256,control_source,outcome,intervention,cycle_s,cube_lifted,cube_settled_s,gripper_clear,evidence_path,notes`. Outcomes are `success`, `failed`, `interrupted`, or `evidence_incomplete`. Use `control_source=studio_blockly` for the recommended route. Log the visible result separately in notes when evidence is incomplete.

The manifest records arm identity/IP, Studio and firmware versions, gripper identity, tool/base offsets, loaded/unloaded payload settings actually used, camera serials and profiles, exact source revision and dirty paths, program hash, and the validated reset procedure. Reproduction is limited to the same documented hardware and fixture geometry.

`settings_sha256` is the SHA-256 of `setup/settings.json`. That file records effective settings, units and their verification method, including settings set inside the Blockly program. After import, compare effective controller/program settings with this snapshot. A settings change creates a new program/settings version and a new qualification block. Keep every started attempt in chronological order, including evidence failures; do not omit failures to construct a passing block.

## Schedule and decision points

All times are proposed Pacific-time work windows; Friday's presentation time was not supplied. Work finishes Thursday evening so Friday is rehearsal and presentation. Allow approximately 8-12 operator-attended hours across Wednesday and Thursday, plus Friday rehearsal; this is a planning allowance.

| Day | Work | Exit condition |
| --- | --- | --- |
| Wed Dec 2, first 60-90 bench minutes | Establish current posture, fixture marks, installed Studio/gripper capability, start and reset path | Required native blocks available; first safe taught route documented |
| Wed Dec 2, next 2-3 bench hours | Teach and single-step motions and jaw commands, dry-run, then one full cycle | One recorded automatic pick/place and native program export |
| Thu Dec 3, first 2-3 bench hours | Correct grasp/clearance/reset failures; run qualification block | 9/10, final 3 successful, using one unchanged version |
| Thu Dec 3, final 1-2 hours | Export/import reproduction, evidence review, preferably with a second operator | Reproduction passes; freeze before leaving the bench, nominally 18:00 |
| Fri Dec 4, at least 60 minutes before presentation | Same setup, 3-cycle dress rehearsal, play backup video once | Verified bundle, live demonstration ready |

If Wednesday bench access is lost, use the same sequence in Thursday's first available session and drop every optional item. If Thursday cannot support one complete qualification and reproduction session, do not claim the schedule is established.

If one automatic cycle is not achieved within the first three hours of teaching, diagnose the failing phase and simplify the taught route. Do not spend Friday's preparation time adding training, perception or a new control interface. If required Studio capabilities are absent, mark this route unqualified and make a concrete scope decision; manual jaw operation is a supervised demo and must be labeled accordingly.

After freeze, any functional change creates a new version and requires requalification. The frozen last passing version is the live-demo candidate.

## Scope deferred from the Friday critical path

500 sim episodes, the co-training sweep, the domain flag, OOD meter, ChArUco fitting, real-demo ingestion, new perception/localization, placement randomization and two-arm work. Keep the original co-training proposal intact. An existing ACT sim rollout may be shown separately with its actual measured result; do not describe IK expert replay or Studio playback as learned control.

## Execution boundaries

Planning authorizes documentation only. Continue to follow `AGENTS.md` and `CLAUDE.md`: no agent-issued arm/gripper commands without explicit user approval; operator executes the physical steps in Studio. Only `.220:30003` is the approved read-only report connection. Do not use `.241` or port 502. No commits/pushes unless asked; never delete `outputs/`; no code copied from `madang6/bpc`.

The previous clearance-monitor descent test failed. This plan does not use that monitor as an automatic motion safeguard. Retain the controller protections and operator stop procedure during the taught-path validation.

## Official references

- [Studio Blockly](https://docs.ufactory.cc/user_manual/ufactoryStudio/5.blockly.html): motion, wait, gripper, and project import/download functions.
- [Studio pick-and-place examples](https://docs.ufactory.cc/user_manual/ufactoryStudio/8.blockly_typical_examples.html): native gripper example is a reference for block structure; its coordinates and payload values are not this bench's program.
- [Studio live control](https://docs.ufactory.cc/user_manual/ufactoryStudio/4.live_control.html): recording describes joint trajectories. Do not assume a recording includes synchronized jaw events. Studio's simulation mode also applies settings to the real robot, so it is not an isolated offline sandbox.

## Decisions remaining

The only product-scope decision is the pending question: is a fixed taught routine sufficient for Friday, or must the physical motion be ACT-controlled? The recommended route, qualification numbers and working time windows are proposed here for review. Actual motion values, fixture dimensions and installed-version compatibility are measured execution outputs, not numbers to invent in this document.
