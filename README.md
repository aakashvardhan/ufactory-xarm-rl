# xarm_twin

UFactory xArm7 + xArm gripper tasks for Isaac Lab: a cube pick-and-place task trained with rsl_rl PPO,
plus a scripted IK expert used as a grasp check and demonstration source.

## Isaac Lab environment

![Isaac Lab bench with the xArm7, cube, bowl, and overhead camera mount](assets/screenshots/isaac-lab-bench.png)

The overhead and wrist cameras capture the same instant as the scripted expert lowers the cube into the bowl.

| Overhead camera | Wrist camera |
| --- | --- |
| ![Overhead view of the gripper holding the cube over the bowl](assets/screenshots/isaac-lab-overhead.png) | ![Wrist view of the cube above the bowl](assets/screenshots/isaac-lab-wrist.png) |

## Requirements

- Isaac Lab 3.0.0 with Isaac Sim 6.2, Python 3.12, PyTorch 2.11 (CUDA 13.0) and RSL-RL 5.5.1. NVIDIA
  driver 580.88 or newer on Windows. Isaac Lab 2.x / Isaac Sim 5.1 are no longer supported: 3.0 changed
  the quaternion order to (x, y, z, w) and made asset data `ProxyArray`s, and the code here follows that.
- Network access on first use. Two assets are loaded by URL from NVIDIA's asset server and cached by
  Omniverse afterwards:
  - `assets/usd/xarm7_gripper.usd` is a thin override layer; it references the stock xArm7 asset under
    `Assets/Isaac/6.2/Isaac/Robots/Ufactory/xarm7/xarm7.usd`.
  - The cube is `Props/Blocks/DexCube/dex_cube_instanceable.usd` from `ISAAC_NUCLEUS_DIR`.

### Setup (Windows)

```
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git C:\IsaacLab3
cd C:\IsaacLab3
uv sync --extra isaacsim --extra video
uv pip install --python .venv\Scripts\python.exe -e <path to this repo> pytest
```

`uv sync` removes packages that are not in Isaac Lab's lock file, so rerun the `uv pip install` line after
every sync. Installing this package registers the tasks with `isaaclab train/play/list_envs` through the
`isaaclab.tasks` entry point. Isaac Sim asks to accept the NVIDIA Omniverse EULA on first start; set
`OMNI_KIT_ACCEPT_EULA=YES` to accept it non-interactively.

Run everything with that environment's Python, `C:\IsaacLab3\.venv\Scripts\python.exe`. When redirecting
output to a file on Windows, also set `PYTHONUTF8=1`: Isaac Lab's start-up summary prints characters the
default code page cannot encode.

## Tasks

| Gym id | Actions | Use |
| --- | --- | --- |
| `XArm7-PickPlace-v0` | joint position targets + binary gripper | PPO training and playback |
| `XArm7-PickPlace-IK-v0` | absolute TCP pose + binary gripper | scripted expert, demonstrations |
| `XArm7-LabPlace-v0` | joint position targets + binary gripper | PPO on the real lab layout: cube A into bowl B |
| `XArm7-LabPlace-IK-v0` | absolute TCP pose + binary gripper | lab-layout scripted expert, reachability |
| `XArm7-LabPlace-Cameras-v0` | joint position targets + binary gripper | lab layout on the detailed bench with both D435i cameras (`--enable_cameras`) |

Rewards, observations and terminations are inherited from Isaac Lab's `IsaacContrib-Lift-Cube-Franka`
(`isaaclab_tasks.contrib.lift`). Playback uses the training task id: `isaaclab play` applies the env
config's `play_mode()` (16 envs, no observation noise) unless `--train_env_cfg` is passed. A checkpoint
selector such as `--checkpoint latest` only finds runs trained under the same task id.

The `XArm7-LabPlace-*` tasks ([xarm_twin/tasks/lab](xarm_twin/tasks/lab)) put each environment in the bench
frame of [xarm_twin/lab.py](xarm_twin/lab.py): the robot on its mounting plate at the .220 base pose fitted from the overhead
image ((0.731, -0.020) m, yaw 176 degrees), the 5.2 cm paper cube and the food bowl at their scanned positions, bench/paper/bowl contact
materials, and a bench-sized table. The policy observes joint state and the cube and bowl positions in the robot
base frame, the frame the real controller reports in. Rewards: reach, lift, carry over the bowl, cube inside the
bowl, and a bonus once the TCP has let go (`Metrics/success_rate`). Resets jitter A and B by ±2 cm (and yaw); start-up
events randomise cube friction (±30%) and cube and bowl mass (±20%), all of which are estimates. The camera
variant swaps the table for the full `lab_bench.usd` and adds the overhead and wrist cameras as sensors; the
policy still observes state.

## Usage

```
python scripts/train.py --task XArm7-PickPlace-v0
python scripts/play.py --task XArm7-PickPlace-v0 --checkpoint latest --viz kit
python scripts/scripted_expert.py --num_envs 64 --episodes 256
python scripts/train.py --task XArm7-LabPlace-v0
python scripts/lab_place_expert.py --num_envs 16 --episodes 32
```

`train.py` and `play.py` run Isaac Lab's `isaaclab train` / `isaaclab play` with `--rl_library rsl_rl`, so
they take the same flags (`--num_envs`, `--max_iterations`, `--checkpoint`, `--video`, ...). There is no
`--headless` flag any more: a run without `--viz` is headless, and `--viz kit` opens the Isaac Sim window.

`scripted_expert.py` scores every finished episode. An episode succeeds if it runs to its time-out with
the cube within `--tol` of the goal; an episode that ends early because the cube fell counts as a failure.
`lab_place_expert.py` runs a top-down hover, grasp, carry, lower, release state machine on
`XArm7-LabPlace-IK-v0`. It counts an episode as a success if it ends with the cube in the bowl and the gripper clear.
It also reports how closely the IK reached each target. First run (2026-11-17): 32/32 successes; grasp TCP error
6 mm, so the scanned cube (64 cm from J1) is within top-down reach.

Other scripts:

- `scripts/make_asset.py` rebuilds `assets/usd/xarm7_gripper.usd` from the stock asset.
- `scripts/diagnostics/check_asset.py` prints joints, limits, bodies and finger positions.
- `scripts/diagnostics/check_tracking_ik.py` reports joint tracking error, finger geometry in the gripper
  frame, and an IK solve for the top-down home pose.
- `scripts/build_scene.py` writes the lab-bench scene into `assets/usd/`: `lab_bench.usd` (bench, mount
  plate, four walls, floor, and the overhead depth camera on its Tarion TKA01-L desk-mount stand), `lab_lights.usd`, `paper_cube.usd` (5.2 cm
  cube), `food_bowl.usd` (square container with five box colliders) and `lab_scene.usd`, which assembles them
  with the xArm7 and its wrist depth camera for viewing in Isaac Sim. The assembly opens with the gripper
  pointing sideways as in the reference photo, its lower finger 64.3 cm above the tabletop, plus a
  guide-purpose measurement marker. `xarm_twin/lab.py` holds the bench, mount, cube and bowl dimensions,
  materials and scanned positions shared by `build_scene.py` and the `XArm7-LabPlace-*` tasks.
- `xarm_twin/cameras.py` holds each camera's calibrated colour intrinsics (rendered at 640 x 360, half the
  real 1280 x 720) and the poses of the wrist and overhead depth cameras. The overhead pose and intrinsics are
  read from `tabletop_scan.json`. `xarm_twin/sensors.py` turns them into Isaac Lab `CameraCfg`s. They use the
  OpenCV pinhole model, which RTX honours, because plain USD aperture offsets would drop the real off-centre
  principal point. `build_scene.py` authors the same attributes on the USD camera prims.
- `scripts/diagnostics/check_scene.py` loads that scene, checks resting heights, a cube drop into the bowl
  and what both depth cameras see, and writes four images to `logs/`.
- `scripts/diagnostics/check_scene_measurements.py` checks the assembled scene's measured dimensions,
  lower-finger clearance, four wall gaps, joint limits and matching joint anchors/drive targets, and that
  the overhead camera matches the RGB-D registration.

Sim-to-real checks. They read recorded real data and send nothing to the robot or the cameras:

- `scripts/diagnostics/check_real_kinematics.py` loads every recorded real joint configuration (manual
  trajectory, waypoint, hardware record; 65 samples) into the simulated arm and compares its TCP with the pose
  the controller reported. 2026-11-17: mean 2.3 mm, max 3.2 mm, orientation 0.23 degrees. That is about the
  controller's display precision, so the robot model, joint conventions and the 172 mm TCP agree with the real arm.
- `scripts/diagnostics/compare_overhead.py` renders the overhead camera in `XArm7-LabPlace-Cameras-v0` and
  compares it with the real one. Writes `logs/overhead_compare_*.png`. 2026-11-17 results:
  - Bench-top depth: rendered minus real median −0.1 mm, p90 6 mm.
  - Renderer vs analytic pinhole depth: 0.5 mm, so the principal point is honoured.
  - Table outline: 0.6% of bench pixels disagree.
  - Cube A's top: the real depth puts it at **63 mm**, against the modelled 52 mm cube. On 2026-11-30 a ruler
    measured the cube at 58 ± 2 mm on every side; the model now uses 58 mm, leaving about 5 mm to explain.
  - Arm: posed at the controller's 22:34 joints, the sim arm aligns best with the real 22:36 image when the
    base is shifted **+3.0 cm in x, −2.0 cm in y and −4 degrees in yaw** from the requested (0.701, 0) / 180.
    That pose is now the scene's base pose, and the fit at it returns zero offset (score 0.954).

## Tests

```
python -m pytest
```

These tests do not start the simulator. They check that the package imports without Isaac Lab loaded and
that the gym ids are registered.

## ACT pick-and-place

See the [xArm7 data, training, and deployment guide](docs/xarm7-data-training-deployment.md) for the recorded bench trials, simulation datasets, model checkpoints, and deployment status.

Record and replay the fixed cube-A-to-bowl-B task at 30 Hz with 120 Hz physics and the native 640×480 RGB
profiles of both D435i cameras. The ACT commands use a separate environment from Isaac Lab. The robot
interface for this workflow is [UFACTORY Studio](http://192.168.1.220:18333/control?lang=en&channel=prod)
through its browser controls and built-in exports. USB camera probes and captures run locally.

### One simulated episode

```powershell
$isaac = 'C:\IsaacLab3\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
& $isaac scripts/lab_place_expert.py --record-root outputs/act/pilot
& $isaac scripts/act_pipeline.py audit outputs/act/pilot/episode-0000 --report outputs/act/pilot-audit.json
& $isaac scripts/lab_place_expert.py --replay outputs/act/pilot/episode-0000 --label-lead 0 --record-root outputs/act/replays
& $isaac scripts/lab_place_expert.py --replay outputs/act/pilot/episode-0000 --label-lead 1 --record-root outputs/act/replays
& $isaac scripts/act_pipeline.py compare-replays outputs/act/pilot/episode-0000 outputs/act/replays/replay-0 outputs/act/replays/replay-1 --report outputs/act/replay-comparison.json
```

Each raw sample retains both RGB frames, the measured state, and the simulation tick. After each action
the recorder also retains that action's original request, resolved targets for all physics substeps, and
cube pose. The last sample is captured before the automatic reset. A successful episode includes a lift
and at least one second with the cube in the bowl and the TCP clear. Use a new output directory for each
run. Supply `--start-joints path/to/start.json` with an array of seven verified bench joint angles in degrees
for mixed-data collection and policy evaluation. Replay restores the start angles stored with its episode.

### Export and test ACT

Use the sibling `so101-lerobot-sim2real` LeRobot 0.6.1 checkout at
`a99f1f756d19ca61c472414720af7aedb748418d`. From this repository:

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path (Get-Location) '.venv'
uv sync --project ../so101-lerobot-sim2real --locked --extra training --no-install-project --python 3.12
(Resolve-Path ../so101-lerobot-sim2real/src).Path | Set-Content .venv/Lib/site-packages/xarm_local_lerobot.pth -Encoding ascii
$act = '.\.venv\Scripts\python.exe'
& $act scripts/act_pipeline.py export outputs/act/pilot-dataset outputs/act/pilot/episode-0000 --lead 1 --pilot
& $act scripts/act_pipeline.py train outputs/act/pilot-dataset outputs/act/smoke-train --smoke
$checkpoint = 'outputs/act/smoke-train/checkpoints/last/pretrained_model'
& $act scripts/act_pipeline.py evaluate-heldout $checkpoint outputs/act/pilot-dataset --smoke
& $isaac scripts/lab_place_expert.py --policy $checkpoint --lerobot-python $act --record-root outputs/act/policy-smoke
& $act scripts/act_pipeline.py evidence outputs/act/replays/replay-1 outputs/act/evidence
```

The smoke checkpoint exercises training, reload, and one simulated rollout. The task result comes from
the rollout's success flag. The export audit verifies numeric rows and decoded RGB at selected raw
sample indices. To test the effect of the idle tail, export the simulation pilot to a fresh output
directory with `--pilot --trim-settled-tail`. This keeps one second of the final uninterrupted release
and records the exclusive raw-frame boundary in the dataset manifest. The raw recording still contains
every frame. Use the trimmed dataset with `evaluate-heldout --smoke` for both checkpoints to compare them
on the same target frames.

For mixed training, pass eight successful raw episode directories from each source to
`export` with the validated label lead and omit `--pilot`. Export reserves the last episode supplied from
each source for validation and writes training and validation as separate datasets. Use `train` without
`--smoke` for the final checkpoint, then run `evaluate-heldout` on the validation split.

### Camera monitoring and Studio data

```powershell
.\scripts\verify_act.ps1 -Episode outputs/act/pilot/episode-0000 -Dataset outputs/act/pilot-dataset -ProbeCameras -Repeat 3
```

Each verification pass runs the software tests, validates selected raw and exported data, and checks
both cameras when requested. `-Repeat 0` runs passes until interrupted or a check fails. The camera test
uses the RealSense SDK installed in the Isaac environment or staged under `logs/camera_sdk`.

### ACT camera optics calibration

The native ACT cameras load [the measured optics and mounts](assets/calibration/act_camera_optics.json).
Both 640×480 RGB profiles report zero distortion coefficients. The overhead mount was fitted from native
stereo depth and tabletop texture, using the archived scan as the bench frame. The wrist mount uses the
same tabletop features and a stationary Studio pose sampled before, during, and after the USB capture.
ACT rendering uses eight RTX bounces for the transparent bowl. Use `--glass-bounces 3` on the renderer
check to reproduce the earlier, darker rendering. The brightness check uses a patch in the RGB
image. Measuring the bowl material's physical index of refraction requires a separate optical setup.

```powershell
& $isaac scripts/diagnostics/inspect_cameras.py --sdk-path logs/camera_sdk --output outputs/act/camera-optics/paired --rgb-size 640 480 --warmup-frames 28 --save-rgbd-samples 24
& $act scripts/diagnostics/fit_camera_mounts.py outputs/act/camera-optics/paired outputs/act/camera-optics/fit-paired --studio-poses outputs/act/camera-optics/studio-pose.jsonl --controller-config assets/calibration/hardware/20261113T223406Z/controller.json
& $isaac scripts/diagnostics/render_camera_optics.py outputs/act/camera-optics/paired outputs/act/camera-optics/rendered
```

The Studio JSONL contains visible readouts with `host_unix_ms`, `joints_deg`, and `tcp_mm_deg` and must
bracket the USB capture. The fit reserves separate tabletop regions for evaluation. The renderer check
reads the actual camera matrices and scores depth at the same pose. Mixed training requires simulation
episodes recorded with the current camera calibration.

### Real demonstrations in Studio

Use Studio hand-guiding for the first bench episode, with supervised Studio waypoint playback as the
fallback. Use `act_pipeline.py cameras --capture <directory> --seconds <duration>` while the operator records
in Studio. The offline `ingest-studio` command accepts a CSV derived from a verified Studio export.
It rotates USB wrist RGB by 180° so the jaws enter from the top in the ACT images, matching simulation.
The USB capture preserves the native orientation. Isaac Lab uses the corresponding rotated principal point.
The CSV requires `time_unix_s`, `joint1_deg` through `joint7_deg`, a measured `gripper_position`, and
`phase` from `hover`, `descend`, `grasp`, `lift`, `carry`, `lower`, `release`, or `retreat`.
Preserve the original export and record the verified alignment to the camera system clock with
`--clock-offset-s`. Pass the measured gripper endpoints with `--open-position` and `--closed-position`,
and mark successful trials with `--verified-success` after video review.

The `ingest-report` command uses the controller's read-only 100 Hz report instead of a Studio export. Record
the report with `scripts/diagnostics/record_controller_report.py` while the cameras capture. The command takes
the report directory, the camera capture, and a jaw track CSV. The jaw track has `time_unix_s` and
`gripper_position` on the host clock, plus an optional `phase` column. The report carries no gripper value,
so name the jaw track's origin with `--jaw-source`. The wrist frames set the timeline. Joints are read at
each frame time minus `--camera-minus-report-s`; bench session 01 pooled this delay to -0.0308 s. Jaw and phase
hold their last reading. Frames outside the report or the jaw track are trimmed. The command refuses a report
with skipped samples, one under 400 packets, and any dropped camera frame. The raw report, jaw track and capture
manifest are copied into the episode.

```powershell
& $act scripts/act_pipeline.py ingest-report $s/report-take-01 $s/take-01/cameras $s/take-01/jaw.csv `
    outputs/act/final/real-00 --camera-minus-report-s -0.0308 --open-position $jawOpen `
    --closed-position $jawClosed --jaw-source "<how the jaw was read>" --verified-success
```

Actual Studio exports and live deployment still need bench verification. The archived Studio status reports
contain 1.90 Hz joint measurements, and the gripper query is from a separate session. Real collection needs
a Studio export with measured joint and gripper positions and alignable timestamps. A physical ACT
trial additionally needs a verified live target and feedback path through Studio and bench approval.

## Hardware verification

The [2026-11-13 hardware record](assets/calibration/hardware/20261113T223406Z/VERIFICATION.md)
contains live arm/control-box identities, firmware, mounting and tool settings, gripper firmware/position
reads, and working RGB/depth checks for both D435i cameras. It remains partial: physical mounting,
bracket/cable inspections and the complete wrist assembly's measured payload/COM need confirmation.
The configured 0.82 kg / [0, 0, 48] mm exactly matches the default gripper preset; camera/bracket inclusion
has not been verified. Both cameras were detected over USB 3.2, with different firmware versions.

## Manual arm recordings

`assets/calibration/manual_waypoints/` preserves manually identified physical-arm poses. The
`cube_grasp_ready` waypoint records the user's cube-grasp position on **192.168.1.220**, including
all seven joint angles, TCP pose, tool/world offsets and the original controller reports. Positions
are in millimetres and angles in degrees. The grasp label is user-provided; gripper opening was not
reported. This waypoint does not contain the movement that preceded its capture.

To record another waypoint or a timed trajectory while moving the arm in UFactory Studio:

```powershell
.\scripts\record_arm_trajectory.ps1 -Label next_waypoint
.\scripts\record_arm_trajectory.ps1 -DurationSeconds 60 -Label cube_pick
```

Each call creates a separate timestamped directory under `assets/calibration/manual_trajectories/`
with `reports.jsonl` and `manifest.json`. Reports include host UTC receipt timestamps and elapsed
seconds. The controller's own time is retained verbatim and its timezone is unknown. The recorder
receives Studio status reports and sends connection heartbeats; it sends no robot or gripper commands.
Sampling follows Studio's reporting rate and displayed precision, so these are demonstration records,
not fixed-rate servo trajectories or instructions to replay them. A zero-duration capture stops at the
first status report. The first `cube_grasp_manual` session also includes `trajectory.csv` and
`summary.json` for inspection.

## Modelling notes

- **Physical overhead scan:** `assets/calibration/tabletop_scan.json` overrides A/B XY placement on
  rebuild. A is at **(0.107, 0.244) m** and B at **(0.102, -0.081) m** in the tabletop frame.
  RealSense D435i **134322070512** supplied 20 aligned depth frames and RGB. Registration fits the
  wood tabletop and its adjoining long/short edges at scene corner **(-0.120, -0.221) m**.
  The plane residual is **1.68 mm**, not an absolute placement-accuracy claim. Transparent bowl depth
  is unreliable, so its centre uses the visible rim outline at the retained 65 mm rim height.
  Treat placement as approximate at centimetre scale. Dimensions, orientations and resting heights
  are retained. This supersedes the photo-derived A/B placement and distances described below.
  Since 2026-11-17 the overhead camera's pose and intrinsics are also taken from this registration (the
  scan's 1280 x 720 colour frame, half-scaled). The camera was not moved between the scan and the
  2026-11-13 hardware record: both views match. Capture and analysis are in `logs/physical_scan/`.
- Active scene arm: **192.168.1.220**. The table is **92.4 x 183.1 cm**. J1 is at the
  image-fitted position **X = 73.1 cm, Y = -2.0 cm, yaw 176 degrees** (requested: X = 70.1 cm, Y = 0,
  yaw 180), **7.3 cm** inside the +X long edge and **22.1 cm** from
  the left short edge. The scene origin remains the previous base location. The assembly is raised
  76 cm so its floor is at world Z = 0; scene metadata records measurements in the tabletop frame.
- The photo review of **IMG_2472 through IMG_2478** places the robot and camera clamp on the **same
  +X edge**, with A/B at the **opposite -X edge**. This corrects the earlier interpretation of the photo's
  top edge. B's outer rim is **14.3 cm** from that edge and its bottom-right rim envelope corner is
  **53 cm from the photo-reference J1 at X = 58.3 cm**; A's nearest side is **18 cm** from the same edge. B is left of A (+Y points right
  in the reference top view). Their **38.4 cm** sideways separation and B's **15 cm** rim size are estimates.
- A/B and the camera retain their positions after the base translation. The mounting plate and robot
  cabling follow J1. The current J1-to-B corner distance is approximately **55.4 cm** (scanned B, fitted J1).
- The clamp is **56 cm horizontally from the photo-reference J1**, approximately **54.8 cm** from
  the translated J1. Its pole is **55 cm** from clamp base to
  shoulder; shoulder-to-elbow and elbow-to-wrist links are each **26.4 cm**. The boom reaches inward
  and **45 degrees left** (scene yaw -135 degrees), with an estimated **42 cm** horizontal projection.
  The photo-estimated 81.2 cm lens height and -135 degree boom are superseded by the registration:
  lens at **(0.363, 0.235, 0.853) m**, looking along (-0.34, -0.30, -0.89). With the taped clamp
  position and link lengths, the stand cannot reach that pose: it falls **6.4 cm** short. The built stand
  lengthens its ball-head stem and the build prints a warning. One of the tape measurements is off; the
  camera pose is the trusted one. The camera-to-robot transform still depends on the unsurveyed base pose.
- Base pose source (applied 2026-11-17): two independent sources put J1 a few centimetres from the requested
  (0.701, 0) / 180 degrees.
  - The overhead image fit puts it at (0.731, -0.020) m and yaw 176 degrees (5 mm / 1 degree grid).
  - With that pose, the TCP the real controller lowered into B lands 1.0 cm from B's scanned centre,
    against 2.9 cm with the requested pose.
  - It is not a survey; a TCP-touch survey of table corners would replace it.
- The arm uses the **recorded .220 joint posture as the IK seed**, with flange XY approximately
  **(48 cm, -14 cm)** in its own base frame. The target preserves **64.3 cm clearance at the lowest
  finger mesh point**, a horizontal finger direction and sideways opening. It closely retains the
  photographed shoulder/elbow configuration instead of the earlier arbitrary folded pose. The wrist
  camera has its metal bracket, adjustment slots, lens face and cable. The gripper drive remains at an
  estimated **21.1 degrees**. This is a saved scene pose, not a command to the physical arm.
- `scripts/scene_details.py` adds deterministic butcher-block and wrinkled-paper textures, blue A/B
  cards, a clear bowl with rolled rim, camera lens panels and rear fins, plate slots and bolts, cable
  routing, a black vented equipment tower, pump bottle, mini tripod, nearby grey desk, storage cabinet,
  wall monitor/whiteboard, blinds, suspended cable trays and strip lights. These details are estimated from the photos;
  unrelated personal text in the background is not reproduced. Generated textures live in
  `assets/usd/textures/` and use relative references. The equipment tower has a static box collider;
  trim, labels, cable geometry and other decorative props do not add rigid bodies or colliders.
- Unmeasured room geometry remains approximate: **76 cm** table height, **4.4 cm** thickness and four
  **2.6 m** walls around a **2.924 x 3.831 m** interior. Walls remain 1 m from the tabletop edges; nearby
  equipment occupies some of that space. These room dimensions are not a surveyed reconstruction.
  `scripts/diagnostics/render_scene_views.py` saves front, opposite, detail, plan and room images to
  `logs/photo_scene_*.png` without advancing physics. Use these alongside the original photographs.

- The lab's arms are xArm 7s (controller type 7, firmware v2.7.1) at 192.168.1.220 and 192.168.1.241. The
  TCP offset (172 mm along the flange z-axis) and tool payload (0.82 kg, centre of mass 48 mm out) in
  `xarm_twin/assets.py` were read from the controller at 192.168.1.241 and verified by a read-only report
  from **192.168.1.220** for the current scene. Both report zero TCP orientation and base/world offsets.

- Gravity is disabled on the robot links to stand in for the real controller's gravity compensation.
  Joint torques in simulation therefore carry no gravity load.
- Drive gains in `xarm_twin/assets.py` are starting values, not yet fitted to the real arm.
- `TCP_OFFSET`, `GRIPPER_OPEN` and `GRIPPER_CLOSED` in `xarm_twin/assets.py` are the single source for the
  tool geometry; the env, the expert and the diagnostics all import them.
