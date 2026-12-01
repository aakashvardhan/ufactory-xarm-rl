# Target-Free Wrist Calibration (Table Plane + Tabletop Landmarks) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure the wrist camera mount (`gripper_from_camera`) without any printed target. Use the bench table, seen by the wrist D435i's own depth from several tilted poses, as the calibration plane. Separately estimate the base's in-plane offset (x, y, yaw) from existing tabletop texture landmarks, and score both on held-out poses.

**Architecture:**
- **Mount from the table plane.** At each stationary pose, the wrist depth gives the table plane in the ACT camera frame: a unit normal and a distance. The table is a fixed plane in the robot base frame, so across poses with different wrist tilts a closed-form solve plus Levenberg–Marquardt refinement recovers all six mount parameters, together with the table's height and tilt in the base frame.
- **What the plane can't see.** The base's x, y and yaw don't change the plane, so they can't leak into the mount fit. They are estimated afterwards from the wood-grain landmarks that `check_wrist_tabletop.py` already extracts (bench XY from the calibrated overhead ↔ observed wrist pixel), with the mount held fixed.
- **Outputs.** A candidate optics file only when the held-out poses improve. A base report that is never applied.
- **Clearance monitor.** A live, read-only monitor uses the same wrist depth to estimate how far the gripper fingertips are above the table, and warns the operator before contact.

**Tech Stack:** Python 3.12, numpy, OpenCV, the existing RealSense probe (`inspect_cameras.py`), Node (Studio capture), pytest.

**Spec:** `ACT_HANDOFF.md`, section "1. Establish a measured wrist projection" (and the Camera profiles and Geometry issue rows). The user has ruled out any printed target, so the ChArUco board and survey steps of that section are replaced by the wrist-depth table plane and the existing tabletop landmarks. Evidence: `outputs/act/real-reference/wrist-tabletop-registration.md`. Supersedes `2026-11-30-wrist-charuco-calibration.md` and `2026-11-30-wrist-handeye-calibration.md`.

## Global Constraints

- **No printed or placed target.** Only the bench table, its texture, and the existing cube and bowl.
- **Interpreters.** Tests: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q` from the repo root (11 pass today; tests may import `scripts.diagnostics.*`, as `check_wrist_tabletop.py` already does). Analysis scripts: `.venv\Scripts\python.exe` (`$act`). Renders: Isaac Python. Set `$env:PYTHONUTF8 = '1'`.
- **No new dependencies.** numpy, OpenCV and Pillow only (no scipy; `.venv` is `uv sync`ed from the sibling lockfile).
- **Never command either arm.** All scripts are read-only. The lab operator sets every pose by hand-guiding in Studio Manual Mode.
- **Preserve originals.** New output directories only. Nothing writes inside a capture directory; derived outputs go to siblings `C-render/` and `C-tabletop/`. `act_camera_optics.json` changes only in Task 7's promotion step, after archiving. `xarm_twin/lab.py` is never edited.
- **Orientation exactly once.** `fit_camera_mounts.Capture` already converts depth points into the ACT camera frame (180° for `gripper_cam` `250122074608`). Do not flip again.
- **Frames.** Bench frame as in `lab.py`. Studio TCP is `[mm, deg]` with R = Rz·Ry·Rx in the base frame, zero world offset, translation-only TCP offset. Transforms are 4×4, `<to>_from_<from>`, in metres. A plane `(n, o)` means `n·p + o = 0`, with `n` a unit vector pointing to the camera's side and `o > 0` the camera's distance from it.
- **Depth limits.** The D435i stops measuring below about 0.2 m, and `Capture` discards depth outside 0.20–1.30 m. Training poses keep the wrist camera at least 0.25 m from the table. A depth-scale bias of about 1% shifts distances by about 3 mm at 0.3 m; record it as a limitation and do not correct it.
- **Clearance is advisory.** The fingertip-clearance monitor (Task 6) reads the wrist depth stream only. It warns the operator and cannot stop the arm. Any doubt (too little valid depth, no plane found) reports STOP, never a stale OK. A RealSense device serves one process at a time, so the monitor must exit before each capture.
- **Tape reference** (user photo `IMG_2630.jpeg`, 2026-11-30, tool vertical, fingers open): wrist camera lens face about 180 mm above the table, fingertip pads about 54 mm, read from the photo with about ±5 mm parallax.
- **Targets (spec).** Held-out pixel median < 5 px is the initial aim (`TARGET_MEDIAN_PX = 5.0`). The mount is selected only if the held-out plane residuals improve and the held-out landmark pixels are no worse. Otherwise the old calibration is carried forward and no candidate is written.
- **Git.** Branch `wrist-plane`. This plan modifies **untracked** files (`act_data.py`, `render_studio_pose.py`, `check_wrist_tabletop.py`, `fit_camera_mounts.py`). The commit steps assume the user approved a baseline commit of the untracked ACT files before Task 1; otherwise skip them.

## Review Focus

1. **The operator only rolls the wrist (joint 7) or only translates it.** A roll about the table normal leaves the plane unchanged, so the mount is unobservable. The solve must refuse, naming tilt diversity. *Pinned in Task 3, `test_plane_solve_refuses_views_without_tilt_diversity`.*
2. **The wrist is closer than the D435i's minimum range, or the cube and gripper fill the view.** No plane can be fitted; the error must say so instead of a numpy crash. *Pinned in Task 2, `test_too_close_table_is_refused`.*
3. **Hand-guided arm creeping during the capture.** The RGB-D frames must be bracketed by identical Studio readings. *Pinned in Task 2, `test_rgbd_pose_requires_a_stationary_bracketing_studio_reading`.*
4. **The 180° wrist flip missed or doubled in the plane normal.** *Pinned in Task 2, `test_wrist_plane_is_reported_in_the_rotated_act_camera_frame`.*
5. **The gripper close enough to the table that the wrist depth goes invalid, or the view blocked by the cube or a hand.** The clearance monitor must report STOP, never the last good reading. *Pinned in Task 6, `test_missing_depth_is_a_stop`.*

---

### Task 1: Shared geometry and the flange refactor

**Files:**
- Create: `xarm_twin/wrist_calibration.py`
- Create: `tests/calibration_fixtures.py`
- Modify: `scripts/diagnostics/check_wrist_tabletop.py:34-45`: `studio_prediction` returns `bench_from_gripper(sample["tcp_mm_deg"], controller) @ X`
- Modify: `scripts/diagnostics/fit_camera_mounts.py:253-264`: `studio_mount` uses `mount = bench_from_gripper(pose["tcp_mm_deg"], status)`, keeping its checks and return value
- Test: `tests/test_wrist_calibration.py`

**Interfaces:**
- Produces:
  - `base_from_gripper(tcp_mm_deg, controller_status) -> (4,4)`. Rotation Rz·Ry·Rx; translation `(tcp_xyz - R @ offset_xyz) / 1000`. It raises `ValueError` containing "translation-only" on a non-zero world offset or TCP rotation offset.
  - `bench_from_base_lab() -> (4,4)` from `lab.ROBOT_POS` and `lab.ROBOT_QUAT`.
  - `bench_from_gripper(tcp, status) = bench_from_base_lab() @ base_from_gripper(tcp, status)`.
  - `act_matrix(camera) -> (3,3)` from `act_camera_intrinsics`.
  - `project(matrix, frame_from_camera, points (N,3)) -> (N,2)`; raises `ValueError` containing "behind the camera" if any depth ≤ 0.
  - `pose_delta(a, b) -> (mm, deg)` of `inv(a) @ b`.
  - `pose_vector(T) -> (6,)` (rotation vector, translation) and its inverse `pose_matrix(v)`.
  - `score_pixels(predicted, observed) -> {"points", "span_xy_px", "median_px", "p90_px", "max_px", "median_dx_px", "median_dy_px"}`, with signed values `observed - predicted`.
  - `levenberg_marquardt(residuals, x0, iterations=200) -> (x, cost)`:

```python
def levenberg_marquardt(residuals, x, iterations=200):
    r = residuals(x); cost = r @ r; damping = 1e-3
    for _ in range(iterations):
        jac = np.column_stack([(residuals(x + e) - residuals(x - e)) / 2e-6 for e in np.eye(len(x)) * 1e-6])
        normal = jac.T @ jac
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)), -jac.T @ r)
        trial = residuals(x + step)
        if trial @ trial < cost:
            x, r, cost, damping = x + step, trial, trial @ trial, damping / 10
            if np.linalg.norm(step) < 1e-10:
                break
        else:
            damping *= 10
    return x, cost
```

- [ ] **Step 1: Write the fixtures and failing tests.** `tests/calibration_fixtures.py` (later tasks append to it):

```python
import json
from pathlib import Path

import cv2
import numpy as np

from xarm_twin.act_data import ACT_CAMERA_OPTICS
from xarm_twin.wrist_calibration import act_matrix

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = json.loads((ROOT / "assets/calibration/hardware/20261113T223406Z/controller.json")
                        .read_text(encoding="utf-8"))["status"]
EXISTING = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
K = act_matrix("gripper_cam")


def rotation(axis, deg):
    axis = np.asarray(axis, dtype=float)
    return cv2.Rodrigues(np.radians(deg) * axis / np.linalg.norm(axis))[0]


def transform(rot=np.eye(3), pos=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, pos
    return pose


def look_at(eye, target, up=(1.0, 0.0, 0.0)):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, up); x /= np.linalg.norm(x)
    return transform(np.column_stack((x, np.cross(z, x), z)), eye)


def perturb(pose, mm, deg):
    return pose @ transform(rotation((0.6, 0.8, 0.0), deg), np.array([0.6, 0.0, 0.8]) * mm / 1000)
```

`tests/test_wrist_calibration.py`:

```python
import numpy as np
import pytest

from calibration_fixtures import CONTROLLER, EXISTING, K, look_at, rotation, transform
from xarm_twin.act_data import ACT_CAMERA_OPTICS
from xarm_twin.wrist_calibration import bench_from_gripper, levenberg_marquardt, pose_delta, project, score_pixels


def test_flange_transform_reproduces_the_stored_wrist_pose():
    predicted = bench_from_gripper(ACT_CAMERA_OPTICS["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ EXISTING
    np.testing.assert_allclose(predicted, ACT_CAMERA_OPTICS["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)


def test_flange_transform_rejects_rotated_tcp_offsets():
    with pytest.raises(ValueError, match="translation-only"):
        bench_from_gripper([0] * 6, {"xarm_tcp_offset": [0, 0, 172, 0, 0, 10], "xarm_world_offset": [0] * 6})


def test_projection_hits_the_principal_point_and_refuses_points_behind():
    camera = look_at((0.4, 0.1, 0.3), (0.4, 0.1, 0.0))
    np.testing.assert_allclose(project(K, camera, [[0.4, 0.1, 0.0]]), [[K[0, 2], K[1, 2]]], atol=1e-9)
    with pytest.raises(ValueError, match="behind the camera"):
        project(K, camera, [[0.4, 0.1, 0.5]])


def test_pose_delta_reports_translation_and_rotation():
    moved = transform(rotation((0, 0, 1), 2.0), (0.003, 0.004, 0.0))
    assert pose_delta(np.eye(4), moved) == pytest.approx((5.0, 2.0))


def test_score_reports_signed_shift():
    predicted = np.array([[10.0, 10.0], [100.0, 50.0], [300.0, 200.0]])
    result = score_pixels(predicted, predicted + [2.0, -3.0])
    assert result["points"] == 3 and result["median_px"] == pytest.approx(np.sqrt(13))
    assert (result["median_dx_px"], result["median_dy_px"]) == pytest.approx((2.0, -3.0))
    assert result["span_xy_px"] == pytest.approx([290.0, 190.0])


def test_levenberg_marquardt_solves_a_nonlinear_fit():
    t = np.linspace(0, 1, 20)
    x, cost = levenberg_marquardt(lambda p: p[0] * np.exp(p[1] * t) - 2.0 * np.exp(-1.5 * t), np.array([1.0, 0.0]))
    np.testing.assert_allclose(x, [2.0, -1.5], atol=1e-6)
    assert cost < 1e-12
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.wrist_calibration'`

- [ ] **Step 3: Implement `xarm_twin/wrist_calibration.py`** per the Interfaces block. Then point the two scripts at `bench_from_gripper`. Check: `.venv\Scripts\python.exe -c "import scripts.diagnostics.check_wrist_tabletop, scripts.diagnostics.fit_camera_mounts"` exits 0.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/wrist_calibration.py tests/calibration_fixtures.py tests/test_wrist_calibration.py scripts/diagnostics/check_wrist_tabletop.py scripts/diagnostics/fit_camera_mounts.py
git commit -m "feat: shared wrist geometry and LM solver"
```

---

### Task 2: Stationary RGB-D capture and the wrist table plane

**Files:**
- Modify: `scripts/diagnostics/capture_studio_pose.cjs:95-126`: optional `--rgbd` flag
- Create: `scripts/diagnostics/wrist_plane_capture.py`
- Test: `tests/test_wrist_plane_capture.py`

**Interfaces:**
- Consumes: `fit_camera_mounts.Capture(root, serial, probe, role)` (exposes `.normal`, `.distance`, `.check_points`) and `fit_camera_mounts.studio_mount(studio_path, controller_path, probes) -> (mount, capture_pose)`; `act_data.CAMERAS`.
- Produces:
  - `capture_studio_pose.cjs <out> [--rgbd]`. With `--rgbd`, after the 2 s RGB capture succeeds, the script runs `.venv/Scripts/python.exe scripts/diagnostics/inspect_cameras.py --sdk-path logs/camera_sdk --output <out>/rgbd --probe-frames --rgb-size 640 480 --save-rgbd-samples 30`. Studio rows keep being recorded until it exits, with a 30 s budget. Factor the existing spawn-and-poll loop into one `runWhileRecording(args, budgetIterations)` helper used by both commands. Usage: `node scripts/diagnostics/capture_studio_pose.cjs <new output directory> [--rgbd]`.
  - `@dataclass RgbdPose(studio: dict, probes: dict[str, dict], rgbd_root: Path, started_at_utc: str)`.
  - `load_rgbd_pose(capture: Path, controller_path: Path) -> RgbdPose`. It reads `capture/rgbd/cameras.json` and calls `studio_mount(capture / "studio-pose.jsonl", controller_path, probes)`, so it inherits that function's bracketing and "not stationary" checks.
  - `@dataclass PlaneObservation(normal: np.ndarray (3,), distance_m: float, check_rms_mm: float, samples: int)`.
  - `table_plane_observation(rgbd_root: Path, probe: dict) -> PlaneObservation`, built from `Capture(rgbd_root, CAMERAS["gripper_cam"], probe, "gripper_cam")`. `check_rms_mm` is the RMS distance of `check_points` (the odd frames) to the plane. Any `ValueError` from `Capture` is re-raised as `ValueError(f"No usable tabletop plane in the wrist depth ({error})")`, and so is a numpy `ValueError` from an empty cloud.

- [ ] **Step 1: Write the failing tests** in `tests/test_wrist_plane_capture.py`

```python
import json

import numpy as np
import pytest

from scripts.diagnostics.wrist_plane_capture import load_rgbd_pose, table_plane_observation
from xarm_twin.act_data import CAMERAS

DEPTH = {"fx": 420.0, "fy": 420.0, "ppx": 424.0, "ppy": 240.0}


def lens(width, values):
    return {"width": width, "height": 480, "fps": 30, "intrinsics": {**values, "coeffs": [0.0] * 5}}


def write_plane_probe(root, normal, offset, frames=4):
    """Native D435i frames of the plane normal·p + offset = 0, with the normal toward the camera."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    rows, cols = np.indices((480, 848))
    rays = np.stack(((cols - DEPTH["ppx"]) / DEPTH["fx"], (rows - DEPTH["ppy"]) / DEPTH["fy"], np.ones(cols.shape)), -1)
    z16 = np.rint(-offset / (rays @ normal) * 1000).astype(np.uint16)
    np.savez(root / "plane_rgbd.npz", rgb=np.zeros((frames, 480, 640, 3), np.uint8),
             depth_z16=np.repeat(z16[None], frames, 0), aligned_depth_z16=np.zeros((frames, 480, 640), np.uint16))
    return {"active_profiles": {"stream.color": lens(640, {"fx": 600.0, "fy": 600.0, "ppx": 320.0, "ppy": 240.0}),
                                "stream.depth": lens(848, DEPTH)},
            "depth_to_color_extrinsics": {"rotation_column_major": [1, 0, 0, 0, 1, 0, 0, 0, 1], "translation_m": [0, 0, 0]},
            "depth_scale_m": 0.001, "raw_rgbd_samples": "plane_rgbd.npz",
            "frames": [{"host_unix_ns": (1000 + i) * 10**6} for i in range(frames)]}


def test_wrist_plane_is_reported_in_the_rotated_act_camera_frame(tmp_path):
    plane = table_plane_observation(tmp_path, write_plane_probe(tmp_path, (0.2, 0.1, -1.0), 0.30))
    # The wrist image is rotated 180 degrees, so x and y of the native normal flip exactly once.
    np.testing.assert_allclose(plane.normal, np.array([-0.2, -0.1, -1.0]) / np.linalg.norm([0.2, 0.1, -1.0]), atol=2e-3)
    assert plane.distance_m == pytest.approx(0.30, abs=5e-4)
    assert plane.check_rms_mm < 1.0


def test_too_close_table_is_refused(tmp_path):
    with pytest.raises(ValueError, match="tabletop plane"):
        table_plane_observation(tmp_path, write_plane_probe(tmp_path, (0.0, 0.0, -1.0), 0.15))


def write_capture(root, moving=False):
    capture = root / "pose"
    (capture / "rgbd").mkdir(parents=True)
    probe = {"frames": [{"host_unix_ns": (5000 + i) * 10**6} for i in range(4)]}
    inventory = {"started_at_utc": "2026-12-01T00:00:00+00:00",
                 "cameras": [{"info": {"serial_number": serial}, "frame_probe": probe} for serial in CAMERAS.values()]}
    (capture / "rgbd" / "cameras.json").write_text(json.dumps(inventory), encoding="utf-8")
    rows = []
    for index, stamp in enumerate((4500, 5002, 5600)):
        joints = [10.0] * 7
        if moving and index == 1:
            joints[3] = 10.4
        rows.append({"host_unix_ms": stamp, "state": "Normal", "joints_deg": joints,
                     "tcp_mm_deg": [500, 0, 300, 180, 0, 0]})
    (capture / "studio-pose.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    controller = root / "controller.json"
    controller.write_text(json.dumps({"status": {"xarm_tcp_offset": [0, 0, 172, 0, 0, 0],
                                                 "xarm_world_offset": [0] * 6}}), encoding="utf-8")
    return capture, controller


def test_rgbd_pose_requires_a_stationary_bracketing_studio_reading(tmp_path):
    pose = load_rgbd_pose(*write_capture(tmp_path))
    assert pose.studio["tcp_mm_deg"] == [500, 0, 300, 180, 0, 0]
    assert set(pose.probes) == set(CAMERAS.values()) and pose.started_at_utc == "2026-12-01T00:00:00+00:00"
    with pytest.raises(ValueError, match="not stationary"):
        load_rgbd_pose(*write_capture(tmp_path / "moving", moving=True))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_plane_capture.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.diagnostics.wrist_plane_capture'`

- [ ] **Step 3: Implement `scripts/diagnostics/wrist_plane_capture.py`** per the Interfaces block.

- [ ] **Step 4: Add `--rgbd` to `capture_studio_pose.cjs`.** Check: `node --check scripts/diagnostics/capture_studio_pose.cjs` exits 0, and `node scripts/diagnostics/capture_studio_pose.cjs` with no arguments prints the new usage line and exits 2. The live run is verified in Task 7.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_plane_capture.py -q`
Expected: `3 passed`

- [ ] **Step 6: Commit**

```bash
git add scripts/diagnostics/capture_studio_pose.cjs scripts/diagnostics/wrist_plane_capture.py tests/test_wrist_plane_capture.py
git commit -m "feat: stationary wrist RGB-D capture and table-plane observation"
```

---

### Task 3: Plane-based mount solve

**Files:**
- Create: `xarm_twin/plane_hand_eye.py`
- Modify: `tests/calibration_fixtures.py` (append `synthetic_plane_views`)
- Test: `tests/test_plane_hand_eye.py`

**Interfaces:**
- Consumes: `bench_from_base_lab`, `pose_vector`, `pose_matrix`, `levenberg_marquardt` (Task 1).
- Produces:
  - `MIN_VIEWS = 6`; `MIN_TILT_SPREAD_DEG = 8.0`; `ANGLE_WEIGHT_M = 0.6` (an angular residual in radians is multiplied by this so it weighs like metres; it is the ratio of the modelled noise levels, 0.5 mm distance / 0.05° normal ≈ 0.57 m).
  - `@dataclass PlaneView(name: str, base_from_gripper: (4,4), normal_camera: np.ndarray | None, distance_m: float | None, studio_sample: dict = field(default_factory=dict))`. `None` means the plane was unavailable; only held-out views may have it.
  - `table_plane_lab() -> (normal (3,), offset float)`: bench z = 0 expressed in the base frame of `bench_from_base_lab()`. It is `((0, 0, 1), 0.010)` today.
  - `predict_plane(base_from_gripper, gripper_from_camera, plane) -> (normal_camera, distance_m)`. With `C = base_from_gripper @ gripper_from_camera`: `normal_camera = C_R.T @ n` and `distance = n · C_t + o`.
  - `tilt_spread_deg(views) -> float`. Let `a_i = R_iᵀ n_lab`, the table normal in each gripper frame. Centre the `a_i`, then take the second singular value divided by `sqrt(N)`, in degrees. It is near zero when the gripper only rolls about the table normal or only translates.
  - `@dataclass PlaneFit(gripper_from_camera: (4,4), plane: tuple[(3,), float], residuals: dict[str, {"angle_deg", "distance_mm"}], tilt_spread_deg: float, lean_spread_deg: float, translation_sigma_mm: float, offset_sigma_mm: float)`. Added after the final review: `lean_spread_deg` is the third singular value of the same centred `a_i`; below `MIN_LEAN_SPREAD_DEG = 3.0` the solve refuses with "lean diversity". The two sigmas are 1σ from `inv(JᵀJ)·rms²` at the solution (reported, not a gate).
  - `solve_plane_hand_eye(views) -> PlaneFit`. It raises `ValueError` containing "at least 6" below `MIN_VIEWS` views with a plane, and "tilt diversity" below `MIN_TILT_SPREAD_DEG`.
    1. **Rotation:** Kabsch/SVD for `R_X` minimising Σ‖R_X n_c,i − a_i‖² (camera-frame normals onto gripper-frame normals).
    2. **Translation and offset:** linear least squares on `(n_labᵀ R_i) t + o = d_i − n_lab · p_i` for `t_X` and `o`.
    3. **Refinement:** LM over 9 parameters: `pose_vector(X)` (6), the table tilt as a small rotation vector about base x and y applied to `n_lab` (2), and `o` (1). The residuals per view are `[(n_pred − n_meas) * ANGLE_WEIGHT_M, d_pred − d_meas]`.

- [ ] **Step 1: Append the fixture and write the failing tests.** Append to `tests/calibration_fixtures.py`:

```python
from xarm_twin.plane_hand_eye import PlaneView, predict_plane, table_plane_lab
from xarm_twin.wrist_calibration import bench_from_base_lab


def synthetic_plane_views(truth, plane=None, bench_from_base=None, count=12, tilt=True,
                          normal_noise_deg=0.0, distance_noise_mm=0.0, seed=0):
    """Wrist views around the cube area; tilted 15/45 deg toward 12 azimuths, or rolled only."""
    plane = table_plane_lab() if plane is None else plane
    bench_from_base = bench_from_base_lab() if bench_from_base is None else bench_from_base
    rng = np.random.default_rng(seed)
    views = []
    for index in range(count):
        azimuth = np.radians(30 * index)
        lean = np.radians(15 + 30 * (index % 2)) if tilt else 0.0
        eye = np.array([0.43 + 0.08 * np.cos(azimuth), 0.15 + 0.08 * np.sin(azimuth), 0.30 + 0.01 * index])
        forward = np.array([np.sin(lean) * np.cos(azimuth), np.sin(lean) * np.sin(azimuth), -np.cos(lean)])
        camera = look_at(eye, eye + forward)
        if not tilt:
            camera[:3, :3] = camera[:3, :3] @ rotation((0, 0, 1), 40 * index)  # roll about the vertical only
        base_from_gripper = np.linalg.inv(bench_from_base) @ camera @ np.linalg.inv(truth)
        normal, distance = predict_plane(base_from_gripper, truth, plane)
        noisy = rotation(rng.normal(size=3), normal_noise_deg) @ normal if normal_noise_deg else normal
        views.append(PlaneView(f"view-{index:02d}", base_from_gripper, noisy,
                               distance + rng.normal(0, distance_noise_mm / 1000)))
    return views
```

`tests/test_plane_hand_eye.py`:

```python
import numpy as np
import pytest

from calibration_fixtures import EXISTING, perturb, rotation, synthetic_plane_views
from xarm_twin.plane_hand_eye import solve_plane_hand_eye, table_plane_lab
from xarm_twin.wrist_calibration import pose_delta


def test_lab_table_plane_sits_one_plate_below_the_base():
    normal, offset = table_plane_lab()
    np.testing.assert_allclose(normal, [0, 0, 1], atol=1e-12)
    assert offset == pytest.approx(0.010)


def test_plane_solve_recovers_mount_and_table_from_tilted_views():
    truth = perturb(EXISTING, mm=8, deg=3)
    plane = (rotation((1, 0, 0), 0.4) @ np.array([0.0, 0.0, 1.0]), 0.012)
    # Noise-free: the solver must land on the truth.
    exact = solve_plane_hand_eye(synthetic_plane_views(truth, plane))
    millimetres, degrees = pose_delta(exact.gripper_from_camera, truth)
    assert millimetres < 1e-6 and degrees < 1e-6 and exact.plane[1] == pytest.approx(0.012, abs=1e-9)
    # With D435i-like noise: about 3x the 1-sigma error of this geometry (1.26 mm, 0.075 deg, 0.076 deg, 1.03 mm).
    views = synthetic_plane_views(truth, plane, normal_noise_deg=0.05, distance_noise_mm=0.5)
    fit = solve_plane_hand_eye(views)
    millimetres, degrees = pose_delta(fit.gripper_from_camera, truth)
    assert millimetres < 4.0 and degrees < 0.25
    assert np.degrees(np.arccos(np.clip(fit.plane[0] @ plane[0], -1, 1))) < 0.25
    assert fit.plane[1] == pytest.approx(0.012, abs=3.5e-3)
    assert fit.tilt_spread_deg > 8.0 and set(fit.residuals) == {view.name for view in views}


def test_plane_solve_refuses_views_without_tilt_diversity():
    with pytest.raises(ValueError, match="tilt diversity"):
        solve_plane_hand_eye(synthetic_plane_views(EXISTING, tilt=False))


def test_plane_solve_needs_at_least_six_views():
    with pytest.raises(ValueError, match="at least 6"):
        solve_plane_hand_eye(synthetic_plane_views(EXISTING)[:5])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_plane_hand_eye.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.plane_hand_eye'`

- [ ] **Step 3: Implement `xarm_twin/plane_hand_eye.py`** per the Interfaces block.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_plane_hand_eye.py tests/test_wrist_calibration.py -q`
Expected: `10 passed`

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/plane_hand_eye.py tests/calibration_fixtures.py tests/test_plane_hand_eye.py
git commit -m "feat: solve the wrist mount from the table plane seen by wrist depth"
```

---

### Task 4: Base in-plane offset from tabletop landmarks

**Files:**
- Create: `xarm_twin/base_offset.py`
- Modify: `tests/calibration_fixtures.py` (append `synthetic_landmarks`)
- Test: `tests/test_base_offset.py`

**Interfaces:**
- Consumes: `bench_from_base_lab`, `project`, `levenberg_marquardt` (Task 1).
- Produces:
  - `MIN_LANDMARKS = 12` (total across views).
  - `@dataclass LandmarkSet(bench_xy: (K,2), px: (K,2))`, with bench z = 0 and pixels in the wrist ACT view.
  - `offset_base(dx_mm, dy_mm, dyaw_deg) -> (4,4)`, defined as `translate(dx, dy, 0) @ bench_from_base_lab() @ Rz(dyaw)`: a yaw about J1, then a shift in the bench frame.
  - `project_landmarks(bench_from_base, base_from_gripper, gripper_from_camera, matrix, bench_xy) -> (K,2)`.
  - `@dataclass BaseOffset(dx_mm: float, dy_mm: float, dyaw_deg: float, rms_px: float, points: int)`.
  - `fit_base_offset(views: Sequence[tuple[(4,4), LandmarkSet]], gripper_from_camera, matrix) -> BaseOffset`. LM over `(dx_mm, dy_mm, dyaw_deg)` from zero, with the mount held fixed. It raises `ValueError` containing "landmarks" when fewer than `MIN_LANDMARKS` points are supplied.

- [ ] **Step 1: Append the fixture and write the failing tests.** Append to `tests/calibration_fixtures.py`:

```python
from xarm_twin.base_offset import LandmarkSet, project_landmarks


def synthetic_landmarks(views, truth, bench_from_base, count=10, seed=0):
    """Wood-grain landmarks near the cube area, observed exactly; keyed by view name."""
    rng = np.random.default_rng(seed)
    marks = {}
    for view in views:
        bench_xy = np.array([0.43, 0.15]) + rng.uniform(-0.08, 0.08, (count, 2))
        marks[view.name] = LandmarkSet(bench_xy, project_landmarks(bench_from_base, view.base_from_gripper, truth, K, bench_xy))
    return marks
```

`tests/test_base_offset.py`:

```python
import pytest

from calibration_fixtures import EXISTING, K, synthetic_landmarks, synthetic_plane_views
from xarm_twin.base_offset import fit_base_offset, offset_base
from xarm_twin.wrist_calibration import bench_from_base_lab


def test_base_offset_recovers_a_shifted_and_rotated_base():
    true_base = offset_base(10.0, -4.0, 0.5)
    views = synthetic_plane_views(EXISTING, bench_from_base=true_base)[:4]
    marks = synthetic_landmarks(views, EXISTING, true_base)
    result = fit_base_offset([(v.base_from_gripper, marks[v.name]) for v in views], EXISTING, K)
    assert abs(result.dx_mm - 10.0) < 0.5 and abs(result.dy_mm + 4.0) < 0.5 and abs(result.dyaw_deg - 0.5) < 0.05
    assert result.rms_px < 1e-3 and result.points == 40


def test_base_offset_needs_enough_landmarks():
    views = synthetic_plane_views(EXISTING)[:2]
    marks = synthetic_landmarks(views, EXISTING, bench_from_base_lab(), count=5)
    with pytest.raises(ValueError, match="landmarks"):
        fit_base_offset([(v.base_from_gripper, marks[v.name]) for v in views], EXISTING, K)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_base_offset.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.base_offset'`

- [ ] **Step 3: Implement `xarm_twin/base_offset.py`** per the Interfaces block.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_base_offset.py -q`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/base_offset.py tests/calibration_fixtures.py tests/test_base_offset.py
git commit -m "feat: estimate the base in-plane offset from tabletop landmarks with the mount fixed"
```

---

### Task 5: Held-out evaluation, candidate optics and the fit CLI

**Files:**
- Modify: `xarm_twin/act_data.py:21-30`: move the module-level loop into `validate_optics(optics) -> None`, called on load
- Modify: `scripts/diagnostics/render_studio_pose.py:108-114`: add `"act_camera_calibration": ACT_CAMERA_CALIBRATION` and `"color_to_gripper_opencv": ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"]` to the report
- Create: `xarm_twin/plane_report.py`
- Create: `scripts/diagnostics/fit_wrist_plane.py`
- Test: `tests/test_plane_report.py`

**Interfaces:**
- Consumes: Tasks 1–4; `select_stationary_pose(capture)` from `render_studio_pose.py`; the landmark CSV written by `check_wrist_tabletop.py` (`bench_x_m, bench_y_m, observed_x_px, observed_y_px, …, heldout, inlier, homography_error_px`).
- Produces, in `plane_report.py`:
  - `TARGET_MEDIAN_PX = 5.0`.
  - `load_landmarks(csv_path) -> LandmarkSet`: rows with `inlier == "True"` only.
  - `check_render(pose_audit, studio_sample) -> None`. It raises `ValueError` containing "rerender" when `act_camera_calibration` or `color_to_gripper_opencv` is missing or differs from the current optics, or when the wrist `intrinsics_px` differ from `act_matrix("gripper_cam")` by more than 1e-3 px. It raises "different capture" when `pose_audit["studio_sample"] != studio_sample`.
  - `evaluate_plane_fit(train, heldout, existing, optics, controller, captured_at_utc, landmarks: dict[str, LandmarkSet] | None = None, isaac: dict[str, (4,4)] | None = None) -> tuple[dict, dict | None]`.
    1. Run `solve_plane_hand_eye(train)`.
    2. Plane scores per held-out view with a plane: `existing` (lab plane, existing mount) and `fitted` (fitted plane and mount), each `{"angle_deg", "distance_mm"}`. Views without a plane get `{"status": "unavailable"}`. Raise `ValueError` containing "held-out" if no held-out view has a plane.
    3. Base offset: `fit_base_offset` over the training views that have landmarks, when they total ≥ `MIN_LANDMARKS`; otherwise `{"status": "insufficient landmarks"}`.
    4. Pixel scores (`score_pixels`) per held-out view with landmarks:
       - `existing`: lab base with the existing mount;
       - `fitted_lab_base`: lab base with the fitted mount;
       - `fitted_measured_base`: `offset_base(...)` with the fitted mount, when the base was fitted;
       - `isaac_existing`: `isaac[name]`, and `isaac_fitted`: `isaac[name] @ inv(existing) @ X`, when an Isaac pose is given.

    The report is `{"plane_fit": {"color_to_gripper_opencv", "table_plane_base": {"normal", "offset_m"}, "table_tilt_deg", "table_offset_minus_lab_mm", "tilt_spread_deg", "train_residuals", "delta_from_existing": {"mm", "deg"}}, "heldout_plane": {...}, "heldout_plane_pooled": {key: {"median_angle_deg", "median_abs_distance_mm"}}, "base_in_plane": {...}, "heldout_px": {...}, "heldout_px_pooled": {...}, "selected", "meets_5px_target"}`.

    `selected` is "fitted" iff the pooled fitted median angle and median |distance| are both below existing **and**, when held-out landmarks exist, the pooled `fitted_lab_base.median_px ≤ existing.median_px`. `meets_5px_target` is `None` without landmarks. The candidate is built only when the fitted mount is selected:
    - `captured_at_utc` set to the argument;
    - `gripper_cam.color_to_gripper_opencv = X`;
    - `gripper_cam.color_to_bench_opencv = bench_from_gripper(optics["studio_pose"]["tcp_mm_deg"], controller) @ X`;
    - `gripper_cam.fit = {"method": "wrist-depth table plane", "views", "heldout", "tilt_spread_deg", "heldout_plane_pooled"}`;
    - `gripper_cam.previous = {"captured_at_utc", "color_to_gripper_opencv"}`.

    The candidate passes `validate_optics`, and `optics` is not mutated.
- CLI: `fit_wrist_plane.py --train C1 ... --heldout H1 [H2] --output DIR [--controller assets/calibration/hardware/20261113T223406Z/controller.json]`. For each capture it:
  1. calls `load_rgbd_pose` and `table_plane_observation`. A training plane failure is logged in `fit.json` and the pose is skipped (the solve then enforces `MIN_VIEWS`); a held-out failure gives `None`;
  2. computes `base_from_gripper` from the Studio TCP;
  3. loads landmarks from `C-tabletop/calibrated_overhead_rgbd-landmarks.csv` if present;
  4. for held-out captures with `C-render/pose-audit.json`, runs `check_render` against `select_stationary_pose(C)`'s sample and takes `isaac[name]` from `simulated_cameras.gripper_cam.color_to_bench_opencv`.

  `captured_at_utc` is the latest training `started_at_utc`. It writes into a new `DIR`:
  - `fit.json`: inputs, paths and SHA-256 hashes, per-pose planes and failures, the report;
  - `<heldout>-landmark-residuals.csv`;
  - `candidate-act_camera_optics.json` when one is returned.

  It prints `selected`, the pooled plane and pixel medians, and `base_in_plane`.

- [ ] **Step 1: Write the failing tests** in `tests/test_plane_report.py`

```python
import copy

import numpy as np
import pytest

from calibration_fixtures import CONTROLLER, EXISTING, K, perturb, synthetic_landmarks, synthetic_plane_views
from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, validate_optics
from xarm_twin.plane_report import check_render, evaluate_plane_fit, load_landmarks
from xarm_twin.wrist_calibration import bench_from_base_lab, bench_from_gripper

STAMP = "2026-12-01T00:00:00+00:00"


def evaluate(train_truth, held_truth):
    train = synthetic_plane_views(train_truth, normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    held = synthetic_plane_views(held_truth)[10:]
    marks = {**synthetic_landmarks(train, train_truth, bench_from_base_lab()),
             **synthetic_landmarks(held, held_truth, bench_from_base_lab(), seed=3)}
    return evaluate_plane_fit(train, held, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP, landmarks=marks)


def test_selection_adopts_a_mount_that_improves_the_heldout_poses():
    truth = perturb(EXISTING, mm=8, deg=3)
    report, candidate = evaluate(truth, truth)
    plane, pixels = report["heldout_plane_pooled"], report["heldout_px_pooled"]
    assert report["selected"] == "fitted" and report["meets_5px_target"]
    assert plane["fitted"]["median_angle_deg"] < plane["existing"]["median_angle_deg"]
    assert pixels["fitted_lab_base"]["median_px"] < pixels["existing"]["median_px"]
    assert abs(report["base_in_plane"]["dx_mm"]) < 1.0
    validate_optics(candidate)
    fitted = np.asarray(candidate["gripper_cam"]["color_to_gripper_opencv"])
    np.testing.assert_allclose(bench_from_gripper(candidate["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ fitted,
                               candidate["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)
    assert candidate["captured_at_utc"] == STAMP
    np.testing.assert_array_equal(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], EXISTING)


def test_selection_keeps_the_existing_mount_when_only_training_improves():
    report, candidate = evaluate(perturb(EXISTING, mm=8, deg=3), EXISTING)
    assert report["selected"] == "existing" and candidate is None


def test_render_must_match_its_capture_and_the_current_calibration():
    sample = {"joints_deg": [1.0] * 7, "tcp_mm_deg": [0.0] * 6}
    audit = {"studio_sample": sample, "act_camera_calibration": ACT_CAMERA_CALIBRATION,
             "color_to_gripper_opencv": EXISTING.tolist(),
             "simulated_cameras": {"gripper_cam": {"intrinsics_px": K.tolist()}}}
    check_render(audit, sample)
    with pytest.raises(ValueError, match="rerender"):
        check_render({k: v for k, v in audit.items() if k != "act_camera_calibration"}, sample)
    with pytest.raises(ValueError, match="rerender"):
        check_render({**audit, "color_to_gripper_opencv": perturb(EXISTING, 5, 0).tolist()}, sample)
    with pytest.raises(ValueError, match="different capture"):
        check_render(audit, {**sample, "joints_deg": [2.0] * 7})


def test_landmark_csv_keeps_only_verified_matches(tmp_path):
    path = tmp_path / "calibrated_overhead_rgbd-landmarks.csv"
    path.write_text("bench_x_m,bench_y_m,observed_x_px,observed_y_px,sim_x_px,sim_y_px,studio_x_px,studio_y_px,"
                    "heldout,inlier,homography_error_px\n"
                    "0.4,0.1,100,200,0,0,0,0,False,True,0.5\n"
                    "0.5,0.2,300,250,0,0,0,0,True,False,9.0\n", encoding="utf-8")
    marks = load_landmarks(path)
    np.testing.assert_allclose(marks.bench_xy, [[0.4, 0.1]])
    np.testing.assert_allclose(marks.px, [[100, 200]])


def test_optics_validation_rejects_a_wrong_serial():
    bad = copy.deepcopy(ACT_CAMERA_OPTICS)
    bad["gripper_cam"]["serial"] = "000000000000"
    with pytest.raises(ValueError, match="gripper_cam"):
        validate_optics(bad)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_plane_report.py -q`
Expected: FAIL with `ImportError: cannot import name 'validate_optics'`

- [ ] **Step 3: Implement `validate_optics`** in `act_data.py` (today's checks and message, raised per camera key), then `xarm_twin/plane_report.py`.

- [ ] **Step 4: Add the two fields to `render_studio_pose.py` and implement `scripts/diagnostics/fit_wrist_plane.py`.** Check: `.venv\Scripts\python.exe scripts/diagnostics/fit_wrist_plane.py --help` exits 0.

- [ ] **Step 5: Run the full suite**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`
Expected: `31 passed` (11 existing + 6 geometry + 3 capture + 4 plane + 2 base + 5 report)

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/act_data.py xarm_twin/plane_report.py scripts/diagnostics/render_studio_pose.py scripts/diagnostics/fit_wrist_plane.py tests/test_plane_report.py
git commit -m "feat: score the table-plane wrist mount on held-out poses and write a candidate calibration"
```

---

### Task 6: Fingertip-to-table clearance monitor from wrist depth

**Files:**
- Create: `xarm_twin/plane_fit.py`: move `fit_plane` here verbatim from `scripts/diagnostics/fit_camera_mounts.py:35-59`; `fit_camera_mounts.py` then imports it
- Create: `xarm_twin/clearance.py`
- Create: `assets/calibration/wrist_clearance.json`
- Create: `scripts/diagnostics/monitor_clearance.py`
- Modify: `tests/calibration_fixtures.py` (append `plane_depth`)
- Test: `tests/test_clearance.py`

**Interfaces:**
- Consumes: `fit_plane(points) -> (normal, offset)` (normal toward the camera, offset > 0; raises `ValueError` without a dominant plane); `ACT_CAMERA_OPTICS["gripper_cam"]` (`color_to_gripper_opencv`, `depth_to_rgb`, `usb_to_act_rotation_deg`).
- Produces:
  - `MIN_DEPTH_M = 0.08`; `MAX_DEPTH_M = 1.0`; `STRIDE = 4` (pixel subsampling).
  - `@dataclass(frozen=True) ClearanceConfig(fingertip_in_gripper_m: tuple[tuple[float, float, float], ...], warn_mm: float, stop_mm: float, min_valid_fraction: float)`. Changed after the final review: the JSON field may be one 3-vector or a list of them; `assess` reports the minimum clearance over all points.
  - `load_clearance_config(path) -> ClearanceConfig`. It raises `ValueError` naming a missing field, and one containing "stop_mm" unless `0 < stop_mm < warn_mm`.
  - `fingertip_in_camera(gripper_from_camera, fingertip_in_gripper) -> (3,)`: the fingertip in the ACT camera frame, `inv(X)` applied to the point.
  - `depth_to_act_points(depth_m (H,W), intrinsics (fx, fy, ppx, ppy), depth_to_color (R (3,3), t (3,)), rotation_deg) -> (N,3)`. It keeps every `STRIDE`-th pixel with depth in `[MIN_DEPTH_M, MAX_DEPTH_M]`, moves the points into the colour frame, and flips x and y once when `rotation_deg == 180`. This matches `fit_camera_mounts.Capture`.
  - `@dataclass ClearanceReading(status: str, clearance_mm: float | None, camera_distance_mm: float | None, valid_fraction: float, reason: str)`, with status `"ok" | "warn" | "stop"`.
  - `assess(depth_m, intrinsics, depth_to_color, rotation_deg, fingertip_camera, config) -> ClearanceReading`. `valid_fraction` is the share of all pixels with in-range depth.
    - Below `config.min_valid_fraction`: `stop`, with a reason containing "depth".
    - If `fit_plane` raises: `stop`, with a reason containing "plane".
    - Otherwise `clearance_mm = (n · fingertip_camera + offset) * 1000` and `camera_distance_mm = offset * 1000`, giving `stop` at or below `stop_mm`, `warn` at or below `warn_mm`, else `ok`.
  - `assets/calibration/wrist_clearance.json`: `{"fingertip_in_gripper_m": [0, 0, 0.172], "warn_mm": 30, "stop_mm": 15, "min_valid_fraction": 0.3, "depth_profile": [424, 240, 30], "tape_check": {"photo": "IMG_2630.jpeg", "date": "2026-11-30", "pose": "tool vertical, fingers open", "camera_face_above_table_mm": 180, "fingertip_above_table_mm": 54, "uncertainty_mm": 5}}`. The 0.172 m fingertip is the controller's TCP preset; Task 7 checks it against the tape. Grasping the 52 mm cube at mid-height puts the fingertips at about 26 mm, so a warning during a deliberate grasp is expected.
  - CLI `monitor_clearance.py [--config assets/calibration/wrist_clearance.json] [--log PATH.jsonl] [--seconds S] [--until-enter]`. It opens only the wrist camera (`250122074608`), depth only, at `depth_profile`, and reads the depth intrinsics from the live profile. The fingertip comes from the current `color_to_gripper_opencv`, and the depth-to-colour transform from the stored `depth_to_rgb`.
    - It assesses the latest frame at no more than 10 Hz and rewrites one console line: `STOP|WARN|OK clearance 54 mm | camera 180 mm | valid 92%`.
    - It beeps with `winsound.Beep` on WARN (1500 Hz, 80 ms) and STOP (2500 Hz, 200 ms), at most twice a second.
    - With `--log`, it appends one JSON line per assessment: `host_unix_ns`, `frame_number`, `depth_timestamp_ms`, the reading fields, and the config SHA-256.
    - It exits on Esc, `q`, Ctrl+C, `--seconds`, or Enter with `--until-enter`, and always stops the pipeline. It never connects to the arm or Studio.

- [ ] **Step 1: Append the fixture and write the failing tests.** Append to `tests/calibration_fixtures.py`:

```python
LOW_RES = (210.0, 210.0, 212.0, 120.0)  # 424x240 depth intrinsics: fx, fy, ppx, ppy


def plane_depth(normal_native, offset, intrinsics=LOW_RES, shape=(240, 424)):
    """Metric depth of the plane normal·p + offset = 0 seen by an unrotated depth camera."""
    fx, fy, ppx, ppy = intrinsics
    normal = np.asarray(normal_native, float) / np.linalg.norm(normal_native)
    rows, cols = np.indices(shape)
    rays = np.stack(((cols - ppx) / fx, (rows - ppy) / fy, np.ones(shape)), -1)
    return -offset / (rays @ normal)
```

`tests/test_clearance.py`:

```python
import json

import numpy as np
import pytest

from calibration_fixtures import LOW_RES, plane_depth, rotation, transform
from xarm_twin.clearance import ClearanceConfig, assess, fingertip_in_camera, load_clearance_config

IDENTITY = (np.eye(3), np.zeros(3))
CONFIG = ClearanceConfig((0.0, 0.0, 0.172), warn_mm=30.0, stop_mm=15.0, min_valid_fraction=0.3)
FINGERTIP = np.array([0.0, 0.03, 0.126])  # ACT camera frame: 126 mm ahead of the lens, as in the tape photo


def test_tape_pose_reproduces_the_measured_fingertip_clearance():
    reading = assess(plane_depth((0, 0, -1), 0.180), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG)
    assert reading.status == "ok"
    assert reading.camera_distance_mm == pytest.approx(180.0, abs=0.5)
    assert reading.clearance_mm == pytest.approx(54.0, abs=0.5)


def test_tilted_table_is_measured_in_the_rotated_act_frame():
    native = np.array([0.2, 0.1, -1.0]) / np.linalg.norm([0.2, 0.1, -1.0])
    fingertip = np.array([0.02, -0.01, 0.126])
    reading = assess(plane_depth(native, 0.20), LOW_RES, IDENTITY, 180, fingertip, CONFIG)
    act_normal = native * [-1, -1, 1]  # the 180-degree wrist flip, applied once
    assert reading.clearance_mm == pytest.approx((act_normal @ fingertip + 0.20) * 1000, abs=0.5)


@pytest.mark.parametrize("offset, status", [(0.166, "ok"), (0.151, "warn"), (0.136, "stop")])
def test_status_follows_the_fingertip_clearance(offset, status):
    assert assess(plane_depth((0, 0, -1), offset), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG).status == status


def test_missing_depth_is_a_stop():
    reading = assess(np.zeros((240, 424)), LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG)
    assert reading.status == "stop" and reading.clearance_mm is None and "depth" in reading.reason
    mostly_invalid = plane_depth((0, 0, -1), 0.180)
    mostly_invalid[:200] = 0.0  # only 1/6 of the view still sees the table
    assert assess(mostly_invalid, LOW_RES, IDENTITY, 180, FINGERTIP, CONFIG).status == "stop"


def test_fingertip_is_expressed_in_the_camera_frame():
    mount = transform(rotation((0, 0, 1), 90), (0.07, 0.0, 0.03))
    np.testing.assert_allclose(fingertip_in_camera(mount, (0.0, 0.0, 0.172)),
                               np.linalg.inv(mount)[:3, :3] @ [0, 0, 0.172] + np.linalg.inv(mount)[:3, 3], atol=1e-12)


def test_clearance_config_rejects_inverted_thresholds(tmp_path):
    path = tmp_path / "clearance.json"
    path.write_text(json.dumps({"fingertip_in_gripper_m": [0, 0, 0.172], "warn_mm": 15, "stop_mm": 30,
                                "min_valid_fraction": 0.3}), encoding="utf-8")
    with pytest.raises(ValueError, match="stop_mm"):
        load_clearance_config(path)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_clearance.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.clearance'`

- [ ] **Step 3: Move `fit_plane` to `xarm_twin/plane_fit.py`** (body unchanged; `fit_camera_mounts.py` imports it). Then implement `xarm_twin/clearance.py` and write `assets/calibration/wrist_clearance.json` per the Interfaces block. Check that `load_clearance_config('assets/calibration/wrist_clearance.json')` loads.

- [ ] **Step 4: Implement `scripts/diagnostics/monitor_clearance.py`** per the CLI interface. Check: `.venv\Scripts\python.exe scripts/diagnostics/monitor_clearance.py --help` exits 0. The live check against the tape is Task 7 Step 1.

- [ ] **Step 5: Run the full suite**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`
Expected: `38 passed` (31 + 7 clearance)

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/plane_fit.py xarm_twin/clearance.py assets/calibration/wrist_clearance.json scripts/diagnostics/monitor_clearance.py scripts/diagnostics/fit_camera_mounts.py tests/calibration_fixtures.py tests/test_clearance.py
git commit -m "feat: read-only fingertip-to-table clearance monitor from wrist depth"
```

---

### Task 7: Bench session, promotion and the rerender

This task is operational. It needs the lab operator, both USB cameras and Studio in Manual Mode with state Normal. Ask the user before starting. No script commands the arm. Leave the cube and bowl in place but keep them small in the wrist view.

**Files:**
- Create: `outputs/act/real-reference/plane/` (ignored evidence)
- Modify (promotion only): `assets/calibration/act_camera_optics.json`
- Modify: `outputs/act/real-reference/wrist-tabletop-registration.md`: append a "Table-plane calibration" section

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$act = '.venv/Scripts/python.exe'
$cal = 'outputs/act/real-reference/plane'
New-Item -ItemType Directory -Force "$cal/clearance" | Out-Null
function Watch($log) {
    # Runs while the operator positions the arm; Enter releases the wrist camera for the capture.
    & $act scripts/diagnostics/monitor_clearance.py --until-enter --log "$cal/clearance/$log.jsonl"
}
function Pose($name) {
    Watch $name
    node scripts/diagnostics/capture_studio_pose.cjs "$cal/$name" --rgbd
    & $isaac scripts/diagnostics/render_studio_pose.py "$cal/$name" "$cal/$name-render" --fixed-cube
    & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/$name-render" "$cal/$name-tabletop"
}
```

- [ ] **Step 0: Ask about a hard limit.** The monitor only warns. Ask the user whether the operator should also set a lower TCP limit in Studio's safety boundary settings, and whether that boundary applies during Manual-Mode hand-guiding on this controller. Record the answer and any setting changed. This plan changes no controller setting itself.

- [ ] **Step 1: Check the monitor against the tape.** Copy `C:\Users\GUA-ADMIN\Downloads\IMG_2630.jpeg` to `$cal/clearance/IMG_2630.jpeg`. The operator holds the tool vertical with the fingers open and the fingertip pads 54 mm above the table, checked with the tape as in the photo. Run `Watch tape-check`.
  - Expected: `camera` reads 180 ± 8 mm and `clearance` 54 ± 8 mm.
  - If `camera` is right but `clearance` is off, change `fingertip_in_gripper_m[2]` in `wrist_clearance.json` by the difference, rerun, and record the old and new value in its `tape_check`.
  - If `camera` is off, stop: the depth stream or the mount is wrong.

  The reading covers only the gripper points listed in `fingertip_in_gripper_m`: today one TCP point, valid with the tool near vertical. With the fingers open and the tool leaning, a pad corner sits lower than that point. Once the jaw axis is verified, add both pad tips at the open width to the list; the monitor then reports the lowest of them.

  Then lower the gripper slowly toward the bare table. WARN must sound before the pads are 30 mm up and STOP before 15 mm, checked against the tape. The reading must never show OK on a blank or blocked view. Cover the lens briefly: expect STOP.

- [ ] **Step 2: One pose first.** Take a parked-height pose with the wrist tilted about 20°. Run `Pose view-01`. Expected: `$cal/view-01/rgbd/250122074608_rgbd.npz` exists, and the following prints a distance near the expected camera height and a sub-millimetre `check_rms_mm`:
  ```powershell
  & $act -c "from pathlib import Path; from scripts.diagnostics.wrist_plane_capture import *; p = load_rgbd_pose(Path('$cal/view-01'), Path('assets/calibration/hardware/20261113T223406Z/controller.json')); print(table_plane_observation(p.rgbd_root, p.probes['250122074608']))"
  ```
  Fix any capture problem before continuing.

- [ ] **Step 3: Ten training poses (`view-01..10`).** Tilt the wrist toward different directions around the circle (forward, back, left, right and the diagonals), alternating small (about 15°) and large (about 45°) leans, at camera heights of 0.25–0.45 m. The large leans are what separate the mount's height from the table's height: with leans of 30° or less those two are about 94% correlated and the mount translation is only good to about 3 mm. If every pose leans by about the same angle, the fit refuses with "lean diversity"; mix the angles. Rolling joint 7 alone adds nothing. Run `Pose view-NN` for each.

- [ ] **Step 4: Two held-out poses.** Run `Pose held-parked` and `Pose held-pregrasp`; the latter is the full pre-grasp, the closest the fingertips come to the table in this session, so the operator watches the monitor while lowering into it. The pre-grasp may be closer than the depth range. If so its plane is reported "unavailable" and it is scored by landmarks only.

- [ ] **Step 5: Fit and score.**
  ```powershell
  $train = 1..10 | ForEach-Object { "$cal/view-{0:d2}" -f $_ }
  & $act scripts/diagnostics/fit_wrist_plane.py --train @train --heldout "$cal/held-parked" "$cal/held-pregrasp" --output "$cal/fit-01"
  ```
  Read the report in this order:
  1. `tilt_spread_deg` should be well above 8° and `lean_spread_deg` above 3°. `translation_sigma_mm` and `offset_sigma_mm` (1σ from the fit's covariance) should be a few millimetres at most; larger values mean the poses did not pin the mount, so add more varied leans before trusting the result. The training residuals should be about 0.1° and 1 mm. A single outlier pose usually means the cube or gripper took over the plane fit; retake that pose.
  2. `table_tilt_deg` and `table_offset_minus_lab_mm` show whether the base is level and at the modelled height.
  3. The held-out plane: fitted against existing.
  4. The held-out pixels: `fitted_lab_base` against `existing`, then `fitted_measured_base`. If the measured base removes most of the remaining vertical shift, the twin's base pose is part of the 75–95 px error.

- [ ] **Step 6: Promote the mount (only if `selected` is "fitted").**
  ```powershell
  $old = (Get-Content assets/calibration/act_camera_optics.json -Raw | ConvertFrom-Json).captured_at_utc -replace '[:+]', '-'
  Copy-Item assets/calibration/act_camera_optics.json "assets/calibration/act_camera_optics-$old.json"
  Copy-Item "$cal/fit-01/candidate-act_camera_optics.json" assets/calibration/act_camera_optics.json
  & $isaac scripts/diagnostics/render_camera_optics.py outputs/act/camera-optics/real "$cal/optics-check"
  ```
  Expected: `ACT_CAMERA_OPTICS_OK`; the full suite gives `56 passed` (as of the end of Tasks 1–6, the final-review fixes and the monitor exit-order fix). The monitor's fingertip position comes from the mount, so repeat the Step 1 tape check (`Watch tape-check-after`); expect the same ±8 mm.

  **Base:** if `base_in_plane` reports a shift or yaw clearly beyond its RMS, together with the table offset, report the measured `ROBOT_X/Y/YAW_DEG` and plate height to the user. Ask before editing `xarm_twin/lab.py`; that change moves the whole twin and is outside this plan.

- [ ] **Step 7: Rerender the saved parked and pre-grasp poses with the promoted mount.**
  ```powershell
  $real = 'outputs/act/real-reference'
  foreach ($pose in 'pregrasp-capture-20261129-202937', 'pregrasp-confirmed-20261129-203245') {
      & $isaac scripts/diagnostics/render_studio_pose.py "$real/$pose" "$cal/$pose-render" --fixed-cube
  }
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-capture-20261129-202937-render" "$cal/parked-check"
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-confirmed-20261129-203245-render" "$cal/pregrasp-check" `
      --parked-top "$cal/pregrasp-capture-20261129-202937-render/top_cam-real-usb.png"
  ```
  Expected: the pre-grasp vertical offset falls well below 75–95 px, or the remainder matches the reported base offset. Inspect the table, cube, bowl and visible gripper in `comparison.png`. If the table aligns but the cube is still offset, record that the cube's size and placement need measuring next (out of scope).

- [ ] **Step 8: Record and commit.** Append the table-plane section to `wrist-tabletop-registration.md`: the tape check (before and after promotion), the lowest clearance logged at each pose, training spread and residuals, held-out plane and pixel scores (count, coverage, median, p90, max, signed shift), the table tilt and offset, the base offset, the selected calibration, and links to `fit.json`. Then:
  ```bash
  git add assets/calibration/act_camera_optics.json assets/calibration/act_camera_optics-*.json assets/calibration/wrist_clearance.json
  git commit -m "calib: adopt wrist-depth table-plane mount and tape-checked fingertip clearance"
  ```
