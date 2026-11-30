> **Superseded** by `2026-11-30-wrist-plane-calibration.md` (no printed target). Kept for reference.

# Wrist Hand-Eye and Base Survey Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure the wrist camera mount (`gripper_from_camera`) and the robot base pose in the bench frame as two separate quantities, so a base error can no longer hide inside the mount fit. Score both on held-out poses.

**Architecture:** One printed ChArUco board serves three measurements. The calibrated overhead camera locates the board in the bench frame, so no tape-measure survey is needed.
- **Touch survey:** the operator touches board corners with the closed gripper. Those corners in the bench frame, against the TCP in the base frame, give `bench_from_base`.
- **Robot-world hand-eye:** the board stays fixed while the wrist views it from about 12 varied poses. A joint solve gives `gripper_from_camera` and `base_from_board` without any bench reference. Composed with the overhead's `bench_from_board`, it gives a second, independent `bench_from_base`.
- **Held-out scoring:** pre-grasp and parked poses are scored with the existing mount, the fitted mount under the lab base, and the fitted mount under each measured base.

The new mount is promoted only if it wins on the held-out poses. A base change is reported, never applied automatically.

**Tech Stack:** Python 3.12, numpy, OpenCV (`cv2.aruco.CharucoDetector`, `cv2.calibrateRobotWorldHandEye`, `cv2.solvePnP`), Pillow, pytest.

**Spec:** `ACT_HANDOFF.md`, section "1. Establish a measured wrist projection" (with the Camera profiles and Geometry issue rows of its evidence table). Evidence for the strategy: `outputs/act/real-reference/wrist-tabletop-registration.md`. Single-pose mount corrections did not transfer between poses (89 px and 19 px left over), and `xarm_twin/lab.py` says the base pose is "fitted instead … Not surveyed: a TCP-touch survey … would replace it". This plan supersedes `2026-11-30-wrist-charuco-calibration.md`.

## Global Constraints

- **Interpreters.** Tests: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q` (11 pass today). Board, detect, survey and fit scripts: `.venv\Scripts\python.exe` (`$act`). Renders: Isaac Python. Set `$env:PYTHONUTF8 = '1'`.
- **No new dependencies.** Use numpy, OpenCV and Pillow only. No scipy: `.venv` is `uv sync`ed from the sibling LeRobot lockfile. Refinement uses the numpy Levenberg–Marquardt in Task 3.
- **Never command either arm.** Every script is read-only. The lab operator sets every pose and touch by hand-guiding in Studio Manual Mode. Leave the gripper as-is during camera poses and closed during touches.
- **Preserve originals.** Output directories must not already exist. Nothing writes inside a capture directory; derived outputs go to siblings `C-charuco/` and `C-render/`. `assets/calibration/act_camera_optics.json` changes only in Task 7's promotion step, after archiving the old file. `xarm_twin/lab.py` is never edited by this plan.
- **Orientation exactly once.** Detections are stored in native USB pixels and converted to the ACT view only through `xarm_twin.act_data` (`orient_usb_rgb`, the new `act_pixels`, `act_camera_intrinsics`). The wrist (`gripper_cam`, `250122074608`) is rotated 180°; the overhead (`top_cam`, `134322070512`) is not.
- **Frames and units.** Bench frame as in `xarm_twin/lab.py`. Studio TCP is `[x,y,z mm, roll,pitch,yaw deg]` with R = Rz·Ry·Rx in the robot base frame, valid only with zero world offset and a translation-only TCP offset. Transforms are 4×4 numpy arrays named `<to>_from_<from>`, in metres, with OpenCV camera axes. Board frame: OpenCV ChArUco object frame (origin at the outer grid corner beside marker 0, +x along a row, +y down the printed page, z into the paper).
- **The overhead pose is the bench reference.** Use `ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"]` (1.57 px held-out). It is an input, never fitted.
- **Targets (spec).** Held-out median < 5 px is the initial aim (`TARGET_MEDIAN_PX = 5.0`). The fitted mount is selected only if its pooled held-out median under the lab base beats the existing mount's. Otherwise the old calibration is carried forward and no candidate is written.
- **Git.** Work on branch `wrist-charuco`. This plan modifies four **untracked** files: `xarm_twin/act_data.py`, `scripts/diagnostics/render_studio_pose.py`, `check_wrist_tabletop.py` and `fit_camera_mounts.py`. The commit steps assume the user approved a baseline commit of the untracked ACT files before Task 1; without that, skip every commit step.

## Review Focus

1. **The operator only translates the wrist between poses.** Hand-eye is then unsolvable or wildly wrong; the solve must refuse and say rotation diversity is missing. *Pinned in Task 5, `test_solve_refuses_views_without_rotation_diversity`.*
2. **A touch made with the tool tilted.** A TCP length error then leaks into the surveyed XY; the touch must be refused. *Pinned in Task 4, `test_touch_must_be_near_vertical`.*
3. **Board bumped during the hand-eye session.** Every overhead view of the board must agree within 3 mm. *Pinned in Task 3, `test_board_fixed_check_flags_a_moved_board`.*
4. **Scale file left half-filled or mistyped.** A pitch typo rescales every metric result, so it must be refused, naming the field. *Pinned in Task 1, `test_scale_file_rejects_unmeasured_or_implausible_values`.*
5. **Wrist 180° rotation applied twice or never.** *Pinned in Task 2, `test_detect_capture_writes_native_rows_and_act_view_summary`.*

---

### Task 1: Board, printable page and measured scale

**Files:**
- Create: `xarm_twin/charuco.py`
- Create: `scripts/diagnostics/make_charuco_board.py`
- Test: `tests/test_charuco.py`

**Interfaces:**
- Produces:
  - `PX_PER_MM = 20`; `PAGE_MM = (297, 210)`; `MAX_PITCH_ERROR = 0.03`.
  - `@dataclass(frozen=True) BoardSpec(dictionary: str, squares: tuple[int, int], square_mm: float, marker_mm: float)` with `to_json()`, `from_json(d)`, `corner_count` (`(sx-1)*(sy-1)`) and `board() -> cv2.aruco.CharucoBoard` (nominal, metres).
  - `DEFAULT_BOARD = BoardSpec("DICT_4X4_50", (7, 5), 38.0, 28.0)`: 266×190 mm, 24 inner corners.
  - `detect_corners(rgb, spec) -> (ids int (K,), px float (K,2))`, sorted by id, using `cv2.aruco.CharucoDetector(spec.board()).detectBoard(gray)`. It returns empty arrays when nothing is found.
  - `board_page(spec, px_per_mm=PX_PER_MM, page_mm=PAGE_MM) -> (H,W) uint8`: the board centred on the page. The bottom margin label reads: dictionary, squares, square/marker mm, "origin = outer grid corner beside marker 0", "+x →", "+y ↓".
  - `save_page(path, page, px_per_mm=PX_PER_MM)`: PNG with `dpi = px_per_mm * 25.4`.
  - `@dataclass(frozen=True) MeasuredBoard(spec, pitch_mm: tuple[float, float], source: dict)` with `points(ids) -> (K,3)` metres in the board frame. Corner `k` is at `((k % (sx-1) + 1) * pitch_x, (k // (sx-1) + 1) * pitch_y, 0)`.
  - `load_board(path) -> MeasuredBoard`. The scale JSON is `{"board": spec.to_json(), "span_x": {"squares": int, "measured_mm": float}, "span_y": {...}, "notes": str}`. `source` holds the raw JSON plus its SHA-256. The loader raises `ValueError` when:
    - a field is `null` or missing (the message names it);
    - `squares` is outside `1..squares-1` for its axis (message contains "squares");
    - the measured pitch is off `square_mm` by more than `MAX_PITCH_ERROR` (message contains "pitch").

- [ ] **Step 1: Write the failing tests** in `tests/test_charuco.py`

```python
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from xarm_twin.charuco import DEFAULT_BOARD, PX_PER_MM, BoardSpec, board_page, detect_corners, load_board, save_page


def scale_dict(**overrides):
    data = {"board": DEFAULT_BOARD.to_json(), "span_x": {"squares": 6, "measured_mm": 231.0},
            "span_y": {"squares": 4, "measured_mm": 150.0}, "notes": "fixture"}
    data.update(overrides)
    return data


def write_json(tmp_path, data, name="scale.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_default_board_is_pinned():
    assert DEFAULT_BOARD == BoardSpec("DICT_4X4_50", (7, 5), 38.0, 28.0)
    assert DEFAULT_BOARD.corner_count == 24
    assert BoardSpec.from_json(DEFAULT_BOARD.to_json()) == DEFAULT_BOARD


def test_measured_board_uses_each_axis_pitch(tmp_path):
    board = load_board(write_json(tmp_path, scale_dict()))
    assert board.pitch_mm == pytest.approx((38.5, 37.5))
    np.testing.assert_allclose(board.points([0, 1, 6, 23]), [[0.0385, 0.0375, 0], [0.077, 0.0375, 0],
                                                             [0.0385, 0.075, 0], [0.231, 0.15, 0]], atol=1e-12)
    nominal = load_board(write_json(tmp_path, scale_dict(span_x={"squares": 6, "measured_mm": 228.0},
                                                         span_y={"squares": 4, "measured_mm": 152.0}), "n.json"))
    np.testing.assert_allclose(nominal.points(range(24)), DEFAULT_BOARD.board().getChessboardCorners(), atol=1e-6)


@pytest.mark.parametrize("field, value, message", [
    ("span_x", None, "span_x"),
    ("span_x", {"squares": 6, "measured_mm": 250.0}, "pitch"),
    ("span_y", {"squares": 0, "measured_mm": 152.0}, "squares"),
    ("span_y", {"squares": 5, "measured_mm": 190.0}, "squares"),
])
def test_scale_file_rejects_unmeasured_or_implausible_values(tmp_path, field, value, message):
    with pytest.raises(ValueError, match=message):
        load_board(write_json(tmp_path, scale_dict(**{field: value})))


def test_generated_page_prints_at_actual_size_and_detects_every_corner(tmp_path):
    page = board_page(DEFAULT_BOARD)
    assert page.shape == (210 * PX_PER_MM, 297 * PX_PER_MM) and page.dtype == np.uint8
    save_page(tmp_path / "board.png", page)
    assert Image.open(tmp_path / "board.png").info["dpi"] == pytest.approx((508, 508), abs=0.01)
    small = cv2.resize(page, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    ids, px = detect_corners(np.repeat(small[..., None], 3, axis=2), DEFAULT_BOARD)
    assert ids.tolist() == list(range(24))
    step = 38.0 * PX_PER_MM * 0.25
    np.testing.assert_allclose(px[1] - px[0], [step, 0], atol=1.0)  # +x runs right on the page
    np.testing.assert_allclose(px[6] - px[0], [0, step], atol=1.0)  # +y runs down the page
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.charuco'`

- [ ] **Step 3: Implement `xarm_twin/charuco.py`** per the Interfaces block.

- [ ] **Step 4: Implement `scripts/diagnostics/make_charuco_board.py OUTPUT_DIR`**: creates the directory (must not exist) and writes `board-page.png`, `board-spec.json` and `board-scale-template.json` (`measured_mm: null` on both axes, `squares` pre-filled with 6 and 4). It prints "Print board-page.png at 100% scale (no fit-to-page), then measure the span across 6 squares (x) and 4 squares (y)."

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: `7 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/charuco.py scripts/diagnostics/make_charuco_board.py tests/test_charuco.py
git commit -m "feat: ChArUco board, printable page and measured scale"
```

---

### Task 2: Corner detection across a stationary capture

**Files:**
- Modify: `xarm_twin/act_data.py`: add `act_pixels` next to `orient_usb_rgb`
- Modify: `xarm_twin/charuco.py`
- Create: `scripts/diagnostics/detect_charuco.py`
- Test: `tests/test_charuco.py`

**Interfaces:**
- Consumes: Task 1; `CAMERAS`, `IMAGE_SHAPE`, `image_path`, `orient_usb_rgb` from `act_data`.
- Produces:
  - `act_data.act_pixels(camera, native_px) -> (K,2)`: identity for 0°, `(W-1-u, H-1-v)` for 180°.
  - `charuco.MIN_CORNERS = 6`, `MIN_SPAN = 0.20`, `MIN_DETECTION_RATE = 0.9`, `MAX_SPREAD_PX = 0.5`.
  - `@dataclass Corner(id: int, px: (2,), detections: int, spread_px: float, status: str)`, where status is `"stable" | "unstable" | "intermittent"`.
  - `aggregate_detections(rows: Iterable[(frame_row, corner_id, u, v)], frames: int) -> list[Corner]`, sorted by id. `px` is the per-axis median and `spread_px` the 90th percentile distance from it. A corner is "intermittent" if `detections < MIN_DETECTION_RATE * frames`, otherwise "unstable" if `spread_px > MAX_SPREAD_PX`, otherwise "stable".
  - `view_check(corners) -> {"stable": n, "span_xy": [fx, fy], "pass": bool}`. Only stable corners count. It passes with ≥ `MIN_CORNERS` stable corners whose span covers ≥ `MIN_SPAN` of both width and height.
  - `detect_capture(capture: Path, spec: BoardSpec, output: Path) -> dict`. It reads `capture/cameras/capture.json` and every native `.npy` frame, writes into a `mkdtemp` sibling and renames it at the end, and writes:
    - `corners.csv`: `camera, serial, frame_row, frame_number, device_timestamp_ms, timestamp_domain, host_received_s, corner_id, u_native_px, v_native_px`;
    - `summary.json`: `{camera: {"serial", "frames", "stable", "span_xy", "pass", "corners": {"<id>": {"px_act", "detections", "spread_px", "status"}}}, "board": spec.to_json(), "capture": str}`, aggregated natively and then converted once with `act_pixels`;
    - `<camera>-corners.png`: the middle frame in the ACT view, stable corners green, others red, ids labelled.

    It returns the summary.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_charuco.py`)

```python
import csv

from xarm_twin.act_data import CAMERAS, IMAGE_SHAPE, act_pixels, image_path, orient_usb_rgb
from xarm_twin.charuco import Corner, aggregate_detections, detect_capture, view_check


def test_act_pixels_match_the_oriented_image():
    native = np.zeros(IMAGE_SHAPE, np.uint8)
    native[10, 600] = 255
    v, u = np.argwhere(orient_usb_rgb("gripper_cam", native)[..., 0])[0]
    np.testing.assert_array_equal(act_pixels("gripper_cam", [[600, 10]]), [[u, v]])
    np.testing.assert_array_equal(act_pixels("top_cam", [[600, 10]]), [[600, 10]])


def test_aggregation_keeps_only_corners_stable_across_the_capture():
    frames = 10
    rows = [(f, 0, 100.0 + 0.1 * (f % 2), 50.0) for f in range(frames)]
    rows += [(f, 1, 200.0 + 3.0 * (f % 2), 50.0) for f in range(frames)]
    rows += [(f, 2, 300.0, 50.0) for f in range(5)]
    corners = aggregate_detections(rows, frames)
    assert [c.status for c in corners] == ["stable", "unstable", "intermittent"]
    np.testing.assert_allclose(corners[0].px, [100.05, 50.0])


def test_view_check_requires_enough_well_spread_stable_corners():
    spread = [Corner(i, np.array([100.0 + 60 * (i % 4), 100.0 + 120 * (i // 4)]), 10, 0.1, "stable") for i in range(8)]
    assert view_check(spread)["pass"]
    assert not view_check([Corner(i, np.array([100.0 + i, 100.0]), 10, 0.1, "stable") for i in range(8)])["pass"]
    assert not view_check(spread[:5])["pass"]
    assert not view_check([Corner(c.id, c.px, c.detections, 2.0, "unstable") for c in spread])["pass"]


def synthetic_capture(root, frames=3):
    page = board_page(DEFAULT_BOARD)
    height, width, _ = IMAGE_SHAPE
    board = cv2.resize(page, (width, round(width * page.shape[0] / page.shape[1])), interpolation=cv2.INTER_AREA)
    native = np.full(IMAGE_SHAPE, 255, np.uint8)
    native[:board.shape[0]] = board[..., None]
    capture = root / "capture"
    rows = {}
    for camera in CAMERAS:
        (capture / "cameras" / camera).mkdir(parents=True)
        for index in range(frames):
            np.save(image_path(capture / "cameras", camera, index), native)
        rows[camera] = [[1000 + i, 1e5 + i * 1000 / 30, "timestamp_domain.system_time", 5 + i / 30] for i in range(frames)]
    (capture / "cameras" / "capture.json").write_text(json.dumps({"schema": 1, "frames": rows}), encoding="utf-8")
    return capture


def test_detect_capture_writes_native_rows_and_act_view_summary(tmp_path):
    summary = detect_capture(synthetic_capture(tmp_path), DEFAULT_BOARD, tmp_path / "out")
    assert summary["top_cam"]["pass"] and summary["gripper_cam"]["pass"]
    with (tmp_path / "out" / "corners.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 3 * 24 and {r["serial"] for r in rows} == set(CAMERAS.values())
    top = np.array(summary["top_cam"]["corners"]["0"]["px_act"])
    wrist = np.array(summary["gripper_cam"]["corners"]["0"]["px_act"])
    np.testing.assert_allclose(wrist, [IMAGE_SHAPE[1] - 1 - top[0], IMAGE_SHAPE[0] - 1 - top[1]], atol=1e-6)
    assert (tmp_path / "out" / "gripper_cam-corners.png").exists()
    with pytest.raises(FileExistsError):
        detect_capture(tmp_path / "capture", DEFAULT_BOARD, tmp_path / "out")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: FAIL with `ImportError: cannot import name 'act_pixels'`

- [ ] **Step 3: Implement `act_pixels`, `Corner`, `aggregate_detections`, `view_check` and `detect_capture`** per the Interfaces block.

- [ ] **Step 4: Implement `scripts/diagnostics/detect_charuco.py CAPTURE [--board board-spec.json] [--output DIR] [--require top_cam,gripper_cam]`**. The board defaults to `DEFAULT_BOARD` and the output to `<CAPTURE>-charuco`. It prints each camera's `stable`, `span_xy` and `pass`, and exits 1 if a camera listed in `--require` fails (default both). It still writes everything.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: `11 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/act_data.py xarm_twin/charuco.py scripts/diagnostics/detect_charuco.py tests/test_charuco.py
git commit -m "feat: detect and aggregate stable ChArUco corners across a stationary capture"
```

---

### Task 3: Shared geometry, the overhead board pose and the solver

**Files:**
- Create: `xarm_twin/wrist_calibration.py`
- Modify: `scripts/diagnostics/check_wrist_tabletop.py:34-45`: `studio_prediction` returns `bench_from_gripper(sample["tcp_mm_deg"], controller) @ X`
- Modify: `scripts/diagnostics/fit_camera_mounts.py:253-264`: `studio_mount` computes `mount = bench_from_gripper(pose["tcp_mm_deg"], status)`, keeping its checks and return value
- Create: `tests/calibration_fixtures.py` (shared synthetic geometry, imported by Tasks 3–6 tests; `python -m pytest` puts `tests/` on the path)
- Test: `tests/test_wrist_calibration.py`

**Interfaces:**
- Consumes: `act_data.ACT_CAMERA_OPTICS`, `act_camera_intrinsics`; `cameras.quat_matrix`; `lab.ROBOT_POS`, `lab.ROBOT_QUAT`.
- Produces:
  - `base_from_gripper(tcp_mm_deg, controller_status) -> (4,4)`. Rotation is Rz·Ry·Rx of the TCP angles; translation is `(tcp_xyz - R @ tcp_offset_xyz) / 1000`. It raises `ValueError` containing "translation-only" on a non-zero world offset or TCP rotation offset.
  - `bench_from_base_lab() -> (4,4)` from `lab.ROBOT_POS` and `lab.ROBOT_QUAT`.
  - `bench_from_gripper(tcp_mm_deg, controller_status) = bench_from_base_lab() @ base_from_gripper(...)`.
  - `act_matrix(camera) -> (3,3)` from `act_camera_intrinsics`. The name avoids a clash with `fit_camera_mounts.intrinsic_matrix`.
  - `project(matrix, frame_from_camera, points (N,3)) -> (N,2)`; raises `ValueError` containing "behind the camera" if any depth ≤ 0.
  - `frame_from_camera_pnp(points, px, matrix) -> (4,4)`, using `cv2.SOLVEPNP_IPPE` and then `cv2.solvePnPRefineLM`, with ≥ 4 points.
  - `pose_delta(a, b) -> (mm, deg)` of `inv(a) @ b`.
  - `score_pixels(predicted, observed) -> {"points", "span_xy_px", "median_px", "p90_px", "max_px", "median_dx_px", "median_dy_px"}`. Signed values are `observed - predicted`.
  - `levenberg_marquardt(residuals: Callable[[ndarray], ndarray], x0) -> (x, cost)`:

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

  - `pose_vector(T) -> (6,)` as `(rotation vector, translation)` and `pose_matrix(v) -> (4,4)`, its inverse.
  - `MAX_BOARD_SPREAD_MM = 3.0`. `bench_from_board_overhead(board_points (K,3), px (K,2)) -> (4,4)` is `TOP @ frame_from_camera_pnp(...)^-1`, where `TOP = ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"]` with `act_matrix("top_cam")`. It needs ≥ `charuco.MIN_CORNERS` points.
  - `check_board_fixed(estimates: dict[str, (4,4)]) -> float`: the maximum pairwise translation distance in mm. It raises `ValueError` containing "board moved" above `MAX_BOARD_SPREAD_MM`.

- [ ] **Step 1: Write the shared fixtures and the failing tests.** `tests/calibration_fixtures.py`:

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
TOP = np.asarray(ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"])
K, K_TOP = act_matrix("gripper_cam"), act_matrix("top_cam")
BOARD = np.array([[0.038 * (1 + k % 6), 0.038 * (1 + k // 6), 0.0] for k in range(24)])


def face_up(x, y, yaw_deg, z=0.003):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([0, 0, np.radians(yaw_deg)]))[0] @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = (x, y, z)
    return pose


BENCH_FROM_BOARD = face_up(0.30, 0.25, 0.0)


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def look_at(eye, target, up=(1.0, 0.0, 0.0)):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, up); x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = eye
    return pose


def perturb(pose, mm, deg):
    delta = np.eye(4)
    delta[:3, :3] = cv2.Rodrigues(np.radians(deg) * np.array([0.6, 0.8, 0.0]))[0]
    delta[:3, 3] = np.array([0.6, 0.0, 0.8]) * mm / 1000
    return pose @ delta


CENTRE = tuple(apply(BENCH_FROM_BOARD, BOARD).mean(axis=0) * [1, 1, 0])  # about (0.433, 0.155, 0)
```

`tests/test_wrist_calibration.py`:

```python
import cv2
import numpy as np
import pytest

from calibration_fixtures import (
    ACT_CAMERA_OPTICS, BENCH_FROM_BOARD, BOARD, CENTRE, CONTROLLER, EXISTING, K, K_TOP, TOP, apply, face_up, look_at,
)
from xarm_twin.wrist_calibration import (
    bench_from_board_overhead, bench_from_gripper, check_board_fixed, frame_from_camera_pnp, levenberg_marquardt,
    pose_delta, project, score_pixels,
)


def test_flange_transform_reproduces_the_stored_wrist_pose():
    predicted = bench_from_gripper(ACT_CAMERA_OPTICS["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ EXISTING
    np.testing.assert_allclose(predicted, ACT_CAMERA_OPTICS["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)


def test_flange_transform_rejects_rotated_tcp_offsets():
    with pytest.raises(ValueError, match="translation-only"):
        bench_from_gripper([0] * 6, {"xarm_tcp_offset": [0, 0, 172, 0, 0, 10], "xarm_world_offset": [0] * 6})


def test_projection_and_pnp_round_trip():
    camera = look_at((0.42, 0.30, 0.35), CENTRE)
    grid = apply(BENCH_FROM_BOARD, BOARD)
    np.testing.assert_allclose(frame_from_camera_pnp(grid, project(K, camera, grid), K), camera, atol=1e-6)
    with pytest.raises(ValueError, match="behind the camera"):
        project(K, look_at((0.42, 0.30, -0.35), (0.42, 0.30, -1.0)), grid)


def test_pose_delta_reports_translation_and_rotation():
    moved = np.eye(4)
    moved[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(2.0)]))[0]
    moved[:3, 3] = [0.003, 0.004, 0.0]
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


def test_overhead_locates_the_board_in_the_bench_frame():
    px = project(K_TOP, TOP, apply(BENCH_FROM_BOARD, BOARD))
    np.testing.assert_allclose(bench_from_board_overhead(BOARD, px), BENCH_FROM_BOARD, atol=1e-6)


def test_board_fixed_check_flags_a_moved_board():
    assert check_board_fixed({"a": BENCH_FROM_BOARD, "b": face_up(0.301, 0.25, 0.0)}) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="board moved"):
        check_board_fixed({"a": BENCH_FROM_BOARD, "b": face_up(0.305, 0.25, 0.0)})
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.wrist_calibration'`

- [ ] **Step 3: Implement `xarm_twin/wrist_calibration.py`** per the Interfaces block.

- [ ] **Step 4: Point both existing scripts at `bench_from_gripper`** as listed under Files. Check: `.venv\Scripts\python.exe -c "import scripts.diagnostics.check_wrist_tabletop, scripts.diagnostics.fit_camera_mounts"` exits 0.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: `8 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/wrist_calibration.py tests/calibration_fixtures.py tests/test_wrist_calibration.py scripts/diagnostics/check_wrist_tabletop.py scripts/diagnostics/fit_camera_mounts.py
git commit -m "feat: shared flange transform, overhead board pose and LM solver"
```

---

### Task 4: Touch survey of the robot base

**Files:**
- Create: `xarm_twin/base_survey.py`
- Create: `scripts/diagnostics/survey_base.py`
- Test: `tests/test_base_survey.py`

**Interfaces:**
- Consumes: `bench_from_base_lab`, `bench_from_board_overhead`, `pose_delta` (Task 3); `load_board`, `MIN_CORNERS` (Tasks 1–2); `select_stationary_pose(capture)` from `scripts/diagnostics/render_studio_pose.py` (no Isaac import at module level).
- Produces:
  - `MAX_TOUCH_TILT_DEG = 10.0`; `MIN_TOUCHES = 4`; `MIN_TOUCH_SPAN_M = 0.15`.
  - `touch_tilt_deg(tcp_mm_deg) -> float`: the angle between the tool z axis (third column of Rz·Ry·Rx) and base −z.
  - `check_touch(tcp_mm_deg) -> None`: raises `ValueError` containing "vertical" above `MAX_TOUCH_TILT_DEG`. With a vertical tool, a TCP length error moves only the surveyed height.
  - `fit_bench_from_base(bench_points (N,3), base_points (N,3)) -> tuple[(4,4), np.ndarray (N,) residual mm]`. It is a 4-DoF fit (yaw + xyz, base assumed level, as `lab.ROBOT_QUAT` is): a 2-D Kabsch on centred XY for yaw and XY, and z from the mean difference. It raises `ValueError` containing "touches" when `N < MIN_TOUCHES` or the bench XY span (max pairwise distance) is below `MIN_TOUCH_SPAN_M`.
  - `base_delta(bench_from_base, reference) -> {"dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "tilt_deg"}`: translation differences in the bench frame; the yaw difference wrapped to (−180, 180].
- CLI: `survey_base.py --board SCALE.json --touch CAPTURE=CORNER_ID [...] --output DIR [--controller assets/calibration/hardware/20261113T223406Z/controller.json]`. For each touch it:
  1. calls `select_stationary_pose(CAPTURE)` for the Studio sample, then `check_touch`;
  2. takes the base point as `tcp_mm_deg[:3] / 1000`, requiring the controller's world offset to be zero;
  3. takes the bench point as `bench_from_board_overhead(stable top_cam corners from CAPTURE-charuco/summary.json) @ board.points([CORNER_ID])`.

  It writes `DIR/base-survey.json`: `{"bench_from_base", "residual_mm": {capture: r}, "rms_mm", "minus_lab": base_delta(fit, bench_from_base_lab()), "touches": [{capture, corner_id, tcp_mm_deg, tilt_deg, bench_point, base_point}], "board": board.source}`. It prints `minus_lab` and the residuals.

- [ ] **Step 1: Write the failing tests** in `tests/test_base_survey.py`

```python
import cv2
import numpy as np
import pytest

from xarm_twin.base_survey import base_delta, check_touch, fit_bench_from_base, touch_tilt_deg
from xarm_twin.wrist_calibration import bench_from_base_lab


def level_pose(x, y, z, yaw_deg):
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([0, 0, np.radians(yaw_deg)]))[0]
    pose[:3, 3] = (x, y, z)
    return pose


TRUTH = level_pose(0.735, -0.025, 0.012, 175.5)
TOUCHED = np.array([[0.25, 0.05, 0.003], [0.45, 0.05, 0.003], [0.25, 0.35, 0.003], [0.50, 0.40, 0.003],
                    [0.38, 0.22, 0.003], [0.30, 0.45, 0.003]])


def test_touch_fit_recovers_a_level_base_pose():
    rng = np.random.default_rng(1)
    in_base = (TOUCHED - TRUTH[:3, 3]) @ TRUTH[:3, :3] + rng.normal(0, 0.0005, TOUCHED.shape)
    fitted, residual_mm = fit_bench_from_base(TOUCHED, in_base)
    delta = base_delta(fitted, TRUTH)
    assert max(abs(delta["dx_mm"]), abs(delta["dy_mm"]), abs(delta["dz_mm"])) < 1.0 and abs(delta["dyaw_deg"]) < 0.2
    assert residual_mm.shape == (6,) and residual_mm.max() < 2.0


def test_touch_fit_needs_enough_well_spread_touches():
    with pytest.raises(ValueError, match="touches"):
        fit_bench_from_base(TOUCHED[:3], TOUCHED[:3])
    clustered = np.array([[0.30, 0.10, 0.0], [0.33, 0.10, 0.0], [0.30, 0.13, 0.0], [0.33, 0.13, 0.0]])
    with pytest.raises(ValueError, match="touches"):
        fit_bench_from_base(clustered, clustered)


def test_touch_must_be_near_vertical():
    assert touch_tilt_deg([500, 0, 50, 180, 0, 0]) == pytest.approx(0.0, abs=1e-9)
    assert touch_tilt_deg([500, 0, 50, 172, 0, 0]) == pytest.approx(8.0)
    check_touch([500, 0, 50, -178, 5, 40])
    with pytest.raises(ValueError, match="vertical"):
        check_touch([500, 0, 50, 180, 15, 0])


def test_base_delta_against_the_lab_pose():
    lab = bench_from_base_lab()
    assert base_delta(lab, lab) == pytest.approx({"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0, "tilt_deg": 0}, abs=1e-9)
    moved = lab.copy()
    moved[:3, 3] += [0.010, -0.002, 0.0]
    assert base_delta(moved, lab)["dx_mm"] == pytest.approx(10.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_base_survey.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.base_survey'`

- [ ] **Step 3: Implement `xarm_twin/base_survey.py`** per the Interfaces block.

- [ ] **Step 4: Implement `scripts/diagnostics/survey_base.py`** per the CLI interface. Check: `.venv\Scripts\python.exe scripts/diagnostics/survey_base.py --help` exits 0.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_base_survey.py -q`
Expected: `4 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/base_survey.py scripts/diagnostics/survey_base.py tests/test_base_survey.py
git commit -m "feat: TCP touch survey of the robot base against overhead-located board corners"
```

---

### Task 5: Robot-world hand-eye solve

**Files:**
- Create: `xarm_twin/hand_eye.py`
- Test: `tests/test_hand_eye.py`

**Interfaces:**
- Consumes: `project`, `frame_from_camera_pnp`, `levenberg_marquardt`, `pose_vector`, `pose_matrix` (Task 3).
- Produces:
  - `MIN_VIEWS = 8`; `MIN_ROTATION_SPREAD_DEG = 10.0`.
  - `@dataclass HandEyeView(name: str, base_from_gripper: (4,4), ids: (K,), board_points: (K,3), px: (K,2), studio_sample: dict = field(default_factory=dict), isaac_bench_from_camera: np.ndarray | None = None)`. `board_points` is in the board frame; `px` is the wrist ACT view.
  - `rotation_spread_deg(views) -> float`: stack the rotation vectors of `R_0ᵀ R_i` (i ≥ 1) as rows of M; return the second singular value of M divided by `sqrt(len(views) - 1)`, in degrees. This is near zero when all relative rotations share one axis or there are none.
  - `@dataclass HandEyeResult(gripper_from_camera: (4,4), base_from_board: (4,4), rms_px: float, per_view_rms_px: dict[str, float], rotation_spread_deg: float)`.
  - `solve_hand_eye(views, matrix) -> HandEyeResult`. It raises `ValueError` containing "at least 8" below `MIN_VIEWS`, and "rotation diversity" below `MIN_ROTATION_SPREAD_DEG`. It works in three steps:
    1. `camera_from_board_i = inv(frame_from_camera_pnp(board_points, px, matrix))`.
    2. `cv2.calibrateRobotWorldHandEye(R/t of camera_from_board_i, R/t of inv(base_from_gripper_i), method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)` returns `board_from_base` and `camera_from_gripper`; invert both.
    3. Refine the 12 parameters `(pose_vector(gripper_from_camera), pose_vector(base_from_board))` with `levenberg_marquardt`. The residuals are the stacked `project(matrix, inv(base_from_board) @ base_from_gripper_i @ gripper_from_camera, board_points_i) - px_i`.

    The OpenCV argument directions are easy to swap; the synthetic test pins them.

- [ ] **Step 1: Write the failing tests** in `tests/test_hand_eye.py`

```python
import numpy as np
import pytest

from calibration_fixtures import BENCH_FROM_BOARD, BOARD, CENTRE, EXISTING, K, apply, look_at, perturb
from xarm_twin.hand_eye import HandEyeView, solve_hand_eye
from xarm_twin.wrist_calibration import bench_from_base_lab, pose_delta, project

# Eyes up to 15 cm either side of the board centre: about 20-25 deg of tilt variety on top of the roll sweep.
EYES = [(0.43, 0.16, 0.40), (0.58, 0.16, 0.32), (0.28, 0.16, 0.34), (0.43, 0.31, 0.33), (0.43, 0.01, 0.35),
        (0.55, 0.28, 0.30), (0.31, 0.04, 0.36), (0.55, 0.03, 0.38), (0.32, 0.27, 0.31), (0.50, 0.20, 0.42)]


def synthetic_views(truth, bench_from_base=None, eyes=EYES, roll=True, noise_px=0.0, seed=0):
    bench_from_base = bench_from_base_lab() if bench_from_base is None else bench_from_base
    rng = np.random.default_rng(seed)
    grid = apply(BENCH_FROM_BOARD, BOARD)
    views = []
    for index, eye in enumerate(eyes):
        angle = np.radians(35 * index) if roll else 0.0
        if roll:
            camera = look_at(eye, CENTRE, up=(np.cos(angle), np.sin(angle), 0.0))
        else:
            camera = look_at(eye, CENTRE)
            camera[:3, :3] = look_at(eyes[0], CENTRE)[:3, :3]  # pure translation between views
        px = project(K, camera, grid) + rng.normal(0, noise_px, (len(grid), 2))
        base_from_gripper = np.linalg.inv(bench_from_base) @ camera @ np.linalg.inv(truth)
        views.append(HandEyeView(f"view-{index:02d}", base_from_gripper, np.arange(24), BOARD, px,
                                 isaac_bench_from_camera=camera @ np.linalg.inv(truth) @ EXISTING))
    return views


def test_solve_recovers_mount_and_board_from_varied_views():
    truth = perturb(EXISTING, mm=8, deg=3)
    result = solve_hand_eye(synthetic_views(truth, noise_px=0.3), K)
    assert result.rotation_spread_deg > 10.0
    millimetres, degrees = pose_delta(result.gripper_from_camera, truth)
    assert millimetres < 1.0 and degrees < 0.2
    expected = np.linalg.inv(bench_from_base_lab()) @ BENCH_FROM_BOARD
    millimetres, degrees = pose_delta(result.base_from_board, expected)
    assert millimetres < 1.0 and degrees < 0.2
    assert result.rms_px < 0.6 and len(result.per_view_rms_px) == len(EYES)


def test_solve_refuses_views_without_rotation_diversity():
    with pytest.raises(ValueError, match="rotation diversity"):
        solve_hand_eye(synthetic_views(EXISTING, roll=False), K)


def test_solve_needs_at_least_eight_views():
    with pytest.raises(ValueError, match="at least 8"):
        solve_hand_eye(synthetic_views(EXISTING)[:7], K)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_hand_eye.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.hand_eye'`

- [ ] **Step 3: Implement `xarm_twin/hand_eye.py`** per the Interfaces block.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_hand_eye.py -q`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/hand_eye.py tests/test_hand_eye.py
git commit -m "feat: robot-world hand-eye solve with joint reprojection refinement"
```

---

### Task 6: Held-out evaluation, candidate optics and the fit CLI

**Files:**
- Modify: `xarm_twin/act_data.py:21-30`: move the module-level loop into `validate_optics(optics: dict) -> None` and call it on load
- Modify: `scripts/diagnostics/render_studio_pose.py:108-114`: add `"act_camera_calibration": ACT_CAMERA_CALIBRATION` and `"color_to_gripper_opencv": ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"]` to the returned report
- Create: `xarm_twin/hand_eye_report.py`
- Create: `scripts/diagnostics/fit_hand_eye.py`
- Test: `tests/test_hand_eye.py`

**Interfaces:**
- Consumes: Tasks 3–5; the `summary.json` format (Task 2); `select_stationary_pose`.
- Produces, in `hand_eye_report.py`:
  - `TARGET_MEDIAN_PX = 5.0`.
  - `check_render(pose_audit, studio_sample) -> None`. It raises `ValueError` containing "rerender" when `act_camera_calibration` or `color_to_gripper_opencv` is missing or differs from the current optics, or when the wrist `intrinsics_px` differ from `act_matrix("gripper_cam")` by more than 1e-3 px. It raises `ValueError` containing "different capture" when `pose_audit["studio_sample"] != studio_sample`.
  - `evaluate_hand_eye(train, heldout, matrix, bench_from_board, existing, optics, controller, captured_at_utc, survey_bench_from_base=None) -> tuple[dict, dict | None]`. It solves on `train`, sets `bench_from_base_he = bench_from_board @ inv(base_from_board)`, and scores each held-out view's wrist corners. The predictions are camera poses projecting `apply(bench_from_board, board_points)`:
    - `existing`: `bench_from_base_lab() @ B @ existing`
    - `fitted_lab_base`: `bench_from_base_lab() @ B @ X`
    - `fitted_hand_eye_base`: `bench_from_base_he @ B @ X`
    - `fitted_survey_base`: `survey @ B @ X`, only when a survey is given
    - `hand_eye_direct`: `inv(base_from_board) @ B @ X`, projecting `board_points` directly
    - `isaac_existing`: `isaac_bench_from_camera`, when present
    - `isaac_fitted`: `isaac_bench_from_camera @ inv(existing) @ X`, when present

    The report is `{"hand_eye": {"color_to_gripper_opencv", "base_from_board", "rms_px", "per_view_rms_px", "rotation_spread_deg", "delta_from_existing": {"mm", "deg"}}, "base": {"hand_eye_minus_lab", "survey_minus_lab"?, "hand_eye_minus_survey"?}, "heldout": {name: {key: score}}, "heldout_pooled": {key: score}, "selected", "meets_5px_target"}`. All base comparisons use `base_delta`. `selected` is "fitted" iff `heldout_pooled.fitted_lab_base.median_px < heldout_pooled.existing.median_px`, and `meets_5px_target` refers to `fitted_lab_base`.

    The candidate is `None` unless the fitted mount is selected. Otherwise it is a deep copy of `optics` with these changes, and it must pass `validate_optics`:
    - `captured_at_utc` set to the argument;
    - `gripper_cam.color_to_gripper_opencv = X`;
    - `gripper_cam.color_to_bench_opencv = bench_from_gripper(optics["studio_pose"]["tcp_mm_deg"], controller) @ X`;
    - `gripper_cam.fit = {"method": "robot-world hand-eye", "views", "heldout", "heldout_median_px", "rms_px"}`;
    - `gripper_cam.previous = {"captured_at_utc", "color_to_gripper_opencv"}`.

    `optics` must not be mutated.
- CLI: `fit_hand_eye.py --board SCALE.json --overhead C0 --train C1 ... --heldout H1 [H2 ...] --output DIR [--base-survey base-survey.json] [--controller ...]`.
  1. It loads `bench_from_board` from C0's stable overhead corners.
  2. For every capture (train and held-out) it calls `select_stationary_pose` and reads `-charuco/summary.json`, requiring the board spec there to equal the scale file's and ≥ `MIN_CORNERS` stable wrist corners. Captures whose overhead sees ≥ `MIN_CORNERS` stable corners add a board estimate for `check_board_fixed`, together with C0's.
  3. Held-out captures also need `-render/pose-audit.json`, which must pass `check_render`; the render supplies `isaac_bench_from_camera` (`simulated_cameras.gripper_cam.color_to_bench_opencv`).
  4. `captured_at_utc` is the latest training `host_unix_ms` as ISO-8601 UTC.

  It writes into a new `DIR`:
  - `fit.json`: inputs with paths and SHA-256 hashes, the board estimates and spread, and the report;
  - `<heldout>-residuals.csv`: corner id, observed u/v, then u/v per prediction key;
  - `<heldout>-overlay.png`: arrows from `existing` (amber) and `fitted_lab_base` (cyan) predictions to the observed corners on the ACT-view wrist frame;
  - `candidate-act_camera_optics.json`, when one is returned.

  It prints `selected`, the pooled medians per key, and the `base` block.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_hand_eye.py`)

```python
import copy

from calibration_fixtures import CONTROLLER
from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, validate_optics
from xarm_twin.hand_eye_report import check_render, evaluate_hand_eye
from xarm_twin.wrist_calibration import bench_from_gripper

HELD_EYES = [(0.47, 0.12, 0.36), (0.38, 0.22, 0.30)]
STAMP = "2026-12-01T00:00:00+00:00"


def evaluate(train_truth, held_truth, bench_from_base=None, survey=None):
    train = synthetic_views(train_truth, bench_from_base, noise_px=0.2)
    held = synthetic_views(held_truth, bench_from_base, eyes=HELD_EYES, seed=5)
    return evaluate_hand_eye(train, held, K, BENCH_FROM_BOARD, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP, survey)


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


def test_selection_adopts_a_mount_that_improves_the_heldout_poses():
    truth = perturb(EXISTING, mm=8, deg=3)
    report, candidate = evaluate(truth, truth)
    pooled = report["heldout_pooled"]
    assert report["selected"] == "fitted" and report["meets_5px_target"]
    assert pooled["fitted_lab_base"]["median_px"] < pooled["existing"]["median_px"]
    assert pooled["hand_eye_direct"]["median_px"] < 1.0
    validate_optics(candidate)
    fitted = np.asarray(candidate["gripper_cam"]["color_to_gripper_opencv"])
    np.testing.assert_allclose(bench_from_gripper(candidate["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ fitted,
                               candidate["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)
    assert candidate["captured_at_utc"] == STAMP
    np.testing.assert_array_equal(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], EXISTING)


def test_selection_keeps_the_existing_mount_when_only_training_improves():
    report, candidate = evaluate(perturb(EXISTING, mm=8, deg=3), EXISTING)
    assert report["selected"] == "existing" and candidate is None


def test_a_base_error_is_reported_separately_from_the_mount():
    real_base = bench_from_base_lab().copy()
    real_base[:3, 3] += [0.010, 0.0, 0.0]
    truth = perturb(EXISTING, mm=8, deg=3)
    report, _ = evaluate(truth, truth, bench_from_base=real_base, survey=real_base)
    assert report["base"]["hand_eye_minus_lab"]["dx_mm"] == pytest.approx(10.0, abs=1.0)
    assert abs(report["base"]["hand_eye_minus_survey"]["dx_mm"]) < 1.0
    assert max(pose_delta(np.asarray(report["hand_eye"]["color_to_gripper_opencv"]), truth)) < 1.0
    pooled = report["heldout_pooled"]
    assert pooled["fitted_hand_eye_base"]["median_px"] < pooled["fitted_lab_base"]["median_px"]


def test_optics_validation_rejects_a_wrong_serial():
    bad = copy.deepcopy(ACT_CAMERA_OPTICS)
    bad["gripper_cam"]["serial"] = "000000000000"
    with pytest.raises(ValueError, match="gripper_cam"):
        validate_optics(bad)
```

In `test_a_base_error_is_reported_separately_from_the_mount`, the scenario keeps `BENCH_FROM_BOARD` fixed and moves the real base 10 mm. The hand-eye mount must still come out right (< 1 mm), while the fitted mount under the lab base must do worse than under the measured base.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_hand_eye.py -q`
Expected: FAIL with `ImportError: cannot import name 'validate_optics'`

- [ ] **Step 3: Implement `validate_optics`** in `act_data.py`, keeping today's checks and message and raising per camera key.

- [ ] **Step 4: Implement `xarm_twin/hand_eye_report.py`** per the Interfaces block.

- [ ] **Step 5: Add the two fields to `render_studio_pose.py`'s report and implement `scripts/diagnostics/fit_hand_eye.py`.** Check: `.venv\Scripts\python.exe scripts/diagnostics/fit_hand_eye.py --help` exits 0.

- [ ] **Step 6: Run the full suite**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`
Expected: `42 passed` (11 existing + 11 charuco + 8 geometry + 4 base survey + 8 hand-eye)

- [ ] **Step 7: Commit**

```bash
git add xarm_twin/act_data.py xarm_twin/hand_eye_report.py scripts/diagnostics/render_studio_pose.py scripts/diagnostics/fit_hand_eye.py tests/test_hand_eye.py
git commit -m "feat: score hand-eye mount and base on held-out poses and write a candidate calibration"
```

---

### Task 7: Bench session, promotion and the board-free rerender

This task is operational. It needs the lab operator, both USB cameras and Studio in Manual Mode with state Normal. Ask the user before starting. No script commands the arm.

**Files:**
- Create: `outputs/act/real-reference/handeye/` (ignored evidence)
- Modify (promotion only): `assets/calibration/act_camera_optics.json`
- Modify: `outputs/act/real-reference/wrist-tabletop-registration.md`: append a "Hand-eye calibration" section

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$act = '.venv/Scripts/python.exe'
$cal = 'outputs/act/real-reference/handeye'
```

- [ ] **Step 1: Print and measure the board.** Run `& $act scripts/diagnostics/make_charuco_board.py "$cal/board"`. Print at 100%, mount the page flat on a stiff backing, measure both spans and fill `board-scale.json` from the template. Verify: `& $act -c "from xarm_twin.charuco import load_board; print(load_board('$cal/board/board-scale.json').pitch_mm)"`.

- [ ] **Step 2: Touch survey (6 touches, 3 board placements).** Place the board in three places spread across the reachable bench. In each, the operator closes the gripper and touches two well-separated inner corners (for example ids 0 and 23) with the tool vertical. Run for each touch:
  ```powershell
  node scripts/diagnostics/capture_studio_pose.cjs "$cal/touch-0N"
  & $act scripts/diagnostics/detect_charuco.py "$cal/touch-0N" --require top_cam
  ```
  Then:
  ```powershell
  & $act scripts/diagnostics/survey_base.py --board "$cal/board/board-scale.json" `
      --touch "$cal/touch-01=0" "$cal/touch-02=23" "$cal/touch-03=0" "$cal/touch-04=23" "$cal/touch-05=0" "$cal/touch-06=23" `
      --output "$cal/base-survey"
  ```
  Expected: `rms_mm` of a few mm or less. Note the `minus_lab` values. If one touch dominates the residual, retake it.

- [ ] **Step 3: Fix the board for the hand-eye session.** Remove the cube and place the board where the cube sits at pre-grasp. Park the arm clear of the board, then:
  ```powershell
  node scripts/diagnostics/capture_studio_pose.cjs "$cal/overhead"
  & $act scripts/diagnostics/detect_charuco.py "$cal/overhead" --require top_cam
  ```

- [ ] **Step 4: 12 training views (`view-01..12`).** Vary the wrist roll over ±45° (joint 7), the tilt by 20–30° in different directions, and the height between near pre-grasp and parked. Keep at least 6 corners in the wrist view. Capture each as in Step 3 and detect with `--require gripper_cam`; the arm may hide the board from the overhead, which only removes that view from the board-moved check.

- [ ] **Step 5: Two held-out views.** Take `held-pregrasp` (full pre-grasp pose) and `held-parked`, captured and detected like the training views. Render each:
  `& $isaac scripts/diagnostics/render_studio_pose.py "$cal/held-pregrasp" "$cal/held-pregrasp-render" --fixed-cube` (same for `held-parked`).

- [ ] **Step 6: Fit and score.**
  ```powershell
  $train = 1..12 | ForEach-Object { "$cal/view-{0:d2}" -f $_ }
  & $act scripts/diagnostics/fit_hand_eye.py --board "$cal/board/board-scale.json" --overhead "$cal/overhead" `
      --train @train --heldout "$cal/held-pregrasp" "$cal/held-parked" --base-survey "$cal/base-survey/base-survey.json" `
      --output "$cal/fit-01"
  ```
  Read the result in this order:
  1. `hand_eye_direct` should be near the training RMS. If it is not, the hand-eye itself is inconsistent: check `per_view_rms_px` for a bad view.
  2. `base.hand_eye_minus_survey` should be small. Two independent base measurements that agree mean the base is now measured.
  3. Compare `fitted_lab_base` with `fitted_hand_eye_base`. If the measured base clearly beats the lab base, the twin's base pose is part of the 75–95 px error.

- [ ] **Step 7: Promote the mount (only if `selected` is "fitted").**
  ```powershell
  $old = (Get-Content assets/calibration/act_camera_optics.json -Raw | ConvertFrom-Json).captured_at_utc -replace '[:+]', '-'
  Copy-Item assets/calibration/act_camera_optics.json "assets/calibration/act_camera_optics-$old.json"
  Copy-Item "$cal/fit-01/candidate-act_camera_optics.json" assets/calibration/act_camera_optics.json
  & $isaac scripts/diagnostics/render_camera_optics.py outputs/act/camera-optics/real "$cal/optics-check"
  ```
  Expected: `ACT_CAMERA_OPTICS_OK`, then the full test suite gives `42 passed`.

  **Base pose:** if `hand_eye_minus_survey` agrees within 3 mm and 0.3°, and both differ from the lab base by more than that, report the measured `ROBOT_X/Y/Z/YAW_DEG` to the user. Ask before editing `xarm_twin/lab.py`: that change moves the whole twin, so it is outside this plan. After a base change the mount does not need refitting, because the hand-eye mount does not depend on the base.

- [ ] **Step 8: Remove the board and rerender the saved parked and pre-grasp poses.**
  ```powershell
  $real = 'outputs/act/real-reference'
  foreach ($pose in 'pregrasp-capture-20261129-202937', 'pregrasp-confirmed-20261129-203245') {
      & $isaac scripts/diagnostics/render_studio_pose.py "$real/$pose" "$cal/$pose-render" --fixed-cube
  }
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-capture-20261129-202937-render" "$cal/parked-tabletop"
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-confirmed-20261129-203245-render" "$cal/pregrasp-tabletop" `
      --parked-top "$cal/pregrasp-capture-20261129-202937-render/top_cam-real-usb.png"
  ```
  Expected: the pre-grasp tabletop vertical offset falls well below 75–95 px, or the remaining error is explained by the reported base delta. Inspect the table, cube, bowl and visible gripper in `comparison.png`. If the table aligns but the cube is offset, record that the cube's dimensions and placement need measuring next (out of scope). Judge grasping only from a contact-enabled replay.

- [ ] **Step 9: Record and commit.** Append to `wrist-tabletop-registration.md`: held-out count, coverage, median, p90, max and signed shift per key; the base comparison; the selected calibration; and links to `fit.json`, the overlays and `base-survey.json`. Then:
  ```bash
  git add assets/calibration/act_camera_optics.json assets/calibration/act_camera_optics-*.json
  git commit -m "calib: adopt robot-world hand-eye wrist mount"
  ```
