> **Superseded** by `2026-11-30-wrist-plane-calibration.md` (no printed target). Kept for reference.

# Wrist ChArUco Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the wrist camera's single-pose mount estimate with one rigid `gripper_from_camera` transform fitted to a surveyed ChArUco board across three stationary poses, scored on a fourth held-out pose.

**Architecture:** Two new pure modules hold the logic. `xarm_twin/charuco.py` covers the board, survey and detection. `xarm_twin/wrist_calibration.py` covers geometry, the multi-pose fit and selection. Three thin scripts in `scripts/diagnostics/` wrap them: `make_charuco_board.py`, `detect_charuco.py` and `fit_wrist_charuco.py`. They consume the existing `capture_studio_pose.cjs` captures and the `render_studio_pose.py` renders. Each capture `C` gets sibling outputs `C-charuco/` (detections) and `C-render/` (Isaac render). Captures are never written into. The fit writes a report and, only when it wins on the held-out pose, a candidate `act_camera_optics.json` that the operator promotes by hand.

**Tech Stack:** Python 3.12, numpy, OpenCV `cv2.aruco.CharucoDetector` (4.13 in `.venv`, 4.14 in Isaac), Pillow, pytest.

**Spec:** `ACT_HANDOFF.md`, section "1. Establish a measured wrist projection" (with the Camera profiles and Geometry issue rows of its evidence table). Supporting evidence: `outputs/act/real-reference/wrist-tabletop-registration.md`.

## Global Constraints

- **Interpreters.** Tests: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q` (as `scripts/verify_act.ps1` does; 11 pass today). Board, detect and fit scripts: `.venv\Scripts\python.exe` (`$act`). Renders: Isaac Python. Set `$env:PYTHONUTF8 = '1'`.
- **No new dependencies.** Use numpy, OpenCV and Pillow only. No scipy: `.venv` is `uv sync`ed from the sibling LeRobot lockfile and would drop it. The least-squares fit is a small numpy Levenberg–Marquardt (Task 3).
- **Never command either arm.** Every script is read-only. The lab operator sets poses by hand-guiding in Studio Manual Mode. Leave the gripper as-is for all calibration captures.
- **Preserve originals.** Every output directory must not already exist (`mkdir(parents=True, exist_ok=False)`). Nothing writes inside a capture directory. `assets/calibration/act_camera_optics.json` changes only in Task 5's promotion step, and the previous file is archived first.
- **Orientation exactly once.** Store detections in native USB pixels. Convert to the ACT view only through `xarm_twin.act_data` (`orient_usb_rgb`, the new `act_pixels`, `act_camera_intrinsics`). The wrist (`gripper_cam`, serial `250122074608`) is rotated 180°; the overhead (`top_cam`, `134322070512`) is not.
- **Frames and units.** Bench frame as in `xarm_twin/lab.py`: z = 0 on the bench top, metres. Studio TCP is `[x,y,z mm, roll,pitch,yaw deg]` with R = Rz·Ry·Rx in the robot base frame. Transforms are 4×4 numpy arrays named `<to>_from_<from>`; OpenCV camera axes. `color_to_gripper_opencv` in the optics JSON is `gripper_from_camera` in ACT-view camera axes.
- **Base stays anchored.** `lab.ROBOT_POS` / `ROBOT_YAW_DEG` and the overhead pose are inputs, never fitted parameters.
- **Targets (spec).** Held-out median < 5 px is the initial aim (`TARGET_MEDIAN_PX = 5.0`). The fitted mount is selected only if its held-out Studio median beats the existing mount's. Otherwise the old calibration is carried forward and no candidate is written.
- **Git.** Work on branch `wrist-charuco`. This plan modifies four **untracked** files: `xarm_twin/act_data.py`, `scripts/diagnostics/render_studio_pose.py`, `check_wrist_tabletop.py` and `fit_camera_mounts.py`. Committing them also commits the pre-existing ACT work in them. The commit steps assume the user approved a baseline commit of the untracked ACT files before Task 1. Without that approval, skip every commit step and leave changes in the working tree.

## Review Focus

1. **Survey file left half-filled or mistyped** (template `null`, pitch typo, origin off the bench): the loader must refuse it and name the field. A silent wrong board pose poisons every residual. *Pinned in Task 1, `test_survey_rejects_unmeasured_or_implausible_values`.*
2. **Wrist sees only part of the board, or corners flicker in a "stationary" capture:** only corners that are stable across the capture are used, and the view check fails loudly when too few or too clustered. *Pinned in Task 2, `test_aggregation_keeps_only_corners_stable_across_the_capture` and `test_view_check_requires_enough_well_spread_stable_corners`.*
3. **Wrist 180° rotation applied twice or never:** detections from a synthetic capture must land at the rotated pixel in the ACT view. *Pinned in Task 2, `test_detect_capture_writes_native_rows_and_act_view_summary`.*
4. **Board bumped between captures:** overhead PnP across poses must catch it before the wrist fit absorbs it. *Pinned in Task 4, `test_overhead_check_flags_a_board_moved_between_captures`.*
5. **Render made with a different calibration or from a different capture than the one being fitted** (the existing renders predate this plan): the fit must refuse and say to rerender. *Pinned in Task 4, `test_render_must_match_its_capture_and_the_current_calibration`.*

---

### Task 1: Board specification, printable page and bench survey

**Files:**
- Create: `xarm_twin/charuco.py`
- Create: `scripts/diagnostics/make_charuco_board.py`
- Test: `tests/test_charuco.py`

**Interfaces:**
- Produces:
  - `PX_PER_MM = 20`; `PAGE_MM = (297, 210)` (A4 landscape); `MAX_PITCH_ERROR = 0.03`.
  - `@dataclass(frozen=True) BoardSpec(dictionary: str, squares: tuple[int, int], square_mm: float, marker_mm: float)` with `to_json() -> dict`, `from_json(d) -> BoardSpec`, `corner_count -> int` (`(sx-1)*(sy-1)`) and `board() -> cv2.aruco.CharucoBoard` (nominal size, metres).
  - `DEFAULT_BOARD = BoardSpec("DICT_4X4_50", (7, 5), 38.0, 28.0)`: 266×190 mm, 24 inner corners.
  - `corner_ids_to_board_points(spec, pitch_mm: tuple[float, float], ids) -> np.ndarray (K,3)` in metres. Corner `k` sits at `((k % (sx-1) + 1) * pitch_x, (k // (sx-1) + 1) * pitch_y, 0)`, which matches `CharucoBoard.getChessboardCorners()` at nominal pitch.
  - `board_page(spec, px_per_mm=PX_PER_MM, page_mm=PAGE_MM) -> np.ndarray (H,W) uint8`: the board centred on a white page. The bottom margin carries a label with the dictionary, squares, square/marker mm, "origin = outer grid corner beside marker 0", "+x →" and "+y ↓".
  - `save_page(path, page, px_per_mm=PX_PER_MM)`: PNG with `dpi = px_per_mm * 25.4` so it prints at actual size.
  - `@dataclass(frozen=True) BoardSurvey(spec, pitch_mm: tuple[float, float], thickness_m: float, bench_from_board: np.ndarray, source: dict)` with `corners_bench(ids) -> (K,3)`.
  - `load_survey(path) -> BoardSurvey`.
- Survey JSON (template written by the script, `null`s for the operator to fill):
  `{"board": spec.to_json(), "span_x": {"squares": int, "measured_mm": float}, "span_y": {...}, "thickness_mm": float, "origin_bench_m": [x, y], "yaw_deg": float, "notes": str, "placement_photo": str}`.
  `origin_bench_m` is the outer grid corner beside marker 0 (board-frame origin). `yaw_deg` is the angle of board +x from bench +X, counter-clockwise seen from above.
- Board-to-bench convention (board lies face up, so its OpenCV z points into the table):
  `bench_from_board = [[Rz(yaw) @ diag(1,-1,-1), (x, y, thickness_m)], [0,0,0,1]]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_charuco.py`

```python
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from xarm_twin.charuco import (
    DEFAULT_BOARD, PX_PER_MM, BoardSpec, board_page, corner_ids_to_board_points, detect_corners, load_survey,
    save_page,
)


def survey_dict(**overrides):
    data = {"board": DEFAULT_BOARD.to_json(), "span_x": {"squares": 6, "measured_mm": 228.0},
            "span_y": {"squares": 4, "measured_mm": 152.0}, "thickness_mm": 3.0,
            "origin_bench_m": [0.30, 0.10], "yaw_deg": 0.0, "notes": "fixture", "placement_photo": "p.jpg"}
    data.update(overrides)
    return data


def write_survey(tmp_path, data):
    path = tmp_path / "survey.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_default_board_is_pinned():
    assert DEFAULT_BOARD == BoardSpec("DICT_4X4_50", (7, 5), 38.0, 28.0)
    assert DEFAULT_BOARD.corner_count == 24
    assert BoardSpec.from_json(DEFAULT_BOARD.to_json()) == DEFAULT_BOARD


def test_board_points_use_measured_pitch_per_axis():
    points = corner_ids_to_board_points(DEFAULT_BOARD, (38.5, 37.5), [0, 1, 6, 23])
    np.testing.assert_allclose(points, [[0.0385, 0.0375, 0], [0.077, 0.0375, 0],
                                        [0.0385, 0.075, 0], [0.231, 0.15, 0]], atol=1e-12)
    nominal = corner_ids_to_board_points(DEFAULT_BOARD, (38.0, 38.0), range(24))
    np.testing.assert_allclose(nominal, DEFAULT_BOARD.board().getChessboardCorners(), atol=1e-6)


def test_survey_places_board_face_up_in_bench_frame(tmp_path):
    survey = load_survey(write_survey(tmp_path, survey_dict(yaw_deg=90.0)))
    np.testing.assert_allclose(survey.pitch_mm, (38.0, 38.0))
    # yaw 90: board +x -> bench +Y, board +y (down the page) -> bench +X; top surface at the board thickness.
    np.testing.assert_allclose(survey.corners_bench([0, 1, 6]),
                               [[0.338, 0.138, 0.003], [0.338, 0.176, 0.003], [0.376, 0.138, 0.003]], atol=1e-9)


@pytest.mark.parametrize("field, value, message", [
    ("thickness_mm", None, "thickness_mm"),
    ("span_x", {"squares": 6, "measured_mm": 250.0}, "pitch"),
    ("span_y", {"squares": 0, "measured_mm": 152.0}, "squares"),
    ("origin_bench_m", [2.0, 0.1], "outside the bench"),
])
def test_survey_rejects_unmeasured_or_implausible_values(tmp_path, field, value, message):
    with pytest.raises(ValueError, match=message):
        load_survey(write_survey(tmp_path, survey_dict(**{field: value})))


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

`detect_corners` belongs to Task 2. Write it here as a minimal implementation (Step 3) because the page test needs it; Task 2 adds its own tests.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.charuco'`

- [ ] **Step 3: Implement `xarm_twin/charuco.py`** (the interfaces above, plus `detect_corners(rgb, spec) -> (ids int (K,), px float (K,2))` sorted by id, returning empty arrays when nothing is found. It uses `cv2.aruco.CharucoDetector(spec.board()).detectBoard(gray)`.)
  `load_survey` collects every `null` or missing field and raises `ValueError` naming them. It also raises when:
  - `squares` is not in `1..squares-1` for its axis (message contains "squares");
  - the measured pitch differs from `square_mm` by more than `MAX_PITCH_ERROR` (message contains "pitch");
  - `thickness_mm` is outside `[0, 20]`;
  - any of the four outer board corners in bench XY falls outside `[BENCH_X0, BENCH_X0+BENCH_SIZE[0]] × [BENCH_Y0, BENCH_Y0+BENCH_SIZE[1]]` from `xarm_twin.lab` (message contains "outside the bench").

  `source` keeps the raw JSON plus its SHA-256.

- [ ] **Step 4: Implement `scripts/diagnostics/make_charuco_board.py OUTPUT_DIR`**: creates the directory (must not exist) and writes `board-page.png` (via `save_page`), `board-spec.json` and `board-survey-template.json` (the survey JSON with `null` for every measured field). It prints "Print board-page.png at 100% scale (no fit-to-page)."

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: `8 passed` (the parametrized survey test counts as 4).

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/charuco.py scripts/diagnostics/make_charuco_board.py tests/test_charuco.py
git commit -m "feat: ChArUco board spec, printable page and bench survey loader"
```

---

### Task 2: Corner detection across a stationary capture

**Files:**
- Modify: `xarm_twin/act_data.py`: add `act_pixels` next to `orient_usb_rgb`
- Modify: `xarm_twin/charuco.py`
- Create: `scripts/diagnostics/detect_charuco.py`
- Test: `tests/test_charuco.py`

**Interfaces:**
- Consumes: `BoardSpec`, `DEFAULT_BOARD`, `detect_corners`, `board_page` (Task 1); `CAMERAS`, `IMAGE_SHAPE`, `image_path`, `orient_usb_rgb` from `act_data`.
- Produces:
  - `act_data.act_pixels(camera: str, native_px) -> np.ndarray (K,2)`: identity for 0°, `(W-1-u, H-1-v)` for 180°.
  - `charuco.MIN_CORNERS = 6`, `MIN_SPAN = 0.20` (fraction of image width and of height), `MIN_DETECTION_RATE = 0.9`, `MAX_SPREAD_PX = 0.5`.
  - `@dataclass Corner(id: int, px: np.ndarray (2,), detections: int, spread_px: float, status: str)`, where status is `"stable" | "unstable" | "intermittent"`.
  - `aggregate_detections(rows: Iterable[tuple[frame_row, corner_id, u, v]], frames: int) -> list[Corner]` sorted by id. `px` is the per-axis median. `spread_px` is the 90th percentile distance from that median. A corner is "intermittent" if `detections < MIN_DETECTION_RATE * frames`, otherwise "unstable" if `spread_px > MAX_SPREAD_PX`, otherwise "stable".
  - `view_check(corners: list[Corner]) -> dict` → `{"stable": n, "span_xy": [fx, fy], "pass": bool}`, using stable corners only and ACT-view pixels.
  - `detect_capture(capture: Path, spec: BoardSpec, output: Path) -> dict`: reads `capture/cameras/capture.json` and every native `.npy` frame, detects per frame, and writes:
    - `output/corners.csv`, one row per frame detection: `camera, serial, frame_row, frame_number, device_timestamp_ms, timestamp_domain, host_received_s, corner_id, u_native_px, v_native_px`;
    - `output/summary.json`, `{camera: {"serial", "frames", "stable", "span_xy", "pass", "corners": {"<id>": {"px_act": [u, v], "detections", "spread_px", "status"}}}, "board": spec.to_json(), "capture": str}`, with pixels aggregated natively and then converted once with `act_pixels`;
    - `output/<camera>-corners.png`, the middle frame in the ACT view with stable corners green, others red, and ids labelled.

    It returns the summary dict.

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
    rows = [(f, 0, 100.0 + 0.1 * (f % 2), 50.0) for f in range(frames)]    # 0.1 px jitter
    rows += [(f, 1, 200.0 + 3.0 * (f % 2), 50.0) for f in range(frames)]  # flickers 3 px
    rows += [(f, 2, 300.0, 50.0) for f in range(5)]                       # seen in half the frames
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
    # Both cameras saw the same native frame, so the wrist's ACT pixel is the top camera's rotated by 180°.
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

- [ ] **Step 3: Implement `act_pixels` in `act_data.py`, and `Corner`, `aggregate_detections`, `view_check`, `detect_capture` in `charuco.py`** per the Interfaces block. `detect_capture` must not write until all frames are read. Write into a `mkdtemp` sibling and rename at the end, the same pattern as `EpisodeWriter`.

- [ ] **Step 4: Implement `scripts/diagnostics/detect_charuco.py CAPTURE [--board board-spec.json] [--output DIR]`**. The board defaults to `DEFAULT_BOARD`; output defaults to `<CAPTURE>-charuco`. It prints each camera's `stable`, `span_xy` and `pass`, and exits with status 1 if either camera fails. All outputs are still written so the operator can see why.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_charuco.py -q`
Expected: `13 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/act_data.py xarm_twin/charuco.py scripts/diagnostics/detect_charuco.py tests/test_charuco.py
git commit -m "feat: detect and aggregate stable ChArUco corners across a stationary capture"
```

---

### Task 3: Wrist geometry and the multi-pose mount fit

**Files:**
- Create: `xarm_twin/wrist_calibration.py`
- Modify: `scripts/diagnostics/check_wrist_tabletop.py:34-45`: `studio_prediction` becomes `bench_from_gripper(sample["tcp_mm_deg"], controller) @ X`
- Modify: `scripts/diagnostics/fit_camera_mounts.py:253-264`: `studio_mount` computes `mount` with `bench_from_gripper`
- Test: `tests/test_wrist_calibration.py`

**Interfaces:**
- Consumes: `act_data.ACT_CAMERA_OPTICS`, `act_camera_intrinsics`; `cameras.quat_matrix`; `lab.ROBOT_POS`, `lab.ROBOT_QUAT`.
- Produces:
  - `bench_from_gripper(tcp_mm_deg, controller_status: dict) -> (4,4)`. This is the existing flange math moved verbatim. It raises `ValueError("... translation-only ...")` on a non-zero world offset or TCP rotation offset.
  - `act_matrix(camera: str) -> (3,3)` built from `act_camera_intrinsics` (not `intrinsic_matrix`, which `fit_camera_mounts.py` already defines with a different signature).
  - `project(matrix, bench_from_camera, points_bench (N,3)) -> (N,2)`. It raises `ValueError("... behind the camera ...")` if any depth ≤ 0.
  - `bench_from_camera_pnp(points_bench, px, matrix) -> (4,4)`, using `cv2.solvePnP(..., flags=cv2.SOLVEPNP_IPPE)` and then `cv2.solvePnPRefineLM`. It needs ≥ 4 points.
  - `pose_delta(a, b) -> tuple[float, float]`: translation in mm and rotation angle in degrees of `inv(a) @ b`.
  - `score_pixels(predicted, observed) -> dict`: `{"points", "span_xy_px", "median_px", "p90_px", "max_px", "median_dx_px", "median_dy_px"}`. Signed values are `observed - predicted`.
  - `@dataclass CornerSet(ids: np.ndarray, points_bench: np.ndarray (K,3), px: np.ndarray (K,2))`, with px in the ACT view.
  - `@dataclass PoseObservation(name: str, bench_from_gripper: (4,4), isaac_bench_from_camera: (4,4), wrist: CornerSet, overhead: CornerSet, studio_sample: dict)`.
  - `@dataclass FitResult(gripper_from_camera: (4,4), rms_px: float, single_pose: dict[str, (4,4)])`.
  - `fit_gripper_from_camera(poses: Sequence[PoseObservation], matrix, initial: Sequence[(4,4)]) -> FitResult`.

    The parameters are `(rotation vector, translation m)` of `gripper_from_camera`. The residuals are the stacked `project(matrix, B_i @ X, wrist.points_bench) - wrist.px` over all poses. Starting points are each of `initial` plus each pose's single-pose estimate `inv(B_i) @ bench_from_camera_pnp(...)`. Keep the lowest final cost. `single_pose` holds those per-pose PnP estimates, which diagnose disagreement between poses. The solver is this numpy Levenberg–Marquardt:

```python
def _levenberg_marquardt(residuals, x, iterations=200):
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

- [ ] **Step 1: Write the failing tests** in `tests/test_wrist_calibration.py`

```python
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from xarm_twin.act_data import ACT_CAMERA_OPTICS
from xarm_twin.wrist_calibration import (
    CornerSet, PoseObservation, bench_from_camera_pnp, bench_from_gripper, fit_gripper_from_camera,
    act_matrix, pose_delta, project, score_pixels,
)

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = json.loads((ROOT / "assets/calibration/hardware/20261113T223406Z/controller.json")
                        .read_text(encoding="utf-8"))["status"]
EXISTING = np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])
K = act_matrix("gripper_cam")
# A 7x5 board's 24 corners at 38 mm pitch, face up at (0.30, 0.10), 3 mm thick.
GRID = np.array([[0.30 + 0.038 * (1 + k % 6), 0.10 + 0.038 * (1 + k // 6), 0.003] for k in range(24)])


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


EYES = [(0.42, 0.18, 0.34), (0.47, 0.22, 0.30), (0.39, 0.16, 0.40), (0.45, 0.24, 0.32)]
CENTRE = (0.433, 0.195, 0.0)  # middle of GRID


def synthetic_poses(truth, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    poses = []
    for index, eye in enumerate(EYES):
        camera = look_at(eye, CENTRE)
        observed = project(K, camera, GRID) + rng.normal(0, noise_px, (len(GRID), 2))
        wrist = CornerSet(np.arange(24), GRID, observed)
        empty = CornerSet(np.arange(0), np.zeros((0, 3)), np.zeros((0, 2)))
        poses.append(PoseObservation(f"pose-{index}", camera @ np.linalg.inv(truth), camera, wrist, empty, {}))
    return poses


def test_flange_transform_reproduces_the_stored_wrist_pose():
    wrist = ACT_CAMERA_OPTICS["gripper_cam"]
    predicted = bench_from_gripper(ACT_CAMERA_OPTICS["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ EXISTING
    np.testing.assert_allclose(predicted, wrist["color_to_bench_opencv"], atol=1e-9)


def test_flange_transform_rejects_rotated_tcp_offsets():
    with pytest.raises(ValueError, match="translation-only"):
        bench_from_gripper([0] * 6, {"xarm_tcp_offset": [0, 0, 172, 0, 0, 10], "xarm_world_offset": [0] * 6})


def test_projection_and_pnp_round_trip():
    camera = look_at((0.42, 0.18, 0.35), CENTRE)
    np.testing.assert_allclose(bench_from_camera_pnp(GRID, project(K, camera, GRID), K), camera, atol=1e-6)
    with pytest.raises(ValueError, match="behind the camera"):
        project(K, look_at((0.42, 0.18, -0.35), (0.42, 0.18, -1.0)), GRID)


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


def test_multi_pose_fit_recovers_the_mount_from_a_perturbed_start():
    truth = perturb(EXISTING, mm=8, deg=3)
    poses = synthetic_poses(truth, noise_px=0.3)[:3]
    result = fit_gripper_from_camera(poses, K, initial=[EXISTING])
    millimetres, degrees = pose_delta(result.gripper_from_camera, truth)
    assert millimetres < 1.0 and degrees < 0.2
    assert result.rms_px < 0.6
    assert set(result.single_pose) == {pose.name for pose in poses}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.wrist_calibration'`

- [ ] **Step 3: Implement `xarm_twin/wrist_calibration.py`** per the Interfaces block.

- [ ] **Step 4: Point both existing scripts at `bench_from_gripper`.** In `check_wrist_tabletop.py`, `studio_prediction` keeps its signature and returns `bench_from_gripper(studio_sample["tcp_mm_deg"], controller) @ np.asarray(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"])`. In `fit_camera_mounts.py`, `studio_mount` keeps its stationarity checks and its return value and replaces lines 253-264 with `mount = bench_from_gripper(pose["tcp_mm_deg"], status)`. Check: `.venv\Scripts\python.exe -c "import scripts.diagnostics.check_wrist_tabletop, scripts.diagnostics.fit_camera_mounts"` exits 0.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: `6 passed`

- [ ] **Step 6: Commit**

```bash
git add xarm_twin/wrist_calibration.py tests/test_wrist_calibration.py scripts/diagnostics/check_wrist_tabletop.py scripts/diagnostics/fit_camera_mounts.py
git commit -m "feat: multi-pose wrist mount fit with shared flange transform"
```

---

### Task 4: Overhead board check, held-out selection, candidate optics and the fit CLI

**Files:**
- Modify: `xarm_twin/act_data.py:21-30`: move the module-level loop into `validate_optics(optics: dict) -> None` and call it on load
- Modify: `scripts/diagnostics/render_studio_pose.py:108-114`: add `"act_camera_calibration": ACT_CAMERA_CALIBRATION` and `"color_to_gripper_opencv": ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"]` to the returned report
- Modify: `xarm_twin/wrist_calibration.py`
- Create: `scripts/diagnostics/fit_wrist_charuco.py`
- Test: `tests/test_wrist_calibration.py`

**Interfaces:**
- Consumes: everything Task 3 produced; `BoardSurvey`, `load_survey`, `BoardSpec` (Task 1); the `summary.json` format from `detect_capture` (Task 2); `select_stationary_pose(capture) -> (state, images, report)` from `scripts/diagnostics/render_studio_pose.py` (imports nothing from Isaac at module level).
- Produces, in `wrist_calibration.py`:
  - `TARGET_MEDIAN_PX = 5.0`; `MAX_BOARD_SPREAD_MM = 3.0`.
  - `check_render(pose_audit: dict, studio_sample: dict) -> None`. It raises `ValueError` whose message contains "rerender" when `act_camera_calibration` or `color_to_gripper_opencv` is missing or differs from the current `ACT_CAMERA_OPTICS`. It raises `ValueError` containing "different capture" when `pose_audit["studio_sample"] != studio_sample`. It also requires the render's wrist `intrinsics_px` to match `act_matrix("gripper_cam")` within 1e-3 px.
  - `overhead_board_check(poses, matrix, bench_from_camera) -> dict`. For each pose with ≥ `charuco.MIN_CORNERS` overhead corners it gives `{"corners", "camera_delta_mm", "camera_delta_deg", "surveyed_reprojection": score_pixels(...)}`: PnP from surveyed points against the calibrated overhead pose. Other poses get `{"status": "insufficient"}`. The result also includes `"spread_mm"`, the maximum pairwise distance between the PnP camera centres. It raises `ValueError` containing "board moved" when `spread_mm > MAX_BOARD_SPREAD_MM`.
  - `evaluate_calibration(train: Sequence[PoseObservation], heldout: PoseObservation, matrix, existing, optics: dict, controller: dict, captured_at_utc: str) -> tuple[dict, dict | None]`. It runs the fit with `initial=[existing]`. For every pose and role it scores four predictions against the wrist observations:
    - `studio_existing`: `B @ existing`
    - `studio_fitted`: `B @ X`
    - `isaac_existing`: `isaac_bench_from_camera`
    - `isaac_fitted`: `isaac_bench_from_camera @ inv(existing) @ X`

    It returns `(report, candidate)` with `report = {"fit": {"color_to_gripper_opencv", "rms_px", "delta_from_existing": {"mm", "deg"}, "single_pose_delta": {name: {"mm", "deg"}}}, "train": {name: {...4 scores}}, "heldout": {name: {...4 scores}}, "selected": "fitted"|"existing", "meets_5px_target": bool}`. `selected` is "fitted" iff held-out `studio_fitted.median_px < studio_existing.median_px`. `candidate` is `None` unless the fitted mount is selected. Otherwise it is a deep copy of `optics` with these changes:
    - `captured_at_utc` set to the argument;
    - `gripper_cam.color_to_gripper_opencv` set to `X`;
    - `gripper_cam.color_to_bench_opencv` set to `bench_from_gripper(optics["studio_pose"]["tcp_mm_deg"], controller) @ X`, which keeps `render_camera_optics.py`'s consistency check true;
    - `gripper_cam.fit` replaced by `{"method": "charuco multi-pose", "train": [...], "heldout": name, "heldout_median_px", "rms_px"}`;
    - `gripper_cam.previous` set to `{"captured_at_utc", "color_to_gripper_opencv"}` from the input.

    The candidate passes `validate_optics`. The input `optics` must not be mutated.
- CLI: `fit_wrist_charuco.py --survey S --train C1 C2 C3 [...] --heldout C4 --output DIR [--controller assets/calibration/hardware/20261113T223406Z/controller.json]`. It requires ≥ 3 training captures and the held-out capture must not be among them. For each capture `C` it:
  1. calls `select_stationary_pose(C)` for the Studio sample and the oriented images;
  2. runs `check_render(json(C-render/pose-audit.json), sample)`;
  3. reads stable corners from `C-charuco/summary.json` (wrist and overhead, `px_act`) and requires the board spec there to equal the survey's;
  4. maps ids to `survey.corners_bench`;
  5. requires ≥ `MIN_CORNERS` stable wrist corners.

  It then runs `overhead_board_check` against `ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"]` and `evaluate_calibration` with `captured_at_utc` equal to the latest training `host_unix_ms` as ISO-8601 UTC. It writes into a new `DIR`:
  - `fit.json`: survey path + SHA-256, board, controller path, intrinsics, per-pose Studio samples and corner counts, the overhead check, and the report;
  - `<pose>-residuals.csv`: `corner_id, observed_u, observed_v` plus u/v for each of the four predictions;
  - `heldout-overlay.png`: the held-out wrist frame in the ACT view, with arrows from the `studio_existing` (amber) and `studio_fitted` (cyan) predictions to the observed corners;
  - `candidate-act_camera_optics.json`, only when one is returned.

  It prints `selected`, held-out medians and `meets_5px_target`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_wrist_calibration.py`)

```python
import copy

from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, validate_optics
from xarm_twin.wrist_calibration import check_render, evaluate_calibration, overhead_board_check

TOP = np.asarray(ACT_CAMERA_OPTICS["top_cam"]["color_to_bench_opencv"])
K_TOP = act_matrix("top_cam")


def with_overhead(poses, shifts_mm):
    for pose, shift in zip(poses, shifts_mm, strict=True):
        seen_at = GRID + [shift / 1000, 0.0, 0.0]
        pose.overhead = CornerSet(np.arange(24), GRID, project(K_TOP, TOP, seen_at))
    return poses


def test_overhead_check_flags_a_board_moved_between_captures():
    report = overhead_board_check(with_overhead(synthetic_poses(EXISTING), [0, 0, 0, 0]), K_TOP, TOP)
    assert report["spread_mm"] < 0.5
    assert report["pose-0"]["surveyed_reprojection"]["median_px"] < 0.1
    with pytest.raises(ValueError, match="board moved"):
        overhead_board_check(with_overhead(synthetic_poses(EXISTING), [0, 0, 5, 0]), K_TOP, TOP)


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


def test_selection_adopts_a_fit_that_improves_the_heldout_pose():
    truth = perturb(EXISTING, mm=8, deg=3)
    poses = synthetic_poses(truth, noise_px=0.2)
    report, candidate = evaluate_calibration(poses[:3], poses[3], K, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER,
                                             "2026-12-01T00:00:00+00:00")
    held = report["heldout"]["pose-3"]
    assert report["selected"] == "fitted" and report["meets_5px_target"]
    assert held["studio_fitted"]["median_px"] < held["studio_existing"]["median_px"]
    validate_optics(candidate)
    fitted = np.asarray(candidate["gripper_cam"]["color_to_gripper_opencv"])
    np.testing.assert_allclose(fitted, report["fit"]["color_to_gripper_opencv"])
    np.testing.assert_allclose(bench_from_gripper(candidate["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ fitted,
                               candidate["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)
    assert candidate["captured_at_utc"] == "2026-12-01T00:00:00+00:00"
    np.testing.assert_array_equal(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], EXISTING)


def test_selection_keeps_the_existing_mount_when_only_training_improves():
    training = synthetic_poses(perturb(EXISTING, mm=8, deg=3))[:3]
    heldout = synthetic_poses(EXISTING)[3]
    report, candidate = evaluate_calibration(training, heldout, K, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER,
                                             "2026-12-01T00:00:00+00:00")
    assert report["selected"] == "existing" and candidate is None
    assert report["train"]["pose-0"]["studio_fitted"]["median_px"] < report["train"]["pose-0"]["studio_existing"]["median_px"]


def test_optics_validation_rejects_a_wrong_serial():
    bad = copy.deepcopy(ACT_CAMERA_OPTICS)
    bad["gripper_cam"]["serial"] = "000000000000"
    with pytest.raises(ValueError, match="gripper_cam"):
        validate_optics(bad)
```

`PoseObservation` must be a mutable dataclass: `with_overhead` assigns `pose.overhead`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_wrist_calibration.py -q`
Expected: FAIL with `ImportError: cannot import name 'validate_optics'`

- [ ] **Step 3: Implement `validate_optics` in `act_data.py`** (same checks and message as today's loop, raised per camera key) and call it at import.

- [ ] **Step 4: Implement `check_render`, `overhead_board_check` and `evaluate_calibration` in `wrist_calibration.py`** per the Interfaces block.

- [ ] **Step 5: Add the two fields to `render_studio_pose.py`'s report**, then implement `scripts/diagnostics/fit_wrist_charuco.py` per the CLI interface. Check: `.venv\Scripts\python.exe scripts/diagnostics/fit_wrist_charuco.py --help` exits 0.

- [ ] **Step 6: Run the full suite**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`
Expected: `34 passed` (11 existing + 12 charuco + 11 wrist calibration)

- [ ] **Step 7: Commit**

```bash
git add xarm_twin/act_data.py xarm_twin/wrist_calibration.py scripts/diagnostics/render_studio_pose.py scripts/diagnostics/fit_wrist_charuco.py tests/test_wrist_calibration.py
git commit -m "feat: score wrist mounts on a held-out ChArUco pose and write a candidate calibration"
```

---

### Task 5: Bench session, promotion and the board-free rerender

This task is operational. It needs the lab operator, both USB cameras and Studio in Manual Mode with state Normal. Ask the user before starting it. No script commands the arm.

**Files:**
- Create: `outputs/act/real-reference/charuco/` (ignored evidence)
- Modify (promotion only): `assets/calibration/act_camera_optics.json`
- Modify: `outputs/act/real-reference/wrist-tabletop-registration.md`: append a "ChArUco calibration" section linking `fit.json` and the overlay

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$act = '.venv/Scripts/python.exe'
$cal = 'outputs/act/real-reference/charuco'
```

- [ ] **Step 1: Make and survey the board.** Run `& $act scripts/diagnostics/make_charuco_board.py "$cal/board"`. Print `board-page.png` at 100% and mount it flat. Measure the span across 6 squares (x) and 4 squares (y), the thickness, the origin corner position from fixed bench references, and the yaw. Copy `board-survey-template.json` to `board-survey.json`, fill it in, and save a placement photo beside it. Verify: `& $act -c "from xarm_twin.charuco import load_survey; print(load_survey('$cal/board/board-survey.json').bench_from_board)"` prints a 4×4 without error. The board stays fixed until Step 4 ends.

- [ ] **Step 2: Parked view first.** With the arm parked and stationary, run:
  ```powershell
  node scripts/diagnostics/capture_studio_pose.cjs "$cal/board-pose-01"
  & $act scripts/diagnostics/detect_charuco.py "$cal/board-pose-01"
  ```
  Expected: both cameras `pass`. If the wrist fails, move the board (and re-survey it) or choose a pose that sees more of it. Do not continue on a failing view.

- [ ] **Step 3: Three more stationary poses** (`board-pose-02..04`) with varied wrist orientation and height. Make `board-pose-04` a full pre-grasp pose and reserve it as held-out. Run capture and detect for each, as in Step 2.

- [ ] **Step 4: Render each pose** with the current calibration:
  `& $isaac scripts/diagnostics/render_studio_pose.py "$cal/board-pose-0N" "$cal/board-pose-0N-render" --fixed-cube` for N = 1..4.

- [ ] **Step 5: Fit and score.**
  ```powershell
  & $act scripts/diagnostics/fit_wrist_charuco.py --survey "$cal/board/board-survey.json" `
      --train "$cal/board-pose-01" "$cal/board-pose-02" "$cal/board-pose-03" --heldout "$cal/board-pose-04" --output "$cal/fit-01"
  ```
  Expected: `fit.json`, four residual CSVs and `heldout-overlay.png`. Before accepting the result, inspect the overlay, `single_pose_delta` and per-pose signed shifts.
  - If the single-pose estimates disagree by several mm or degrees, the base and wrist terms are trading off. Name the ambiguous term and take the one extra pose that resolves it, as `board-pose-05`, a fresh `fit-02`.
  - If `selected` is "existing", stop here and keep the current calibration.

- [ ] **Step 6: Promote (only if `selected` is "fitted").** Archive first, then copy:
  ```powershell
  $old = (Get-Content assets/calibration/act_camera_optics.json -Raw | ConvertFrom-Json).captured_at_utc -replace '[:+]', '-'
  Copy-Item assets/calibration/act_camera_optics.json "assets/calibration/act_camera_optics-$old.json"
  Copy-Item "$cal/fit-01/candidate-act_camera_optics.json" assets/calibration/act_camera_optics.json
  & $isaac scripts/diagnostics/render_camera_optics.py outputs/act/camera-optics/real "$cal/optics-check"
  ```
  Expected: the last command prints `ACT_CAMERA_OPTICS_OK`. Then run the full test suite; expected `34 passed`.

- [ ] **Step 7: Remove the board and rerender the saved parked and pre-grasp poses.**
  ```powershell
  $real = 'outputs/act/real-reference'
  foreach ($pose in 'pregrasp-capture-20261129-202937', 'pregrasp-confirmed-20261129-203245') {
      & $isaac scripts/diagnostics/render_studio_pose.py "$real/$pose" "$cal/$pose-render" --fixed-cube
  }
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-capture-20261129-202937-render" "$cal/parked-tabletop"
  & $act scripts/diagnostics/check_wrist_tabletop.py "$cal/pregrasp-confirmed-20261129-203245-render" "$cal/pregrasp-tabletop" `
      --parked-top "$cal/pregrasp-capture-20261129-202937-render/top_cam-real-usb.png"
  ```
  Expected: the pre-grasp tabletop median vertical offset falls well below the previous 75–95 px. Inspect the static tabletop, the cube, the bowl and the visible gripper in `comparison.png`. If the table aligns but the cube is still offset, record that the cube's dimensions, placement and yaw need measuring next; that is out of scope here. Judge grasping only from a contact-enabled replay, not these fixed-cube renders.

- [ ] **Step 8: Record and commit.** Append the ChArUco section to `wrist-tabletop-registration.md`: held-out point count, coverage, median, p90, max, signed shift, selected calibration, and links to `fit.json` and the overlay. Then:
  ```bash
  git add assets/calibration/act_camera_optics.json assets/calibration/act_camera_optics-*.json
  git commit -m "calib: adopt ChArUco multi-pose wrist mount"
  ```
