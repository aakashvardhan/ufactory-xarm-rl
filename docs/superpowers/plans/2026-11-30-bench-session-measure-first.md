# Bench Session: Measure First Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the next bench session into a measurement session. Read the arm from the controller's own 100 Hz state report (read-only), time-align it with both cameras, check the depth sensor against a tape, calibrate the wrist mount, and judge every result against something independent of our own fit.

**Architecture:** Raw first, then parse. A recorder connects only to the controller's real-time report port and stores the exact bytes it receives with host timestamps; parsing, timing and checks run offline on those bytes, so a parser mistake never costs a bench session. Three small pure modules do the analysis:
- `controller_report` parses the 87-byte packets;
- `stream_sync` measures rate, gaps, clock drift and the camera-to-arm delay;
- `calibration_checks` runs leave-one-out, bootstrap, the depth-scale fit and the two-camera cube check.

A thin check CLI writes one `checks.json` with pass/fail against thresholds fixed in this plan before any data is taken.

**Tech Stack:** Python 3.12, numpy, OpenCV, stdlib `socket`/`struct`, pytest. No new dependencies.

**Spec:** `ACT_HANDOFF.md` §1 (measured wrist projection) and §2 (Studio data path, timing, live path). The user approved proposing a read-only connection to the controller's state report in addition to Studio exports. This plan replaces Task 7 of `docs/superpowers/plans/2026-11-30-wrist-plane-calibration.md`; its Tasks 1–6 are merged and are inputs here.

**Vendor facts this plan relies on** (checked 2026-11-30):
- Port 30003 is the controller's real-time report, firmware V1.8.0+, 100 Hz ([UFACTORY TCP port data description](https://docs.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port)). This controller runs firmware 2.7.1 (`assets/calibration/hardware/20261113T223406Z/controller.json`).
- Port 502 is the command port; 30001/30002 are slower reports (`x_config.py` in xArm-Python-SDK).
- Packet layout from the SDK's own parser (`__handle_report_real` in `xarm/x3/base.py`), 87 bytes:

| Bytes | Field | Encoding |
|---|---|---|
| 0–3 | length | u32 big-endian |
| 4 | state (low 4 bits), mode (high 4 bits) | u8 |
| 5–6 | command count | u16 big-endian |
| 7–34 | 7 joint angles, rad | 7 × float32 little-endian |
| 35–58 | TCP x, y, z (mm), roll, pitch, yaw (rad) | 6 × float32 little-endian |
| 59–86 | 7 joint torques | 7 × float32 little-endian |

- The real-time report carries **no gripper position** and **no device timestamp or packet counter**.

## Global Constraints

- **Read-only, enforced in code.** The recorder opens exactly one TCP connection, to port **30003** on the arm's IP, and never calls `send`/`sendall`. It never opens 502, 30000, 30001 or 30002, never talks to Studio's websocket, and has no command code path. Nothing in this plan commands either arm.
- **Arms:** 192.168.1.220 (active, the only one connected to here); 192.168.1.241 is never touched. The operator moves the arm by hand in Studio Manual Mode.
- **Raw first.** Every recording keeps its original bytes (`report.bin`), its receive log, Studio's original export and the camera frames untouched. All derived files go to new sibling directories.
- **Thresholds are fixed now** (the constants in Tasks 1–4) and are not tuned after seeing data. If one fails, the session records the failure; it does not move the line.
- **Interpreters:** tests `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q` (56 pass today); scripts `.venv\Scripts\python.exe`; renders Isaac Python; `$env:PYTHONUTF8 = '1'`.
- **No new dependencies:** numpy, OpenCV, Pillow, stdlib.
- **Units:** joints in the report are radians; TCP position mm, orientation rad; transforms 4×4 `<to>_from_<from>` in metres; times in seconds (`*_s`) or nanoseconds (`*_ns`) as named.
- **Git:** work on branch `bench-measure-first`; stage files by explicit path only (unrelated uncommitted files exist in the tree).

## Review Focus

1. **The recorder sends something, or connects to a command port.** It must be impossible, not just unlikely. *Pinned in Task 2, `test_recorder_sends_nothing_and_keeps_the_exact_bytes` and `test_recorder_refuses_any_port_but_the_realtime_report`.*
2. **TCP delivers packets split or merged across reads.** The splitter must reassemble exactly and refuse a corrupt length rather than drift. *Pinned in Task 1, `test_stream_is_split_on_the_length_field_regardless_of_read_boundaries`.*
3. **A network stall gets interpolated over** and becomes fake smooth motion in the training labels. *Pinned in Task 3, `test_joint_lookup_refuses_to_interpolate_across_a_gap`.*
4. **The camera-to-arm delay estimate locks onto the wrong peak** (repetitive motion). It must refuse when the peak is not distinct. *Pinned in Task 3, `test_lag_estimate_refuses_an_ambiguous_peak`.*
5. **The cube is not in view, or the bowl is mistaken for it,** in the two-camera check, producing a confident wrong number. *Pinned in Task 4, `test_cube_top_returns_none_when_the_cube_is_not_there`.*

---

### Task 1: Parse the real-time report

**Files:**
- Create: `xarm_twin/controller_report.py`
- Create: `tests/tests_support_report.py` (the `packet()` builder below; Task 2's tests import it too)
- Test: `tests/test_controller_report.py`

**Interfaces:**
- Produces:
  - `REALTIME_PORT = 30003`; `PACKET_BYTES = 87`; `NOMINAL_PERIOD_S = 0.010`.
  - `@dataclass(frozen=True) ReportSample(state: int, mode: int, command_count: int, joints_rad: tuple[float, ...], tcp: tuple[float, ...], torques: tuple[float, ...])`.
  - `parse_packet(packet: bytes) -> ReportSample`: raises `ValueError` containing "length" unless `len(packet) == PACKET_BYTES` and the length field equals `PACKET_BYTES`.
  - `split_stream(data: bytes) -> tuple[list[tuple[int, bytes]], bytes]`: (offset, packet) pairs for every complete packet, plus the unconsumed tail. Raises `ValueError` containing "length" if a length field is not `PACKET_BYTES` (no resynchronising guesses).
  - `load_recording(directory: Path) -> dict[str, np.ndarray]`: reads `report.bin` and `report-recv.csv` (Task 2) and returns `t_host_unix_s (N,)`, `t_host_mono_s (N,)`, `joints_rad (N,7)`, `tcp (N,6)`, `torques (N,7)`, `state (N,)`, `mode (N,)`, `command_count (N,)`. Each packet gets the receive time of the read that delivered its last byte.

The layout table in the plan header is the specification. If the first real bytes show the length field means something else (for example 83, excluding the header), stop and report: the recorder keeps raw bytes, so only this parser changes.

- [ ] **Step 1: Write the test helper and the failing tests.** `tests/tests_support_report.py`:

```python
import struct

PACKET_BYTES = 87  # duplicated on purpose: the helper must not import the code under test
JOINTS = (2.9395, 0.5515, -3.2463, 0.1868, 1.5289, 0.1920, -1.5167)
TCP = (354.4, -92.6, 136.6, -2.8693, -0.7278, -0.2723)


def packet(state=2, mode=2, count=7, joints=JOINTS, tcp=TCP, torques=(0.1,) * 7, length=PACKET_BYTES):
    body = bytes([state | mode << 4]) + struct.pack(">H", count)
    body += struct.pack("<7f", *joints) + struct.pack("<6f", *tcp) + struct.pack("<7f", *torques)
    return struct.pack(">I", length) + body
```

`tests/test_controller_report.py`:

```python
import numpy as np
import pytest

from tests_support_report import JOINTS, TCP, packet
from xarm_twin.controller_report import PACKET_BYTES, parse_packet, split_stream


def test_packet_fields_follow_the_sdk_layout():
    sample = parse_packet(packet(state=1, mode=2, count=513))
    assert (sample.state, sample.mode, sample.command_count) == (1, 2, 513)
    np.testing.assert_allclose(sample.joints_rad, JOINTS, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sample.tcp, TCP, rtol=1e-6)
    assert len(packet()) == PACKET_BYTES


def test_stream_is_split_on_the_length_field_regardless_of_read_boundaries():
    stream = packet(count=1) + packet(count=2) + packet(count=3)[:40]
    packets, tail = split_stream(stream)
    assert [offset for offset, _ in packets] == [0, PACKET_BYTES]
    assert [parse_packet(p).command_count for _, p in packets] == [1, 2]
    assert tail == packet(count=3)[:40]
    with pytest.raises(ValueError, match="length"):
        split_stream(packet(length=83) + packet())
```

- [ ] **Step 2: Run to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_controller_report.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'xarm_twin.controller_report'`

- [ ] **Step 3: Implement `xarm_twin/controller_report.py`** per the Interfaces block, with `struct` formats `>I`, `>H`, `<7f`, `<6f`, `<7f`.

- [ ] **Step 4: Run to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_controller_report.py -q`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/controller_report.py tests/tests_support_report.py tests/test_controller_report.py
git commit -m "feat: parse the xArm real-time state report"
```

---

### Task 2: Read-only report recorder

**Files:**
- Create: `scripts/diagnostics/record_controller_report.py`
- Test: `tests/test_record_controller_report.py`

**Interfaces:**
- Consumes: `REALTIME_PORT`, `PACKET_BYTES`, `split_stream`, `load_recording` (Task 1).
- Produces:
  - `record(host: str, output: Path, seconds: float | None, *, port: int = REALTIME_PORT, stop: threading.Event | None = None) -> dict`. Before connecting, raises `ValueError` containing "30003" when `port != REALTIME_PORT` and `host != "127.0.0.1"`. The `port` parameter exists only so tests can reach a local fake controller; the CLI never exposes it. Writes into a new directory `output` (must not exist):
    - `report.bin`: every received byte, in order, unmodified;
    - `report-recv.csv`: one row per `recv`: `byte_offset, nbytes, host_mono_ns, host_unix_ns`;
    - `summary.json`: host, port, start/end UTC, bytes, packets, median/p99/max interval (ms), `bytes_sent: 0`.
    Returns the summary.
  - The socket is wrapped so `send`, `sendall` and `sendto` raise `RuntimeError("read-only recorder")`; the code never calls them.
  - CLI: `record_controller_report.py HOST OUTPUT [--seconds S]`. HOST must be `192.168.1.220` unless `--allow-host` is given (so the second arm is never reached by a typo). Ctrl+C stops cleanly and still writes `summary.json`.

- [ ] **Step 1: Write the failing tests** in `tests/test_record_controller_report.py`

```python
import socket
import threading

import pytest

from tests_support_report import packet
from scripts.diagnostics.record_controller_report import record
from xarm_twin.controller_report import PACKET_BYTES, load_recording


def fake_controller(payload, chunks):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    received = []

    def serve():
        connection, _ = server.accept()
        connection.settimeout(0.5)
        for start in range(0, len(payload), chunks):
            connection.sendall(payload[start:start + chunks])
        try:
            received.append(connection.recv(1024))
        except socket.timeout:
            received.append(b"")
        connection.close()
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1], received


def test_recorder_sends_nothing_and_keeps_the_exact_bytes(tmp_path):
    payload = b"".join(packet(count=i) for i in range(5))
    port, received = fake_controller(payload, chunks=50)  # deliberately splits packets across reads
    summary = record("127.0.0.1", tmp_path / "rec", seconds=1.0, port=port)
    assert (tmp_path / "rec" / "report.bin").read_bytes() == payload
    assert summary["packets"] == 5 and summary["bytes_sent"] == 0
    assert received == [b""]  # the fake controller saw zero bytes from the recorder
    assert list(load_recording(tmp_path / "rec")["command_count"]) == [0, 1, 2, 3, 4]


def test_recorder_refuses_any_port_but_the_realtime_report(tmp_path):
    for port in (502, 30000, 30001, 30002):
        with pytest.raises(ValueError, match="30003"):
            record("192.168.1.220", tmp_path / f"p{port}", seconds=0.1, port=port)
```

- [ ] **Step 2: Run to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_record_controller_report.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `record()` and the CLI** per the Interfaces block: connect, `settimeout(0.25)`, loop on `recv(4096)` until `seconds` elapse, `stop` is set, or the peer closes; append the bytes and one CSV row per read.

- [ ] **Step 4: Run to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_record_controller_report.py tests/test_controller_report.py -q`
Expected: `4 passed`. Also `.venv\Scripts\python.exe scripts/diagnostics/record_controller_report.py --help` exits 0.

- [ ] **Step 5: Commit**

```bash
git add scripts/diagnostics/record_controller_report.py tests/test_record_controller_report.py
git commit -m "feat: read-only recorder for the controller's 100 Hz state report"
```

---

### Task 3: Stream timing: rate, gaps, drift, delay

**Files:**
- Create: `xarm_twin/stream_sync.py`
- Create: `scripts/diagnostics/analyze_timing_take.py`
- Test: `tests/test_stream_sync.py`

**Interfaces:**
- Produces:
  - `GAP_FACTOR = 1.5`; `MAX_INTERPOLATION_GAP_S = 0.05`; `LAG_SEARCH_S = 0.3`; `MIN_PEAK_RATIO = 1.2`; `MIN_PEAK_CORRELATION = 0.5` (added by ruling during execution: a peak whose Pearson correlation is below 0.5 is refused as "ambiguous", so a missed tap window or a delay beyond ±0.3 s never yields a number).
  - `stream_stats(times_s, nominal_period_s) -> dict`: `count`, `median_period_ms`, `p99_period_ms`, `max_gap_ms`, `gaps` (list of `[start_s, duration_ms]` for intervals > `GAP_FACTOR × nominal`).
  - `fit_clock(device_s, host_s) -> dict`: least-squares `host = offset + (1 + drift) × device`; returns `offset_s`, `drift_ppm`, `residual_p99_ms`. Used for camera frames (device timestamp vs host arrival).
  - `frame_motion(gray_frames: np.ndarray (N,H,W) uint8) -> (N,)`: mean absolute difference to the previous frame (first value 0), on frames downsampled ×4.
  - `estimate_lag(t_ref, s_ref, t_other, s_other, max_lag_s=LAG_SEARCH_S) -> dict`: for every 1 ms shift within ±`max_lag_s`, correlate the `other` signal's real samples (z-scored) against the `ref` signal interpolated at those sample times minus the shift, then refine the best shift with a parabola. Interpolating the 30 Hz camera signal onto a 1 ms grid instead biased a 20 ms tap by up to 6.6 ms; this was ruled during execution. A peak at the edge of the search window raises `ValueError` too. Returns `lag_s` (positive: `other` happens later than `ref`) and `peak_ratio` (best peak / best peak more than 30 ms away). Raises `ValueError` containing "ambiguous" when `peak_ratio < MIN_PEAK_RATIO`.
  - `joints_at(query_s, report_t_s, joints, lag_s=0.0) -> (M,7)`: linear interpolation at `query_s - lag_s`; raises `ValueError` containing "gap" if any query falls inside an interval longer than `MAX_INTERPOLATION_GAP_S`, or "outside" if beyond the recording.
  - `MAX_TAP_DISAGREEMENT_S = 0.010`; `MAX_DRIFT_PPM = 100`; `MAX_MOTION_GAP_MS = 100`.
  - CLI `analyze_timing_take.py REPORT_DIR CAPTURE_DIR --tap START END --tap START END --output DIR`. `--tap` gives a window in seconds from the report's first packet around each operator tap (read from the operator's notes or phone video). It:
    1. loads the report with `load_recording`; joint speed is the norm of the joint velocity (`np.gradient` over `t_host_unix_s`);
    2. loads the wrist frames (`CAPTURE_DIR/cameras/gripper_cam/*.npy`, grey) and their times (`capture.json` frame timestamps, system-time domain, ms → s);
    3. runs `estimate_lag` inside each tap window;
    4. runs `fit_clock` per camera (device timestamp against host arrival) and `stream_stats` on the report.

    It writes `timing.json` with all numbers, a pass flag against each constant above, and the mean of the two tap delays as `camera_minus_report_s`.

- [ ] **Step 1: Write the failing tests** in `tests/test_stream_sync.py`

```python
import numpy as np
import pytest

from xarm_twin.stream_sync import estimate_lag, fit_clock, joints_at, stream_stats


def taps(t, at=(1.0, 4.0)):
    return sum(np.exp(-((t - a) / 0.02) ** 2) for a in at)


def test_stream_stats_reports_rate_and_gaps():
    t = np.r_[np.arange(0, 1, 0.01), np.arange(1.2, 2, 0.01)]
    stats = stream_stats(t, 0.010)
    assert stats["median_period_ms"] == pytest.approx(10.0)
    assert stats["max_gap_ms"] == pytest.approx(210.0, abs=0.1)
    assert len(stats["gaps"]) == 1


def test_clock_fit_recovers_offset_and_drift():
    device = np.arange(0, 60, 1 / 30)
    host = 2.5 + device * (1 + 40e-6) + np.random.default_rng(0).normal(0, 0.0005, device.size)
    fit = fit_clock(device, host)
    assert fit["offset_s"] == pytest.approx(2.5, abs=1e-3) and fit["drift_ppm"] == pytest.approx(40, abs=5)


def test_lag_estimate_recovers_a_known_delay_from_two_taps():
    t_arm = np.arange(0, 5, 0.01)
    t_cam = np.arange(0, 5, 1 / 30)
    result = estimate_lag(t_arm, taps(t_arm), t_cam, taps(t_cam - 0.047))
    assert result["lag_s"] == pytest.approx(0.047, abs=0.005)


def test_lag_estimate_refuses_an_ambiguous_peak():
    t = np.arange(0, 5, 0.01)
    periodic = np.sin(2 * np.pi * 10 * t)  # repeats every 100 ms, inside the ±300 ms search
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_lag(t, periodic, t, np.sin(2 * np.pi * 10 * (t - 0.02)))


def test_joint_lookup_refuses_to_interpolate_across_a_gap():
    t = np.r_[np.arange(0, 1, 0.01), np.arange(1.2, 2, 0.01)]
    joints = np.tile(t[:, None], (1, 7))
    np.testing.assert_allclose(joints_at(np.array([0.505]), t, joints)[0], 0.505)
    with pytest.raises(ValueError, match="gap"):
        joints_at(np.array([1.1]), t, joints)
    with pytest.raises(ValueError, match="outside"):
        joints_at(np.array([2.5]), t, joints)
```

- [ ] **Step 2: Run to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_stream_sync.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `xarm_twin/stream_sync.py` and the CLI** per the Interfaces block (numpy only; `np.correlate` on the 1 ms grid).

- [ ] **Step 4: Run to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_stream_sync.py -q`
Expected: `5 passed`. Also `.venv\Scripts\python.exe scripts/diagnostics/analyze_timing_take.py --help` exits 0.

- [ ] **Step 5: Commit**

```bash
git add xarm_twin/stream_sync.py scripts/diagnostics/analyze_timing_take.py tests/test_stream_sync.py
git commit -m "feat: measure stream rate, gaps, clock drift and camera-to-arm delay"
```

---

### Task 4: Calibration checks against independent references

**Files:**
- Modify: `scripts/diagnostics/fit_camera_mounts.py` (`Capture.__init__`): also keep `self.cloud = np.vstack(clouds)` (ACT camera frame, metres). No other change.
- Create: `xarm_twin/calibration_checks.py`
- Create: `scripts/diagnostics/check_wrist_calibration.py`
- Test: `tests/test_calibration_checks.py`

**Interfaces:**
- Consumes: `solve_plane_hand_eye`, `plane_residual`, `PlaneView` (`xarm_twin/plane_hand_eye.py`); `pose_delta`, `bench_from_base_lab` (`xarm_twin/wrist_calibration.py`); `lab.CUBE_POS`; `synthetic_plane_views` (`tests/calibration_fixtures.py`); the loaders in `scripts/diagnostics/fit_wrist_plane.py` (`load_capture`) and `wrist_plane_capture.py`.
- Produces, in `calibration_checks.py`, with thresholds fixed now:
  - `LOO_MAX_ANGLE_DEG = 0.3`; `LOO_MAX_DISTANCE_MM = 2.0`; `BOOT_MAX_TRANSLATION_MM = 3.0`; `BOOT_MAX_ROTATION_DEG = 0.3`; `DEPTH_SCALE_TOLERANCE = 0.01`; `CUBE_AGREEMENT_MM = 3.0`.
  - `leave_one_out(views) -> dict[name, dict]`: refit without each view; for the left-out view, its `plane_residual` against that refit (`angle_deg`, `distance_mm`) and the refit mount's `pose_delta` from the full fit (`mount_delta_mm`, `mount_delta_deg`). A refit the solver refuses is recorded as `{"refused": message}`.
  - `bootstrap_mount(views, draws=200, seed=0) -> dict`: resample views with replacement, refit, and report the 95th percentile of `pose_delta` from the full fit (`translation_p95_mm`, `rotation_p95_deg`) and how many draws the solver refused (`refused`).
  - `depth_scale_fit(pairs) -> dict`: `pairs` are `(plane_distance_m, tape_m)` at different heights; fit `plane = slope × tape + offset`; returns `slope`, `offset_mm`, `max_residual_mm`. Needs ≥ 3 pairs spanning ≥ 0.10 m of tape, else `ValueError` containing "pairs". The offset absorbs the unknown lens-to-optical-centre distance; only the slope is judged.
  - `cube_top(points_bench, cube_xy, radius_m=0.06, min_points=200) -> np.ndarray | None`: points within `radius_m` of `cube_xy` horizontally with 0.02 < z < 0.12 m; the top face is the points within 4 mm of their 95th-percentile height; returns the face centroid, or `None` when fewer than `min_points` qualify.
- CLI `check_wrist_calibration.py --fit FIT_DIR --train C… --heldout H… [--depth-pair CAPTURE=TAPE_MM …] --output DIR`:
  1. reloads the training views exactly as `fit_wrist_plane.py` does, then runs `leave_one_out` and `bootstrap_mount`;
  2. for each held-out capture, moves the wrist cloud to the bench with the fitted mount (under the lab base, and under the measured base offset when `fit.json` has one) and the overhead cloud with `top_cam.color_to_bench_opencv`, and compares `cube_top` from each sensor near `lab.CUBE_POS`;
  3. fits the depth scale from the `--depth-pair` captures (plane distance from `table_plane_observation`);
  4. writes `checks.json`: every number, each against its threshold, `pass` per check, and an overall `pass` that is true only when every check that had data passed. Checks without data are listed as `not run`, never as passed.

- [ ] **Step 1: Write the failing tests** in `tests/test_calibration_checks.py`

```python
import numpy as np
import pytest

from calibration_fixtures import EXISTING, perturb, synthetic_plane_views
from xarm_twin.calibration_checks import bootstrap_mount, cube_top, depth_scale_fit, leave_one_out


def test_leave_one_out_predicts_each_left_out_plane():
    views = synthetic_plane_views(perturb(EXISTING, 8, 3), normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    result = leave_one_out(views)
    assert set(result) == {v.name for v in views}
    assert max(abs(r["distance_mm"]) for r in result.values()) < 3.0
    assert max(r["angle_deg"] for r in result.values()) < 0.3


def test_bootstrap_reports_the_spread_of_the_mount():
    views = synthetic_plane_views(perturb(EXISTING, 8, 3), normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    result = bootstrap_mount(views, draws=50, seed=1)
    assert 0 < result["translation_p95_mm"] < 5.0 and 0 < result["rotation_p95_deg"] < 0.5


def test_depth_scale_fit_recovers_slope_and_ignores_the_lens_offset():
    tape = np.array([0.18, 0.25, 0.32, 0.40])
    fit = depth_scale_fit(list(zip(1.012 * tape - 0.004, tape)))
    assert fit["slope"] == pytest.approx(1.012, abs=1e-6) and fit["offset_mm"] == pytest.approx(-4.0, abs=1e-3)
    with pytest.raises(ValueError, match="pairs"):
        depth_scale_fit([(0.18, 0.18), (0.20, 0.20), (0.21, 0.21)])


def cube_cloud(center_xy, edge=0.052, step=0.002):
    g = np.arange(-edge / 2, edge / 2, step)
    x, y = np.meshgrid(g, g)
    top = np.column_stack((x.ravel() + center_xy[0], y.ravel() + center_xy[1], np.full(x.size, edge)))
    table = np.column_stack((np.random.default_rng(0).uniform(-0.2, 0.2, (4000, 2)) + center_xy, np.zeros(4000)))
    return np.vstack((top, table))


def test_cube_top_finds_the_face_centre():
    centre = cube_top(cube_cloud((0.40, 0.10)), (0.40, 0.10))
    np.testing.assert_allclose(centre, [0.40, 0.10, 0.052], atol=0.002)


def test_cube_top_returns_none_when_the_cube_is_not_there():
    assert cube_top(cube_cloud((0.40, 0.10)), (0.60, 0.30)) is None
```

- [ ] **Step 2: Run to verify they fail**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest tests/test_calibration_checks.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement** the `Capture.cloud` attribute, `calibration_checks.py`, and the CLI per the Interfaces block.

- [ ] **Step 4: Run to verify they pass**

Run: `C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`
Expected: `70 passed` (56 existing + 2 + 2 + 5 + 5). `check_wrist_calibration.py --help` exits 0.

- [ ] **Step 5: Commit**

```bash
git add scripts/diagnostics/fit_camera_mounts.py xarm_twin/calibration_checks.py scripts/diagnostics/check_wrist_calibration.py tests/test_calibration_checks.py
git commit -m "feat: leave-one-out, bootstrap, depth-scale and two-camera cube checks for the wrist mount"
```

---

### Task 5: The bench session

Operational. Needs the lab operator, both cameras, Studio in Manual Mode (state Normal) and about 2 hours. The arm is moved only by hand. Every block writes into a new directory under `$s`.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path logs/camera_sdk).Path
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$act = '.venv/Scripts/python.exe'
$s = 'outputs/act/real-reference/session-01'
New-Item -ItemType Directory -Force "$s/clearance" | Out-Null
```

- [ ] **Step 0: Gates (before anything connects).**
  - Lab sign-off that a read-only client may connect to port 30003 on `192.168.1.220`. Note Studio's client list (it showed 3 clients on 2026-11-13).
  - Decide whether the operator sets a lower TCP limit in Studio's safety boundary.
  - Decide the jaw source for real demos. The 30003 report has no gripper position. Options: (a) Studio's displayed jaw value, which is command-side; (b) a read-only gripper query on port 502, which is the command channel and needs separate approval; (c) measuring the jaw opening from the wrist image, where the fingertips appear. Record the choice; this session only measures (a) against what the wrist image shows.

- [ ] **Step 1: Report stream, arm stationary (10 min).** Start `& $act scripts/diagnostics/record_controller_report.py 192.168.1.220 "$s/report-still" --seconds 60`, and take a Studio screenshot halfway.
  Pass:
  - the recorder exits 0, and `summary.json` shows `bytes_sent: 0`, `rate_hz` of 100 ± 1 and `max_gap_ms` < 100;
  - all 7 joints from the report (converted to degrees) match Studio's display to its 0.1° resolution;
  - Studio shows no new error or warning and the same state and mode before and after.

  Note `packet_length` from the summary. The layout was taken from the SDK for 87-byte packets; the parser also accepts a constant longer packet and reads its first 87 bytes. The joint comparison with Studio is what confirms those bytes mean what we think, so do not skip it. Timestamps come from Windows' precise clocks (recorded in `summary.json`), because Python's default clocks on this PC tick every 15.6 ms.

- [ ] **Step 2: Timing take (15 min).** Start, in order:
  1. the report recorder (`report-timing`, `--seconds 120`) in its own PowerShell window, since it holds its console and prints a status line every 5 s;
  2. the cameras, in a second window: `& $act scripts/act_pipeline.py cameras --seconds 90 --operator-start --capture "$s/timing/cameras" --report "$s/timing/camera-report.jsonl"` (press Enter when the operator is ready; recording starts 2 s later);
  3. a Studio Recording.

  The operator holds still for 3 s, gives the wrist one sharp tap-and-stop, moves the arm through a slow pick-like path for about a minute, holds still, gives a second sharp tap-and-stop, and holds. How to tap:
  - The tap is a small, quick nudge that ends in stillness: about 1 cm, then hold. An out-and-back wiggle gives two motion peaks, and the analysis correctly refuses it as "ambiguous".
  - Point the wrist camera at a textured patch (wood grain, not a blank wall) so the image clearly changes.
  - A big, fast move saturates the image-motion signal and scatters a single tap's delay by about ±5 ms, close to the 10 ms agreement threshold. Keep it small. Stop and export the Studio Recording, and keep the original file byte for byte.
  Analysis:
  1. Find the taps: `& $act scripts/diagnostics/analyze_timing_take.py "$s/report-timing" "$s/timing" --list-speed-peaks` prints the largest joint-speed peaks as seconds from the first packet.
  2. Pick a window of about ±1 s around each tap, then run `& $act scripts/diagnostics/analyze_timing_take.py "$s/report-timing" "$s/timing" --tap A0 A1 --tap B0 B1 --output "$s/timing-analysis"`.

  Pass (`timing.json` `passed`):
  - both taps give a delay;
  - the two delays agree within 10 ms;
  - no report gap over 100 ms.

  Camera clock drift is recorded for information only. The cameras stamp frames with the PC's own clock, so it cannot reveal a camera fault.

  Then compare the Studio export with the report by hand, since its format is unknown until seen. After shifting by `camera_minus_report_s`, note:
  - which export columns track the report's measured joints, and how closely;
  - the export's sample rate and timestamp source;
  - whether its jaw field changes when the jaw physically moves (measured) or when the slider moves (commanded).

- [ ] **Step 3: Depth scale and clearance (15 min).** With the tool vertical, the operator holds the wrist camera at four heights, roughly 0.22, 0.28, 0.35 and 0.42 m, read off the tape from the table to the lens face. Stay above 0.20 m: below that the depth is discarded. The fit needs at least three heights at least 2 cm apart. The 1% tolerance is about 2 mm over this range, so read carefully:
  - hook or butt the tape on the table and keep it vertical, not sloping;
  - read at eye level, level with the lens face;
  - read each height twice and use the mean;
  - take the readings on the same side of the camera each time.

  An unknown constant offset (tape hook, lens-face position) does not matter; only the slope is judged. Capture each with `node scripts/diagnostics/capture_studio_pose.cjs "$s/depth-NN" --rgbd`.
  Pass: `depth_scale_fit` slope within 1.000 ± 0.010. If it fails, run the RealSense Viewer on-chip calibration and tare for the wrist camera, record its health score, and redo this step before calibrating.
  Then do the clearance tape check from the calibration plan's Task 7 Step 1: about 180 mm camera, 54 mm fingertip, WARN before 30 mm, STOP before 15 mm, and a covered lens gives STOP.

- [ ] **Step 4: Calibration poses (45 min).** Keep the report recorder running for the whole block (`report-calibration`). Then follow the calibration plan's Task 7 Steps 2–4, but take **12** training poses instead of 10 (`view-01..12`), alternating about 15° and about 45° leans in different directions, at 0.25–0.45 m, plus `held-parked` and `held-pregrasp`. Why 12: on synthetic data with 10 views, the bootstrap's rotation spread came out at 0.277°, just under its fixed 0.3° limit; 12 views give margin without moving the threshold. Run the clearance monitor while positioning, then `Pose` each.

  For the two-camera cube check:
  - Leave the cube exactly where the table scan put it, `lab.CUBE_POS`, for the whole block; the check searches within 6 cm of it.
  - In both held-out poses, make sure the gripper does not hide the cube top from the overhead camera.
  - In `held-pregrasp`, keep the fingertips at least 13 cm above the table, so the overhead camera cannot mistake them for the cube top.

- [ ] **Step 5: Fit and check (offline, 20 min).**
  ```powershell
  $train = 1..12 | ForEach-Object { "$s/view-{0:d2}" -f $_ }
  & $act scripts/diagnostics/fit_wrist_plane.py --train @train --heldout "$s/held-parked" "$s/held-pregrasp" --output "$s/fit"
  & $act scripts/diagnostics/check_wrist_calibration.py --fit "$s/fit" --train @train --heldout "$s/held-parked" "$s/held-pregrasp" `
      --depth-pair "$s/depth-01=220" --depth-pair "$s/depth-02=280" --depth-pair "$s/depth-03=350" --depth-pair "$s/depth-04=420" `
      --output "$s/checks"
  ```
  Use the tape readings actually taken. Promote the mount, using the calibration plan's Task 7 Step 6, only if `checks.json` shows `promote: true`. That requires:
  - the fit selected the new mount;
  - all four checks ran and passed: leave-one-out, bootstrap, depth scale, and the two-camera cube top within 3 mm.

  A check that could not run blocks promotion. `self_consistent` (leave-one-out plus bootstrap) is reported separately and is not enough on its own.

  Otherwise keep the current calibration and record which check failed. Measure the cube height with the ruler and record it beside the two-camera cube-top heights; it is a third, physical reference (a ruler gave 58 ± 2 mm on every side on 2026-11-30, which the model now uses; the earlier depth reading was 63 mm). To read it to about 1 mm without calipers:
  1. Stand the ruler upright against one side of the cube, zero end on the table.
  2. Lay a second straight edge (the tape case or a book edge) flat across the cube top so it reaches the ruler.
  3. Read where it meets the ruler, at eye level.
  4. Repeat on the opposite side and average. The paper cube may not be square, so also note the difference between the two sides.

- [ ] **Step 6: Record.** Write `$s/README.md` with:
  - the gate decisions and the jaw-source choice;
  - every pass/fail number from Steps 1–5 with links to the raw directories;
  - the measured report rate and Studio export rate side by side;
  - the camera-to-arm delay;
  - what remains blocked: the live command path, and the jaw if (b) or (c) was not approved.

  Do not commit `outputs/` (it is ignored). Commit the code tasks and any promoted calibration file by explicit path.

## Out of scope here, next in line

- **Clean demo images:** record a motion by hand, then replay it with Studio playback while the cameras record. That needs Studio to move the arm, so it needs approval and its own plan.
- **Pre-registered evaluation:** fixed trial count, randomized starts, Wilson intervals, blind video scoring. It belongs to the evaluation plan, before any policy trial.
