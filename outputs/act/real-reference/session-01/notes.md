# Session 01 notes

## Step 0
- Lab sign-off for a read-only client on 192.168.1.220:30003: done (user, 2026-11-30).

## Step 1: report stream, arm still (2026-12-01 03:10:22–03:11:22 UTC)
- Recording: `report-still/` (summary.json, report.bin, report-recv.csv).
- Recorder exit 0, bytes_sent 0, 5968 packets, rate_hz 99.42, max_gap_ms 62.5. PASS.
- Joints (deg) 166.74, -15.12, -186.89, 39.64, 77.69, 14.68, -96.11; unchanged over 60 s. Matched Studio's display (user). PASS.
- TCP 424.8, -168.2, 5.1 mm; rpy -175.69, -24.31, 1.18 deg. State 2, mode 2 (Manual).
- packet_length 135 (not 87). Bytes 87..134 = 12 float32, all 0.0 in every inspected packet (matches the SDK's force/torque fields; no FT sensor). First 87 bytes confirmed by the Studio joint match.
- Finding: packets arrive in bursts of ~5 every ~47 ms (1271 reads, median 5 packets/read). Implied controller period 10.058 ms. Per-packet arrival stamps are therefore ~50 ms coarse; fixed before Step 2 (ACK frequency on the recorder socket + sample-time reconstruction).
- Step 1 data re-read with the reconstruction: period 10.057 ms, arrival lateness median 25.6 / p99 51.9 / max 65.5 ms, envelope max_step 2.3 ms (< 5 ms: no skipped samples).

## Timestamp fix check (branch report-timestamps), 20 s, arm still
- Recording: `report-ackfreq/`. ack_frequency applied, bytes_sent 0, exit 0.
- Median read interval 10.06 ms (was 46.9), arrival lateness p99 7.8 ms (was 51.9), max_gap 27.7 ms (was 62.5),
  sample period 10.061 ms, max_step 0.8 ms, sample_times_ok true. The bursts were the PC's delayed ACKs.

## Step 2: timing take 1 (report-timing/, timing/) — NO ARM MOTION, not analysable
- Report: 11931 packets, 99.41 Hz, max_gap 30.1 ms, sample_times_ok true, ack applied, bytes_sent 0, exit 0.
- Cameras: 2699 top / 2698 wrist frames at 29.98 fps, exit 0; frames span 5.6-95.6 s from the report's first packet
  (started without --operator-start; no Enter possible from the agent's terminal).
- Operator reported taps at ~8 s and ~72 s. The report shows no motion: joint spread over 120 s <= 0.0002 deg,
  TCP spread 0.00 mm, torque spread <= 0.08, state 2, mode 2 throughout.
- Pose differs from Step 1 (J2 -7.23 vs -15.12, J4 28.99 vs 39.64, J6 13.67 vs 14.68 deg): the arm was moved
  between Step 1 and Step 2, but not during the take.
- Image motion: both cameras changed only around 20-22 s (wrist up to 11.5 grey levels, overhead 3.5), a smaller
  bump in the wrist camera around 40-45 s; nothing near 8 s or 72 s.

## Step 2: timing take 2 (report-timing-2/, timing-2/) — arm moved; second tap outside the camera window
- Report: 11931 packets, 99.42 Hz, max_gap 42.9 ms, max_step 1.1 ms, sample_times_ok, ack applied, bytes_sent 0, exit 0.
- Cameras: 2698 frames each, 5.58-95.54 s from the report's first packet; drift -1.0 / -3.6 ppm.
- Motion (speed > 0.01 rad/s): isolated tap 18.91-19.54 s (still 0-18.9 and 19.5-34.2 s); path 34.2-76.9 s;
  still 76.9-101.0 s; two short motions 101.04-101.31 s and 104.17-104.86 s, after the cameras stopped.
- Analysis with tap 1 [18.4, 20.0] and an isolated path motion as the second event (rule deviation, not a tap):
  - `timing-2-analysis/`, event [64.9, 66.3]: lags 48.0 / 58.4 ms, corr 0.995 / 0.996, disagreement 10.4 ms > 10 -> passed false.
  - `timing-2-analysis-alt/`, event [36.25, 37.9]: lags 48.0 / 67.0 ms, corr 0.995 / 0.992, disagreement 19.0 ms -> passed false.
- Reading: the wrist camera's images are stamped ~48-67 ms after the report's samples (mean of runs ~55 ms). The spread
  between events (10-19 ms) is above the 10 ms rule; two of the three events were slow path motions, not taps.

## Step 2: timing take 3 (report-timing-3/, timing-3/) — good operator take, camera timestamps lost
- Report (180 s): 17896 packets, 99.42 Hz, max_gap 35.2 ms, max_step 1.2 ms, sample_times_ok, bytes_sent 0, exit 0.
- Motion: tap 1 18.6-19.6 s; path 31.8-117.4 s; tap 2 130.8-132.1 s. Both taps isolated and inside the camera window.
- Cameras (150 s) exited 1: "Missing, duplicate or unordered camera frames." 4489 .npy frames per camera were saved in
  `timing-3/.cameras-cmq5roxc/`, but act_cameras.capture raises before writing capture.json, so the per-frame
  timestamps (held in memory) were lost and the take cannot be analysed. Which camera dropped is unknown.
  The 90 s captures (takes 1, 2) passed the same check.
- Fixed on main (7f37a37): a capture that fails the frame check now writes capture.json and stays in its temp folder.

## Step 2: timing take 4 (report-timing-4/, timing-4/failed-frame-check/) — both taps measured, rule not met
- Report (180 s): 17899 packets, 99.43 Hz, max_step 1.3 ms, sample_times_ok, bytes_sent 0, exit 0. Arrival gaps of
  62-124 ms in a burst between 17.2 and 22.1 s (arm still); no samples skipped. max_gap 123.7 ms > 100 -> report_max_gap_ok false.
- Cameras (150 s) exited 1 again; capture kept (moved from `.cameras-vepicpzh` to `timing-4/failed-frame-check/cameras`).
  Both cameras dropped frames at the same moments: 31.7-32.1 s and 136.5-136.9 s (report clock), ~370 ms each,
  counter jumps of 3+8 / 2-3+7-8 frames -> a host-side stall (disk writes ~55 MB/s or scanning), not the cameras.
- Motion: tap 1 38.3-39.0 s, path 45-124 s, tap 2 143.4-144.0 s. Neither tap window touches a camera gap.
- `timing-4-analysis/`: tap 1 [37.6, 39.8] lag 70.4 ms (corr 0.980), tap 2 [142.7, 144.8] lag 53.6 ms (corr 0.973),
  disagreement 16.8 ms > 10 -> taps_agree false; camera_minus_report 62.0 ms; passed false.
- All events so far (takes 2 and 4): 48, 58, 67, 70, 54 ms -> camera stamped ~50-70 ms after the arm, mean ~60 ms,
  spread about +-10 ms. Candidate cause of the spread: auto-exposure (exposure time changes where in the frame
  interval the image is taken); act_cameras does not set exposure, so the D435i default auto-exposure is on.

## Between takes (2026-12-01): camera fixes before the Step 2 retake
- Frame drops (take 4): frames are now written off the capture threads (8dd704b). 20 s real capture: 599/600 frames, passed.
- Camera clock: frames were in `system_time` (host time a frame reached the PC) because Windows had no UVC metadata
  keys for the D435i. Ran Intel's `realsense_metadata_win10.ps1` v2.59.1 (`-op install`; undo with `-op remove`):
  keys added for both cameras (MI_00 and MI_03), then a librealsense hardware reset. Frames now report `global_time`
  (camera capture clock mapped to the host clock); arrival was ~78 ms after the stamp. Auto-exposure still on.
- Code accepts `global_time` (ddfeb44). 10 s real capture: both `global_time`, camera-to-camera nearest stamp
  median 4.0 ms (was 16.2 ms in `system_time`).
- Expect the camera_minus_report lag to change from takes 2/4 (48-70 ms), since those stamps included the transfer.

## Step 2: timing take 5 — aborted before tap 1, no arm connection
- Report recorder: TimeoutError connecting to 192.168.1.220:30003 (report-timing-5.log). Cameras and cue window stopped
  by hand after a few seconds; partial camera temp folder left in timing-5/.cameras-elx91kfx (no tap recorded).
- Cause: the PC's Wi-Fi adapter (static 192.168.1.50) was disconnected; ping and ports 30003/18333 unreachable.
- Next take is 6. The cue script now waits for the recorder to connect before starting the cameras and shows ABORT
  if the recorder or cameras stop.

## Step 2: timing take 6 (report-timing-6/, timing-6/) — both taps clean; rule not met (taps disagree, report gap)
- Run with the cue window (timing-6/cues.json); cue clock = report clock + 0.51 s. Wi-Fi ADS_Lab_5G.
- Report (180 s): 17895 packets, 99.41 Hz, max_step 1.5 ms, sample_times_ok, bytes_sent 0, exit 0. Arrival gaps up to
  129.9 ms in three bursts (0-4 s, 59-66 s, 104-108 s), none near a tap -> report_max_gap_ok false. Samples not lost.
- Cameras (150 s): 4496 / 4497 frames, 29.98 fps, both global_time, passed, no drops (writer fix works). Drift 0.5 / -5.9 ppm.
- Motion: tap 1 29.92-30.56 s, path 42.4-107.2 s, tap 2 125.09-125.59 s (report clock); taps isolated.
- `timing-6-analysis/`: tap 1 lag -15.7 ms (corr 0.993), tap 2 -32.4 ms (corr 0.991), disagreement 16.7 ms > 10 ->
  taps_agree false; camera_minus_report -24.0 ms; passed false.
- Window sensitivity (12 windows per tap, half-width 0.8-1.6 s, shifted +-0.2 s): lags unchanged (-15.7 / -32.4 ms),
  so the 16.7 ms is a real difference between the two events, not window choice.
- Sign flipped from takes 2/4 (+48..+70 ms, system_time arrival stamps) to negative: the wrist image is now stamped
  ~16-32 ms before the report's packet of the same motion. Spread unchanged (16.8 -> 16.7 ms), so the USB arrival
  stamp was not its cause. Remaining candidates: auto-exposure (tap 2 is at a different pose/scene than tap 1; the
  colour sensor reports no actual_exposure metadata), Wi-Fi delivery of the report.

## Before take 7 (2026-12-01): fixed exposure
- Colour sensors only take exposure 39/78/156/312 (x100 us); no actual_exposure metadata. Fixed at 78 (7.8 ms), gain 64,
  auto-exposure off, read back and recorded per capture (commit after ddfeb44). 10 s capture: grey 140 / 124, passed.
- Settings persist on the cameras until reset/unplug; depth/RGB calibration captures do not set exposure themselves.

## Gap rule decision (user, 2026-12-01, before take 7)
- Keep report_max_gap_ok (<= 100 ms) unchanged on Wi-Fi; a failure is recorded as a known Wi-Fi limitation (relevant to live deployment, not to recorded samples). Take 7 changes only the exposure.

## Step 2: timing take 7 (report-timing-7/, timing-7/) — fixed exposure; taps not estimable
- Cue clock = report clock + 0.39 s. Wi-Fi quiet this time: max_gap 35.4 ms (report_max_gap_ok true), max_step 1.1 ms,
  17896 packets, bytes_sent 0. Cameras 4497 / 4497 frames, global_time, exposure 78 / gain 64 / AE off, passed.
- Tap 1 (28.93-31.14 s) was a slow ~2 s push with several speed peaks (0.09-0.20 rad/s): lag -29.7 ms (corr 0.977),
  -27.8..-40.6 ms over 12 windows (narrow windows differ). Tap 2 (124.39-125.57 s) had three peaks in 0.3 s
  (to 0.46 rad/s), an out-and-back: refused as ambiguous (peak ratio 1.018 < 1.2) for every window.
- `timing-7-analysis/`: taps_estimated false -> passed false. The exposure hypothesis is not yet tested.
- Take 8: coach a single ~0.5 s push of ~1 cm, then dead still (take 6's taps: 0.5-0.65 s, one peak 0.12-0.18 rad/s).

## Step 2: timing take 8 (report-timing-8/, timing-8/) — fixed exposure; tap 1 not estimable
- Cue clock = report clock + 0.40 s. Report 17894 packets, max_gap 52.8 ms (ok), max_step 1.4 ms, bytes_sent 0.
  Cameras 4497 / 4497, global_time, exposure 78 / gain 64, passed.
- Tap 1 (29.73-30.75 s): five speed peaks in 0.35 s (to 0.45 rad/s) -> ambiguous (ratio 1.006) for every window.
  Tap 2 (125.00-126.11 s, to 0.77 rad/s): lag -45.3 ms (corr 0.887), -45.2..-45.4 over 12 windows.
- `timing-8-analysis/`: taps_estimated false -> passed false.
- Exploratory (not the pass rule): 3 s windows along the slow path of takes 6-8 give almost no usable lag (19-21 of
  ~20 windows refused as ambiguous/weak): smooth path motion has no sharp correlation peak. Taps are needed.
- All single-tap estimates with global_time stamps: take 6 -15.7 / -32.4 (auto exposure), take 7 -29.7 (slow push),
  take 8 -45.3 ms (fixed exposure). Camera image consistently stamped 16-45 ms before the report's packet.

## Step 2 result: pooled over takes 6-8 (user, 2026-12-01: no more takes) — rule not met, delay estimated
- Tried offline (exploration, discarded): an arm-side signal of joint displacement between frame times instead of
  speed. Worse (take 8 tap 1 -> -141 ms, take 7 tap 2 still ambiguous). Not used.
- `pool_timing_takes.py` (new) over timing-6/7/8-analysis -> `timing-pooled.json`: 4 taps with an estimate
  (-15.7, -32.4, -29.7, -45.3 ms), 2 excluded (ambiguous). Camera minus report **-30.8 ms**, sd 12.1 ms,
  95% CI -50.1 .. -11.5 ms, global_time. Mixed exposure (2 auto, 2 fixed).
- Step 2 pass rule (two taps within 10 ms in one take): NOT met in any take; recorded, threshold unchanged.
  For pairing frames with joints: the wrist image is stamped ~31 ms (about one frame) before the report sample of
  the same arm state; one event's delay varies by ~12 ms sd.

## Step 3: depth scale (wrist camera, tool tilted ~25 deg: pitch -25.6, kept the same for every height)
- depth-01: tape 221 mm (operator), depth plane 214.1 mm, rms 0.5 mm. Studio Normal / Manual.
- depth-02 (2026-12-02): tape 280 / 281 mm (mean 280.5), depth plane 261.8 mm, rms 1.1 mm. Studio Normal / Manual.
  NOT usable as a depth-scale pair: the tool tilt changed (pitch -35.5 vs -25.6 deg, roll -179.6 vs -174.3), so the
  lens-face-to-camera offset changed between heights. Two-point slope with depth-01 0.80 (meaningless for that reason).
  Retake at the depth-01 tilt as depth-02-retake; keep this capture as raw evidence.
- depth-22-pitch35 (2026-12-02): angle set with Studio jog (pitch -35.6, roll -179.0, yaw 15.8; Manual on for the
  capture), tape 222 / 223 mm (mean 222.5), depth plane 220.9 mm, rms 3.65 mm. Pairs with depth-02 (same pitch/roll).
  Two-point slope vs tape 0.705 -> tape and depth disagree. But the controller's TCP z rose 43.3 mm (51.2 -> 94.5)
  between the two captures and the depth plane rose 40.9 mm (slope 0.945), while the tape rose 58 mm. With pitch and
  roll equal, every rigid point rises by the same z (yaw turns about the vertical), so the tape readings are the outlier.
  Also observed: the arm sank ~10 mm in Manual mode while being handled; operator says they were moving it.

## Depth-scale reference decision (user, 2026-12-02)
- No more tape readings. The height reference for the depth-scale slope is the controller's TCP z (independent of the
  depth camera; pitch/roll held equal across captures, so every rigid point moves by the same z). Pairs are passed to
  check_wrist_calibration.py as --depth-pair CAPTURE=TCP_Z_MM (only the slope is judged; the offset is free).
  Threshold unchanged (slope 1.000 +- 0.010). Captures from here on are taken with Manual Mode off (the arm holds
  rigidly), after jogging Z in the Base frame.
- depth-z179-pitch35 (2026-12-02): Studio Normal / Position (Manual off), TCP z 179.1, pitch -35.7, roll -179.7;
  depth plane 342.7 mm, rms 2.9 mm.
- Depth-scale fit over depth-22-pitch35 / depth-02 / depth-z179-pitch35 against TCP z (51.2 / 94.5 / 179.1 mm):
  slope 0.953, max residual 0.24 mm, span 128 mm -> FAIL (|slope-1| 0.047 > 0.010). Very linear, so a real scale
  error: the wrist D435i reports distances ~4.7% short. Plan: on-chip calibration + tare for the wrist camera
  before the calibration poses. Not run yet (writes to the camera; awaiting user).

## Wrist camera on-chip calibration (user approved, 2026-12-02)
- Tool: scripts/diagnostics/onchip_calibration.py (pyrealsense2 2.59.1; RealSense Viewer not installed). Scene: table
  top at the depth-z179-pitch35 pose (~34 cm), arm still.
- onchip-01: health -0.297 (0.25-0.75 band). Factory table backed up as onchip-01/backup.bin (sha256 8d7f085d...).
- Wrote onchip-01/proposed.bin to the wrist camera 21:34:14 UTC (sha256 dede5abc..., read back identical).
- onchip-02 (check run after writing, not applied): health 0.012 -> good.
- Restore with: onchip_calibration.py apply 250122074608 outputs/act/real-reference/session-01/onchip-01/backup.bin
- Next: repeat the three depth heights at pitch -35.5 / roll 180 (TCP z ~51, ~95, ~179) and refit the slope.
- Depth scale after on-chip calibration (Studio Normal / Position, pitch -35.0..-35.7, roll 179.3..180):
  oc-depth-z54 / z100 / z179: TCP z 53.5 / 99.8 / 179.1 mm -> plane 218.9 / 265.4 / 344.0 mm, rms 1.2 / 1.3 / 1.7 mm.
  Slope 0.9953 (|slope-1| 0.0047 <= 0.010), max residual 0.24 mm, span 126 mm -> PASS. depth-scale-after-onchip.json.
  Step 3 depth scale done (reference: controller TCP z). Clearance tape check and Steps 4-6 remain.

## Step 3: clearance monitor (2026-12-02, after the on-chip calibration)
- Reference: arm TCP z + 10 mm mounting plate (lab.PLATE, estimate) instead of the tape (user decision: no tape).
- static-z54 (pitch -35.3, roll 180, TCP z 53.5): clearance 62.5 mm (62.4-62.6) vs 63.5 expected -> within +-8, PASS.
  Camera 219.1 mm (depth capture 218.9). First 2 frames STOP during warm-up (as designed).
- cover-lens (30 s): covered ~2.1-11.1 s and again from 28.1 s -> STOP (too little valid depth) throughout, except one
  OK at 3.3 s with 43% valid depth reading 62.6 mm (hand partly over the lens, table still measured correctly). No OK
  with a wrong value. PASS.
- Not done yet: the descent test (WARN before 30 mm, STOP before 15 mm), which needs the tool vertical.
- Descent test (clearance/descent.jsonl; arm compared live via the 30003 report), tool vertical (pitch 2.3, roll 180),
  Manual off, Z jogged down in Base frame:
  monitor vs arm fingertip (TCP z + 10 mm plate): 69/63, 66/60, 62/56, 59/53, 53/47, 50/45, 46/40, 42/37, 38/32,
  34/28, 33/26, WARN 29/22 mm. Bias +5..+7 mm with the tool vertical (it was -1 mm at pitch -35), constant with
  height -> a tilt-dependent error in the estimated wrist mount (no hand-eye calibration yet), not depth scale.
  WARN fired at ~22 mm real -> FAILS "WARN before 30 mm". STOP not approached (would fire at ~9 mm real).
  Operator stopped at WARN and raised the arm to TCP z 59.
- Until the wrist mount is calibrated (Step 4), treat the monitor as reading ~7 mm high with the tool vertical.

## Step 4: calibration poses (2026-12-02, in progress)
- Angles set with Studio Base-frame jog, Manual Mode off for captures (arm holds rigidly); clearance monitor not run
  while positioning (camera serves one process; fingertips >= 13 cm up at these heights).
- report-calibration: 90 min controller-report recording over views 01-08 (ended on its --seconds limit): 536788 packets, 99.40 Hz, bytes_sent 0, max_gap 145 ms, sample_times_ok FALSE (not investigated; the plane fit uses the Studio pose readouts, not this report).
- Captured (lean / camera-to-table / plane rms): view-01 15.8 deg 313 mm 1.38; view-02 41.2 / 277 / 1.47;
  view-03 15.6 / 334 / 1.48; view-04 45.7 / 275 / 1.98; view-05 39.6 / 273 / 2.09; view-06 16.3 / 326 / 1.59;
  view-07 15.0 / 355 / 1.11; view-08 46.0 / 348 / 2.26 (fewer table samples).
- Remaining: view-09..12, held-parked, held-pregrasp (cube must stay at its scanned place).
- view-09 34.3 deg / 370 mm / 1.17; view-10 12.4 / 364 / 1.35.
- view-11 capture refused: Studio "Stop(5)" persisted > 1 min after a jog with the arm still (the STOP button was not
  pressed, no message shown). In views 01-08 state 5 always cleared to 2 within ~26 s. Operator toggled Manual Mode on
  -> state 2 (Normal). view-11/ holds only the refused attempt (studio-before.png). Retaken as view-11b in Manual
  Mode (state 2, no drift over 2 s): lean 47.8 / 342 mm / rms 2.00.
- held-parked (first try, jogged): wrist camera faced the robot base, not the cube; overhead saw cube A. Not used.
- Hand-guided the held-out poses in Manual Mode with snapshot checks (scratchpad snap.py, read-only cameras).
  At TCP X ~650 the arm's upper links hid the cube from the overhead camera; pulling back to X ~450 hit a joint
  limit (J4 221.4 deg of 225; J3 -279, J5 -242: a wound-up posture after hand-guiding).
- held-parked-2: TCP (643, -105, 157), lean 14.4, Manual/Normal, plane 313 mm rms 1.76. Wrist sees cube A near
  centre; overhead view of the cube blocked by the arm (cube check lists it and does not count it, per judge_cube).
- Pre-grasp held-out skipped (user, 2026-12-02): arm wound up (J4 near its 225 deg limit; C23 joint-limit error
  when leaving Manual Mode at J4 224.9, cleared in Studio, Initial Position not used). Arm left in Manual/Normal at
  TCP (671, -137, 251), J4 215.

## Step 5: fit and checks (offline)
- fit_wrist_plane.py --train view-01..10, view-11b, view-12 --heldout held-parked-2 -> fit/: selected EXISTING.
  Held-out plane: existing 1.41 deg / 6.0 mm, fitted 0.96 deg / 7.4 mm. Pixel scoring empty: no tabletop landmarks
  (render_studio_pose + check_wrist_tabletop not run for held-parked-2); base in plane: insufficient landmarks.
- check_wrist_calibration.py (depth pairs = oc-depth-z54/z100/z179 against TCP z) -> checks/checks.json:
  leave_one_out FAIL (1.47 deg, 2.48 mm), bootstrap FAIL (6.65 mm, 2.00 deg), depth_scale pass (0.9953),
  cube_agreement not run (overhead found no cube top in held-parked-2). promote: False. Calibration unchanged.
- report-calibration-2 (views 09-12 and held-out poses) ended on its 60 min limit; see its summary.json.
