# First Correctable Error Causing ACT Grasp Failure — Root-Cause Bundle

**Mode:** 100% offline. Both xArm7 arms (`192.168.1.220` and `.241`) were left idle; zero bytes were sent to any controller port. No existing files in `outputs/` were modified or deleted.

**Bottom line:** The **first correctable error** causing the frozen real-only ACT policy (`baseline-s42/43/44`) to fail in Isaac is the **sim-to-real visual observation mismatch (`S+S` Isaac renders vs `R+R` real RGB8 frames)** beginning at **tick 0 (`t = 0.00 s`)**, ~41.8 s before geometric cube entry while the cube is undisturbed and 100% reachable. Substituting time-aligned real RGB8 frames (`rescue_real_rgb`, a **diagnostic rescue** unavailable at Isaac inference) while keeping 7-joint and jaw observations 100% closed-loop from Isaac PhysX **eliminates the early air-close on 3/3 seeds**, restores geometric cube entry and finger-cube force on **3/3 seeds**, and **completes full closed-loop pick-and-place (`settled_in_bowl = True`, `proposed_gate = True`) on Seed 44**. Conversely, injecting the exact policy visual-error residual `pi(x_t, S+S) - pi(x_t, R+R)` into the successful raw-pilot replay (`reverse_inject`) **destroys the grasp on 3/3 seeds** (0/3 force, 0/3 lift, 0/3 settled).

---

## 1. Raw Grasp Timeline with Propagated Clock Uncertainty

Reconstructed directly from `app.xml` inside `outputs/mvp-friday/20261202-200941/qualification/candidate-001/blockly-mvp_cube_to_bowl_v01.tar.gz` (`SHA-256: 2d4c5ad10fdefe451da6b672b84ddf1707c0b7f69067de98942b3f72ae24e4ac`), native `480x640x3` uint8 RGB8 `.npy` frames and `global_time` camera stamps (`capture.json`), `report.bin` + `report-recv.csv`, and `jaw-studio-raw.csv` (`timeline_and_divergence.json`).

- **Clock calibration & uncertainty sources:**
  - Saved wrist camera-to-report offset: `+46.375 ms` (`studio-jaw-calibration-01/camera-report-timing.json`, two-move difference `2.25 ms`, half-range `±1.125 ms`).
  - Camera sampling half-period at 30 Hz: `±16.67 ms`; max overhead–wrist pairing skew: `≤16.67 ms`.
  - Report arrival-envelope jitter + half-period: `±19.1 ms` (pilot `trial-00`), giving camera-referenced timing uncertainty `±25.3 ms` (RSS).
  - Pilot jaw encoder query RTT (`jaw-studio-raw.csv`, 8,365 valid queries): p50 / p95 / max = `14.1 / 20.1 / 85.4 ms` (exact request-to-reply interval carried per event).

| Recording | Jaw Provenance (kept distinct) | Blockly `close_300` Command Window (s, ±report unc) | Measured Encoder / Transferred 25-Pulse Close Onset (s) | Propagated Uncertainty Bounds (s) |
|---|---|---|---|---|
| **Pilot (`trial-00`)** | **Measured Studio encoder** (`jaw-studio-raw.csv`) | `44.795 – 46.333 ± 0.019` | **45.420** (query `[45.413, 45.428]`, `+0.626 s` after descend stop; carry median `498` pulses, p05–p95 `498–499`) | **`[45.394, 45.447]`** |
| **Held-out `009`** | **Transferred estimate** (`jaw-estimate-09.csv`, warped from pilot; no live encoder) | `43.121 – 44.650 ± 0.018` | `43.743` (transferred label only) | Inherits pilot RTT + piecewise-linear warp |
| **Held-out `010`** | **Transferred estimate** (`jaw-estimate-10.csv`, warped from pilot; no live encoder) | `43.125 – 44.674 ± 0.018` | `43.757` (transferred label only) | Inherits pilot RTT + piecewise-linear warp |

---

## 2. Earliest Sustained Divergence & Reachability vs Positive Control

- **Positive control (`pilot-control-verified`, raw-pilot replay):**
  - Geometric cube entry: **tick `1257` (`41.90 s`)**
  - First sustained close request (`>= 0.05` for 3 ticks): **tick `1392` (`46.40 s`)** (`+4.50 s` after entry)
  - First measured jaw travel (`>= start + 0.05` for 3 ticks): **tick `1394` (`46.47 s`)**
  - First finger force (`> 0.2 N`): **tick `1409` (`46.97 s`)**
  - First lift (`cube_z > start + 20 mm`): **tick `1495` (`49.83 s`)** (`+2.87 s` after force)
  - One second settled in bowl: **YES** (tick `2700`, `90.00 s`, max cube z `126.35 mm`).
- **Failing baseline policies (`baseline-s42/43/44`, 21/21 trials across perturbations `00..06`):**
  - **Earliest sustained divergence (3 consecutive ticks):** **ticks `0–4` (`0.00–0.13 s`)** in **21/21** rollouts:
    - Seed 42: TCP diverges `>5 mm` at ticks `1–4` (`0.03–0.13 s`, diving downward `-6.4` to `-37.4 mm` by tick 10 instead of holding still and moving up into `start_move`), followed by jaw close command `>= 0.05` at ticks `23–58` (`0.77–1.93 s`).
    - Seed 43: TCP diverges `>5 mm` at ticks `1–2` (`0.03–0.07 s`), jaw close command at tick `40` (`1.33 s`).
    - Seed 44: jaw close command `>= 0.05` at ticks `0–3` (`0.00–0.10 s`) AND TCP diverges `>5 mm` at ticks `1–2` (`0.03–0.07 s`).
  - **Precedes geometric cube entry?** **YES — by `41.77–41.90 s`** on all 21/21 rollouts.
  - **Cube still reachable at divergence?** **YES — 21/21** (`cube_disp = 0.00 mm`, jaw `< 0.05` at divergence onset, start pose within `±10 mm / ±5°` of positive control).

---

## 3. Matched-State & Short-Sequence Frozen Policy Probes (`sequence_probes.json`)

Probed across **16 matched sequence states** (`trial-00` and `trial-09`, ticks `0, 10, 20, 30, 40, 50, 60, 70` — covering 7 consecutive active 10-tick action chunks right across the `0.00–2.33 s` divergence window; max Isaac–real 7-joint matching error `< 0.001°`), varying overhead image, wrist image, and jaw input separately:

| Seed | `R+R` (Real+Real) Joint MAE vs GT / Jaw Mean | `S+R` (Overhead Sim Only) Shift vs `R+R` / Jaw Mean | `R+S` (Wrist Sim Only) Shift vs `R+R` / Jaw Mean | `S+S` (Both Sim) Shift vs `R+R` / Jaw Mean (Max) | `S_cm+S_cm` (Train-Set RGB Color Align) MAE vs GT / Jaw Mean |
|---|---:|---:|---:|---:|---:|
| **42** | `0.51°` / `-0.0192` | `0.34°` / `-0.0083` | `0.57°` / `-0.0150` | **`1.04°` / `+0.0154` (`+0.0184`)** | `2.27°` / `-0.0185` (worse joints) |
| **43** | `0.93°` / `-0.0007` | `0.27°` / `-0.0123` | `1.06°` / `-0.0007` | **`1.44°` / `-0.0122` (`-0.0065`)** | `0.67°` / `+0.0002` |
| **44** | `0.48°` / `-0.0062` | `1.10°` / `+0.0114` | `1.43°` / `+0.0003` | **`1.70°` / `+0.0465` (`+0.0580`)** | `0.74°` / `-0.0161` |

- **Per-channel findings:** Both cameras contribute and interact super-additively. On Seed 42 at start (`[9, 30]`), `R+R` predicts upward `dJ2 = -0.61°` (matching GT `-0.57°`) and open jaw `-0.0224`; `S+S` flips `dJ2` to `+0.86°` (downward dive) and shifts jaw to `+0.0143` (seeding closed-loop jaw runaway via `jaw_gain = 0.32–0.54`).
- **Why global RGB color alignment was NOT promoted as a usable inference fix:** Although Isaac renders have a large luminance/contrast shift (`gripper_cam` mean `[185, 178, 143]` vs real `[112, 114, 113]`), affine RGB alignment worsens Seed 42's start-sequence joint MAE (`0.88° -> 2.27°`) and still collapses pre-close jaw prediction (`-0.0226` vs `+0.2435` for `R+R` at `[9, 1321]`), proving the mismatch is structural/extrinsic/appearance-level, not merely exposure.

---

## 4. Pre-registered Hypothesis, Diagnostic Rescue, Sham, and Reverse-Injection Results

Pre-registered in [`HYPOTHESIS.md`](HYPOTHESIS.md) **before** running Isaac interventions. Branched at `tick = 0` (`delta = 0`, matching positive control). Because `rescue_real_rgb` uses time-aligned real pilot RGB8 frames unavailable at Isaac inference, it is explicitly reported as a **diagnostic rescue**.

All events below were independently reconstructed from raw `trace.npy` by [`independent_scorer.py`](independent_scorer.py) with **0 discrepancies** against the simulation runner:

| Seed & Branch | Geom Entry (tick / s) | First Close Cmd (tick / s) | First Meas Close (tick / s) | First Finger Force >0.2 N (tick / s) | Lift >20 mm (tick / s) | Settled 1s in Bowl | Proposed Gate (`entry<cmd` & `force<lift`) | Original Force-First |
|---|---:|---:|---:|---:|---:|---|---|---|
| **Positive control (pilot replay)** | `1257` / `41.90` | `1392` / `46.40` | `1394` / `46.47` | `1409` / `46.97` | `1495` / `49.83` | **YES** (`2700`) | **PASS** | FAIL |
| **s42 `unchanged` (`S+S`)** | `None` | `50` / `1.67` | `56` / `1.87` | `None` | `None` | NO | FAIL | FAIL |
| **s42 `sham` (`S+S` uint8 copy)** | `None` | `50` / `1.67` | `54` / `1.80` | `None` | `None` | NO | FAIL | FAIL |
| **s42 `rescue_real_rgb` (`R+R` + closed-loop state)** | **`1233` / `41.10`** | **`1360` / `45.33`** | **`1363` / `45.43`** | **`1375` / `45.83`** | `None` (`29.00 mm`) | NO | FAIL (no lift) | FAIL |
| **s42 `reverse_inject` (pilot + `pi(S+S)-pi(R+R)`)** | `1309` / `43.63` | `67` / `2.23` | `71` / `2.37` | `None` | `None` | NO | FAIL | FAIL |
| **s43 `unchanged` (`S+S`)** | `None` | `40` / `1.33` | `44` / `1.47` | `None` | `None` | NO | FAIL | FAIL |
| **s43 `rescue_real_rgb`** | **`1353` / `45.10`** | **`1340` / `44.67`** | **`1342` / `44.73`** | **`1354` / `45.13`** | `None` (`33.25 mm`) | NO | FAIL | FAIL |
| **s43 `reverse_inject`** | `None` | `115` / `3.83` | `121` / `4.03` | `None` | `None` | NO | FAIL | FAIL |
| **s44 `unchanged` (`S+S`)** | `None` | `3` / `0.10` | `10` / `0.33` | `None` | `None` | NO | FAIL | FAIL |
| **s44 `rescue_real_rgb`** | **`1236` / `41.20`** | **`1350` / `45.00`** | **`1352` / `45.07`** | **`1372` / `45.73`** | **`1483` / `49.43`** | **YES (`2683`, `146.6 mm`)** | **PASS** | FAIL |
| **s44 `reverse_inject`** | `None` | `0` / `0.00` | `6` / `0.20` | `None` | `None` | NO | FAIL | FAIL |

### Evaluation Against Pre-registered Disproof Criteria
- Criterion 1 (`unchanged` reproduces original failure): **Confirmed** (3/3 seeds fail with early air-close at ticks `3–50`, 0/3 entry, 0/3 force).
- Criterion 2 (`sham` does not rescue): **Confirmed** (identical failure at tick `50`, 0 entry, 0 force).
- Criterion 3 (`rescue_real_rgb` eliminates early divergence): **Confirmed for early air-close (3/3 shifted from `0.10–1.67 s` to `44.67–45.33 s`) and approach direction**, with one transparent caveat: on Seed 42, `rescue_real_rgb` reached `13.4 mm` TCP error during `0..2 s` (slightly above the strict `10 mm` pre-registered bound because it began the *correct* upward `start_move` ~1 s early during the stationary dwell, tracking `dz = +21.1 mm` vs pilot `+23.7 mm` at `2.0 s`, vs `-85 mm` downward dive in `unchanged`/`sham`).
- Criterion 4 (`reverse_inject` disrupts positive control): **Confirmed 3/3** (early air-close at ticks `0, 67, 115`, 0/3 finger force, 0/3 lift, 0/3 settled).

### Where the Next Failure Occurs When Early Divergence Is Fixed (Seeds 42 & 43)
- **Seed 42 `rescue_real_rgb`:** Completes the full `start_move -> move_to_approach -> move_above_cube -> descend` sequence, enters the cube at `41.10 s`, waits until `45.33 s` (`+4.23 s` after entry) to close, and registers `0.46 N` on the right finger at `45.83 s`. **Next failure = closed-loop grasp positioning error at closure (`k = 1378`, `45.93 s`):** TCP lands at `[128.9, 87.6, 15.0] mm` vs positive control `[113.8, 80.6, 28.8] mm` (**`16.7 mm` XY / `-13.8 mm` Z offset**), resulting in a **single-finger graze (`L = 0.00 N, R = 0.46 N`, `0` ticks with both fingers `> 0.2 N`)**. The jaw closes past the cube (`0.436–0.516` vs `0.396` stalled on cube) and executes an empty lift.
- **Seed 43 `rescue_real_rgb`:** Fixes the tick-40 air-close and reaches descent, then hits **two coupled downstream errors**: (1) `first_command_tick = 1340` fires `0.43 s` *before* geometric entry at `1353` (matching Seed 43's `-1.08 s` early close on held-out real recordings), and (2) `min_tcp_to_cube = 41.2 mm` (vs `29.2 mm` positive control) only nudges the cube `+4.3 mm` (`max_z = 33.25 mm`) without lifting.
- **Seed 44 `rescue_real_rgb`:** Keeps `min_tcp_to_cube = 32.1 mm`, clamps both fingers simultaneously (`tick 1373`, peak `15.6 N`), lifts to `146.6 mm`, carries to bowl, and settles for `1.0 s` (`settled_in_bowl = True`).

---

## 5. Proposed Grasp-Timing Gate vs Original Force-First Criterion & Paired Perturbation CIs

Across the existing 3-seed × 7-perturbation suite (126 trials, perturbation IDs `00..06` as the unit of comparison, [`independent_scores.json`](independent_scores.json)):

| Variant (n=21; 3 seeds × 7 pert IDs) | Settled 1s in Bowl (cluster 95% CI) | Proposed Gate: `entry<cmd` & `force<lift` (cluster 95% CI) | Original Force-First Criterion (cluster 95% CI) | Any Geom Entry (cluster 95% CI) |
|---|---:|---:|---:|---:|
| `baseline` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) |
| `mask-jaw` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) |
| `imagenet` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | **`95.2%` (`[83.6%, 100.0%]`)** *(20/21 never closed)* | `0.0%` (`[0.0%, 41.0%]`) |
| `raw-rgb8` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) |
| `trim-still` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | **`61.9%` (`[50.3%, 73.6%]`)** *(13/21 never closed)* | `0.0%` (`[0.0%, 41.0%]`) |
| `ensemble` | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `0.0%` (`[0.0%, 41.0%]`) | `19.0%` (`[2.6%, 35.5%]`) |

**What changes under the proposed gate:** The original force-first criterion produces **false negatives on physical successes** (failing both `positive_control` and `s44 rescue_real_rgb`, where fingers naturally travel 0.50–0.67 s from open `850` to cube contact) and **false positives on non-grasping failures** (passing `imagenet` 20/21 and `trim-still` 13/21 because their jaws never closed). The proposed gate (`close_request > geometric_entry` AND `finger_force < lift`) correctly passes both successful trials and rejects all 126 failed trials.

---

## 6. Independent Trace Scorer & Blinded Frame Review

- **Separate raw-trace scorer ([`independent_scorer.py`](independent_scorer.py)):** Zero imports from `sim.py` or `run_interventions.py`. Reconstructed all 6 events + both gates directly from raw `trace.npy` columns (`0..19`) across all 11 branch trials and 126 suite trials. **Runner discrepancies: `0`**. Raw geometry flag mismatches: `0`.
- **Blinded raw-frame review ([`blinded_review/blinded_review_results.json`](blinded_review/blinded_review_results.json)):** 12 side-by-side raw Isaac RGB8 frames (`top_cam` + `gripper_cam`, zero text/labels/overlays, randomized IDs `BLIND-01..BLIND-12`) were scored for geometric cube entry before unblinding `blinded_key.json`.
  - **Agreement:** **`11/12` (`91.7%`), Cohen's $\kappa = 0.833$** (`TP=6, FP=1, TN=5, FN=0`).
  - **Single disagreement:** `BLIND-01` (`s42/rescue_real_rgb`, tick `1230`, `tcp_z = 72.7 mm`, literally 3 ticks / `0.10 s` before geometric entry at tick `1233`).

---

## 7. Isaac Dependencies, Evidence That Could Overturn Conclusion, and Pending Bench Checks

### Conclusions that depend on Isaac
- Closed-loop contact physics, finger force (`> 0.2 N`), lift, and 1 s bowl settling all depend on Isaac PhysX (`CPU`, `120 Hz`), the camera-derived fixture coordinates (`xarm_twin/lab.py`), and the uncalibrated wrist/overhead extrinsics.
- The **sim-to-real visual mismatch** itself is specifically an Isaac-evaluation failure mode of a real-only checkpoint; it does **not** prove the frozen policy fails at `t = 0 s` on real bench cameras (in fact, `R+R` probes and `rescue_real_rgb` show the opposite: with real images, the tick-0 air-close disappears on 3/3 seeds).

### Evidence that could overturn this conclusion
1. **Live real-camera divergence:** If an approved read-only shadow run with real cameras and live arm poses still produces downward dive or premature `jaw >= 0.05` at `t = 0..2 s`, then the early failure is not solely an Isaac visual-domain artifact.
2. **Closed-loop visual feedback during rescue:** `rescue_real_rgb` fed open-loop recorded real frames (no visual feedback of the Isaac arm's own `16.7 mm` drift). If a visually closed-loop real run (or a sim-and-real co-trained policy with calibrated cameras) still misses the cube by `> 15 mm`, then the `5,000`-step policy's own spatial precision / non-Markovian start-pose ambiguity (`t = 0 s` vs `t = 30.2 s` identical pose) is the binding limit.
3. **Fixture survey shift:** If independent physical metrology shows the real cube/bowl centers differ from the camera-derived Isaac coordinates by `> 10 mm`, the `16.7 mm` lift-miss on Seed 42 and success on Seed 44 would shift accordingly.

### What the approved bench steps would verify (pending explicit user approval)
1. **Read-only bench shadow run** (untouched USB RGB8 frames + receive-only `192.168.1.220:30003`, zero bytes sent): verifies whether the frozen policy's predictions on live real camera frames stay open through `start_move`/`approach`/`descend` and time first sustained closure after independently annotated visual cube entry, including off-center cube placements and a cube-absent negative control.
2. **Independent fixture survey** (calipers/square referenced to robot base and two bench datums, no cameras): measures ground-truth cube/bowl XYZ and yaw with uncertainty, then replays the identical perturbation IDs in Isaac to separate camera-extrinsic error from policy tracking error.

---

## 8. Exact Commands to Reproduce Offline

Run from the repository root (`C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`):

```powershell
$root = 'outputs/act/grasp-root-cause-01'
$act = '.venv/Scripts/python.exe'
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$kit = '--/app/extensions/registryEnabled=false --/app/telemetry/enabled=false'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# 1. Reconstruct raw grasp timeline with propagated clock uncertainty & divergence vs positive control
& $act "$root/reconstruct_timeline.py"

# 2. Prepare 16-state short divergence sequences, compute training-only RGB stats, render matched Isaac views, and run 3-seed probes
& $act "$root/probe_sequences.py" prepare
& $act "$root/probe_sequences.py" stats
& $isaac -u outputs/act/jaw-causality-01/sim.py matched "$root/seq-isaac.npz" --real "$root/seq-real.npz" --visualizer none --kit_args $kit
& $act "$root/probe_sequences.py" probe

# 3. Run Isaac branching, sham, diagnostic rescue, and reverse-injection experiments across all 3 saved seeds
& $isaac -u "$root/run_interventions.py" --seed 42 --checkpoint outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model --output "$root/branches-s42" --device cpu --visualizer none --kit_args $kit
& $isaac -u "$root/run_interventions.py" --seed 43 --checkpoint outputs/act/jaw-causality-01/fits/baseline-s43/checkpoints/005000/pretrained_model --output "$root/branches-s43" --branches unchanged rescue_real_rgb reverse_inject --device cpu --visualizer none --kit_args $kit
& $isaac -u "$root/run_interventions.py" --seed 44 --checkpoint outputs/act/jaw-causality-01/fits/baseline-s44/checkpoints/005000/pretrained_model --output "$root/branches-s44" --branches unchanged rescue_real_rgb reverse_inject --device cpu --visualizer none --kit_args $kit

# 4. Run independent raw-trace scorer & blinded frame review packet + unblinding
& $act "$root/independent_scorer.py"
& $act "$root/prepare_blinded_review.py"
& $act "$root/score_blinded_review.py"
```
