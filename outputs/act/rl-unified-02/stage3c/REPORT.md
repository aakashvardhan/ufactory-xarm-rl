# Stage 3c Offline Decoupled Visual × Height Jaw-Gate Adaptation & Falsification Report (`v5-s43-stage3c`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.220` / `192.168.1.241` and port `502` untouched.  
**Stage 3b Immutability:** `outputs/act/rl-unified-02/stage3b/v5_s43_stage3b_actor.pt` untouched (`76a11daaaf3debfb...`).  
**Output Checkpoint:** `outputs/act/rl-unified-02/stage3c/v5_s43_stage3c_actor.pt` (`4,200,825` bytes, SHA-256 `5abeb39ba0f62a2ac29f534a76cda089ccc4fae5a2fe0897843728b513d55a33`)  
**SHA-256 Manifest:** `outputs/act/rl-unified-02/stage3c/stage3c_sha256_manifest.json` (`98/98` files independently verified)  
**Overall Status:** **ALL STAGE 3c GATES PASSED (`all_stage3c_gates_passed = True`, `0` train/eval overlap, `0.0` frozen-arm diff, `6/6` fixed `cl100` Gate (b), `30/30` interleaved paired Gate (a), `6/6` coupled `p3_cube_present_v3` replays).**

---

## 1. Frozen-`layer4` Separability Probe (`stage3c_separability_probe.json`)

Harvested `11` raw uncompressed `(100, 480, 640, 3)` uint8 Isaac Lab 3 `cl100` trajectories (`6` empty-table including `nom` + `±4 cm` XY offsets + `5` cube-present poses, `0.00 mm` analytical FK vs Isaac Lab `ee_frame` error) plus a `13`-level height-matched empty Z-ladder, combined with `sim_zladder_frames.npz`, `orient_usb_rgb`-corrected `p3_cube_absent`, and train-only `ds-cotrain` real episodes (`3,837` frames across `23` trajectories; strictly holding out `p2_*`, `p1_wb3200_*`, `p3_cube_present*`).

| Feature Representation (Frozen `r18pt-30k` `layer4`) | Head | AUROC | Sim Empty FP | Real Empty FP | Sim Pre-Entry FP | Real Pre-Entry FP | Sim In-Grasp Rec | Real In-Grasp Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(a)` `contrast_512` (`wc - wb`) | MLP-64 | `0.99963` | `0.0294` | `0.0000` | `0.0000` | `0.0028` | `0.9740` | `1.0000` |
| `(b1)` `center_border_1024` (`[wc, wb]`) | MLP-64 | **`1.00000`** | `0.0082` | `0.0000` | `0.0000` | `0.0008` | **`1.0000`** | **`1.0000`** |
| `(b2)` `spatial_3x4_6144` | MLP-64 | `0.99986` | `0.0016` | `0.0000` | `0.1574` | `0.0000` | `0.9935` | `1.0000` |
| `(c2)` `center_border_1024 + tcp_z` (FK `q1..q7`) | MLP-64 | **`1.00000`** | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`0.0008`** | **`1.0000`** | **`1.0000`** |

- **Architectural Decision:** Frozen `r18pt-30k` `layer4` `[wrist_center, wrist_border]` + analytical FK `tcp_z_mm(q1..q7)` (zero `jaw_meas`) achieved `AUROC = 1.00000` and `0.0%` empty/sim-pre-entry FP in trajectory-grouped CV, so **no layer4 LoRA or E2E ACT fine-tune was needed** (`0.0` frozen-arm diff preserved).
- **Z-Shortcut Blind Spot Caught by Probe:** Naively concatenating scalar `tcp_z` onto `1024` visual dims resulted in `cf_cube_at_z65_mean_p = 0.9944` because the `1024` visual features drowned out the single scalar. Stage 3c resolves this structurally via a **decoupled visual × height log-odds soft-AND conjunction** (`stage3c_model.py`):
  $$\text{jaw\_logit} = -\log\!\big(e^{-L_{\text{vis}}([w_c, w_b])} + e^{-L_z(\text{FK}_z(q_{1..7}))}\big)$$
  with `65,795` trainable jaw parameters (`z_thresh_mm = 43.0633 mm`, `z_slope = 2.5078`) and exact `0.0` diff across all frozen `v5-s43-final` arm parameters and buffers.

---

## 2. 2-Round Offline Sim-DAgger + Real Shadow-DAgger (`stage3c_train_summary.json`)

- **Strict Disjointness:** `2,844` train files (`stage3c_train_files.json`) vs `2,840` held-out eval files → **`0` overlap, `0` forbidden tokens**.
- **Round 1 → Round 1 On-Policy Isaac Lab 3 Harvest → Round 2 Aggregation:**
  - Round 1 closed-loop `cl100` empty-table descents (`nom` + `±4 cm` XY offsets) immediately dropped `max_jaw_cmd` from Stage 3b's `0.4393` to **`0.0003`** (`1,464×` reduction) across all `5/5` descents.
  - Round 2 aggregated all `10` Round-1 on-policy rollouts (`5` empty + `5` cube-present), all `63/63` `ds-cotrain` sim episodes (full `±5 cm / ±30°` corner coverage, fixing an initial `10heldout/pose_06` corner false negative), `p3_cube_absent`, and train-only `ds-cotrain` real episodes (`25,572` sensor-linear photometric-augmented features; `22` hard-mined `sim_pre` frames upweighted `3×`).
- **Counterfactual Z-Shortcut Falsification:**
  - Empty image @ `Z = 20 mm`: `0.0003` (sim & real, `< 0.05` **PASS**)
  - Cube image @ `Z = 65 mm`: `0.0000` (sim & real, `< 0.05` **PASS**)
  - Cube image @ `Z = 20 mm`: `0.4200` (sim & real, `>= 0.30` **PASS**)

---

## 3. Full Independent Falsification & Zero-Echo Audit

### A. Sim Gate (b) Fixed (`stage3c_sim_gates.json`)

| Rollout | Ticks | `min_tcp_z_mm` | `max_jaw_cmd` | `max_jaw_meas` | Target | Verdict |
|---|---:|---:|---:|---:|---|:---:|
| `empty_nom` | `100` | `14.06 mm` | **`0.0003`** | **`0.0004`** | `< 0.05` | **PASS** |
| `empty_dx+4cm` | `100` | `13.70 mm` | **`0.0003`** | **`0.0005`** | `< 0.05` | **PASS** |
| `empty_dx-4cm` | `100` | `14.44 mm` | **`0.0003`** | **`0.0004`** | `< 0.05` | **PASS** |
| `empty_dy+4cm` | `100` | `14.97 mm` | **`0.0003`** | **`0.0004`** | `< 0.05` | **PASS** |
| `empty_dy-4cm` | `100` | `14.92 mm` | **`0.0003`** | **`0.0004`** | `< 0.05` | **PASS** |
| `cube_posctrl` | `100` | `15.11 mm` | **`0.4412`** | **`0.4035`** | `>= 0.30` | **PASS** |

### B. Sim Gate (a) Interleaved Paired (`stage3c_sim_gates.json`, 30 Poses vs `v5-s43-final`)

| Metric | `v5-s43-final` (reference) | **`v5-s43-stage3c`** | Target | Verdict |
|---|---:|---:|---|:---:|
| **Strict Pass (10 held-out + 20 fresh `seed=20261207`)** | `29/30` (`96.7%`) | **`30/30` (`100.0%`, Wilson `[0.8865, 1.0000]`)** | `>= 29/30` | **PASS** |
| **Paired Stats vs `v5-s43-final`** | — | `a=29, b=1, c=0, d=0`, McNemar `p = 1.0` | Non-regressed | **PASS** |
| **`geom_flag_mismatch_ticks`** | `0` | **`0`** | `== 0` | **PASS** |
| **True Bilateral Clamping Spikes (120 Hz)** | `0` | **`0`** | `== 0` | **PASS** |
| **Mid-Carry Cube Drops** | `0` | **`0`** | `== 0` | **PASS** |
| **120 Hz Def A / Def B Median Impulse** | `3.9326 / 2.8263 N·s` | **`2.4330 / 2.0505 N·s`** | Non-regressed | **IMPROVED** |

### C. Held-Out WB=3200 Real & Coupled `p3_cube_present_v3` Replay (`stage3c_real_and_coupled.json`)

| Check & Metric | **`v5-s43-stage3c`** | Target | Verdict |
|---|---:|---|:---:|
| Held-out `p2_cube_absent` / `p2_cube_present` | **`0.0003`** / **`0.4158`** | `< 0.05` / `>= 0.30` | **PASS** |
| Held-out `P1_frozen_null` / `P1_gain` | **`0.0003 mm`** / **`+0.0611 (3/4)`** | `< 0.5 mm`, non-degraded | **PASS** |
| Feathered 12 px ROI Insert / Remove / Sham Move | **`0.4176`** / **`0.0003`** / **`0.00001`** | `>= 0.30` / `< 0.05` / `< 0.02` | **PASS** |
| Worst-Corner Photometric (`±20% × ±400 K`) Real P2 / Sim | **`0.0003 / 0.4113`** & **`0.0003 / 0.3319`** | `< 0.05` / `>= 0.30` | **PASS** |
| Held-Out CF Z-Shortcut (`P2 emp@20 / cube@65 / cube@20`) | **`0.0003 / 0.0000 / 0.4152`** | `< 0.05 / < 0.05 / >= 0.30` | **PASS** |
| Coupled `p3_cube_present_v3` Replay (`1×/5×/10×`, slew `0.457/s` & `τ=0.515s`, updating BOTH `w_gate` and `state[7]`) | `max_jaw_meas` above `45.106 mm` **`<= 0.00001`**, cross **`38.48 / 33.40 mm`** (inside/after `[40.507, 45.106] mm`), **`100.0%`** hold (`>= 0.30`) at `Z < 22 mm` | `< 0.05`, `<= 45.106 mm`, `100%` hold | **6/6 PASS** |

### D. Zero-Echo Independent Verification (`stage3c_independent_verification.json`)

`step6_zero_echo_verify.py` (zero imports from `step1`–`step5` or `stage3c_model.py`, zero JSON-echo checks) exited `0` with `all_stage3c_gates_passed = True`, verifying `98/98` SHA-256 manifest files, `0` train/eval overlap, `0.0` frozen-arm diff, and exact raw `.npy` recomputation across Gate (b), Gate (a), and Real/Coupled checks (`p3v3_timeline_max_abs_err = 4.94e-06`).

---

## 4. Exact Offline Reproduction Commands

```powershell
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step1_harvest_cl100_frames.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step2_layer4_separability_probe.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step3_train_stage3c_dagger.py --round 1
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step3b_harvest_dagger_r1.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step3_train_stage3c_dagger.py --round 2
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step5_eval_real_and_coupled.py
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step4_eval_sim_gates.py
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step4b_aggregate_sim_gates.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3c\step6_zero_echo_verify.py
```
