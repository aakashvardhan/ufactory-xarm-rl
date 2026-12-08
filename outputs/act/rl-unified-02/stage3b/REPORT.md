# Stage 3b Offline Jaw-Head Adaptation & Falsification Report (`v5-s43-stage3b`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.241` and port `502` untouched.  
**Output Checkpoint:** `outputs/act/rl-unified-02/stage3b/v5_s43_stage3b_actor.pt` (`4,386,485` bytes, SHA-256 `76a11daaaf3debfb...`)  
**SHA-256 Manifest:** `outputs/act/rl-unified-02/stage3b/stage3b_sha256_manifest.json` (`53/53` files independently verified)  
**Overall Verdict:** **ZERO-ECHO INTEGRITY VERIFIED (`53/53` SHA-256, `0` train/eval overlap, `0.0` frozen-weight diff) — STATIC/OPEN-LOOP REAL-BENCH GATES PASS, BUT CLOSED-LOOP EMPTY-TABLE DESCENT (`cl100`) & PRE-ENTRY CUBE-PRESENT CLOSING FAIL (RETRAINING REQUIRED BEFORE LIVE CLOSED-LOOP GRASPING).** `v5-s43-stage3b` closed `v5-s43-final`'s static real-bench empty-table suppression gap (`P2_absent: 0.3725 → 0.0003`, `1,241×` reduction) with zero sim Gate (a) regression (`29/30` interleaved paired, `30/30` majority-vote on 3x discordant repeats, lower Def A & Def B `>30 N` impulse, `0` true bilateral jaw clamping). However, fixing the Gate (b) tick-0 `object_dropping` termination defect revealed that **both** `v5-s43-stage3b` (`max_jaw_cmd = 0.4393`, `max_jaw_meas = 0.4336`) and `v5-s43-final` (`0.4467 / 0.4383`) **FAIL** the true 100-tick closed-loop empty-table descent (`ticks = 100`, `min_tcp_z_mm = 24.26 mm`), and quasi-static sim Z-ladder + coupled `p3_cube_present_v3` dynamics replay prove premature closing above physical entry (`Z = 52.49–69.51 mm` vs blind entry `[40.51, 45.11] mm`) cannot be fixed by a runtime `w_gate` or speed tweak alone.

---

## 1. Pinned Primary Inputs & Preprocessing / WB Parity (`stage3b_parity_audit.json`, `stage3b_sha256_manifest.json`)

- **Pinned Primary Inputs:**
  - `v5-s43-final` (`outputs/act/rl-unified-02/runs/unified-v5-s43/final_actor.pt`): `f9d16803739be037...`
  - Frozen `r18pt-30k` (`model.safetensors`): `8f57ba37379fe85d...`
  - Deep-audit `layer4` masks: `center_mask_15x20.npy` (`150c7317c913aee2...`), `cube_layer4_mask_15x20.npy` (`0dee78b31f5fb205...`)
  - Raw sim bundles (`raw_sim_frames.npz`, `static_q_grasp_frames.npz`, `v2_approach_pose00_frames.npz`), `ds-cotrain` metadata, all 11 WB=3200 probe captures (per-file SHA-256 directory digests), `act_camera_optics.json`, and all 7 USD assets.
- **Preprocessing & Orientation Parity:**
  - All streams (`sim`, `ds-cotrain` sim & real, and all WB=3200 probes) are `uint8 [480, 640, 3]` RGB, scaled via `float32 / 255.0 → CHW` into `r18pt-30k`'s `MEAN_STD` normalizer.
  - **Orientation parity verified:** Raw USB captures in `live-shadow-audit-01/*/frames/*_wrist_raw.npy` require `orient_usb_rgb("gripper_cam", ...)` (180° rotation) to match ACT camera orientation, whereas `ds-cotrain` episodes are already ACT-oriented. Applying `orient_usb_rgb` aligned `p3_cube_absent` low-Z (`Z < 22 mm`) to `p2_cube_absent` with `layer4` cosine similarity `0.9999` (center & border).
- **WB Register Parity:** `100%` of WB=3200 probes (`p3_cube_absent` + all 10 held-out eval probes) passed locked hardware register verification (`exposure=78`, `gain=64`, `white_balance=3200`, `auto_exposure=0`, `auto_wb=0`, before == after, `bytes_sent=0`).

---

## 2. Strict Probe-Level Train/Eval Split & Frozen-Weight Adaptation (`stage3b_train_summary.json`)

- **Train Split (`850` unique files logged in `stage3b_train_files.json`):**
  - Sim empty (`6` raw + sensor-linear photometric augs): `raw_sim_frames.npz`, `static_q_grasp_frames.npz`.
  - Sim cube (`280` raw + augs): `raw_sim_frames.npz`, `static_q_grasp_frames.npz`, `v2_approach_pose00_frames.npz`, plus 20 `ds-cotrain` sim episodes (`sim-pilot-70`) around grasp `[c0-6..c0+14]`.
  - Real cube (`248` raw + augs): `ds-cotrain` 8 real episodes (`ep 63..70`) around grasp initiation `[c0-75..c0+15]`.
  - Real empty (`350` raw + augs): `p3_cube_absent` (`orient_usb_rgb`-corrected WB=3200 full descent `Z = 76.7 → 18.8 → 76.7 mm`).
- **Held-Out Eval Split (`2,840` files, `0` overlap, `0` forbidden tokens):** `p2_cube_absent`, `p2_cube_present`, `p1_wb3200_*` (5 passes), `p3_cube_present`, `p3_cube_present_v2`, `p3_cube_present_v3`.
- **Train-Only CV Model Selection:** Compared `jaw_head`-only (`65` params; failed CV with `cv_sim_cube_mult_min = 0.00027`, `cv_real_empty_mult_max = 0.42725`) vs `jaw_net + jaw_head` (`33,025` params; passed CV with `cv_real_empty_mult_max = 0.00733`, `cv_sim_cube_mult_min = 1.0`, `cv_real_cube_mult_min = 1.0`, `cv_2x2_center_main_effect = -0.0447`). Trained with explicit 2×2 `wrist_center` domain-invariance loss (`(L_rr - L_sr)^2 + (L_rs - L_ss)^2`) and sensor-linear photometric augmentation (`±20%` gain × `±400 K` Planckian-Bradford WB).
- **Frozen Weight Assertion:** Exact **`0.0`** max abs diff on `r18pt-30k` and on `v5-s43-final`'s `arm_net`, `arm_head`, `log_std`, `residual_scale`, `std0`, `log_std0`.

---

## 3. Independent Falsification Results (Checks 1–6)

### Checks 1–4: Real WB=3200 & Static-Sim Falsification (`stage3b_real_falsification.json`)

| Check & Metric | `v5-s43-final` (before) | **`v5-s43-stage3b` (after)** | Target | Verdict |
|---|---:|---:|---|:---:|
| **1. Pre-tanh 2×2 Logits** (`rr / sr / rs / ss`) | `-0.102 / -3.506 / +0.102 / -3.664` | **`-4.005 / -3.995 / -4.011 / -3.994`** | Center bias removed | **PASS** |
| **1. `wrist_center` Main Effect** | `-3.585` | **`+0.013`** (`275×` smaller) | `≈ 0` | **PASS** |
| **2. Held-out `p2_cube_absent`** | `0.3725` (FAIL) | **`0.0003`** (`1,241×` lower) | `< 0.05` | **PASS** |
| **2. Held-out `p2_cube_present`** | `0.4158` | **`0.4158`** | `>= 0.30` | **PASS** |
| **2. Held-out `p3_cube_present*`** (`v1 / v2 / v3` max) | `0.4154 / 0.4080 / 0.4185` | **`0.4154 / 0.3441 / 0.4185`** | all `>= 0.30` | **PASS** |
| **2. Held-out `p1_wb3200_*` Gain / Frozen Null** | `+0.0611 (3/4)` / `0.0003 mm` | **`+0.0611 (3/4)` / `0.0003 mm`** | `< 0.5 mm`, non-degraded | **PASS** |
| **3. P2 12 px Feathered Cube-ROI Insert / Remove** | `0.4130 / 0.4117` (FAIL) | **`0.4168 / 0.0003`** | `>= 0.30` / `< 0.05` | **PASS** |
| **3. P2 12 px Feathered Sham-BG Max Move** | `0.00060` | **`0.00000`** | `< 0.02` | **PASS** |
| **4. Sim Photometric (`±20% × ±400 K`)** (`emp_max / pres_min`) | `0.0008 / 0.3090` | **`0.0003 / 0.3319`** | `< 0.05` / `>= 0.30` | **PASS** |
| **4. Real P2 Photometric (`±20% × ±400 K`)** (`emp_max / pres_min`) | `0.3632 / 0.4123` (FAIL) | **`0.0003 / 0.4123`** | `< 0.05` / `>= 0.30` | **PASS** |
| **4. `jaw_meas` Bifurcation `j*`** (Sim / Real P2) | `0.10509` / `0.82693` (FAIL) | **`0.10515` / `0.10547`** | Matched latch `~0.105` | **PASS** |

### Check 5: Sim Non-Regression (`stage3b_sim_nonregression.json`)

| Metric | `v5-s43-final` (reference) | **`v5-s43-stage3b`** | Verdict |
|---|---:|---:|:---:|
| **Strengthened Gate (b)** (`static_cube / static_empty / sweep_max / cl100_max_cmd`) | `0.3677 / 0.0005 / 0.0179 / 0.4467 (FAIL)` | **`0.3663 / 0.0003 / 0.0092 / 0.4393 (FAIL)`** | **STATIC/SWEEP PASS; CL100 FAIL** |
| **30-Pose Gate (a)** (`10 held-out + 20 fresh seed=20261207`) | `9/10 + 20/20 = 29/30` (`96.7%`) | **`10/10 + 19/20 = 29/30` (`96.7%`, Wilson `[83.3%, 99.4%]`)** | **PASS** |
| **`geom_flag_mismatch_ticks`** (`independent_scorer.py`) | `0` | **`0`** across all 30 poses | **PASS** |
| **Definition A `>30 N` Impulse** (`spikes`, `median / max N·s`, `\|Fz\|/\|F\|`) | `9/30`, `2.75 / 16.91 N·s`, `0.9913` | **`7/30` (`6` uni, `1` bilat), `2.3082 / 16.1246 N·s`, `1.0000`** | **NON-REGRESSED (IMPROVED)** |

### Check 6: Zero-Echo Independent Second Verification (`stage3b_independent_verification.json`)

`step5_independent_verify.py` (no imports from `step1`–`step4` or `step6`–`step10`, zero JSON-echo checks) exited with code `0` (`verification_integrity_passed = True`, `gate_b_cl100_empty_passed = False`, `all_deployment_gates_passed = False`) and confirmed directly from raw `.npy` / `.npz` / `.pt` files:
- `53/53` SHA-256 manifest files matched on disk (including `stage3b_train_summary.json` and all Step 6–10 outputs).
- `0` overlapping files (`850` train vs `2,840` held-out eval) and `0` forbidden eval tokens.
- `0.0` max abs diff across all frozen actor parameters (`arm_net`, `arm_head`, `log_std`, buffers) and identical SHA-verified `r18pt-30k`.
- Exact zero-echo agreement on all recomputed real WB=3200, counterfactual, photometric, `orientation_parity` (strip luma + `layer4` cosine), programmatic `cube_exact_3d = [64, 0, 349, 68]`, `pure_center_excl_emp` swap (`0.00030 < 0.02`), full 350-tick `p3_cube_present_v3` inference (`max_abs_err = 0.00e+00`), sim Z-ladder (`max_err = 4.09e-05`), fixed `cl100` (`shape = (100, 4)`, `min_tcp_z_mm = 24.26 mm`, `max_jaw_cmd = 0.4393`, `max_jaw_meas = 0.4336` → `FAIL`; cube-present posctrl `0.4383` → `PASS`), 30-pose Gate (a), 120 Hz substep Def A & Def B impulse, bifurcation bracket, and interleaved paired Gate (a) metrics.

---

## 3b. Deeper Stage 3b Falsification Checks (Strictly Offline, Pinned Checkpoint `76a11daaaf3debfb...`)

| Check | Raw Output File | Key Quantitative Findings |
|---|---|---|
| **1. Orientation Parity Persistence** | `stage3b_parity_audit.json` (`orientation_parity`) | Explicit `orient_usb_rgb("gripper_cam", ...)` check persisted: `p3_cube_absent` low-Z (`Z < 22 mm`) oriented vs `p2_cube_absent` oriented `layer4` cosine = `0.999925` (center), `0.999952` (border), `0.999215` (spatial-flat) vs un-oriented `0.633035` spatial-flat; vs `ds-cotrain` real spatial-flat `0.862575` (oriented) vs `0.591831` (raw). |
| **2. Layer4 Saliency & P2 Mechanistic Localization** | `stage3b_deeper_offline_checks.json` (`item2_saliency_and_p2_localization`) | Explains exact-3D vs empirical-bbox discrepancy: programmatic `cube_exact_3d` (`[64,0,349,68]` derived from `act_camera_optics.json` + `static_q_grasp_kinematics.json`, `layer4` rows `0..2`, exact match to `cube_layer4_mask_15x20.npy`) has **0%** overlap with `center_mask_15x20` (rows `3..11`) and captures only `6.84%` of input pixel `||∂logit/∂img||_2^2` energy (`first-order Δlogit = +0.032`), whereas real P2 `cube_emp` (`[0,0,335,183]`, rows `0..5`) penetrates `center_mask` rows `3..5` and carries `62.58%` of pixel saliency energy (`56.14%` in `cube_emp \ cube_exact`, `first-order Δlogit = +1.196` of `+1.374` total). **Center-mask-only swap:** pure `center_mask \ cube_emp` moves `pred_jaw` by **`0.00030`** (`< 0.02`, PASS), whereas swapping the full `center_mask` pixel box `[160,96,480,384]` (which includes the cube+shadow overlap `[160,96,335,183]`) moves `pred_jaw` by `0.3233` feathered (`0.2767` hard; `layer4` center-only swap `0.4150`). |
| **3. `p3_cube_present_v3` Descent-Timeline Alignment** | `stage3b_deeper_offline_checks.json` (`item3_p3_cube_present_v3_timeline`), `p3_cube_present_v3_timeline_stage3b.npy` | Against `blind_annotations.json` physical cube entry (`t = 35.016 s`, `Z in [40.507, 45.106] mm`): pre-entry descent FP (`Z > 50 mm`, `pred_jaw >= 0.05`) dropped from `160/160` (`100%`, `v5-s43-final`) to **`23/160` (`14.375%`, `v5-s43-stage3b`)**; first sustained close (`>= 0.05` for 3 ticks) at `t = 29.407 s` (`Z = 55.723 mm`, latency **`-5.609 s`** before physical entry as cube enters wrist FOV); grasp-hold continuity (`Z < 22 mm`) = **`100%`** (`>= 0.30` on `100%` of ticks, `min = 0.4138`). |
| **4. Closed-Loop PhysX `jaw_meas` Bifurcation** | `stage3b_closedloop_bifurcation.json`, `sim_traces/bifurcation_60tick/jpert_*.npy` | 60-tick closed-loop empty-table sweep at `q_grasp_rad`: relaxes to `<= 0.0019` for `j_pert in {0.00, 0.08, 0.095, 0.105}` and self-latches to `~0.41–0.42` for `j_pert in {0.115, 0.13, 0.15}`. Empirical bracket **`[0.105, 0.115]`** matches analytical `j* = 0.10515`. |
| **5. In-Session Interleaved Paired Gate (a) & 120 Hz Substep Forensics** | `stage3b_interleaved_paired_gate_a.json`, `sim_traces_paired/` | Single Isaac Lab 3 session, counterbalanced AB/BA per pose on 10 held-out + 20 fresh (`seed=20261207`): **`29/30` (`96.7%`, Wilson `[83.3%, 99.4%]`)** for both `v5-s43-stage3b` and `v5-s43-final`, `geom_flag_mismatch_ticks = 0`, `a=28, b=1, c=1, d=0`, McNemar exact `p = 1.0`, Newcombe paired RD 95% CI **`[-0.1371, +0.1371]`**. On 3x RTX repeats of the 2 discordant poses: `10heldout p06` `3/3` vs `0/3`, `20fresh p18` `3/3` vs `3/3` (majority-vote **`30/30`** vs `29/30`, RD `+0.0333`, Newcombe `[-0.0834, +0.1667]`). **120 Hz contact forensics:** `8/30` `>30 N` spikes for both; `v5-s43-stage3b` lower impulse on **Def A** (`2.9622` vs `4.6613 N·s` median; `10.4100` vs `16.5112` max) and **Def B (`>30 N` substeps only)** (`2.4719` vs `3.8520 N·s` median; `8.5219` vs `13.8362` max), `|Fz|/||F||` median `1.0000` at peak (`0.9946` across `>30 N` substeps), and **`0` true bilateral jaw-clamping spikes** (`20fresh p18` tick 29 substep 0 is `97.9%` vertical left-finger tabletop grazing with brief `7.09 N` right-finger graze, `cos_3d = -0.221`). |

---

## 3c. Independent Review Follow-Up: Root-Cause & Zero-Echo Verification (`step9`, `step10`, Hardened `step5`)

| Finding & Investigation | Raw Output Files | Quantitative Findings & Mechanistic Root Cause |
|---|---|---|
| **1. Fixed 100-Tick Closed-Loop Empty-Table Descent (`cl100`)** | `stage3b_cl100_fixed.json`, `sim_traces/gate_b/empty_table_100tick_cl.npy`, `empty_table_100tick_cl_v5final.npy`, `cube_present_100tick_cl_posctrl.npy` | Fixed `eval_unified_gates.py` (parking cube at `(-5,-5,+5) m` and re-parking each tick so `TerminationsCfg.object_dropping` at `z < -0.05 m` no longer terminates at tick 0). All 3 rollouts ran full `ticks = 100` and physically descended (`min_tcp_z_mm < 35 mm`): **`v5-s43-stage3b` empty FAILED** (`min_z = 24.26 mm`, `max_jaw_cmd = 0.4393`, `max_jaw_meas = 0.4336`; first `cmd >= 0.05` at tick 16 / `Z_w = 37.83 mm`, driving `jaw_meas = 0.1998 >= 0.18` by tick 20 and latching `w_gate = 0`); **`v5-s43-final` empty FAILED** (`min_z = 24.48 mm`, `max_jaw_cmd = 0.4467`, `max_jaw_meas = 0.4383`); **cube-present positive control PASSED** (`min_z = 24.78 mm`, `max_jaw_cmd = 0.4383`, `max_jaw_meas = 0.4023`). Root cause: Stage 3b only trained on 6 low-Z (`17.2 mm`) sim empty frames, so at replan tick 10 (`Z_w = 86.65 mm`) `jaw_net` fails to suppress late-chunk closing. |
| **2a. Quasi-Static Sim Z-Ladder (`Z_base = 75 → 17 mm`)** | `stage3b_root_cause_and_localization.json` (`part_a_sim_zladder`), `sim_traces/zladder/sim_zladder_frames.npz` | Speed-confounder control proves premature closing is **not real-only**: in sim, `v5-s43-stage3b` already outputs `jaw_logit = +3.436..+3.525` (`dg_jaw = +0.998`, `jaw_mult = 1.0`, `pred_jaw = a_bc_jaw = 0.0682` at `75 mm`, `0.1778` at `55 mm`, `0.4269` at `17 mm`), identical to `v5-s43-final`. Projected `cube_fraction_in_center` decreases from `0.222` (`75 mm`) → `0.080` (`55 mm`) → `0.000` (`<= 50 mm`). Fast 30 Hz sim descent masked this behavior. |
| **2b. Coupled Real-Speed `jaw_meas` Replay (`p3_cube_present_v3`)** | `stage3b_root_cause_and_localization.json` (`part_b_coupled_p3v3_dynamics_replay`) | Fitted real gripper dynamics across all 8 `ds-cotrain` real episodes: first-order lag **`τ_jaw = 0.5150 s`** (RMSE `0.02521`), slew-limited **`v_max = 0.4570 / s`** (RMSE `0.01992`). Coupled closed-loop replay crosses `j* = 0.10515` **prematurely above blind physical entry `[40.507, 45.106] mm`** at all tested speeds (`1×`: `Z = 66.30 mm` exp / `69.51 mm` slew; `5×`: `52.95 / 67.22 mm`; `10×`: `53.87 / 64.45 mm`) AND across all runtime `w_gate` ramp shifts (`[0.15, 0.25]`, `[0.20, 0.30]`, `[0.25, 0.35]`, and `always_on`: still `52.49–66.30 mm`). **Conclusion:** Live closed-loop grasping requires **retraining** (full-descent sim empty frames + pre-entry suppress labels), not just a `w_gate`/speed adjustment. |
| **3. Sim-Border vs Real-Center Localization & `p3_v2` Drop** | `stage3b_root_cause_and_localization.json` (`part_c_localization_audit`) | Programmatic `cube_exact_3d = [64, 0, 349, 68]` matches `cube_layer4_mask_15x20.npy` identically. `sim_static` is 100% border-driven (`px_occ_center_share = 0.000`, `first-order Δlogit`: `center = -0.142`, `border = +0.628`), whereas real P2 (`0.235`, `center = +1.492`, `border = -0.118`) and `p3_cube_present` v1/v2/v3 (`0.315 / 0.410 / 0.247`, `center = +3.088 / +1.379 / +0.741`) are center-driven. **`p3_cube_present_v2`'s `p95 = 0.1796` drop** is explained by its trajectory never descending below **`Z = 71.24 mm`** (`jaw_logit = -2.093` partial attenuation), unlike `v1` (`40.85 mm`) and `v3` (`17.2 mm`); `v5-s43-final`'s `0.3988` was due to its broken positive real-bench empty bias. |

---

## 4. Exact Offline Reproduction Commands

Run from `C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`:

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# 1. Preprocessing & WB parity audit + SHA-256 input manifest
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step1_parity_and_manifest.py

# 2. Strictly disjoint jaw-head adaptation (train-only CV + frozen arm/ACT assertion)
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step2_train_jaw_head.py

# 3. Real WB=3200 & static-sim falsification suite (Checks 1-4)
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step3_eval_real_falsification.py

# 4. Sim non-regression in Isaac Lab 3 (Check 5: Gate b, 30-pose Gate a, 120 Hz substep Def A impulse)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step4_eval_sim_nonregression.py

# 5. Deeper offline checks 1-3 (orientation parity persistence, layer4 saliency & P2 localization, p3_v3 timeline)
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step6_deeper_offline_checks.py

# 6. Deeper check 4: Closed-loop PhysX jaw_meas bifurcation sweep in Isaac Lab 3
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step7_closedloop_bifurcation.py

# 7. Deeper check 5: In-session interleaved paired Gate (a) & full 120 Hz substep contact forensics
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step8_interleaved_paired_gate_a.py

# 8. Fixed 100-tick closed-loop empty-table descent + cube-present posctrl + sim Z-ladder capture (Isaac Lab 3)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step9_cl100_and_zladder.py

# 9. Root-cause Z-ladder eval, coupled real-speed jaw_meas replay, and programmatic localization audit
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step10_root_cause_and_localization.py

# 10. Hardened zero-echo independent verification script from raw files (Check 6 + all deeper & follow-up checks)
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step5_independent_verify.py
```
