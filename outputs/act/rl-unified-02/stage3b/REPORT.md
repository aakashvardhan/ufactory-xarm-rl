# Stage 3b Offline Jaw-Head Adaptation & Falsification Report (`v5-s43-stage3b`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.241` and port `502` untouched.  
**Output Checkpoint:** `outputs/act/rl-unified-02/stage3b/v5_s43_stage3b_actor.pt` (`4,386,485` bytes, SHA-256 `76a11daaaf3debfb...`)  
**SHA-256 Manifest:** `outputs/act/rl-unified-02/stage3b/stage3b_sha256_manifest.json` (`41/41` files independently verified)  
**Overall Verdict:** **ALL 6 INDEPENDENT FALSIFICATION CHECKS PASS.** Closed `v5-s43-final`'s real-bench empty-table suppression gap (`P2_absent: 0.3725 → 0.0003`, `1,241×` reduction) with `0.0` weight diff on `r18pt-30k` and `v5-s43-final`'s arm residual, zero sim regression (`29/30` Gate (a), `ALL_PASS` strengthened Gate (b), lower Definition A `>30 N` impulse), and `0` train/eval file overlap.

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
| **Strengthened Gate (b)** (`static_cube / static_empty / sweep_max / cl100_max`) | `0.3677 / 0.0005 / 0.0179 / -0.0110` | **`0.3663 / 0.0003 / 0.0092 / -0.0122`** | **ALL PASS** |
| **30-Pose Gate (a)** (`10 held-out + 20 fresh seed=20261207`) | `9/10 + 20/20 = 29/30` (`96.7%`) | **`10/10 + 19/20 = 29/30` (`96.7%`, Wilson `[83.3%, 99.4%]`)** | **PASS** |
| **`geom_flag_mismatch_ticks`** (`independent_scorer.py`) | `0` | **`0`** across all 30 poses | **PASS** |
| **Definition A `>30 N` Impulse** (`spikes`, `median / max N·s`, `\|Fz\|/\|F\|`) | `9/30`, `2.75 / 16.91 N·s`, `0.9913` | **`7/30` (`6` uni, `1` bilat), `2.3082 / 16.1246 N·s`, `1.0000`** | **NON-REGRESSED (IMPROVED)** |

### Check 6: Independent Second Verification (`stage3b_independent_verification.json`)

`step5_independent_verify.py` (no imports from `step1`–`step4`) exited with code `0` and confirmed:
- `41/41` SHA-256 manifest files matched on disk.
- `0` overlapping files (`850` train vs `2,840` held-out eval) and `0` forbidden eval tokens.
- `0.0` max abs diff across all frozen actor parameters (`arm_net`, `arm_head`, `log_std`, buffers) and identical SHA-verified `r18pt-30k`.
- Exact agreement on all recomputed real WB=3200, counterfactual, photometric, Gate (a), Gate (b) `cl100`, and 120 Hz substep Definition A impulse metrics (`trace_vs_substep_max_err_N = 3.81e-06 N`).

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

# 5. Independent second verification script from raw files (Check 6)
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage3b\step5_independent_verify.py
```
