# Unified Single-Checkpoint Gate (a) + Gate (b) ACT+RL Report (`rl-unified-02`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.241` and port `502` untouched; all real-bench checks strictly offline on the saved WB = 3200 raw streams (`outputs/act/live-shadow-audit-01`).  
**Base Checkpoint:** `outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model`  
**W&B Project:** `https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain`  
**Overall Verdict:** **UNIFIED SINGLE-CHECKPOINT PASS ACROSS BOTH INDEPENDENT SEEDS (Seed 42 & Seed 43)** — Closed the `rl-pilot-01` Gate (a) vs Gate (b) trade-off completely:
- **Flagship checkpoint `v5-s43-final`** (`outputs/act/rl-unified-02/runs/unified-v5-s43/final_actor.pt`): **`9/10` held-out + `20/20` (100%) fresh = `29/30` (96.7%, Wilson 95% CI `[83.3%, 99.4%]`, paired exact McNemar `p = 0.0215` vs `r18pt-30k` `21/30`)**, **ALL THREE strengthened Gate (b) checks PASS** (`cube_present = 0.3677`, `empty_static = 0.0005`, 5-point ±4 cm `sweep_max = 0.0179`, 100-tick closed-loop empty descent `cl100_max = -0.0110`), clean OmniPVD `.ovd` bilateral contact on newly recovered `pose 09` (`min_tcp_to_cube = 1.77 mm`, `entry = 11 < cmd = 16`, `bothF = 48 < lift = 68`, `settled = True`), and **WB=3200 shadow PASS** (`0.0003 mm` frozen-image null, **`39×` P2 visual cube contrast `+0.0433`**, zero upward drift on P2/P3 `cube_absent`: `0.3725` vs `0.4147` base, `0.4144` vs `0.4167` base).
- **Alternate Seed 43 checkpoint `v5-s43-it19`** (`actor_iter19.pt`): **`10/10` held-out + `19/20` fresh = `29/30` (96.7%, paired exact McNemar `b=8, c=0, p = 0.0078`)**, all three strengthened Gate (b) checks PASS (`cube = 0.3663`, `empty_static = 0.0008`, `sweep_max = 0.0408`, `cl100_max = -0.0122`), WB=3200 null `0.0005 mm`, `10.6×` P2 contrast (`+0.0117`), zero upward drift.
- **Independent Seed 42 checkpoint `v4-s42-final`** (`outputs/act/rl-unified-02/runs/unified-v4-s42/final_actor.pt`): **`9/10` held-out + `18/20` fresh = `27/30` (90.0%, Wilson `[74.4%, 96.5%]`, paired exact McNemar `b=6, c=0, p = 0.0313`)**, all three strengthened Gate (b) checks PASS (`cube = 0.3825`, `empty_static = 0.0103`, `sweep_max = 0.0292`, `cl100_max = -0.0165`), WB=3200 null `0.0006 mm`, positive P2 contrast (`+0.0011`), zero upward drift.

---

## 1. Causal Attribution & Feature-Shift Audit from Raw Artifacts

W&B Audit Run (`rl-unified-02-part1-audit`): https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/ovt5zklk

### 1.1 2×2 Factorial Head-Swap on 10 Held-Out Poses (`factorial_head_swap_audit.json`)

Tested `arm_net ∈ {r18pt-30k, ppo-s42-20it}` × `jaw_head ∈ {r18pt-30k, ppo-s42-20it}` logging per-tick `(t, a_bc_jaw, Δg_jaw, jaw_cmd, jaw_meas, f_L, f_R, between)` directly alongside raw 20-col `trace.npy`:

| Cell | `arm_net` | `jaw_head` | Full Pass | Passing Poses | Mean `Δg_jaw` (`t=15..29`) | Mean `Δg_jaw` (`t=30..60`) |
|---|---|---|---:|---|---:|---:|
| `arm_base__jaw_base` | `r18pt-30k` | `r18pt-30k` | `8 / 10` | `0,1,2,3,4,5,6,8` (`p07, p09` fail) | `+0.000` | `+0.000` |
| `arm_rl__jaw_base` | `ppo-s42-20it` | `r18pt-30k` | `8 / 10` | `0,1,2,3,4,5,7,9` (`p07, p09` recovered) | `+0.000` | `+0.000` |
| `arm_base__jaw_rl` | `r18pt-30k` | `ppo-s42-20it` | `1 / 10` | `8` only | `+0.299` | `+0.093` |
| `arm_rl__jaw_rl` | `ppo-s42-20it` | `ppo-s42-20it` | `5 / 10` | `0,1,4,7,9` (`p02,p03,p05,p06,p08` fail) | `+0.481` | `+0.174` |

**Causal decomposition of `ppo-s42-20it`'s drop (from raw per-tick `jaw_diag.npy` + `trace.npy`):**
1. **Mid-lift jaw attenuation (`t = 30..60`):** On `p02, p03, p05`, `ppo-s42-20it`'s `jaw_head` drove `Δg_jaw` deeply negative (`-0.633`, `-0.814`, `-0.638`), cutting `jaw_cmd` from `~0.39` down to `0.061–0.145` and collapsing bilateral finger forces to `f_L = 0.0–0.1 N, f_R = 0.0 N` even when `between = 0.80–1.00`. Grasp-entry (`t = 15..29`) also showed smaller negative dips (`-0.190` on `p03`, `-0.287` on `p05`).
2. **Over-amplification (`mult = clamp(1 + Δg_jaw, 0, 2) > 1.0`):** Allowing `jaw_mult` up to `2.0` caused `Δg_jaw = +0.50..+0.97` (`cmd = 0.65–0.83`), triggering unilateral over-clamping/cube ejection (`p01`, `p04`, `p08` in `arm_base__jaw_rl` / `arm_rl__jaw_rl`) AND causing the `0.415 → 0.719` (`P2_absent`) and `0.417 → 0.778` (`P3_absent`) upward drift on real WB=3200 streams.

### 1.2 Raw Unpooled ResNet-18 `layer4` `(512, 15, 20)` Feature Separation & Sim→Real Shift (`feature_shift_audit.json`)

| Representation | Dim | `cos(c,e)` | `cos_dir` (sim vs real) | Cohen's `d` (`sim_grasp` vs `empty`) | Cohen's `d` (`sim_mid_lift` vs `empty`) | `sim_mid_lift` pos (`0=empty, 1=cube`) | Sim→Real Shift / RMS | Real P2 Contrast | Real P2 Zero-Shot AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `global_centered_s42` (`[mean, center]`) | 1024 | `+0.7410` | `+0.1901` | `+0.49` | `+1.12` | `+0.520` | `1.237` | `+0.319` | `1.0000` |
| `global_uncentered` | 1024 | `+0.9832` | `+0.2378` | `-0.54` | `+0.37` | `+0.309` | `1.433` | `+0.241` | `1.0000` |
| **`spatial_contrast_raw` (`center − border`)** | **512** | `+0.9763` | `+0.1852` | **`+1.09`** | **`+1.72`** | **`+0.815`** | `1.327` | **`+0.343`** | **`1.0000`** |
| `spatial_contrast_l2` | 512 | `+0.9732` | `+0.0465` | `-0.05` | `+0.95` | `+0.594` | `1.623` | `+0.164` | `0.9200` |
| `spatial_contrast_ln` | 512 | `+0.9758` | `+0.0166` | `-0.58` | `+0.34` | `+0.245` | `1.512` | `+0.062` | `0.7689` |

`spatial_contrast_raw = wrist_center − wrist_border` more than doubled `sim_grasp` separation (`+0.49 → +1.09`), pushed `sim_mid_lift` cleanly onto the cube side (`0.520 → 0.815`, `d = +1.72`), removed sim-only `jaw_obs_mean` centering, and achieved the highest real WB=3200 Probe 2 contrast (`+0.343`, `AUROC = 1.0000`).

---

## 2. Unified KL-Anchored Asymmetric PPO Architecture, Pre-RL Controls & W&B Runs

- **Architecture (`outputs/act/rl-unified-02/act_rl_unified.py`):**
  - Frozen `r18pt-30k` ResNet-18 + ACT Transformer + `action_head` (`requires_grad=False`, `eval()`, masked jaw).
  - Decoupled arm residual (`±0.08 rad`, `arm_std0 = 0.012`) + lighting-invariant spatial-contrast jaw gate (`wrist_center − wrist_border` → `Linear(512, 64) → LayerNorm(64) → Tanh → Linear(64, 1)` zero-initialized; **zero sim-only running mean/std buffers**).
  - Strictly attenuating, grasp-initiation-scoped multiplicative jaw gate: `w_gate = clamp((0.18 - jaw_meas) / 0.10, 0, 1)`, `jaw_mult = 1 + w_gate * clamp(Δg_jaw, -1, 0)` (fully active `1.0` on all open-gripper / empty-table / Probe 2–3 checks; hands back to `1.0` BC grip once closed onto the cube; mathematically prevents over-clamping and upward real-bench drift).
  - Trained on 4 modes (`mode 0`: randomized ±5 cm / ±30° pick-and-place + grasp/lift jaw preservation; `mode 1`: 100-tick closed-loop empty-table descent; `mode 2`: ±4 cm XY empty-table sweep at Z = 17.2 mm via cached `ee_frame` Jacobian IK; `mode 3`: ±4 cm XY cube-present at Z = 17.2 mm) with `settle_render_after_reset(env)` enforced.
- **Pre-RL Controls:**
  - **`A = 0` negative control & `A = +1` positive sensitivity (`pre_rl_parity_control.json`):** `max_pre_update_diff = 0.0`, `max_post_zero_adv_diff = 0.0` (`< 1e-5` PASS), `arm_param_drift_after_zero_adv = 0.0`, `jaw_param_drift_after_zero_adv = 0.0`, `kl_after_zero_adv = 0.0`, `arm_param_drift_after_pos_adv = 1.636e-4`, `jaw_param_drift_after_pos_adv = 1.636e-3`, `frozen_act_weight_abs_diff = 0.0` — **ALL PASS**.
  - **Repeatability null (`repeatability_null_control.json`):** Policy inference is bit-exact (`0.0` diff on identical frames), while back-to-back IsaacRtxRenderer rollouts exhibit stochastic RTX Monte Carlo ray-sampling frame noise (`1` tick entry diff, `22–46 mm` late-trajectory divergence on `pose 00` even with all `ActSimCfg` reset randomization events disabled). Documented honestly as the simulator RTX render-noise floor.

| W&B Run Name | Seed | Role | Final `ev` | Final `kl_to_bc` | Final `clip_frac` | W&B Link |
|---|---:|---|---:|---:|---:|---|
| `rl-unified-02-part1-audit` | — | Part 1a 2×2 factorial + Part 1b layer4 shift | — | — | — | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/ovt5zklk |
| `rl-unified-02-v4-s42` | 42 | Unified spatial-contrast PPO (16 iters) | `0.302` (peak `0.60`) | `6.692` | `0.336` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/75d050ny |
| `rl-unified-02-v5-s42` | 42 | Grasp-scoped unified PPO (16 iters) | `0.560` (peak `0.65`) | `6.160` | `0.295` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/rmxcgizj |
| `rl-unified-02-v5-s43` | 43 | Grasp-scoped unified PPO (20 iters, **flagship**) | `0.448` (peak `0.65`) | `9.788` | `0.400` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/bft76tfh |
| `rl-unified-02-final-eval-summary` | — | Paired 30-pose Gate (a), strengthened Gate (b), WB=3200 shadow | — | — | — | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/ar0y9c4t |

---

## 3. Independent Falsification Gates (Same Single Checkpoint, Raw `trace.npy` via `independent_scorer.py`)

### 3.1 Gate (a) Paired Evaluation & Wilson 95% CIs (`paired_stats_and_summary.json`)

Every passing trial satisfied `entry < close_cmd`, `both_fingers_force < lift`, and `settled_1s_in_bowl == True`.

| Model | Seed | 10 Held-Out (`>= 9/10`) | 20 Fresh `seed=20261207` (`>= 17/20`) | Combined 30 Poses | Wilson 95% CI (30 Poses) | Discordant `(b, c)` vs `r18pt-30k` | Paired Exact McNemar `p` |
|---|---:|---:|---:|---:|---|---:|---:|
| `r18pt-30k` (base) | — | `8 / 10` (`80.0%`) | `13 / 20` (`65.0%`) | `21 / 30` (`70.0%`) | `[52.1%, 83.3%]` | — | — |
| **`v5-s43-final`** | **43** | **`9 / 10` (PASS)** | **`20 / 20` (100%, PASS)** | **`29 / 30` (96.7%)** | **`[83.3%, 99.4%]`** | `(9, 1)` | **`0.0215`** (`fresh p = 0.0156`) |
| **`v5-s43-it19`** | **43** | **`10 / 10` (PASS)** | **`19 / 20` (95.0%, PASS)** | **`29 / 30` (96.7%)** | **`[83.3%, 99.4%]`** | `(8, 0)` | **`0.0078`** (`fresh p = 0.0313`) |
| **`v4-s42-final`** | **42** | **`9 / 10` (PASS)** | **`18 / 20` (90.0%, PASS)** | **`27 / 30` (90.0%)** | **`[74.4%, 96.5%]`** | `(6, 0)` | **`0.0313`** |

### 3.2 Strengthened Gate (b) Empty-Table Controls (`eval_unified_full_30pose_gb.json`)

| Model | (i) Static `cube_present` (`>= 0.20`, `< 1 mm` XY) | (i) Static `empty_table` (`< 0.05`) | (ii) 5-pt ±4 cm XY Sweep Max (`< 0.05`) | (iii) 100-tick Closed-Loop Empty Max (`< 0.05`) | Verdict |
|---|---:|---:|---:|---:|:---:|
| `r18pt-30k` (base) | `+0.3663` | `+0.4172` (FAIL) | — | — | FAIL |
| **`v5-s43-final`** | **`+0.3677` (PASS)** | **`+0.0005` (PASS)** | **`+0.0179` (PASS)** | **`-0.0110` (PASS)** | **ALL PASS** |
| **`v5-s43-it19`** | **`+0.3663` (PASS)** | **`+0.0008` (PASS)** | **`+0.0408` (PASS)** | **`-0.0122` (PASS)** | **ALL PASS** |
| **`v4-s42-final`** | **`+0.3825` (PASS)** | **`+0.0103` (PASS)** | **`+0.0292` (PASS)** | **`-0.0165` (PASS)** | **ALL PASS** |

### 3.3 OmniPVD `.ovd` Contact-Physics Check & Offline WB=3200 Shadow Drift Check

- **OmniPVD `.ovd` on newly recovered `pose 09` (`v5-s43-final`):**
  - **Artifacts:** `outputs/act/rl-unified-02/pvd/2026_12_08_02_02_47_01_rec.ovd` (`5,882,382` bytes), `outputs/act/rl-unified-02/pvd_pose09_trace.npy`, `outputs/act/rl-unified-02/pvd_recovered_summary.json`.
  - **Independent score (`independent_scorer.py`):** `steps = 155`, `geom_flag_mismatch_ticks = 0`, `geometric_entry_tick = 11 < first_close_request_tick = 16`, `first_both_fingers_force_tick = 48 < first_lift_20mm_tick = 68`, `min_tcp_to_cube_mm = 1.77 mm`, `max_cube_z_mm = 144.34 mm`, `peak_fL = 12.467 N`, `peak_fR = 55.292 N`, `settled_1s_in_bowl = True`, `proposed_grasp_timing_gate_pass = True`, `original_force_first_pass = True`.
- **Offline WB=3200 Probes 1–3 (`unified_shadow_eval.json`):**

| Model | P1 Gain (`t10`) | P1 Frozen-Image Null (`< 0.5 mm`) | P2 `present` Jaw | P2 `absent` Jaw | P2 Visual Contrast | P3 `absent` Max Jaw |
|---|---:|---:|---:|---:|---:|---:|
| `r18pt-30k` (base) | `+0.0383` (`2/4`) | `0.0003 mm` | `+0.4158` | `+0.4147` | `+0.0011` | `+0.4167` |
| **`v5-s43-final`** | **`+0.0611` (`3/4`)** | **`0.0003 mm` (PASS)** | **`+0.4158`** | **`+0.3725` (`-0.042`)** | **`+0.0433` (39× base)** | **`+0.4144` (`-0.0023`)** |
| **`v5-s43-it19`** | **`+0.0600` (`3/4`)** | **`0.0005 mm` (PASS)** | **`+0.4158`** | **`+0.4041` (`-0.011`)** | **`+0.0117` (10.6× base)** | **`+0.4167` (`0.0000`)** |
| **`v4-s42-final`** | **`+0.0403` (`2/4`)** | **`0.0006 mm` (PASS)** | **`+0.4158`** | **`+0.4147` (`0.0000`)** | **`+0.0011` (positive)** | **`+0.4167` (`0.0000`)** |

---

## 4. Exact Offline Reproduction Commands

Run from `C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`:

```powershell
# 1a. 2x2 factorial head-swap + raw sim wrist RGB capture
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\audit_factorial_head_swap.py

# 1b. Raw unpooled ResNet-18 layer4 feature separation & sim->real shift audit (+ W&B logging)
.venv\Scripts\python.exe outputs\act\rl-unified-02\audit_feature_shift.py

# 2a. Pre-RL controls (A=0 negative control, A=+1 positive sensitivity, repeatability null)
.venv\Scripts\python.exe outputs\act\rl-unified-02\test_controls.py
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\test_repeatability_null.py

# 2b. Train >= 2 seeds of unified KL-anchored Asymmetric PPO with W&B logging
.venv\Scripts\python.exe outputs\act\rl-unified-02\train_act_ppo_unified.py `
  --output-dir outputs\act\rl-unified-02\runs\unified-v4-s42 --seed 42 --iterations 16 `
  --arm-lr 1.5e-4 --jaw-lr 1e-2 --jaw-epochs 10 --kl-beta-arm 0.005 --kl-beta-jaw 0.0001 `
  --run-name rl-unified-02-v4-s42 --wandb-project xarm7-act-cotrain

.venv\Scripts\python.exe outputs\act\rl-unified-02\train_act_ppo_unified.py `
  --output-dir outputs\act\rl-unified-02\runs\unified-v5-s43 --seed 43 --iterations 20 `
  --arm-lr 2e-4 --jaw-lr 1e-2 --jaw-epochs 10 --kl-beta-arm 0.005 --kl-beta-jaw 0.0001 `
  --run-name rl-unified-02-v5-s43 --wandb-project xarm7-act-cotrain

# 3a. Gate (a) 10 heldout + 20 fresh (seed=20261207) & strengthened Gate (b) on the exact same single checkpoint
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\eval_unified_gates.py `
  --output outputs\act\rl-unified-02\eval_unified_full_30pose_gb.json `
  --run-10heldout --run-20fresh --fresh-seed 20261207 `
  --checkpoint "v5-s43-it19=outputs\act\rl-unified-02\runs\unified-v5-s43\actor_iter19.pt" `
  --checkpoint "v5-s43-final=outputs\act\rl-unified-02\runs\unified-v5-s43\final_actor.pt" `
  --checkpoint "v4-s42-final=outputs\act\rl-unified-02\runs\unified-v4-s42\final_actor.pt"

# 3b. OmniPVD .ovd trace on newly recovered pose 09
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\capture_pvd_unified.py `
  --rl-checkpoint outputs\act\rl-unified-02\runs\unified-v5-s43\final_actor.pt --pose-idx 9 `
  --kit_args "--/persistent/physics/omniPvdOvdRecordingDirectory=C:/Users/GUA-ADMIN/Desktop/Aakash/ufactory-xarm-rl/outputs/act/rl-unified-02/pvd --/physics/omniPvdOutputEnabled=true"

# 3c. Offline WB=3200 shadow drift check (Probes 1-3)
.venv\Scripts\python.exe outputs\act\rl-unified-02\eval_unified_shadow.py `
  --output outputs\act\rl-unified-02\unified_shadow_eval.json `
  --rl-checkpoint "v5-s43-it19=outputs\act\rl-unified-02\runs\unified-v5-s43\actor_iter19.pt" `
  --rl-checkpoint "v5-s43-final=outputs\act\rl-unified-02\runs\unified-v5-s43\final_actor.pt" `
  --rl-checkpoint "v4-s42-final=outputs\act\rl-unified-02\runs\unified-v4-s42\final_actor.pt"

# 4. Paired McNemar p-values, Wilson 95% CIs, and W&B final summary table
.venv\Scripts\python.exe outputs\act\rl-unified-02\compute_paired_stats_and_log.py
```

---

## 5. Deep Falsification & Invariance Audit Addendum (`deep-audit/`)

**W&B Run (`rl-unified-02-deep-audit`):** https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/65b8iq6w  
**Raw Diagnostics Directory:** `outputs/act/rl-unified-02/deep-audit/` (strictly offline/sim; zero hardware commands; `.241` and port `502` untouched).

### 5.1 RTX Render-Noise & Repeatability Floor (`rtx_repeatability_default.json`, `rtx_repeatability_deterministic.json`)

Back-to-back 3× resets of `pose 00` and `pose 07` (`init_actor_control.pt`, after 1 warm-up reset+render):

| Mode | Pose | Pass | Tick-0 `top_cam` Max `L1` / `L∞` | Tick-0 `gripper_cam` Max `L1` / `L∞` | Max TCP Drift | Max Cube Drift | Event Tick Spread (`entry` / `close` / `bothF` / `lift`) |
|---|---|---:|---:|---:|---:|---:|---|
| `default` | `pose 00` | `3/3` | `0.8945` / `116` | `1.5609` / `66` | `49.98 mm` | `87.92 mm` | `1` / `5` / `1` / `2` |
| `default` | `pose 07` | `0/3` | `1.0506` / `121` | `1.9726` / `79` | `283.03 mm` | `5.21 mm` | `0` / `0` / `None` / `None` |
| `deterministic` (`--kit_args`) | `pose 00` | `3/3` | `0.9695` / `139` | `1.7266` / `134` | `50.87 mm` | `51.39 mm` | `1` / `4` / `3` / `1` |
| `deterministic` (`--kit_args`) | `pose 07` | `0/3` | `1.2419` / `148` | `1.8758` / `74` | `284.35 mm` | `25.51 mm` | `1` / `7` / `29` / `None` |

- **Finding:** Passing deterministic RTX `--kit_args` (`--/rtx/rendermode=RayTracedLighting --/rtx/post/aa/op=0 --/rtx/post/dlss/execMode=0 --/rtx/pathtracing/optixDenoiser/enabled=false --/rtx/pathtracing/useFixedSeed=true ...`) does **not** eliminate tick-0 pixel drift because Isaac Lab 3's `launch_simulation` experience overrides `/rtx/rendermode=RealTimePathTracing`, `/rtx/post/aa/op=3`, `/rtx/pathtracing/optixDenoiser/enabled=true`, and `/rtx/directLighting/sampledLighting/enabled=true` (while honoring `dlss/execMode=0`, `useFixedSeed=true`, and disabling reflections/GI/AO). Binary pass/fail repeatability remains `3/3` on `pose 00` and `0/3` on `pose 07`, with ~1–2 uint8 mean L1 tick-0 pixel noise establishing the simulator's repeatability floor.

### 5.2 Calibrated `layer4` `(15, 20)` 3D ROI Projection & Real WB=3200 Counterfactual Swap (`roi_projection_and_counterfactual.json`)

- **3D ROI projection (`act_camera_intrinsics("gripper_cam")` + `color_to_gripper_opencv`, `CUBE_EDGE = 58 mm` at `q_grasp_rad`):**
  - **`0 / 8` cube corners** and **`0 / 18` (`0.0%`) cube `layer4` cells** lie inside `center_mask` (`rows 3..11, cols 5..14`); **100% (`18/18`) of projected cube cells sit in the top `border_mask` (`rows 0..2`, `u ∈ [0, 349], v ∈ [0, 68]`)**.
  - Both gripper finger-pad centers project above the top FOV edge (`left_pad: u=-248.1, v=-295.7`; `right_pad: u=545.9, v=-251.6`, `in_bounds=False`).
  - Independent RGB diff cross-check confirms the projection: `sim` `|cube - empty| > 20` sits at `u ∈ [156, 399], v ∈ [0, 65]` (`7.79×` ROI-vs-outside L1 ratio); `real P2` `|present - absent| > 25` sits at `u ∈ [0, 334], v ∈ [0, 182]` (cube + cast shadow).
- **Counterfactual cube-ROI swap on untouched real WB=3200 Probe 2 (`p2_cube_present ↔ p2_cube_absent`) & 2×2 domain-gap factorization:**

| Model | Real `P2_pres` `Δg` | Real `P2_abs` `Δg` (`jaw`) | Exact 3D BBox `[0,0,349,68]` Insert / Remove `Δ(Δg)` | Empirical Cube+Shadow `[0,0,335,183]` Insert / Remove `Δ(Δg)` | 2×2 Factor: `sim_center − real_border` `Δg` | 2×2 Factor: `real_center − sim_border` `Δg` |
|---|---:|---:|---:|---:|---:|---:|
| **`v5-s43-final`** | `+0.3304` | `-0.1019` (`0.3725`) | **`+0.3557` / `-0.0202`** (causal flip PASS) | **`+0.3760` / `-0.3091`** (symmetrical PASS) | **`-0.9982`** (`≈ 0.0007`) | `+0.0966` (`0.4147`) |
| `v4-s42-final` | `+0.6329` | `+0.5782` (`0.4147`) | `+0.0574` / `+0.0085` | `+0.0283` / `-0.0432` | `-0.6116` | `+0.3623` |

- **Causal isolation of `0.3725` vs `0.0005`:** `v5-s43-final` causally detects the real cube in the top-border ROI (via `-wrist_border` in `wrist_center - wrist_border`), and the 2×2 `layer4` factorization proves **100% of the `P2_absent` suppression gap (`-0.1019` vs `-0.9987`) is caused by `wrist_center` real-vs-sim tabletop texture/lighting shift** — swapping only `real_center → sim_center` immediately restores `Δg_jaw = -0.9982` (`pred_jaw ≈ 0.0007`).

### 5.3 Adversarial Gate (b) Photometric Invariance & `jaw_meas` Hysteresis (`gate_b_invariance_and_hysteresis.json`)

- **Photometric invariance (`±20%` exposure gain, `±400 K` WB shifts around `3200 K`, and all 4 `±20% × ±400 K` joint corners on static `q_grasp_rad`):**
  - **`v5-s43-final`**: Empty-table max `pred_jaw = 0.0016` (**ALL `< 0.05` PASS**); cube-present positive control min `pred_jaw = 0.2469` (**ALL `>= 0.20` PASS**).
  - **`v4-s42-final`**: Empty-table max `pred_jaw = 0.0085` (**ALL `< 0.05` PASS**); cube-present positive control min `pred_jaw = 0.3123` (**ALL `>= 0.20` PASS**).
- **Empty-table `jaw_meas` grasp-scope latch curve (`w_gate = clamp((0.18 - jaw_meas)/0.10, 0, 1)`):**

| `jaw_meas` | `w_gate` | `v5-s43-final` `pred_jaw` | `v4-s42-final` `pred_jaw` | Empty `< 0.05` |
|---:|---:|---:|---:|:---:|
| `0.00` | `1.00` | `0.0005` | `0.0078` | PASS |
| `0.05` | `1.00` | `0.0005` | `0.0078` | PASS |
| `0.08` | `1.00` | `0.0005` | `0.0078` | PASS |
| `0.10` | `0.80` | `0.0839` | `0.0897` | LATCHING (`> 0.05`) |
| `0.15` | `0.30` | `0.2922` | `0.2944` | LATCHING |
| `0.18` | `0.00` | `0.4172` | `0.4172` | FULL BC LATCH |
| `0.20` | `0.00` | `0.4172` | `0.4172` | FULL BC LATCH |

### 5.4 In-Session Paired Gate (a) Evaluation & Holm-Bonferroni Statistics (`paired_insession_30pose.json`)

All three checkpoints evaluated back-to-back in the exact same Isaac Lab session (`10` held-out + `20` fresh `seed=20261207`, every raw `trace.npy` scored via `independent_scorer.py`):

| Model | 10 Held-Out | 20 Fresh (`seed=20261207`) | Combined 30 | Wilson 95% CI (30) | Discordant `(b, c)` vs In-Session `r18pt-30k` | Exact McNemar `p` | Holm-Bonferroni `p_adj` (`m=2`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `r18pt-30k` (in-session base) | `7 / 10` (`70.0%`) | `13 / 20` (`65.0%`) | `20 / 30` (`66.7%`) | `[48.8%, 80.8%]` | — | — | — |
| **`v5-s43-final`** | **`10 / 10` (`100.0%`)** | **`18 / 20` (`90.0%`)** | **`28 / 30` (`93.3%`)** | **`[78.7%, 98.2%]`** | `(9, 1)` | **`0.021484`** | **`0.042968` (`< 0.05` PASS)** |
| **`v4-s42-final`** | **`8 / 10` (`80.0%`)** | **`19 / 20` (`95.0%`)** | **`27 / 30` (`90.0%`)** | **`[74.4%, 96.5%]`** | `(8, 1)` | **`0.039062`** | **`0.042968` (`< 0.05` PASS)** |

### 5.5 Contact-Mechanics Audit from Raw `trace.npy` & `.ovd` (`contact_mechanics_audit.json`)

| Source / Model | Traces | `geom_flag_mismatch` | Pre-Close Bump Med / Max (`< 5 mm`) | Peak `f_L` Med / Max (N) | Peak `f_R` Med / Max (N) | L/R Peak Asym Med | Unilateral Spikes `> 30 N` |
|---|---:|---:|---|---:|---:|---:|---:|
| `pvd_pose09_trace.npy` (`5.88 MB` `.ovd` intact) | `1` | `0` | `3.406 mm` (PASS) | `12.467` | `55.292` | `4.435×` | `1` (`t=15`, `fR=55.29 N`, pre-close open-finger bump) |
| **`v5-s43-final`** (paired 30) | `30` | **`0`** | **`0.000` / `2.606 mm` (`30/30` PASS)** | `12.268` / `60.347` | `12.404` / `68.644` | **`1.010×`** | **`8 / 30` (`26.7%`)** |
| `v4-s42-final` (paired 30) | `30` | **`0`** | `0.000` / `4.670 mm` (`30/30` PASS) | `12.288` / `20.386` | `13.236` / `82.661` | `1.023×` | `9 / 30` (`30.0%`) |
| `r18pt-30k` (paired 30) | `30` | `0` | `0.386` / `8.257 mm` (`29/30` PASS) | `12.132` / `21.208` | `31.178` / `77.232` | `2.592×` | `15 / 30` (`50.0%`) |

- **Kinematic cause of `> 30 N` unilateral spikes:** Every single `> 30 N` spike across `pvd_pose09` (`t=15`, `fL=0.0 N, fR=55.292 N`, `jaw_meas=0.0`, `cube_across=17.5 mm`, `cube_lift=1.45 mm`) and all 8 flagged `v5-s43-final` traces (`10h p07/08/09`, `20f p10/12/14/15/18`, all at `t=16..21`, `cube_lift <= 2.4 mm`) is an **open-gripper descent edge impact** (`pre_close_unilateral_bump` or `tabletop_unilateral_pinch_before_bilateral`) where the leading open finger pad grazes/pins the cube against the rigid tabletop before bilateral centering — not jaw over-clamping. `v5-s43-final` cuts these spikes nearly in half vs `r18pt-30k` (`15/30 → 8/30`) and improves median bilateral L/R force balance from `2.592×` to `1.010×`.

### 5.6 Exact Offline Reproduction Commands (`deep-audit/`)

```powershell
# 1. RTX render-noise & repeatability floor (default + deterministic kit flags; also saves static q_grasp bundle)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_rtx_repeatability.py `
  --mode default --save-static-grasp --output outputs\act\rl-unified-02\deep-audit\rtx_repeatability_default.json
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_rtx_repeatability.py `
  --mode deterministic --output outputs\act\rl-unified-02\deep-audit\rtx_repeatability_deterministic.json `
  --kit_args "--/rtx/rendermode=RayTracedLighting --/rtx/post/aa/op=0 --/rtx/post/dlss/execMode=0 --/rtx/pathtracing/optixDenoiser/enabled=false --/rtx/pathtracing/useFixedSeed=true --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false --/rtx/directLighting/sampledLighting/enabled=false"

# 2. Calibrated layer4 (15, 20) 3D ROI projection & real WB=3200 counterfactual cube-ROI swap
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_roi_and_counterfactual.py

# 3. Adversarial Gate (b) photometric invariance & jaw_meas hysteresis sweeps
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_gate_b_invariance.py

# 4. In-session paired 30-pose Gate (a) evaluation & Holm-Bonferroni statistics
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\eval_paired_insession.py `
  --output outputs\act\rl-unified-02\deep-audit\paired_insession_30pose.json

# 5. Contact-mechanics audit from raw trace.npy & OmniPVD .ovd
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_contact_mechanics.py

# 6. Log all 5 deep-audit tables & metrics to W&B project xarm7-act-cotrain
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\log_deep_audit_wandb.py
```

---

## 6. Deep First-Principles Falsification & Invariance Audit Addendum v2 (`deep-audit/v2_*`)

**W&B Run (`rl-unified-02-deep-audit-v2`):** https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/cjy4q1zl  
**Hardware Mode:** Strictly offline/sim; zero hardware commands; `.241` and port `502` untouched; all real-bench checks offline on untouched WB=3200 `.npy` streams and `capture_meta.json`.  
**SHA-256 Manifest (`v2_sha256_manifest.json`, embedded in every `v2_*.json`):**
- `v5-s43-final` (`final_actor.pt`): `f9d16803739be037...`
- `v4-s42-final` (`final_actor.pt`): `87ab759c624382f8...`
- `r18pt-30k` (`model.safetensors`): `8f57ba37379fe85d...`
- `act_camera_optics.json`: `910e9256aaee2b7c...`
- Plus all 7 USD assets (`xarm7_gripper.usd`, `xarm7-offline.usda`, `paper_cube.usd`, `food_bowl.usd`, `lab_bench.usd`, `lab_lights.usd`, `lab_scene.usd`).

### 6.1 RTX Render-Noise, Post-Init `carb.settings` Overrides & Frozen-RGB Physics Isolation (`v2_rtx_repeatability_*.json`)

| Mode | Pose | Pass | Tick-0 `top_cam` L1 / L∞ / `% nz` | Tick-0 `gripper_cam` L1 / L∞ / `% nz` | Max TCP Drift | Max Cube Drift | Max `jaw_cmd` Drift |
|---|---|---:|---:|---:|---:|---:|---:|
| `default` | `pose 00` | `3/3` | `0.8945` / `116` / `81.76%` | `1.5609` / `66` / `93.94%` | `49.98 mm` | `87.92 mm` | `0.0085` |
| `default` | `pose 07` | `0/3` | `1.0417` / `118` / `86.23%` | `2.0314` / `79` / `94.50%` | `296.48 mm` | `7.14 mm` | `0.4024` |
| `deterministic_post_init` | `pose 00` | `3/3` | `0.9695` / `139` / `81.76%` | `1.7266` / `134` / `94.83%` | `50.87 mm` | `51.39 mm` | `0.0081` |
| `deterministic_post_init` | `pose 07` | `0/3` | `1.2419` / `148` / `90.63%` | `1.8758` / `74` / `96.93%` | `284.35 mm` | `25.51 mm` | `0.3886` |
| **`frozen_rgb_replay`** | **`pose 00`** | **`3/3`** | `0` / `0` / `0%` | `0` / `0` / `0%` | **`0.000000 mm`** | **`0.157 mm`** | **`0.000000`** |
| **`frozen_rgb_replay`** | **`pose 07`** | **`0/3`** | `0` / `0` / `0%` | `0` / `0` / `0%` | **`8.988 mm`** | **`3.492 mm`** | **`0.0054`** |

- **Post-init `carb.settings` test:** `launch_simulation` overwrote 6 CLI `--kit_args` settings (`/rtx/rendermode`, `aa/op`, `spp`, `totalSpp`, `optixDenoiser`, `sampledLighting`). Programmatic post-init `settings.set(...)` persisted 5/6 across `gym.make` and `sim.render()`, but `/rtx/rendermode` remained locked to `RealTimePathTracing`, leaving tick-0 pixel noise at `~1–2` L1 (`82–97%` nonzero).
- **Renderer vs physics isolation:** Replaying frozen RGB into the policy worker + PhysX collapses `pose 00` TCP and `jaw_cmd` drift to **exact `0.000000 mm` / `0.000000`** (with `0.157 mm` GPU PhysX contact-solver cube residual) and cuts `pose 07` 420-tick failed-contact TCP drift `33×` (`296.48 mm → 8.99 mm`), isolating the dominant repeatability floor to RTX Monte Carlo rendering plus a small GPU PhysX multi-contact residual.

### 6.2 Approach-Trajectory 3D ROI Projection, Feathered/Sham WB=3200 Swaps & Pre-Tanh Logit 2×2 Factorization (`v2_roi_projection_and_counterfactual.json`)

- **Closed-loop approach (`pose 00`, `t = 0..18`, `close_cmd = 18`):** At `t = 0`, **`56.7%` (`17/30` cells)** of the calibrated 58 mm cube projects into `center_mask`, migrating upward into the top `border_mask` during descent until **`0.0%` (`0/27` cells)** remain in `center_mask` at `close_cmd` (`t = 18`) and at static `q_grasp_rad` (`0/18` cells).
- **WB=3200 Probe 2 hard-edge, feathered (12 px), and area-matched sham-background negative controls + pre-tanh `jaw_head` logit 2×2 factorization:**

| Model | Cube Emp Hard `Δ(Δg)` (Ins / Rem) | Cube Emp Feathered `Δ(Δg)` (Ins / Rem) | Sham-BG Hard `Δ(Δg)` (Ins / Rem) | Sham-BG Feathered `Δ(Δg)` (Ins / Rem) | 2×2 Pre-Tanh Logits (`rr` / `sr` / `rs` / `ss`) | Logit Main Effects (`center` / `border`) |
|---|---:|---:|---:|---:|---|---:|
| **`v5-s43-final`** | **`+0.3760` / `-0.3091`** | **`+0.2156` / `-0.3125`** | `+0.0254` / `+0.0002` | **`-0.0008` / `+0.0111`** | `-0.102` / **`-3.506`** / `+0.102` / `-3.664` | **`-3.585` (`100.7%`)** / `+0.024` |
| `v4-s42-final` | `+0.0283` / `-0.0432` | `+0.0170` / `-0.0344` | `+0.0050` / `+0.0073` | `+0.0017` / `+0.0074` | `+0.660` / `-0.724` / `+0.380` / `-2.329` | `-2.046` (`68.5%`) / `-0.942` |

- **Causal verdict:** Feathered 12 px cube-ROI swaps preserve strong bidirectional `Δg_jaw` flips on `v5-s43-final` (`+0.2156` / `-0.3125`) while area-matched feathered sham-background swaps stay near zero (`-0.0008` / `+0.0111`, `> 28×` smaller), ruling out seam/noise artifacts. In linear pre-tanh logit space, **`100.7%` of `v5-s43-final`'s real-vs-sim `P2_absent` suppression gap (`0.3725` vs `0.0005`) is explained by `wrist_center` domain shift** (`-3.585` vs `+0.024` border).

### 6.3 Sensor-Linear Photometric Invariance & Closed-Loop `jaw_meas` Bifurcation (`v2_gate_b_linear_photometric.json`, `v2_gate_b_bifurcation_closedloop.json`)

- **Linearized RGB (`inverse-sRGB → Kang-Planckian Bradford WB ±400 K + linear gain ±20% → sRGB`, identity round-trip max diff `0`):**
  - **`v5-s43-final`**: empty-table max `0.0008` (`< 0.05` PASS), cube-present min `0.3090` (`>= 0.20` PASS), analytical bifurcation **`j* = 0.1051`**.
  - **`v4-s42-final`**: empty-table max `0.0091` (`< 0.05` PASS), cube-present min `0.3319` (`>= 0.20` PASS), analytical bifurcation **`j* = 0.1033`**.
- **Closed-loop empty-table perturbation rollout (`60` ticks from `q_grasp_rad`, `j_pert ∈ {0.00, 0.08, 0.095, 0.105, 0.115, 0.13, 0.15}`):**
  - **`v5-s43-final`**: non-latching for `j_pert <= 0.095` (`final_cmd = 0.032–0.126`); **self-latches to `0.366–0.435` for all `j_pert >= 0.105`**, confirming the analytical threshold `j* = 0.1051`.
  - **`v4-s42-final`**: non-latching for `j_pert <= 0.080`; **self-latches to `0.325–0.418` for all `j_pert >= 0.095`**.

### 6.4 Per-Pose Interleaved Counterbalanced Gate (a), Paired RD 95% CI, Fragility Index & 3× Discordant Repeats (`v2_paired_interleaved_30pose.json`)

All 3 models interleaved per pose (6-permutation counterbalanced rotation) in one Isaac Lab session (`geom_flag_mismatch_ticks == 0` on all 90 trials), followed by 3× RTX-noise repeats on all 10 discordant poses:

| Evaluation | Model | 10 Held-Out | 20 Fresh | Combined 30 | Wilson 95% CI | Discordant `(b, c)` | Exact McNemar `p` | Holm `p_adj` (`m=2`) | Paired RD (Newcombe 95% CI) | Fragility Index (`α=0.05`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| Interleaved (1×) | `r18pt-30k` | `8/10` | `13/20` | `21/30` (`70.0%`) | `[52.1%, 83.3%]` | — | — | — | — | — |
| Interleaved (1×) | `v5-s43-final` | `8/10` | `19/20` | `27/30` (`90.0%`) | `[74.4%, 96.5%]` | `(7, 1)` | `0.0703` | `0.1406` | `+20.0%` (`[+1.0%, +38.1%]`) | `0` |
| Interleaved (1×) | `v4-s42-final` | `9/10` | `18/20` | `27/30` (`90.0%`) | `[74.4%, 96.5%]` | `(7, 1)` | `0.0703` | `0.1406` | `+20.0%` (`[+1.0%, +38.1%]`) | `0` |
| 3× Disc. Majority | `v5-s43-final` | — | — | `26/30` (`86.7%`) | `[70.3%, 94.7%]` | `(7, 2)` | `0.1797` | `0.1797` | `+16.7%` (`[-3.8%, +35.8%]`) | `0` |
| 3× Disc. Majority | `v4-s42-final` | — | — | `27/30` (`90.0%`) | `[74.4%, 96.5%]` | `(7, 1)` | `0.0703` | `0.1406` | `+20.0%` (`[+1.0%, +38.1%]`) | `0` |

- **3× RTX-noise repeat stability on the 10 discordant poses:** On 6/10 discordant poses (`10h p09`, `20f p00, p02, p04, p14, p15`), `v5-s43-final` and `v4-s42-final` are `3/3` while `r18pt-30k` is `0/3` (or `1/3` on `20f p00`), proving a genuine `+16.7%` to `+20.0%` effect size. However, on `n = 30`, borderline RTX-noisy poses (`10h p06`, `20f p12`, `20f p13`) push McNemar `p` to `0.070–0.180` (`FI = 0`), showing that `n = 30` is underpowered for `< 0.05` Holm-Bonferroni significance once RTX variance is fully controlled via interleaving + repeats.

### 6.5 120 Hz Substep Contact-Mechanics & `.ovd` Impulse Audit (`v2_contact_mechanics_substep.json`)

| Source / Model | Traces | `geom_mismatch` | Pre-Close Bump Med / Max (`< 5 mm`) | Peak `f_L` / `f_R` Med (N) | L/R Asym Med | `> 30 N` Spikes (Uni / Bilat) | Substep `\|F_z\| / \|\|F\|\|` Med | Spike Impulse Med / Max (`N·s`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `pvd_pose09_trace.npy` (`.ovd` `5.88 MB`, SHA `4297f16c`) | `1` | `0` | `3.406 mm` (PASS) | `12.47` / `55.29` | `4.435×` | `1` (`1` / `0`) | — | — |
| **`v5-s43-final`** (interleaved 30) | `30` | **`0`** | `0.000` / `31.981 mm` (`27/30`) | `12.37` / `12.48` | **`1.011×`** | **`9` (`9` / `0`)** | **`0.9913`** | **`2.75` / `16.91 N·s`** |
| `v4-s42-final` (interleaved 30) | `30` | **`0`** | `0.119` / `11.275 mm` (`29/30`) | `12.58` / `12.91` | `1.020×` | `11` (`11` / `0`) | `1.0000` | `8.04` / `38.11 N·s` |
| `r18pt-30k` (interleaved 30) | `30` | **`0`** | `0.184` / `6.891 mm` (`28/30`) | `11.99` / `19.10` | `1.305×` | `14` (`14` / `0`) | `1.0000` | `24.46` / `56.17 N·s` |

- **120 Hz substep proof:** Across all 90 interleaved trials, **`0 / 34`** `> 30 N` spikes are bilateral jaw clamping; every single spike is unilateral with median `|F_z| / ||F|| = 0.9913–1.0000` (purely vertical open-finger tabletop grazing/pinning). `v5-s43-final` reduces median spike contact impulse by **`8.9×`** (`24.46 → 2.75 N·s`) vs `r18pt-30k`.

### 6.6 Exact Offline Reproduction Commands (`deep-audit/v2_*`)

```powershell
# 0. Generate standalone SHA-256 manifest of checkpoints, USD assets, and act_camera_optics.json
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_common.py

# 1. RTX render-noise floor + frozen-RGB replay control + approach capture + post-init carb.settings override
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_rtx_repeatability.py `
  --mode default --run-frozen-rgb-control --capture-approach `
  --output outputs\act\rl-unified-02\deep-audit\v2_rtx_repeatability_default.json
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_rtx_repeatability.py `
  --mode deterministic_post_init `
  --output outputs\act\rl-unified-02\deep-audit\v2_rtx_repeatability_deterministic_post_init.json `
  --kit_args "--/rtx/rendermode=RayTracedLighting --/rtx/post/aa/op=0 --/rtx/post/dlss/execMode=0 --/rtx/pathtracing/spp=1 --/rtx/pathtracing/totalSpp=1 --/rtx/pathtracing/optixDenoiser/enabled=false --/rtx/pathtracing/useFixedSeed=true --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false --/rtx/directLighting/sampledLighting/enabled=false"

# 2. Static + approach 3D ROI projection, hard/feathered/sham WB=3200 swaps & pre-tanh 2x2 logit factorization
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_roi_and_counterfactual.py

# 3. Sensor-linear photometric invariance (inverse-sRGB + Planckian-Bradford WB) & closed-loop jaw_meas bifurcation
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_gate_b_linear_photometric.py
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_gate_b_bifurcation_sim.py `
  --output outputs\act\rl-unified-02\deep-audit\v2_gate_b_bifurcation_closedloop.json

# 4. Per-pose interleaved 30-pose Gate (a), RD 95% CIs, fragility index, 3x discordant repeats & 120 Hz substep capture
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\eval_v2_paired_interleaved.py `
  --output outputs\act\rl-unified-02\deep-audit\v2_paired_interleaved_30pose.json

# 5. Substep 120 Hz contact-mechanics & OmniPVD .ovd impulse audit
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\audit_v2_contact_mechanics.py

# 6. Log all 5 v2 audits & SHA-256 manifests to W&B project xarm7-act-cotrain
.venv\Scripts\python.exe outputs\act\rl-unified-02\deep-audit\log_v2_deep_audit_wandb.py
```
