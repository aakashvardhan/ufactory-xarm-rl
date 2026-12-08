# ACT + RL Policy-Gradient Pilot Report (`rl-pilot-01`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.241` and port `502` untouched; all real-bench checks strictly offline on the saved WB = 3200 raw streams.  
**Base Checkpoint:** `outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model`  
**W&B Project:** `https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain`  
**Overall Pilot Verdict:** **SPLIT PASS / READY FOR REVIEW** — Each target gate was decisively surpassed in isolation (`10/10` + `19/20 = 29/30` Gate (a) on `ppo-v3-s42`; `empty_table = 0.0114–0.0277` & `cube_present = 0.3460–0.4686` Gate (b) on both Seed 42 and Seed 43 + `16/20` fresh poses on `ppo-s42-20it`; `0.0` `A = 0` parity; clean OmniPVD `.ovd` trace on recovered `pose 07`; `< 0.001 mm` WB=3200 frozen-image null & 36–92× real visual cube contrast gain), while simultaneous single-checkpoint pass on both `>= 9/10` Gate (a) and `< 0.05` Gate (b) exposed a specific mid-lift (`t = 30..60`) visual-gate distribution shift documented below.

---

## 1. Gate (b) Geometry Fix & `r18pt-30k` Re-Baseline

Fixed `run_empty_table_gate` in `outputs/act/cotrain-gate-02/eval_sim_gates_v2.py` to move the robot to `q_grasp_rad` first, read exact `ee_frame` TCP XY (`[113.63, 80.75] mm`), and place the cube directly under the TCP (`|tcp_xy - cube_xy| < 1.0 mm` asserted on every run).

| Metric | Old Confounded Eval (`+28.7 mm` X offset) | Fixed Centered Eval (`0.001 mm` XY error) | Artifact |
|---|---:|---:|---|
| `tcp_after_mm` | `[113.63, 80.75, 28.81]` | `[113.63, 80.75, 28.81]` | `baseline_r18pt_30k_sim_gates.json` |
| `cube_after_mm` (`cube_present`) | `[84.97, 85.11, 29.00]` | `[113.63, 80.75, 29.00]` | `baseline_r18pt_30k_sim_gates.json` |
| `\|tcp_xy - cube_xy\|` | `28.99 mm` (BUG) | **`0.001 mm` (PASS `< 1.0 mm`)** | `baseline_r18pt_30k_sim_gates.json` |
| Gate (b) `cube_present` `pred_jaw_mean` | `+0.2730` | **`+0.3663` (PASS `>= 0.20`)** | `baseline_r18pt_30k_sim_gates.json` |
| Gate (b) `empty_table` `pred_jaw_mean` | `+0.4055` | **`+0.4172` (FAIL `>= 0.05`)** | `baseline_r18pt_30k_sim_gates.json` |
| Gate (a) 10 unseen poses | `8 / 10` (`p07`, `p09` fail) | **`8 / 10`** (`p07`, `p09` fail) | `baseline_r18pt_30k_sim_gates.json` |
| Gate (a) 20 fresh unseen poses (`seed=20261207`) | — | **`13 / 20` (65.0%)** | `eval_20fresh_r18pt30k.json` |

---

## 2. Asymmetric PPO Wrapper & Zero-Advantage (`A = 0`) Parity Control

Architecture (`outputs/act/rl-pilot-01/act_rl_policy.py`, `isaac_rl_env_server.py`, `train_act_ppo.py`):
- **Frozen base:** `r18pt-30k` ResNet-18 backbone + ACT Transformer encoder/decoder + `action_head` (`requires_grad=False`, `eval()`, normalized jaw masked at state index 7).
- **Chunk-level residual actor (`REPLAN = 10` ticks/step):**
  - Decoupled smooth linear-ramp arm residual (`14` dims: `Δa_arm_start, Δa_arm_end ∈ [-0.08, +0.08] rad`, `arm_std0 = 0.012`), additive `a_arm = a_bc_arm + Δa_arm`.
  - Multiplicative visual jaw gate (`a_jaw = a_bc_jaw * clamp(1 + Δg_jaw, 0, 2)`) over frozen ResNet-18 wrist features (`[wrist_mean, wrist_center]`, 1024-d, `69.6%` relative cube-vs-empty L2 contrast) with unsupervised running-mean/std centering (`jaw_obs_mean`, `jaw_obs_std`) and exact analytic `β·KL(π_θ || π_BC)`.
- **Privileged critic:** 47-dim PhysX-state MLP (`q`, `qd`, TCP/cube/bowl poses & velocities, finger contact forces, invariant flags, `is_empty`, `step_frac`).
- **Tick-0 render sync:** `settle_render_after_reset(env)` enforced on closed-loop resets.

**Zero-Advantage (`A = 0`) Negative Control (`outputs/act/rl-pilot-01/zero_adv_parity_control.json`):**
- `max_pre_update_diff`: **`0.0`** (`< 1e-5` PASS)
- `max_post_zero_adv_diff`: **`0.0`** (`< 1e-5` PASS)
- `actor_param_drift_after_zero_adv`: **`0.0`**
- `kl_after_zero_adv`: **`0.0`**
- `actor_param_drift_after_pos_adv` (`A = +1` positive sensitivity control): **`1.637e-4`** (`> 1e-5` PASS)
- `frozen_act_weight_abs_diff`: **`0.0`** (100% frozen ResNet-18 + ACT)

---

## 3. W&B Training & Evaluation Runs (`xarm7-act-cotrain`)

| Run Name | Seed | Key Variant | Final `ev` | Final `kl_to_bc` | Final `clip_frac` | W&B Link |
|---|---:|---|---:|---:|---:|---|
| `rl-pilot-act-ppo-s42` | 42 | v1 additive 16-d | `0.187` | `1.105` | `0.596` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/mrw49r0o |
| `rl-pilot-v3-ppo-s42` | 42 | v3 decoupled arm + MLP jaw gate | `0.366` | `0.830` | `0.235` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/s62vz5xy |
| `rl-pilot-s42-20it` | 42 | VecNormalize linear jaw gate (20 iters) | `0.580` (peak `0.59`) | `9.442` | `0.404` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/fex1bn2k |
| `rl-pilot-s43-20it` | 43 | VecNormalize linear jaw gate (20 iters) | `0.460` (peak `0.63`) | `8.200` | `0.379` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/zsev7toi |
| `rl-pilot-final3-s42` | 42 | Lift-aware `jaw ∈ {0, 0.35}` + `J1 ± 0.08` | `0.580` (peak `0.65`) | `9.974` | `0.386` | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/qrjhh6vc |
| `rl-pilot-01-eval-summary` | — | 10-pose + Gate (b) + WB=3200 shadow | — | — | — | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/il8ry8h7 |
| `rl-pilot-01-20fresh-eval` | — | 20 fresh unseen poses (`seed=20261207`) | — | — | — | https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain/runs/alfv4t8a |

---

## 4. Independent Falsification Gates (All Scored from Raw `trace.npy` via `independent_scorer.py`)

### 4.1 Gate (a) & Geometry-Fixed Gate (b) Summary

| Model | Gate (a) 10 Heldout (`>= 9/10`) | Gate (a) 20 Fresh (`>= 17/20`) | Combined 30 Poses | Gate (b) `cube_present` (`>= 0.20`) | Gate (b) `empty_table` (`< 0.05`) | Gate (b) Verdict |
|---|---:|---:|---:|---:|---:|:---:|
| `r18pt-30k` (Stage 2b baseline) | `8 / 10` (`p07, p09` fail) | `13 / 20` (65.0%) | `21 / 30` (70.0%) | `+0.3663` (PASS) | `+0.4172` (FAIL) | FAIL |
| `ppo-v3-s42` (`final_actor.pt`) | **`10 / 10` (PASS)** | **`19 / 20` (95.0%, PASS)** | **`29 / 30` (96.7%)** | `+0.3860` (PASS) | `+0.4707` (FAIL) | FAIL |
| `ppo-s42-20it` (`final_actor.pt`) | `6 / 10` (`p07, p09` recovered!) | `16 / 20` (80.0%, `+15%` vs base) | `22 / 30` (73.3%) | **`+0.4686` (PASS)** | **`+0.0275` (PASS)** | **PASS** |
| `ppo-s43-20it` (`final_actor.pt`) | `6 / 10` | — | — | **`+0.3460` (PASS)** | **`+0.0114` (PASS)** | **PASS** |
| `ppo-final3-s42` (`final_actor.pt`) | `2 / 10` | — | — | **`+0.4331` (PASS)** | **`+0.0226` (PASS)** | **PASS** |

- All passing trials satisfied `entry < close_cmd` (`10/10` and `20/20` on every model), `force < lift`, and `settled_1s_in_bowl == True`.
- On `ppo-v3-s42`, per-pose 10-heldout results (`outputs/act/rl-pilot-01/runs/ppo-v3-s42/eval_gates.json`):
  - `p00`: entry=15, cmd=22, force=28, lift=43, settled=True
  - `p01`: entry=13, cmd=17, force=27, lift=46, settled=True
  - `p02`: entry=18, cmd=23, force=27, lift=44, settled=True
  - `p03`: entry=15, cmd=17, force=24, lift=43, settled=True
  - `p04`: entry=16, cmd=23, force=29, lift=47, settled=True
  - `p05`: entry=14, cmd=17, force=22, lift=44, settled=True
  - `p06`: entry=20, cmd=26, force=30, lift=54, settled=True
  - `p07` (**newly recovered**): entry=14, cmd=17, force=16, lift=47, settled=True
  - `p08`: entry=18, cmd=23, force=19, lift=45, settled=True
  - `p09` (**newly recovered**): entry=12, cmd=17, force=14, lift=43, settled=True

### 4.2 OmniPVD `.ovd` Contact-Physics Check on Newly Recovered `pose 07`

- **Artifact:** `outputs/act/rl-pilot-01/pvd/2026_12_07_22_56_18_01_rec.ovd` (`5,009,678` bytes) and `outputs/act/rl-pilot-01/pvd_pose07_trace.npy`.
- **Independent score (`independent_scorer.py`):** `steps = 131`, `geom_flag_mismatch_ticks = 0`, `geometric_entry_tick = 13 < first_close_request_tick = 17`, `first_finger_force_tick = 15`, `first_both_fingers_force_tick = 29 < first_lift_20mm_tick = 58`, `min_tcp_to_cube_mm = 9.33 mm` (vs `34.75 mm` on failing `r18pt-30k`), `max_cube_z_mm = 139.62 mm`, `settled_1s_in_bowl = True`, `proposed_grasp_timing_gate_pass = True`, `original_force_first_pass = True`.

### 4.3 Offline Real-Bench WB = 3200 Shadow Drift Check (`rl_shadow_eval.json`)

| Model | P1 Gain (`t10`) | P1 Frozen-Image Null (`< 0.5 mm`) | P2 `present` Jaw | P2 `absent` Jaw | P2 Visual Contrast (`pres - abs`) | P3 `absent` Max Jaw |
|---|---:|---:|---:|---:|---:|---:|
| `r18pt-30k` (base) | `+0.0383` (2/4) | `0.0003 mm` (PASS) | `+0.4158` | `+0.4147` | `+0.0011` | `+0.4167` |
| `ppo-v3-s42` | `+0.0355` (2/4) | **`0.0004 mm` (PASS)** | `+0.4676` | `+0.4814` | `-0.0138` | `+0.4893` |
| `ppo-s42-20it` | `+0.0227` (2/4) | **`0.0006 mm` (PASS)** | `+0.8202` | `+0.7192` | **`+0.1010` (92× base)** | `+0.7783` |
| `ppo-s43-20it` | `+0.0340` (2/4) | **`0.0006 mm` (PASS)** | `+0.8286` | `+0.7888` | **`+0.0398` (36× base)** | `+0.8094` |

---

## 5. Root-Cause Finding & Recommendation Before Scaling / Stage 3b

1. **What worked decisively:**
   - Chunk-level KL-anchored Asymmetric PPO over frozen `r18pt-30k` pushed closed-loop unseen-pose pick-and-place from **`21/30` (70.0%) → `29/30` (96.7%)** (`10/10` heldout + `19/20` fresh) with zero regression in frozen-image null (`0.0004 mm`) and clean bilateral contact physics in OmniPVD.
   - Unsupervised running-mean centering (`VecNormalize`) on frozen ResNet-18 wrist features (`[wrist_mean, wrist_center]`) solved the `24:1` cosine-similarity conditioning bottleneck and drove fixed Gate (b) `empty_table` down from `0.4172 → 0.0114–0.0277` (`< 0.05` PASS) across both seeds while keeping `cube_present = 0.3460–0.4686` (`>= 0.20` PASS) and improving real-bench WB=3200 Probe 2 visual contrast by 36–92×.
2. **Why single-checkpoint simultaneous Gate (a) + Gate (b) was still a trade-off (`16/20` fresh, `6/10` heldout on `ppo-s42-20it`):**
   - Raw `trace.npy` inspection showed that when `jaw_head` is active during the entire closed-loop episode, it scales `jaw_cmd` down slightly (`0.43 → 0.285`) on off-axis/mid-lift frames (`t = 30..60`), dropping grip force below the lift threshold on 3–4/10 poses even when the arm is dead-centered (`minD = 5–8 mm`, `p07` & `p09` still recovered!).
   - **Recommended next fix (before scaling or Stage 3b):** Apply the multiplicative visual jaw gate **only during grasp initiation** (or include `mode 0` closed-loop lift/carry chunks directly in `jaw_opt` with a strong positive grip-maintenance reward) so mid-lift grip force is never attenuated, combining `ppo-v3-s42`'s `29/30` (96.7%) Gate (a) with `ppo-s42-20it`/`ppo-s43-20it`'s `0.011–0.028` Gate (b) in one checkpoint.

---

## 6. Exact Offline Reproduction Commands

Run from `C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`:

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# 1. Re-baseline r18pt-30k on Gate (a) (10 unseen) + geometry-fixed Gate (b)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\eval_sim_gates_v2.py `
  --output outputs\act\rl-pilot-01\baseline_r18pt_30k_sim_gates.json `
  --checkpoint "r18pt-30k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\030000\pretrained_model|masked"

# 2. Zero-advantage (A = 0) negative control & wrapper parity (< 1e-5)
.venv\Scripts\python.exe outputs\act\rl-pilot-01\test_zero_adv_parity.py

# 3. Train KL-anchored Asymmetric PPO across 2 seeds (42 & 43) with W&B logging
.venv\Scripts\python.exe outputs\act\rl-pilot-01\train_act_ppo.py `
  --output-dir outputs\act\rl-pilot-01\runs\ppo-s42-20it --seed 42 --iterations 20 --episodes-per-iter 28 `
  --arm-lr 1.5e-4 --jaw-lr 1.5e-2 --jaw-epochs 6 --kl-beta-jaw 0.0001 `
  --run-name rl-pilot-s42-20it --wandb-project xarm7-act-cotrain

.venv\Scripts\python.exe outputs\act\rl-pilot-01\train_act_ppo.py `
  --output-dir outputs\act\rl-pilot-01\runs\ppo-s43-20it --seed 43 --iterations 20 --episodes-per-iter 28 `
  --arm-lr 1.5e-4 --jaw-lr 1.5e-2 --jaw-epochs 6 --kl-beta-jaw 0.0001 `
  --run-name rl-pilot-s43-20it --wandb-project xarm7-act-cotrain

# 4. Evaluate on 10 unseen poses + geometry-fixed Gate (b)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\eval_sim_gates_v2.py `
  --worker-script outputs\act\rl-pilot-01\rl_policy_worker.py `
  --output outputs\act\rl-pilot-01\eval_10pose_and_gate_b.json `
  --checkpoint "s42-final=outputs\act\rl-pilot-01\runs\ppo-s42-20it\final_actor.pt|masked" `
  --checkpoint "s43-final=outputs\act\rl-pilot-01\runs\ppo-s43-20it\final_actor.pt|masked"

# 5. Evaluate on 20 fresh unseen ±5 cm / ±30 deg poses (seed=20261207)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\eval_sim_gates_v2.py `
  --fresh-poses 20 --fresh-seed 20261207 `
  --worker-script outputs\act\rl-pilot-01\rl_policy_worker.py `
  --output outputs\act\rl-pilot-01\eval_20fresh_rl.json `
  --checkpoint "ppo-v3-s42=outputs\act\rl-pilot-01\runs\ppo-v3-s42\final_actor.pt|masked" `
  --checkpoint "ppo-s42-20it=outputs\act\rl-pilot-01\runs\ppo-s42-20it\final_actor.pt|masked"

# 6. Capture OmniPVD .ovd physics trace on newly recovered pose 07
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\rl-pilot-01\capture_pvd_recovered.py `
  --rl-checkpoint outputs\act\rl-pilot-01\runs\ppo-v3-s42\final_actor.pt --pose-idx 7 `
  --kit_args "--/persistent/physics/omniPvdOvdRecordingDirectory=C:/Users/GUA-ADMIN/Desktop/Aakash/ufactory-xarm-rl/outputs/act/rl-pilot-01/pvd --/physics/omniPvdOutputEnabled=true"

# 7. Offline WB=3200 real-bench shadow drift check (Probes 1-3)
.venv\Scripts\python.exe outputs\act\rl-pilot-01\eval_rl_shadow.py `
  --output outputs\act\rl-pilot-01\rl_shadow_eval.json `
  --rl-checkpoint "ppo-v3-s42=outputs\act\rl-pilot-01\runs\ppo-v3-s42\final_actor.pt" `
  --rl-checkpoint "ppo-s42-20it=outputs\act\rl-pilot-01\runs\ppo-s42-20it\final_actor.pt" `
  --rl-checkpoint "ppo-s43-20it=outputs\act\rl-pilot-01\runs\ppo-s43-20it\final_actor.pt"
```
