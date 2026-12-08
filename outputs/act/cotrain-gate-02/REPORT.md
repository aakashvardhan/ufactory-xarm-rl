# Stage 2b Visual-Localization & Recipe-Fix Gate Report (`cotrain-gate-02`)

**Hardware Mode:** Strictly offline/sim. Zero hardware commands; `192.168.1.241` and port `502` untouched.
**W&B Project:** `aakashvardhan-madabhushi-san-jose-state-university/xarm7-act-cotrain`
**Stage 2b Decision:** **PARTIAL PASS — Gate (a) PASSED (`8/10`), Gate (b) FAILED (and `neg10` broke Gate (a)); Stage 3b HELD per conditional gate.**

---

## 1. Isaac Lab Render-Sync & OmniPVD Physics Sanity Check

Artifact: `outputs/act/cotrain-gate-02/render_sync_diag.json`, `outputs/act/cotrain-gate-02/kit_diag.log`, `outputs/act/cotrain-gate-02/tick0_dumps/*.png`

### 1.1 Tick-0 RGB Render Parity (`pose 01: +3.5 cm X` vs `pose 02: -3.5 cm X`, `ΔX = -70.0 mm`)
| Reset Mode | Camera | Exact Pinhole Shift (`p01→p02`, px) | Measured Cube-ROI Shift (diff centroid, px) | Error (px) | `frac_pixels_diff > 5` | Verdict |
|---|---|---:|---:|---:|---:|:---:|
| `eval_sim_gates_as_is` (3× `sim.render()`, no physics step) | `top_cam` | `(+29.45, -44.91)` | Noise only (`max_diff=39.7`, NCC `0,0`) | **53.70** | `0.00155` | **STALE (BUG)** |
| `eval_sim_gates_as_is` (3× `sim.render()`, no physics step) | `gripper_cam` | `uv1=(-681, 3780)` (stale wrist pose!) | `None` (`max_diff=4.33`, NCC `0,0`) | **821.14** | `0.00000` | **STALE (BUG)** |
| `with_settle_step` (`settle_render_after_reset(env)`) | `top_cam` | `(+29.38, -44.80)` | **`(+30.55, -44.61)`** | **1.19** | `0.02217` | **PASS** |
| `with_settle_step` (`settle_render_after_reset(env)`) | `gripper_cam` | `(+16.03, +153.07)` (top-cropped at `v=39.5`) | `(+6.27, +83.58)` | — | `0.21213` | **PASS** |

- **Root cause confirmed in Kit log (`kit_diag.log` line 197):**
  `[Warning] [rtx.hydra] RenderDelegate : Warning /rtx/hydra/readTransformsFromFabricInRenderDelegate and geometry streaming are enabled together...` — calling `sim.render()` after `write_root_pose_to_sim_index()` without a held physics step (`settle_render_after_reset`) leaves Fabric→RTX transforms stale at tick 0. Fixed in `eval_sim_gates_v2.py`.
- **Kit log errors:** **0 `[Error]` lines.**
- **OmniPVD `.ovd` trace captured:** `outputs/act/cotrain-gate-02/pvd/2026_12_06_21_53_15_01_rec.ovd` (`19,077,623` bytes) covering `sim-mask-jaw-s42-raw` on `pose01_succeed` (`121` steps, `peak_force=16.69 N`, `settled=True`) and `pose02_fail` (`420` steps, `peak_force=0.0 N`, `min_tcp_to_cube=51.04 mm`, `settled=False`).

---

## 2. Sim Recipe Fix on Existing 63 Lossless Episodes

- **Tail trimming (`settled_prefix_stop`):** `15,183` raw frames (`66.2%` idle retreat) → **`6,390` exportable frames** (`ds-sim-trimmed`, `63` eps, median `100` frames/ep).
- **Training (`stage2b-sim-mj-r18pt-30k` in W&B):** `mask-jaw` at state index 7, locally cached `ResNet18_Weights.IMAGENET1K_V1`, `use_imagenet_stats=true`, `use_amp=true`, `batch_size=8`, `30,000` steps (`37.56` epochs, final `loss=0.048`, `l1_loss=0.043`, `kld_loss=0.000`).

### 2.1 Held-Out Visual-Feature Probe (97 Truly Unseen Sim Frames across 13 Unseen Episodes)
Artifact: `outputs/act/cotrain-gate-02/visual_probe_results.json` (spatial soft-argmax `(u,v)` + channel mean from ResNet-18 `feature_map`, episode-grouped CV ridge regression).

| Checkpoint | `top_cam` XY RMSE (mm) | `gripper_cam` XY RMSE (mm) | `both_cams` XY RMSE (mm) | `both_cams` R² | Shuffled Neg Ctrl (mm) |
|---|---:|---:|---:|---:|---:|
| `scratch-5k` (failed baseline) | `21.62` | `18.54` | `16.56` | `0.8969` | `62.86` |
| `r18pt-10k` | **`15.24`** | `19.54` | **`14.29`** | **`0.9232`** | `60.27` |
| `r18pt-20k` | `15.90` | `18.78` | `14.99` | `0.9155` | `60.88` |
| `r18pt-30k` | `15.76` | `19.19` | `15.57` | `0.9089` | `60.49` |

### 2.2 Independent Isaac Lab Gates (`eval_sim_gates_v2.py` + `independent_scorer.py`)
Artifacts: `outputs/act/cotrain-gate-02/stage2b_sim_gates.json`, `outputs/act/cotrain-gate-02/stage2b_neg10_sim_gates.json`, `outputs/act/cotrain-gate-02/gate_b_geom_diag.json`.

| Model | Gate (a) `entry < close_cmd` | Gate (a) `force < lift` | Gate (a) `settled_1s_in_bowl` | Gate (a) Full Pass (`>= 8/10`) | Gate (b) `cube_present` (`>= 0.20`) | Gate (b) `empty_table` (`< 0.05`) | Overall |
|---|---:|---:|---:|:---:|---:|---:|:---:|
| `scratch-5k` (Stage 2 ref) | `0 / 10` | `2 / 10` | `2 / 10` | `0 / 10` (FAIL) | `+0.4203` | `+0.4406` | FAIL |
| `r18pt-10k` (63 ep trimmed) | **`10 / 10`** | **`8 / 10`** | **`8 / 10`** | **`8 / 10` (PASS)** | `+0.2772` (PASS) | `+0.4098` (FAIL) | PARTIAL |
| `r18pt-20k` (63 ep trimmed) | `10 / 10` | `5 / 10` | `5 / 10` | `5 / 10` (FAIL) | `+0.2819` (PASS) | `+0.3980` (FAIL) | FAIL |
| `r18pt-30k` (63 ep trimmed) | **`10 / 10`** | **`8 / 10`** | **`8 / 10`** | **`8 / 10` (PASS)** | `+0.2730` (PASS) | `+0.4055` (FAIL) | PARTIAL |
| `r18pt-neg10-10k` (63+10 neg) | `8 / 10` | `2 / 10` | `2 / 10` | `1 / 10` (FAIL) | `-0.0268` (FAIL) | **`+0.0122` (PASS)** | FAIL |
| `r18pt-neg10-20k` (63+10 neg) | `7 / 10` | `1 / 10` | `1 / 10` | `1 / 10` (FAIL) | `+0.0097` (FAIL) | `+0.1906` (FAIL) | FAIL |

### 2.3 Root-Cause Findings on Gate (b) & `neg10`
1. **Gate (b) geometry confound (`gate_b_geom_diag.json`):** The real `p2_cube_absent` grasp joint angles place the sim TCP at `[113.63, 80.75, 28.81] mm` while the default sim cube sits at `[84.97, 85.11, 29.00] mm` (**`tcp_minus_cube = [+28.66, -4.36, -0.19] mm`**, i.e., 28.7 mm off-center in X). That explains why `cube_present` produced lower jaw (`+0.273`) than `empty_table` (`+0.406`) even on the 63-ep run.
2. **Why `neg10` degraded Gate (a):** `sim-neg-empty-10` included 5 `descend_open_hold` episodes that started from `q_hover` and descended to `q_grasp` without closing (12% of frames), causing ACT's action chunk to average closing with staying open and delaying grasp closure by 5–7 ticks.

---

## 3. Conditional Stage 3b Gate
**HELD / NOT RUN**, because Stage 2b did not yet pass Gate (a) and Gate (b) simultaneously.

---

## 4. Exact Offline Reproduction Commands

Run from `C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`:

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# 1. Tick-0 render-sync parity & OmniPVD .ovd capture
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\diag_render_sync_and_pvd.py `
  --kit_args "--/persistent/physics/omniPvdOvdRecordingDirectory=C:/Users/GUA-ADMIN/Desktop/Aakash/ufactory-xarm-rl/outputs/act/cotrain-gate-02/pvd --/physics/omniPvdOutputEnabled=true"

# 2. Export tail-trimmed 63-episode sim dataset (settled_prefix_stop)
.venv\Scripts\python.exe outputs\act\cotrain-gate-02\export_trimmed_dataset.py `
  outputs\act\cotrain-gate-02\ds-sim-trimmed `
  --sim-glob-root outputs\act\cotrain-gate-01\sim-pilot-70 `
  --repo-id local/xarm7-stage2b-sim-trimmed

# 3. Train pretrained ResNet-18 ACT (mask-jaw, 30k steps, checkpoints at 10k/20k/30k, W&B)
.venv\Scripts\python.exe outputs\act\cotrain-gate-02\train_stage2b.py `
  --dataset outputs\act\cotrain-gate-02\ds-sim-trimmed `
  --output outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb `
  --variant mask-jaw --pretrained-weights ResNet18_Weights.IMAGENET1K_V1 `
  --use-imagenet-stats true --raw-frames --ram-cache --use-amp true `
  --steps 30000 --save-freq 10000 --batch-size 8 --seed 42 `
  --wandb-enable --wandb-project xarm7-act-cotrain --job-name stage2b-sim-mj-r18pt-30k

# 4. Held-out visual-feature cube-XY probe (scratch-5k vs r18pt-10k/20k/30k)
.venv\Scripts\python.exe outputs\act\cotrain-gate-02\probe_visual_features.py `
  --output outputs\act\cotrain-gate-02\visual_probe_results.json `
  --checkpoint "scratch-5k=outputs\act\cotrain-gate-01\fits\sim-mask-jaw-s42-raw\checkpoints\005000\pretrained_model" `
  --checkpoint "r18pt-10k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\010000\pretrained_model" `
  --checkpoint "r18pt-20k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\020000\pretrained_model" `
  --checkpoint "r18pt-30k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\030000\pretrained_model"

# 5. Independent Isaac Lab Gates (a) & (b) with tick-0 render-sync fix
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\eval_sim_gates_v2.py `
  --output outputs\act\cotrain-gate-02\stage2b_sim_gates.json `
  --checkpoint "r18pt-10k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\010000\pretrained_model|masked" `
  --checkpoint "r18pt-20k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\020000\pretrained_model|masked" `
  --checkpoint "r18pt-30k=outputs\act\cotrain-gate-02\fits\sim-mj-r18pt-30k-wb\checkpoints\030000\pretrained_model|masked"

# 6. Gate (b) geometry diagnostic (TCP vs default sim cube at p2_cube_absent joints)
C:\IsaacLab3\.venv\Scripts\python.exe outputs\act\cotrain-gate-02\diag_gate_b_geom.py
```
