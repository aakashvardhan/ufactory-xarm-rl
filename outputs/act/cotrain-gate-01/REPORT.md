# Visual-Control Feasibility & Co-Training Gate Report (`cotrain-gate-01`)

**Hardware Mode:** Strictly read-only on `192.168.1.220:30003` (`ReadOnlySocket`, `bytes_sent == 0` enforced at socket). `192.168.1.241` and port `502` were never touched; zero motion commands were sent.

**Gate Decision: STOP — DO NOT SCALE TO 500 SIM / 20 REAL DEMOS YET.**
Both the **Stage 2 sim-only recipe gate** and the **Stage 3 sim+real co-training gate** **FAILED** on independent falsification tests. Scaling up data volume under the current recipe (from-scratch ResNet-18 `pretrained_backbone_weights=null`, 5,000 steps, 100-step open-loop chunking, zero cube-absent negative data) will burn ~50+ GPU hours without fixing the root cause.

---

## 1. Stage 1 — WB=3200 Probe 1 Confound Closed & 2×2×2×2 Factorial Modality Attribution

### 1.1 Hard Stream Integrity & OOD Decomposition (New WB=3200 Probe 1 + Saved WB=3200 Probe 2)
All 5 new Probe 1 captures discarded `3.5 s` warmup (`92` `top_cam`, `105–106` `gripper_cam` frames), locked `exposure = 78`, `gain = 64`, `white_balance = 3200`, `auto_exposure = 0`, `auto_white_balance = 0`, verified 100% register stability before/after, `timestamp_domain.global_time`, `bytes_sent = 0`, and **`0.0000°` max arm joint drift** across all 5 conditions (`TCP = [622.4, -58.3, 70.0] mm`).

| Pass | Steps | `bytes_sent` | Locked Exp / Gain / WB | Pair Skew max (ms) | 30003 `sample_times_ok` | `top_cam` OOD cos med | `gripper_cam` OOD cos med | Joint `L_∞` med (°) |
|---|---:|---:|---|---:|:---:|---:|---:|---:|
| `p1_wb3200_center_01` | 15 | 0 | `78 / 64 / 3200` | `2.73` | `True` | **`0.0082`** | **`0.0107`** | `0.07` |
| `p1_wb3200_x_plus20` | 15 | 0 | `78 / 64 / 3200` | `9.36` | `True` | `0.0080` | `0.0251` | `0.07` |
| `p1_wb3200_x_minus20` | 15 | 0 | `78 / 64 / 3200` | `8.56` | `True` | `0.0077` | `0.0237` | `0.07` |
| `p1_wb3200_y_plus20` | 15 | 0 | `78 / 64 / 3200` | `2.11` | `True` | `0.0081` | `0.0387` | `0.07` |
| `p1_wb3200_y_minus20` | 15 | 0 | `78 / 64 / 3200` | `9.41` | `True` | `0.0083` | `0.0500` | `0.07` |
| `p2_cube_present` | 15 | 0 | `78 / 64 / 3200` | `0.54` | `True` | `0.0094` | `0.0171` | `0.07` |
| `p2_cube_absent` | 15 | 0 | `78 / 64 / 3200` | `2.03` | `True` | `0.0130` | `0.1415` | `0.07` |

**WB confound closed:** `p1_wb3200_center_01` OOD (`0.0082 / 0.0107`) matches Probes 2–3 (`0.007–0.017`), an 8–10× drop from `WB = 4600`. Yet spatial visual-servoing gain remains **zero** across all 6 saved checkpoints:
- **`baseline-s42/43/44`:** `+0.0067` (3/4), `-0.0051` (2/4), `+0.0022` (2/4) → mean **`+0.0013`**, `7/12` sign agreement.
- **`mask-jaw-s42/43/44`:** `+0.0160` (2/4), `-0.0251` (1/4), `+0.0077` (3/4) → mean **`-0.0005`**, `6/12` sign agreement.

### 1.2 Full 2×2×2×2 Factorial Modality Attribution (`top_cam × gripper_cam × q_joints × jaw_in`)
Exact orthogonal ANOVA variance decomposition (% of total SS) across all 16 cells:

| Model | P1 vs P2 `TCP_abs` var% (`top / wri / q / jaw`) | P2 Pres vs Abs `ΔTCP` var% (`top / wri / q / jaw`) | P2 Pres vs Abs `JAW` var% (`top / wri / q / jaw`) | P2 `present(j=0)` → `absent(j=0)` |
|---|---|---|---|---:|
| `baseline-s42` | `65.9 / 1.9 / 28.9 / 1.5` | `0.0 / 0.2 / 98.6 / 1.0` | `0.0 / 0.1 / 0.2 / 98.8` | `+0.1308 → +0.1607` |
| `baseline-s43` | `81.4 / 3.2 / 10.1 / 1.9` | `0.0 / 2.5 / 92.9 / 4.3` | `0.0 / 18.0 / 0.2 / 73.7` | `+0.3649 → +0.2511` |
| `baseline-s44` | `90.6 / 0.1 / 6.9 / 1.8` | `0.0 / 0.6 / 94.3 / 5.0` | `0.0 / 0.1 / 0.2 / 99.0` | `+0.2563 → +0.2634` |
| `mask-jaw-s42` | `90.7 / 4.3 / 1.4 / 0.0` | `0.0 / 5.1 / 94.9 / 0.0` | `0.0 / 99.95 / 0.0 / 0.0` | `+0.2834 → +0.1147` |
| `mask-jaw-s43` | `25.2 / 71.1 / 1.6 / 0.0` | `0.0 / 6.2 / 93.7 / 0.0` | `0.0 / 99.98 / 0.0 / 0.0` | `+0.2237 → -0.0164` |
| `mask-jaw-s44` | `97.6 / 0.4 / 1.3 / 0.0` | `0.0 / 0.3 / 99.7 / 0.0` | `0.5 / 99.05 / 0.5 / 0.0` | `+0.0272 → -0.0092` |

**Mechanistic conclusion:** Masking `jaw_in` passes its exact negative control (`0.000%` jaw variance) and shifts **`99.05–99.98%`** of jaw variance onto **`gripper_cam`** (suppressing cube-absent grasp `< 0.05` in 2/3 seeds). However, `ΔTCP` under fixed arm pose is `93–99.7%` `q_joints` — no spatial visual servoing exists because all 8 real demos had a fixed cube pose.

---

## 2. Stage 2 — Spatially Randomized Sim Pilot (63 Lossless PNG Episodes, ±5 cm XY / ±30° Yaw)

- **Collection:** `scripts/lab_place_expert.py` recorded 70 attempts (`±5 cm XY / ±30° yaw`, fixed bench bowl, bit-exact lossless PNG at `~207 MB/ep` vs `444 MB` `.npy`; 172 unit tests pass) with **63/70 = 90.0% expert success** (`15,120` training frames).
- **Training:** Compact ACT `sim-baseline-s42` and `sim-mask-jaw-s42` trained 5,000 steps (`batch_size = 8`, `chunk_size = 100`, `pretrained_backbone_weights = null`, final `l1_loss = 0.103`, `kld_loss = 0.014`).
- **Independent Isaac Lab Gates (scored from raw 20-col `trace.npy` via `independent_scorer.py`):**

| Model | Gate (a) Held-Out Settled (10 poses) | Gate (a) `entry < close_cmd` | Gate (a) `force < lift` | Gate (a) Full Pass | Gate (b) `Z=17.2 mm` Present / Empty-Table Jaw | Gate (b) Pass (`< 0.05`) |
|---|---:|---:|---:|---:|---:|:---:|
| `sim-baseline-s42` | `1 / 10` | `0 / 10` | `1 / 10` | **`0 / 10` (FAIL)** | `+0.2670 / +0.2844` | **FAIL** |
| `sim-mask-jaw-s42` | `2 / 10` | `0 / 10` | `2 / 10` | **`0 / 10` (FAIL)** | `+0.4203 / +0.4406` | **FAIL** |

- **Failure diagnosis:** Every `-X` held-out pose (`-3.5 cm`, `-4.0 cm`, `-3.0 cm`) misses the cube by **47–67 mm** (`maxZ = 29.0 mm`, untouched). Both models fire open-loop close commands at ticks `6–10` before/at entry (`10–11`) and command `+0.284` / `+0.441` jaw on an empty table. A from-scratch ResNet-18 ACT trained for 5,000 steps (2.65 epochs) averages over the randomized cube poses instead of learning visual localization.
- **Zero-shot sim→real on WB=3200 Probes 1–3:** `0/4` gates for both models (`sim-baseline`: P1 gain `-0.0132` [1/4], P2 absent `+0.0674`; `sim-mask-jaw`: P1 gain `-0.0184` [0/4], P2 absent `+0.1201`).

---

## 3. Stage 3 — Sim + Real Co-Training Pilot (`ds-cotrain`: 63 Sim + 8 Real, `domain_flag = 0/1`, `mask-jaw`, Real-Share Sweep)

Dataset: `15,120` sim frames (`domain_flag = 0.0`) + `22,986` real frames (`domain_flag = 1.0`). Weighted per-batch `real_share ∈ {0.05, 0.15, 0.30}`, 5,000 steps each (`--raw-frames` lossless reader, `mask-jaw` at state index 7).

### Offline Evaluation on Saved `WB = 3200` Probes 1, 2, 3 (`domain_flag` Swap + Image-Swap Controls)

| Model (`real_share`) | `domain_flag` | P1 Gain (`> 0.3`) & Sign (`4/4`) | P1 Frozen-Img Null (mm) | P2 Present / Absent (`< 0.05`) & Visual Δ | Cross-Pose Img-Swap `q_hover + P2_pres / P2_abs` | P3 Absent Max Jaw (`< 0.05`) & Close Z (mm) | Gates Passed |
|---|:---:|---|---:|---|---|---|---:|
| `cotrain-mj-rs05` (`5%`) | `0 (sim)` | `+0.0270` (`3/4`) | `0.0006` | `+0.3811 / +0.1479` (`+0.233`) | `+0.3815 / +0.1477` | `+0.1924` (`Z=75.0`) | **0 / 4** |
| `cotrain-mj-rs05` (`5%`) | `1 (real)` | `+0.0246` (`3/4`) | `0.0007` | `+0.3940 / +0.1664` (`+0.228`) | `+0.3900 / +0.1646` | `+0.2101` (`Z=75.0`) | **0 / 4** |
| `cotrain-mj-rs15` (`15%`) | `0 (sim)` | `-0.0118` (`2/4`) | `0.0005` | `+0.4031 / +0.0921` (`+0.311`) | `+0.4048 / +0.0917` | `+0.0935` (`Z=24.1`) | **0 / 4** |
| `cotrain-mj-rs15` (`15%`) | `1 (real)` | `-0.0140` (`2/4`) | `0.0005` | `+0.4100 / +0.0919` (`+0.318`) | `+0.4119 / +0.0921` | `+0.0933` (`Z=24.1`) | **0 / 4** |
| `cotrain-mj-rs30` (`30%`) | `0 (sim)` | `+0.0089` (`3/4`) | `0.0006` | `+0.4425 / +0.1358` (`+0.307`) | `+0.4467 / +0.1399` | `+0.1379` (`Z=26.0`) | **0 / 4** |
| `cotrain-mj-rs30` (`30%`) | `1 (real)` | `+0.0068` (`3/4`) | `0.0006` | `+0.4449 / +0.1345` (`+0.310`) | `+0.4484 / +0.1387` | `+0.1367` (`Z=26.0`) | **0 / 4** |

**Key Stage 3 findings:**
1. **No visual-servoing transfer (`+0.007` to `+0.025`, all `<< 0.3`):** Expected given Stage 2 — the sim branch itself did not yet learn visual servoing at 5,000 steps from scratch.
2. **Genuine visual cube sensitivity, but incomplete suppression:** `cotrain-mj-rs15` achieves a `+0.318` visual contrast (`present = +0.410` vs `absent = +0.092`), confirmed by the cross-pose image swap (`q_hover + P2_present` = `+0.412`, `q_hover + P2_absent` = `+0.092`, `q_grasp + P1_center` = `-0.049`). Yet `cube_absent` still sits above `0.05` (`+0.092`–`+0.166`) and still fires sustained closure on Probe 3 descent (`Z = 24.1–26.0 mm`).
3. **`domain_flag` swap (`dom=0` vs `dom=1`) is nearly invariant:** Switching `domain_flag` changes Probe 1 gain by `<= 0.0024` and Probe 2/3 jaw by `<= 0.018` — image appearance already separates sim from real, and neither domain has converged to visual spatial servoing yet.

---

## 4. Exact Offline Reproduction Commands

Run from repository root (`C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`):

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# Stage 1: WB=3200 Probe 1 integrity, OOD, servoing gains, and 2x2x2x2 factorial attribution (6 models)
.venv\Scripts\python.exe outputs\act\cotrain-gate-01\stage1_attribution.py

# Stage 2: Independently re-score all 20 saved raw trace.npy rollouts via independent_scorer.py
.venv\Scripts\python.exe outputs\act\cotrain-gate-01\score_stage2_traces.py

# Stage 2 (zero-shot sim -> real WB=3200 shadow probes)
.venv\Scripts\python.exe outputs\act\cotrain-gate-01\eval_cotrain_shadow.py `
  --output outputs\act\cotrain-gate-01\stage2_sim_on_real_shadow.json `
  --checkpoint "sim-baseline-s42=outputs\act\cotrain-gate-01\fits\sim-baseline-s42\checkpoints\005000\pretrained_model" `
  --checkpoint "sim-mask-jaw-s42=outputs\act\cotrain-gate-01\fits\sim-mask-jaw-s42-raw\checkpoints\005000\pretrained_model|masked"

# Stage 3: Co-trained real-share sweep on WB=3200 Probes 1-3 (domain_flag swap + image-swap controls)
.venv\Scripts\python.exe outputs\act\cotrain-gate-01\eval_cotrain_shadow.py `
  --output outputs\act\cotrain-gate-01\stage3_cotrain_shadow.json `
  --checkpoint "cotrain-mj-rs05=outputs\act\cotrain-gate-01\fits\cotrain-mj-rs05-v2\checkpoints\005000\pretrained_model|masked" `
  --checkpoint "cotrain-mj-rs15=outputs\act\cotrain-gate-01\fits\cotrain-mj-rs15\checkpoints\005000\pretrained_model|masked" `
  --checkpoint "cotrain-mj-rs30=outputs\act\cotrain-gate-01\fits\cotrain-mj-rs30\checkpoints\005000\pretrained_model|masked"

# Unit tests (172 pass, including lossless PNG round-trip)
C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q
```
