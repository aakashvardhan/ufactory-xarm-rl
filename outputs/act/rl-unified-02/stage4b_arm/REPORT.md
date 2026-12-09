# Stage 4b — Causal Arm-Drift Isolation & Frozen-Backbone Arm Adaptation Probe

**Hardware Status:** Strictly offline (`0` bytes sent to `192.168.1.220:502`; `192.168.1.241` untouched).  
**Immutability Verified:** `stage3b/v5_s43_stage3b_actor.pt` (`76a11daaaf3debfb...`), `stage3c/v5_s43_stage3c_actor.pt` (`5abeb39ba0f62a2a...`), and `r18pt-30k` (`8f57ba37379fe85d...`) untouched; `jaw_weight_max_abs_diff = 0.0`.  
**Overall Gate Verdict:** **`HOLD_PORT_502 — FAIL GATE 2 (ANTI-MEMORIZATION VISUAL SERVOING)`** — The minimal-scope frozen-backbone arm probe passes Gate 1 (real hover anti-aliasing & nominal XY alignment) and Gate 3 (exact 0.0 jaw-gate parity & 0/2 replayed Gate L1 false closes), but fails Gate 2 (`p1_wb3200_*`: `1/4` sign, `gain = -0.1567`) because all 8 existing real training episodes share a single fixed nominal cube pose (`[622.7, -57.3] mm`) and frozen `r18pt-30k` `layer4` spatial features do not transfer `±20 mm` cube localization zero-shot from sim to real (`2/4` sign, `-0.1061` wrist / `+0.0099` top).

---

## 1. Step 1 — Offline Causal Attribution (Raw `.npy` + `report.bin`)

- **Raw `report.bin` parity on `l2_01_cube_nom`:** `T = 260` ticks, `3,920` raw 30003 packets, `max |q_bin - q_ticks| = 0.000000 rad`.
- **SIM×REAL 2×2 Camera-Swap Factorial (`a_bc`, `r18pt-30k`):**

| Height (`Z_q`) | `a_bc[0]` Jump Sim→Live (mm) | `top_cam` Main Effect `Δ[X,Y,Z]` (mm) | `gripper_cam` Main Effect `Δ[X,Y,Z]` (mm) | `a_bc[9]` XY Err (`SS / SL / LS / LL`, mm) |
|---|---:|---:|---:|---:|
| `k0_hover` (`157.7 mm`) | `[+11.9, +7.7, -15.1]` → `[+40.5, +14.7, -85.5]` | `[+24.13, +4.38, -34.80]` | `[+4.52, +2.56, -35.67]` | `33.2 / 29.3 / 49.7 / 50.6` |
| `mid_z110` (`108.4 mm`) | `[-40.9, +15.7, -52.1]` → `[-20.0, -12.7, -92.1]` | `[+14.61, -16.50, -35.73]` | `[+6.23, -11.81, -4.29]` | `41.8 / 55.5 / 69.2 / 84.0` |
| `mid_z80` (`80.4 mm`) | `[-26.7, +32.8, -30.2]` → `[-5.7, -1.8, -64.6]` | `[+14.53, -23.99, -26.56]` | `[+6.55, -10.63, -7.83]` | `50.1 / 62.5 / 77.5 / 91.0` |
| `mid_z50` (`52.6 mm`) | `[-20.5, +26.3, -17.7]` → `[-2.8, -14.9, -36.8]` | `[+14.00, -31.17, -10.28]` | `[+3.76, -10.10, -8.78]` | `63.1 / 72.5 / 100.8 / 110.2` |

- **Joint-Space Residual Reachability at `k=0`:** Current `arm_scale = 0.080 rad` cannot physically cancel `max |a_bc(sim)[0] - a_bc(live)[0]| = 0.1724 rad` (`joint2`) or `max |q_0 - a_bc(live)[0]| = 0.2259 rad`.
- **Replan Cadence Attribution (`l2_01_cube_nom`, `v5-s43-stage3c`):** `REPLAN=10` (`k=33` XY err `100.5 mm`, max step jump `43.8 mm`) vs `REPLAN=1` (`96.5 mm`, `16.5 mm`) vs Temporal Ensembling `m=0.01` (`99.0 mm`, `23.2 mm`) — cadence does not cause or fix the drift.
- **Visual Servoing Camera Attribution (`p1_wb3200_*`, `v5-s43-stage3c`):** `both = 3/4 (+0.0482)`, `top_only = 2/4 (-0.0046)`, `wrist_only = 4/4 (+0.0516)`.

---

## 2. Step 2 — Frozen-Backbone `Stage3cResidualActor` Arm Probe

- **Scope:** Adapted ONLY `arm_net` + `arm_head` (`arm_scale = 0.25 rad`) on frozen `r18pt-30k` (`8f57ba37379fe85d...`); exact `0.0` diff on `jaw_vis_net`, `jaw_vis_head`, `z_thresh_mm`, `log_z_slope`, `residual_scale[7,15]`.
- **Disjoint Training Set (`0/4,805` eval overlap):** 8 train-only real episodes (`studio-jaw-pilot-01/episode` + `qualification-e2e-01/episode-02..08`, temporally strided at `stride=22` to match sim descent cadence, `5×` sensor-linear `±20% × ±400 K` photometric augs = `3,200` frames) + 63 `ds-sim-trimmed` sim episodes (`3×` photometric augs, distilling `v5-s43-stage3c` = `5,178` frames).
- **4-Fold Trajectory-Grouped CV:** Mean held-out `real t0_z MAE = 1.59 mm`, `real t9_xy MAE = 2.26 mm`, `sim t0_z MAE = 0.33 mm`, `sim t9_xy MAE = 0.66 mm`.

---

## 3. Step 3 — Mandatory Offline Falsification Gates (`v5_s43_stage4b_arm_probe.pt`)

| Gate | Metric | Measured | Target | Verdict |
|---|---|---:|---:|:---:|
| **Gate 1: Real Hover `k=0`** (`l2_01_cube_nom`) | `\|FK(a[0])_z - FK(q_0)_z\|` / `FK(a[9])_xy` err | `17.24 mm` / `11.58 mm` | `< 20 mm` / `< 15 mm` | **PASS** |
| **Gate 2: Visual Servoing** (`p1_wb3200_*`) | Sign / Mean Gain / Frozen Null | `1/4` / `-0.1567` / `0.0007 mm` | `4/4` / `> +0.15` / `< 0.5 mm` | **FAIL** |
| **Gate 3: Jaw Parity** | Weight Diff / `empty_grasp_v2` / `cube_grasp_v2` / `gate_l1` replay | `0.0` / `0.00028` / `0.41692` / `0/2` false closes | `0.0` / `<0.05` / `>=0.30` / `0/2` | **PASS** |
| **Gate 3: Isaac Lab 3 `cl100` (30-pose)** | Paired vs `v5-s43-stage3c` | Skipped (halted on Gate 2 failure) | `>= 29/30` | **SKIPPED** |
| **Zero-Echo Audit & SHA-256 Manifest** | Train/Eval Overlap / Raw Recompute | `0/4,805` / Exact match | `0` / Exact match | **PASS** |

- **Sim→Real `layer4` Spatial Transfer Diagnostic (`diag_sim2real_spatial_transfer.py`):** Zero-shot Ridge regression on frozen `r18pt-30k` `layer4` `3×4` spatial contrast maps trained ONLY on the 63 randomized sim episodes (`±5 cm` XY, `±20% × ±400 K` photometric augs) achieves `2/4` sign (`mean_gain = -0.1061` wrist, `+0.0099` top) on held-out `p1_wb3200_*`. Together with the 8 existing real episodes having 0 mm cube-position variance, this confirms that **collecting 10–15 targeted WB=3200 randomized-cube real hover→descend→pick→place DAgger demos** (and co-training the arm branch/ACT decoder while keeping Stage 3c's verified jaw gate frozen) is required before any port 502 live motion.

---

## 4. Offline Zero-Echo Reproduction

```powershell
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4b_arm\step1_causal_attribution.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4b_arm\step2_train_arm_probe.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4b_arm\step3a_eval_real_gates.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4b_arm\diag_sim2real_spatial_transfer.py
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4b_arm\step3_zero_echo_audit.py
```
