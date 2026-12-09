# Stage 4 Live Sim-to-Real Transfer & Gate L3 Zero-Echo Audit (`v5-s43-stage3c`)

**Robot:** Physical xArm7 (`192.168.1.220`; `192.168.1.241` untouched).  
**Immutability:** `stage3b/v5_s43_stage3b_actor.pt` (`76a11daaaf3debfb...`) and `stage3c/v5_s43_stage3c_actor.pt` (`5abeb39ba0f62a2a...`) verified untouched.  
**Frozen Backbone:** `r18pt-30k` (`8f57ba37379fe85d...`).  
**SHA-256 Manifest:** `outputs/act/rl-unified-02/stage4_live/stage4_sha256_manifest.json` (`67` raw files hashed).  
**Overall Verdict:** **`NEEDS_TARGETED_REAL_ARM_DAGGER`** — Stage 3c's decoupled visual × height jaw gate transferred cleanly to the physical robot (Gate L0 + Gate L1 `2/2` PASS, `0` faults/collisions), while Gate L2 Trial 1 (`l2_01_cube_nom`) revealed a deterministic `95.6 mm` XY descent miss caused by the **frozen sim-only `r18pt-30k` arm backbone** (`ds-sim-trimmed`, zero real arm trajectories).

---

## 1. Gate L0 — Read-Only Live Pre-Flight Parity (`0` bytes to port `502`)

| Check | Measured | Target | Status |
|---|---|---|---|
| Pinned `v5_s43_stage3c_actor.pt` & `r18pt-30k` SHA-256 | Exact match | Exact match | **PASS** |
| D435i register lock (`before == after`, `global_time`) | `exp=78, gain=64, wb=3200, auto_exp=0, auto_wb=0` | Exact lock | **PASS** |
| `orient_usb_rgb("gripper_cam")` vs `p2_cube_absent` | `layer4 mean cos = 0.9989` (vs unrotated `0.9826`) | `> 0.99` | **PASS** |
| End-to-end CUDA policy latency (RTX 5080 Laptop GPU) | `median = 17.20–18.31 ms`, `p95 = 19.30–20.16 ms` | `< 33 ms` | **PASS** |
| Static shadow @ grasp height: Empty (`empty_grasp_v2`) | `pred_jaw = 0.00028`, `L_vis = -4.0046` | `< 0.05`, `L_vis < 0` | **PASS** |
| Static shadow @ grasp height: Cube (`cube_grasp_v2`) | `pred_jaw = 0.41690`, `L_vis = +3.9757` | `>= 0.30`, `L_vis > 0` | **PASS** |
| FK vs Controller TCP (`empty_grasp_v2`) | `L2 = 1.8873 mm`, `ΔZ = +1.6043 mm` (identical to saved `p2_cube_absent` to `0.0000 mm`; accepted by user, Z-floor enforced on `TCP_ctrl >= 12 mm`) | Accepted constant factory-DH offset | **ACCEPTED** |

---

## 2. Gate L1 — Bounded Live Empty-Table Dry-Run (`2/2 PASS`, Recomputed Zero-Echo)

| Trial | Start | `min_tcp_ctrl_z` | `min_tcp_fk_z` | `max_jaw_cmd` | `max_jaw_meas` | Z-floor clamps | Faults | `regs before==after` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `l1_01_empty_nom` | Nominal hover | `13.501 mm` | `15.171 mm` | **`0.00029`** | **`0.00234`** | `5` | `0` | `True` | **PASS** |
| `l1_02_empty_dx_plus30` | `+30 mm` X hover | `17.922 mm` | `19.684 mm` | **`0.00000`** | **`0.00234`** | `2` | `0` | `True` | **PASS** |

- **Empty-table false-close rate:** `0/2` (`0.0%`), zero gripper latching, zero tabletop collisions or E-stop trips.

---

## 3. Gate L2 — Bounded Live Cube-Present Trial (`0/1`, Wilson 95% CI `[0.0000, 0.7935]`)

| Trial | `min_tcp_ctrl_z` | TCP XY @ `min_Z` | XY Err vs Cube `[622.4, -58.3]` | Pre-entry `>45.1 mm` `max_jaw_cmd` | Close-cross `Z` | Grasp-hold `>=0.30` | Mid-carry drops | Faults | Success |
|---|---:|---|---:|---:|---:|:---:|---:|---:|:---:|
| `l2_01_cube_nom` | `26.853 mm` | `[682.33, -132.77] mm` | **`95.59 mm`** | `0.00000` | `None` | `False` | `0` | `0` | **FAIL (XY miss)** |

Randomized trials (`N = 5`) were intentionally halted after Trial 1 (`(0, 0, 0°)`) exposed a deterministic arm-branch sim-to-real failure.

---

## 4. Causal Failure-Mode Breakdown & Recommendation

1. **Stage 3c Jaw Gate Is Validated on Hardware:**
   - Gate L0 showed a `7.98`-logit live visual separation (`-4.0046` empty → `0.00028` vs `+3.9757` cube → `0.41690`).
   - Gate L1 passed `2/2` closed-loop empty-table descents (`max_jaw_cmd <= 0.00029`, `max_jaw_meas <= 0.00234`).
   - On `l2_01_cube_nom`, because the arm missed the cube by `95.6 mm` (hovering over bare wood), `L_vis` rightly stayed `-3.98` and refused to false-close.
2. **Root Cause of `95.6 mm` XY Miss — Frozen Sim-Only `r18pt-30k` Arm Backbone (`a_bc`):**
   - Inspecting `r18pt-30k/train_config.json` confirms `r18pt-30k` was trained on **100% sim-only** data (`local/xarm7-stage2b-sim-trimmed`, zero real episodes), and Stage 3c froze the arm backbone (`0.0` diff) + RL arm residual (`res_diff` only `[1.2, 5.1, 1.6] mm`).
   - A 2×2 factorial image-swap at `k=0` (`Q_NOM_RAD`, `FK = [627.6, -60.1, 157.7] mm`) isolated the shift directly to `a_bc`:
     - `SIM (top=sim, wri=sim)` → `a_bc[0] = [639.5, -52.3, 142.6]`, `a_bc[9] = [653.9, -68.8, 46.4]` (descends onto cube)
     - `REAL (top=real, wri=real)` (saved `studio-jaw-pilot-01`) → `a_bc[0] = [667.6, -45.4, 74.4]`, `a_bc[9] = [672.0, -48.2, 40.4]` (`+45 mm` X jump at `t=0`)
     - `LIVE (top=live, wri=live)` (`l2_01_cube_nom`) → `a_bc[0] = [668.1, -45.4, 72.2]`, `a_bc[9] = [671.9, -47.6, 38.2]` (`+45 mm` X jump at `t=0`, compounding to `[682.3, -132.8]` by `k=33`)
3. **Targeted Next Step:**
   - Keep the verified Stage 3c jaw gate (`stage3c_model.py` visual × height conjunction), and adapt the **arm policy** via **real-world co-training / targeted real-world arm DAgger** (incorporating the existing real episodes + 10–15 real hover→descend→pick→place trajectories at WB=3200, or unfreezing/re-training the arm residual on real+sim demonstrations).

---

## 5. Offline Zero-Echo Reproduction

```powershell
.venv\Scripts\python.exe outputs\act\rl-unified-02\stage4_live\gate_l3_zero_echo_audit.py
```
