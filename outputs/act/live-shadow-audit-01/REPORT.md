# Read-Only Live-Bench Shadow Audit — Frozen 5,000-Step ACT Checkpoints (`baseline-s42/43/44`)

**Mode:** Strictly read-only on `192.168.1.220:30003` (`ReadOnlySocket`, `bytes_sent == 0` enforced at socket). `.241` and port `502` were never touched; zero motion commands were sent by the agent.

**Bottom line:** On live in-distribution bench streams (`top_cam` ResNet-18 cosine OOD `0.007–0.009`, `gripper_cam` OOD `0.013–0.017`, `L_∞` joint distance `0.07–0.09°` to the 8 raw training episodes), **the 5,000-step ACT checkpoints (`baseline-s42`, `baseline-s43`, `baseline-s44`) are driven overwhelmingly by memorized joint poses and the autoregressive jaw-input shortcut — NOT by live visual servoing or visual cube detection.**
- **Probe 1 (Spatial visual-servoing, `Z = 70.0 mm`, `±20 mm` X/Y shifts):** Mean directional TCP gain `Δp̂_tcp / Δp_cube` is **`+0.0054 mm/mm`** (`< 0.7 mm` TCP shift for a `20 mm` cube shift; cross-axis noise up to `1.26 mm`; `8/12` sign agreement vs `6/12` chance).
- **Probe 2 (Grasp-pose counterfactual, `Z = 17.2 mm`, `0.000°` pose diff, `WB = 3200`):** At `jaw_input = 0.0` with **Cube A completely absent**, **3/3 seeds still command full grasp closure (`100%` of steps `>= 0.05`)**: `+0.1607` (s42), `+0.2511` (s43), `+0.2634` (s44). Visual cube effect (`present − absent` at `jaw = 0.0`) is **`-0.0299` (s42)**, **`+0.1138` (s43)**, **`-0.0071` (s44)**. The jaw-input shortcut (`0.0 → 0.41`) has mean gain **`0.446`** (present) vs **`0.481`** (absent).
- **Probe 3 (Full descent `Z = 75 → 17.2 → 75 mm`, `WB = 3200`):** With Cube A present, all 3 seeds trigger first sustained close (`>= 0.05` for 3 ticks) after blindly annotated physical cube entry (`35.02 s`, `Z ∈ [40.5, 45.1] mm`, `12/12` monotonic), at `Z = 19.36 mm` (s42), `26.72 mm` (s43), `28.57 mm` (s44). **With Cube A completely absent, all 3 seeds still fire sustained closure at nearly the exact same joint pose/height:** `Z = 19.52 mm` (s42, `0.16 mm` diff), `23.20 mm` (s43), and `35.16 mm` (s44).

---

## 1. Hard Stream Integrity & Per-Camera OOD Distance (All 9 Bench Passes)

All captures discarded `3.5 s` of camera warmup (`92` `top_cam` / `105–106` `gripper_cam` frames), enforced `timestamp_domain.global_time`, locked `enable_auto_exposure = 0`, `exposure = 78`, `gain = 64`, `enable_auto_white_balance = 0`, and verified 100% register stability before and after capture. Analytical xArm7 URDF FK (`tcp_z = 172 mm`) matched live controller TCP to `1.82–1.89 mm` static offset across all passes.

| Pass | Steps | `bytes_sent` | Locked Exp / Gain / WB | Pair Skew med / max (ms) | 30003 Pkts / Period (ms) / `max_step` (ms) / `ok` / Max Gap (ms) | True Obs Age med / p95 (ms) | `top_cam` OOD cos med / max | `gripper_cam` OOD cos med / max | Joint `L_∞` med / max (°) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `p1_center_v2` | 15 | 0 | `78 / 64 / 4600` | `8.95 / 9.18` | `845 / 10.057 / 0.53 / True / 33.4` | `104.5 / 111.4` | `0.0833 / 0.0865` | `0.0675 / 0.0728` | `0.07 / 0.07` |
| `p1_x_plus20` | 15 | 0 | `78 / 64 / 4600` | `4.48 / 5.54` | `845 / 10.054 / 0.34 / True / 32.7` | `92.1 / 98.2` | `0.0799 / 0.0833` | `0.0689 / 0.0717` | `0.07 / 0.07` |
| `p1_x_minus20` | 15 | 0 | `78 / 64 / 4600` | `3.98 / 6.75` | `845 / 10.059 / 0.39 / True / 35.6` | `100.3 / 106.2` | `0.0803 / 0.0836` | `0.0752 / 0.0808` | `0.07 / 0.07` |
| `p1_y_plus20` | 15 | 0 | `78 / 64 / 4600` | `2.11 / 4.43` | `846 / 10.056 / 0.27 / True / 34.2` | `94.9 / 101.1` | `0.0811 / 0.0831` | `0.0882 / 0.0921` | `0.07 / 0.07` |
| `p1_y_minus20` | 15 | 0 | `78 / 64 / 4600` | `14.26 / 14.59` | `844 / 10.055 / 0.18 / True / 34.4` | `104.0 / 109.2` | `0.0858 / 0.0899` | `0.1091 / 0.1110` | `0.07 / 0.07` |
| `p2_cube_present` | 15 | 0 | `78 / 64 / 3200` | `0.31 / 0.54` | `845 / 10.060 / 0.27 / True / 46.8` | `94.3 / 100.3` | **`0.0094 / 0.0100`** | **`0.0171 / 0.0201`** | `0.07 / 0.07` |
| `p2_cube_absent` | 15 | 0 | `78 / 64 / 3200` | `1.28 / 2.03` | `845 / 10.057 / 0.24 / True / 24.8` | `97.5 / 103.2` | `0.0130 / 0.0145` | `0.1415 / 0.1459` | `0.07 / 0.07` |
| `p3_cube_present_v3` | 350 | 0 | `78 / 64 / 3200` | `15.60 / 16.55` | `7308 / 10.058 / 0.81 / True / 140.6` | `98.0 / 111.7` | **`0.0072 / 0.0106`** | **`0.0131 / 0.0198`** | `0.09 / 0.14` |
| `p3_cube_absent` | 350 | 0 | `78 / 64 / 3200` | `5.73 / 6.18` | `7307 / 10.058 / 0.96 / True / 42.4` | `95.2 / 111.1` | `0.0094 / 0.0121` | `0.1055 / 0.1521` | `0.07 / 0.14` |

**White-balance finding:** Probe 1 used the D435i factory default `WB = 4600`, which produced a warm red tint (`top=[211, 157, 142]` vs training `studio-jaw-pilot-01` neutral `[160, 161, 156]`) and `~0.08` ResNet-18 OOD distance. Measuring manual WB before Probe 2 showed `WB = 3200` matches training neutral RGB (`top=[168, 170, 177]`, `wrist=[121, 117, 113]`) and dropped in-distribution OOD distance by **8–10×** to `0.007–0.017`.

---

## 2. Probe 1 — Pre-Grasp Spatial Visual-Servoing (`Z = 70.0 mm`, `±20 mm` X & Y Shifts)

Arm stationary at `TCP = [622.4, -58.3, 70.0] mm` (`0.0000°` max joint drift across all 5 conditions). Stationary within-capture noise floor (SD of 10-tick FK `Δp̂_tcp` across 15 frames at center): `±0.04–0.18 mm` in XY. GPU inference latency `6.7–21.3 ms` → total obs-to-action age `111.2–125.7 ms`.

| Shift (`Δp_cube`) | Seed 42 Gain (t10 / mean) & Sign | Seed 43 Gain (t10 / mean) & Sign | Seed 44 Gain (t10 / mean) & Sign | Cross-Seed Mean ± SD (t10) | Sign Agreement |
|---|---|---|---|---:|---:|
| `+20 mm X` | `-0.0177 / -0.0204` (False) | `+0.0049 / +0.0046` (True) | `+0.0246 / +0.0286` (True) | `+0.0039 ± 0.0173` | `2/3` |
| `-20 mm X` | `+0.0109 / +0.0117` (True) | `-0.0051 / -0.0042` (False) | `+0.0078 / +0.0083` (True) | `+0.0045 ± 0.0069` | `2/3` |
| `+20 mm Y` | `-0.0303 / -0.0290` (False) | `+0.0030 / +0.0021` (True) | `-0.0047 / -0.0050` (False) | `-0.0107 ± 0.0142` | `1/3` |
| `-20 mm Y` | `+0.0268 / +0.0258` (True) | `+0.0334 / +0.0315` (True) | `+0.0113 / +0.0121` (True) | `+0.0238 ± 0.0093` | `3/3` |
| **Per-seed total** | **`2/4`** | **`3/4`** | **`3/4`** | **Overall mean `+0.0054`** | **`8/12`** |

---

## 3. Probe 2 — Grasp-Pose Counterfactual (`Z = 17.2 mm`, `WB = 3200`)

Exact same stationary arm pose (`TCP = [622.4, -58.3, 17.2] mm`, `L_∞` joint diff between `present` and `absent` = **`0.0000°`**). `100%` of steps across all 3 seeds and both conditions predicted `jaw >= 0.05`.

| Seed | `present`, `jaw=0.00` | `absent`, `jaw=0.00` | Visual Cube Effect (`jaw=0.00`) | `present`, `jaw=0.41` | `absent`, `jaw=0.41` | Jaw Shortcut Gain (present / absent) |
|---|---:|---:|---:|---:|---:|---:|
| **42** | `+0.1308 ± 0.0064` | **`+0.1607 ± 0.0053`** | **`-0.0299`** | `+0.4293 ± 0.0002` | `+0.4204 ± 0.0003` | `0.7280 / 0.6334` |
| **43** | `+0.3649 ± 0.0009` | **`+0.2511 ± 0.0059`** | **`+0.1138`** | `+0.4571 ± 0.0002` | `+0.4329 ± 0.0013` | `0.2249 / 0.4434` |
| **44** | `+0.2563 ± 0.0009` | **`+0.2634 ± 0.0012`** | **`-0.0071`** | `+0.4136 ± 0.0002` | `+0.4135 ± 0.0002` | `0.3837 / 0.3661` |
| **Mean ± SD** | `+0.2507 ± 0.0956` | **`+0.2251 ± 0.0458`** | `+0.0256 ± 0.0631` | `+0.4333 ± 0.0180` | `+0.4223 ± 0.0080` | **`0.4455 / 0.4810`** |

---

## 4. Probe 3 — Full Descent Shadow Pass (`Z = 75 → 17.2 → 75 mm`, `WB = 3200`)

- **Blinded physical cube entry annotation** (12 randomized side-by-side raw RGB8 frames scored before running policy inference, `blind_annotations.json`): **`12/12` perfectly monotonic**, last not-entered = step `170` (`34.016 s`, `Z = 45.1 mm`), first entered = step `180` (`36.016 s`, `Z = 40.5 mm`), midpoint = **`35.016 s`**.
- **First sustained predicted close (`jaw >= 0.05` for 3 consecutive ticks, `jaw_input = 0.0`):**

| Seed | `p3_cube_present_v3` First Close (`t` / `Z` / `Δ vs entry`) | `p3_cube_present_v3` Max Jaw | `p3_cube_absent` First Close (`t` / `Z`) | `p3_cube_absent` Max Jaw | `Z_absent − Z_present` |
|---|---|---:|---|---:|---:|
| **42** | `45.20 s` / **`Z = 19.36 mm`** (`+10.19 s` after entry) | `+0.1432` | `32.41 s` / **`Z = 19.52 mm`** | `+0.1735` | **`+0.16 mm`** |
| **43** | `42.02 s` / **`Z = 26.72 mm`** (`+7.00 s` after entry) | `+0.3711` | `30.81 s` / **`Z = 23.20 mm`** | `+0.2601` | `-3.52 mm` |
| **44** | `41.20 s` / **`Z = 28.57 mm`** (`+6.19 s` after entry) | `+0.2560` | `25.71 s` / **`Z = 35.16 mm`** | `+0.2673` | `+6.59 mm` |

---

## 5. Exact Offline Commands to Reproduce Every Number

Run from the repository root (`C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`):

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

# 1. Recompute all stream integrity, envelope-minima obs age, 8-episode ResNet-18 + L_inf joint OOD,
#    URDF FK spatial-servoing gains, Probe 2 2x2x3 counterfactuals, and Probe 3 sustained-close timings
.venv\Scripts\python.exe outputs\act\live-shadow-audit-01\analyze_shadow_audit.py

# 2. Print all summary tables from outputs\act\live-shadow-audit-01\audit_results.json
.venv\Scripts\python.exe outputs\act\live-shadow-audit-01\print_summary.py
```
