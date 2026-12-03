# ACT sim-and-real co-training with an out-of-distribution meter: design

Date: 2026-12-02. Status: **draft, not yet approved by the user.** The user asked for it to be written up so another
agent can continue; confirm the "my calls" list below with the user before building. Supersedes the earlier
meter-only draft (`2026-12-02-act-ood-meter-design.md`, deleted).

## Intent and why

ACT stays the policy for the xArm7 "cube A into bowl B" task (`ACT_HANDOFF.md`). The user's problems are the
**failed lift** and **overfitting / out-of-distribution (OOD) inputs**. The user's role for simulation: **sim is for
data collection and for running pick-and-place rehearsals before deploying to the physical arm.** So sim data must
help a policy that runs on the real arm, and every checkpoint is rehearsed in Isaac before it goes near the arm.

Finding that reframes the failed lift: the only closed-loop ACT policies so far were trained for 2 and 160 steps on
one 240-frame sim episode (`outputs/act/evidence/summary.json`). The 160-step model was worse than "hold the current
state" even on its own training data (`outputs/act/evidence/pilot-fit-baseline.json`, joint MAE 0.33 rad vs 0.02 at
grasp). ACT's real behaviour has never been tested; the pipeline itself works end to end.

## Evidence base (read by the user's request, 2026-12-02)

1. Maddukuri, Jiang, Chen et al., "Sim-and-Real Co-Training: A Simple Recipe for Vision-Based Robotic Manipulation",
   arXiv 2503.24361 (UT Austin / NVIDIA / Berkeley, 2025).
2. Wei et al., "Empirical Analysis of Sim-and-Real Cotraining of Diffusion Policies for Planar Pushing from Pixels",
   arXiv 2503.22634 (MIT, 2025).
3. Lei, Liu, Maddukuri, Jiang, Zhu, "A Mechanistic Analysis of Sim-and-Real Co-Training in Generative Robot
   Policies", arXiv 2604.13645 (UT Austin / NVIDIA, 2026).
4. Adang, Chen et al., "Training-free Behavior Cloning" (BPC), arXiv 2609.30134 (Stanford, 2026); code
   github.com/madang6/bpc has **no license** (do not copy code from it).

Findings used here (all diffusion policies, not ACT; mechanics transfer, exact numbers may not):
- Use orders of magnitude more sim than real (papers: 20–50 real vs 1,000–10,000 sim). Paper 1, 20 real demos: 100 →
  1,000 sim raised success 75% → 95%. Gains plateau; only more real data raises the ceiling (paper 2).
- Few real demos matter a lot: with 1,000 sim, 1/5/10/20 real gave 8/40/73/95% (paper 1, CupPnP).
- Co-train jointly; sim-pretrain-then-real-finetune was worse (paper 2).
- Tune the per-batch real share; naive concatenation is not optimal. Paper 1 best ≈ 1% real per batch (0.1–0.5% fell
  sharply, 10% close). Paper 3 search range for the real share: natural ratio N_real/(N_real+N_sim) up to
  √(N_real/N_sim) when N_sim/N_real > 5 (≈ 2–13% for 20 real / 1,000 sim; ≈ 4–20% for 20/500).
- Same task definition and success check in sim and real; camera views roughly aligned (misaligned camera: 95% → 70%,
  paper 1); perfect alignment unnecessary; physics tuning made no difference for pick-and-place (paper 1).
- Sim behaviour must look like real behaviour (paper 1: mismatched motion pattern → near-zero success).
- Let the policy distinguish sim from real: a one-hot domain input helped (paper 2); forced feature alignment
  (MMD/adversarial) did not reliably help (papers 2, 3).
- Randomise object placement and appearance in sim; it doubled success at unseen real positions (paper 1).

## Goals

1. **More, more varied sim data:** about 500 successful sim expert episodes (1,000 if time allows) with wider cube and
   bowl randomisation, stored compressed.
2. **Co-training in the ACT pipeline:** export sim and real into one training set with a per-batch real share set at
   training time, plus a sim/real domain flag in ACT's state input, used consistently in training, held-out scoring
   and inference.
3. **A sim-only ACT baseline** trained properly (up to 30,000 steps), selected on a held-out sim episode against the
   hold-current-state baseline, rehearsed closed-loop in sim.
4. **About 20 real demonstrations** through `ingest-report` (blocked on the jaw source decision, see Constraints).
5. **A co-training sweep** over 3–4 real-share values; select on held-out real and sim episodes; rehearse the
   selected checkpoint in sim before any bench work.
6. **An offline OOD meter** (BPC-style retrieval; user chose "approach B") that records, after each trial, when and how
   the robot left the demonstrated range, **and** scores real episodes against a sim-fitted meter (and the reverse)
   to measure the sim-to-real gap by part (joints, actions, images).

## Non-goals

- The meter never runs inside the control loop, never stops a trial and never changes an action (user: "just record
  it so we can diagnose afterwards").
- No BPC policy here (that is `ACT_HANDOFF.md` §4b), no residual correction on ACT output, no feature-alignment loss
  (MMD/adversarial).
- No live physical trial: the command path to the arm is not approved. Physical work stays read-only.
- No change to ACT's architecture beyond appending the domain flag (and only that) to the state vector.

## Anti-goals (a failure even if it runs)

- A sim rehearsal that is not run before a checkpoint goes to the bench.
- The meter fitted or calibrated on the episode it judges.
- Unexplained single numbers: every OOD flag names the dominant part and the nearest demo moment.
- Commanding either arm, or any write on the arm's command port, without explicit user approval.
- Copying code from `madang6/bpc`.

## Constraints

- **Hardware rules:** never command either arm without asking; only the read-only report client on
  192.168.1.220:30003 is approved; port 502 needs separate approval. The arm is moved by the operator (hand-guiding in
  Studio Manual Mode or Studio's own jog buttons).
- **Raw episode contract** (`xarm_twin/act_data.py`): 30 Hz; `state` (N, 8) = 7 joints rad + jaw closure [0, 1];
  `phase` (sim) or `unlabeled` (closed-loop trials, possibly real); two RGB frames per row, 480×640, `gripper_cam`
  rotated 180° into the ACT view; labels = measured state `lead` rows ahead.
- **Sim recording:** `scripts/lab_place_expert.py --record-root <dir> --episodes <n>`; cube randomised ±2 cm / ±15°
  yaw, bowl ±2 cm (`xarm_twin/tasks/lab/env_cfg.py`). Measured: ~38 s per episode plus 1–2 min Isaac start; **444 MB
  per raw episode** (uncompressed `.npy` frames). Disk C: 727 GB free (2026-12-02). 500 raw episodes ≈ 220 GB.
- **Exporter today** (`xarm_twin/act_lerobot.py export_dataset`): non-pilot export demands exactly 8 sim and 8 real
  successful episodes, holds out the last of each source, and checks the sim camera calibration; a pilot dataset may
  only be smoke-trained. `train()` passes `--save_freq=steps` (final checkpoint only). LeRobot 0.6.1 ACT, chunk 100,
  `n_obs_steps` 1; deployment replans every 10 actions (`xarm_twin/act_runtime.py`).
- **Real side blockers:** (a) jaw source undecided — the 30003 report has no gripper value; `ingest-report` takes a
  separate jaw track CSV and a `--jaw-source` label; (b) wrist camera mount is not calibrated (table-plane calibration
  failed its checks today, existing mount kept); the sim wrist view was 75–95 px off the real one at pre-grasp, which
  the papers say costs real performance; (c) live command path unapproved.
- **Long controller-report recordings fail `sample_times_ok`** (two ~1 h recordings today, short takes pass).
  Investigate before using `ingest-report` on long real takes.
- Windows 11, RTX 5080 Laptop 16 GB; Isaac Lab 3 at `C:\IsaacLab3`; tests via `C:\IsaacLab3\.venv\Scripts\python.exe -m
  pytest` (no simulator, no hardware in tests).

## Approaches considered

For the sim/real split (user asked for top-tier practice):
- **Keep 8 sim + 8 real pooled (current handoff):** simplest, but contradicts every paper (too little sim, untuned mix).
- **Sim-pretrain then real-finetune:** worse than joint co-training in paper 2.
- **Joint co-training, hundreds of sim, ~20 real, tuned real share, domain flag (proposed):** matches all three papers.

For the meter (user chose B):
- A. joints/actions only — blind to scene changes.
- **B. joints + actions + 16×16 images, action-ridge weighted (BPC eq. 12) — chosen.**
- C. ACT's ResNet features — checkpoint-dependent, hard to read, needs LeRobot internals.

## Design

### 1. Sim data (`lab_place_expert.py`, `xarm_twin/act_sim.py`, `xarm_twin/act_data.py`)
- Widen cube and bowl reset ranges for recording (my call: cube ±5 cm x/y, ±30° yaw; bowl ±3 cm; keep the cube–bowl
  layout physically valid and inside the real workspace). Keep the default env ranges for RL unchanged (add a
  recording-specific config or flag).
- Store frames compressed (my call: lossless PNG or `np.savez_compressed`, read back bit-exactly by `RawEpisode`);
  keep reading old `.npy` episodes.
- Before bulk recording, check the expert's success rate at 30 Hz with the wider ranges
  (`lab_place_expert.py --num_envs 16 --episodes 32`); failed episodes are kept separately, never exported.
- Record ~500 successful episodes in batches (overnight), each with seed and calibration recorded in the manifest.

### 2. Co-training export, training and inference
- Exporter: new mode taking any number of sim and real episodes with explicit held-out IDs per source (not "last of
  each"); writes `act-dataset.json` with counts, held-out IDs, `sim_only` when there is no real data, and the domain
  flag definition. Keep the existing 8+8 mode working.
- Domain flag: append one value to `observation.state` (my call: 0 = sim, 1 = real) for both training and inference;
  the 7+1 action stays unchanged. `act_runtime.py` and `lab_place_expert.py --policy` must set the flag (sim rehearsal
  uses 0; real read-only inference uses 1). Normalisation stats include the flag.
- Per-batch real share: LeRobot 0.6.1 has no per-source weighting; implement a weighted sampler (my call: a thin
  wrapper script around LeRobot's training loop, or a LeRobot sampler hook if one exists — check before writing) with
  `--real-share`. `train --save-freq N` for checkpoint selection.
- Held-out scoring (`evaluate-heldout`) reports per source (sim, real) and per phase, against hold-current-state.

### 3. Training runs
- Sim-only baseline: 500 sim episodes (held-out: 5, my call), up to 30,000 steps, checkpoints every 5,000; select the
  first that beats hold-current-state in every phase on held-out sim; 5+ closed-loop sim rehearsals (new seeds) with
  the existing `evidence` review and the meter.
- Co-training sweep (after real demos exist): real shares from the paper-3 range, e.g. {natural, 5%, 10%, 15%}
  (my call); same steps; select on held-out real first, then sim; rehearse in sim before any bench step.

### 4. OOD meter (`xarm_twin/act_ood.py`, numpy only; CLI in `scripts/act_pipeline.py`)
- History vector per row t ≥ T_ini (T_ini = 10 rows = 0.33 s): last T_ini states, last T_ini actions (action at row k =
  measured state at k + lead, the training definition, so demos and trials compare), current frames of both cameras
  area-downsampled to 16×16 RGB in [0, 1]. Future target: next T_f = 10 actions. Windows never cross episodes.
- Normalise each feature by the bank's mean/std (floor 1e-6), then scale each block (states, actions, images) by
  1/√(block size).
- Action-ridge metric (BPC eq. 12): L = (H Hᵀ + λI)⁻¹ H Uᵀ (primal or dual, whichever is smaller); λ by
  leave-one-episode-out prediction error on a log grid; λ on the grid edge raises. Distance d_i = ‖Lᵀ(z − h_i)‖².
  With ~500 episodes the bank is large (~120k windows): subsample windows for fitting and use a nearest-neighbour
  search that scales (builder's choice), documenting the subsampling.
- Per step: smallest and 5th-smallest distance; nearest window's episode/row/phase; per-block normalised distance to
  that window.
- Normal range: leave-one-episode-out on bank episodes plus held-out episodes; per phase 95th/99th percentiles of the
  smallest distance. The phase for a scored step is the **nearest window's phase** (trials record `unlabeled`).
  Out of range = above that phase's 99th percentile; departure = first of 5 consecutive out-of-range steps.
- Report per episode: `ood.json` (meter identity, normal ranges, first departure with dominant block, per-phase
  counts), `ood.csv` (per step: time, recorded phase, phase used, distances, threshold, flag, nearest episode/row/phase,
  block distances), `ood.png` (distance over time, log axis, phase bands, thresholds), `departure.png` (trial frames
  beside nearest demo frames).
- Sim-to-real gap: `ood-fit` on sim episodes, `ood-report` on real episodes (and the reverse); a summary table of
  distances per phase and per block for each direction.
- CLI: `ood-fit <output> <bank episodes...> --heldout <episodes...> --lead 1`; `ood-report <meter> <episode> <output>`
  (refuses an episode whose path or checksum is in the bank).

### 5. Real side (when unblocked)
- Jaw source decision by the user, then ~20 real demos: hand-guided in Manual Mode with cameras + `record_controller_report.py`,
  ingested with `ingest-report --camera-minus-report-s -0.0308` (session-01 pooled delay) and the jaw track.
- Wrist calibration by ChArUco (`docs/superpowers/plans/2026-11-30-wrist-charuco-calibration.md`) before relying on
  sim wrist images matching real.

## Testing
- Unit tests with synthetic data only: weighted sampler hits the requested real share (statistical tolerance);
  domain flag present and correct in export, held-out scoring and runtime; compressed frames round-trip bit-exactly;
  exporter held-out IDs respected; meter tests: identical episode scores zero and names itself; state offset flagged
  at the offset (state block dominant); image change flagged (image block dominant); a change irrelevant to futures
  scores lower under the learned metric than under plain distance; leave-one-out never includes the judged episode;
  `ood-report` refuses a bank episode; λ on grid edge raises.
- Full suite must stay green (`C:\IsaacLab3\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q`, 160 tests on
  2026-12-02).

## Decided by the user
- Keep ACT; borrow BPC ideas for the failed lift and OOD.
- Meter records only, for diagnosis afterwards.
- Meter approach B.
- Sim's role: data collection and pick-and-place rehearsal before deploying to the physical arm.
- Wanted the plan grounded in top-tier papers (above).

## My calls — confirm with the user before building
- ~500 sim demos (1,000 if time allows); ~20 real demos.
- Real share sweep {natural, 5%, 10%, 15%} (paper-3 range for 20/500 is ≈ 4–20%).
- Domain flag as an extra state value (0 sim, 1 real).
- Cube ±5 cm / ±30° yaw and bowl ±3 cm recording ranges.
- Compressed frame storage format.
- 5 held-out sim episodes; checkpoints every 5,000 steps; selection rule "beats hold-current-state in every phase".
- Meter T_ini = 10, T_f = 10, 16×16 RGB at the current row, 1/√(block size) weighting, departure = 5 steps over the
  per-phase 99th percentile.

## Estimated effort (given to the user 2026-12-02)
Code ≈ 2.5 days (sim side ½, co-training 1, meter 1); 500 sim demos ≈ 6 h; sim-only training ≈ 7 h (SO-101 reference,
not measured on this laptop); real prep ≈ 1 day bench; 20 real demos ≈ 3 h; sweep 3–4 × 7 h; evaluation ≈ ½ day.
About two weeks of calendar time. Steps 1–3 and the meter need no hardware.

## Left to the builder
Internal layout of new modules, the λ grid, nearest-neighbour data structure, plotting details, how the weighted
sampler hooks into LeRobot 0.6.1, batch scheduling for overnight recording.
