# Why ACT follows its jaw input

The offline comparison is complete. All five changes and the baseline were evaluated across seeds 42, 43, and 44. No change passed. The run ledger contains 143 complete Isaac trials, with at least 21 per change. Each variant went 0/21 on the seven matched perturbations per seed. The conservative 95% interval is 0–41% for each variant when the shared perturbations are treated as clusters. [Per-seed Wilson intervals, transfer gates, and recorded scores](RESULTS.md)

The saved training table has 22,986 rows across eight episodes. All 22,978 within-episode pairs have an action exactly equal to the next observed state. Holding the jaw is within 5% of full travel on all next-tick targets and 98.2% of sampled ten-tick targets. Seven training jaw tracks were time-warped from the same pilot. The jaw input consequently supplies a strong cue to both the current encoder reading and the future part of the command sequence.

At fixed raw images and seven joint angles, changing the baseline jaw input from 0 to 0.41 moves the mean of its first ten jaw targets from about −0.022 to 0.117 at the start of held-out 009, and from 0.210 to 0.432 just before closing. The pre-grasp output at zero shows that the other observations also cue closing. The counterfactual establishes a shortcut, and the independent observation-neighbour audit shows where it matters.

On the same pre-close frame from held-out 009, the baseline output-to-input slope is 0.539, 0.221, and 0.356 at seeds 42, 43, and 44. The first sustained command is early on both held-out sequences at all three seeds. Jaw-input sensitivity and premature closing therefore replicate under the original recipe.

| Scope | Near matches at +10 ticks | Jaw movement disagreements | Joint movement disagreements | Jaw movement disagreements when the current jaw also matches within 5 pulses |
|---|---:|---:|---:|---:|
| All | 6,333 of 7,667 | 67 | 80 | 42 of 6,209 |
| Within one second of close | 160 of 160 | 37 | 0 | 25 of 125 |
| Within one second of release | 160 of 160 | 19 | 0 | 17 of 143 |
| Arm still | 738 of 762 | 61 | 10 | 37 of 634 |
| Still after retreat | 311 of 311 | 0 | 0 | 0 of 311 |

Each anchor uses its closest match from another training episode. Features come from separate ImageNet ResNet-18 embeddings for the two original RGB8 streams. A near match has no joint differing by more than 1° and cosine distance at most 0.03 in each view. A jaw disagreement is a difference above 42.7 encoder pulses in the upcoming movement relative to the current jaw. A joint disagreement is a difference above 1° in upcoming movement on any joint. Tightening those observation thresholds to 0.5° and 0.015 keeps all 37 ten-tick close disagreements. These are examples of empirical ambiguity at the specified resolution. The transferred labels can create or hide some conflicts.

For example, pilot row 1374 and qualification 003 row 1335 have identical parsed joint angles, cosine distances 0.0045 overhead and 0.0080 wrist, and current jaw values 848 and 850. In the next ten ticks, the pilot encoder moves from 848 to 850 while 003's transferred label moves from 850 to 732. The two observations are 0.063 s and 0.486 s into the same still-after-descent phase. The disagreement occurs even with the current jaw available.

[Ambiguity and timing figure](ambiguity-and-jaw-timing.png) · [Per-row ambiguity map](audit/ambiguity-map.csv) · [All phases and horizons](audit/ambiguity.json)

## Smallest intervention tested

Masking the normalized jaw input to zero eliminated its counterfactual influence at all three 5,000-step seeds. The model still requested closure about 0.75 s before the close window in both held-out recordings at seeds 42 and 44, and about 1.08 s early at seed 43. The first randomized seed-42 rollout closed in the air at 0.33 s and timed out without finger–cube contact. That trial fails both timing measures. All three masked seeds missed the matched-camera gate. Their wrist-only p90 jaw gaps were 0.186, 0.294, and 0.186 travel, compared with 0.029 for the saved baseline.

[Seed 42 recorded score](mask-jaw-s42-recorded.json) · [Seed 43 recorded score](mask-jaw-s43-recorded.json) · [Seed 44 recorded score](mask-jaw-s44-recorded.json) · [First full-duration masked rollout](rollouts-cpu-projected-cube/mask-jaw-s42/rollout-00.json)

The fixed first seven perturbations at each of the three masked seeds produced 0/21 successes. Each seed's Wilson interval was 0–35%. The rate averaged over the three seeds was 0%, with a conservative 95% cluster-boundary interval of 0–41% across the seven shared perturbations. All 21 commanded closure before geometric entry and recorded no finger–cube contact. The shortcut is gone from the model's input path. The grasp behavior still fails the timing and success gates.

## Reference against the original sources

The archive SHA-256 is `2d4c5ad10fdefe451da6b672b84ddf1707c0b7f69067de98942b3f72ae24e4ac`. The program opens to 850 after the initial joint move, requests 300 when the descent finishes, and requests 775 after lowering over the bowl. All three gripper blocks wait. The raw 30003 stream brackets each gripper command between arm-motion blocks. It provides no gripper measurement or exact dispatch time. Relative to first arm motion, the close window is 44.795–46.333 s on the pilot and 43.121–44.650 s on held-out 009. The parser matched the two joint endpoints and six Cartesian endpoints to the program.

The pilot encoder first moves 25 pulses toward closed at 45.420 s, with request and reply stamps at 45.413 and 45.428 s. Its carry reading is 498 pulses at the median, with the middle 90% at 498–499. The raw encoder query shows a different value from the requested target of 300. The pilot reopens at 82.336 s by the same 25-pulse threshold. The seven training copies and two held-out copies carry labels derived from this one trace. `measured` is missing in the independent audit for every copied episode.

The audit independently parses each 135-byte packet and uses the receive-byte offsets and local arrival minima to reconstruct time. It reads wrist and overhead frame-clock stamps from the original captures, pairs them within half a frame, and applies the saved 46.375 ms wrist camera-to-report offset. That offset and the fixture coordinates remain dependencies on prior calibration. The raw query timestamp bounds describe sampling uncertainty and do not determine physical contact timing.

[Timed Blockly, measured pilot, and estimated label provenance](reference-verified/reference.json) · [Training table and source-frame preflight](preflight.json)

## What the simulator comparison means

The saved baseline, seed 42, starts closing 0.41–0.42 s before the Blockly close window on both held-out raw recordings, using the current frame as the command-issue clock. The temporal ensemble at seed 42 moves these two events into their reference windows, 0.42 and 0.35 s after descent ends. At 18 matched pre-close states, the absolute seven-joint pose mismatch was below 0.001°. Overhead substitution changed p90 joint targets by 0.41° and jaw targets by 0.067 travel. Wrist substitution changed them by 1.54° and 0.029 travel. Both combined changed them by 2.84° and 0.114 travel and flipped two close decisions. The preregistered limit is 1° and 0.05 travel with no close-decision flips. The baseline fails the transfer gate. The camera swap measures fresh chunks at matched snapshots. Temporal smoothing over a moving trajectory is evaluated in the recorded and closed-loop runs.

The independent raw-pilot replay placed and settled the cube after retreat. The projected grasp corridor admitted the cube at 41.90 s, the first sustained command was at 46.40 s, measured closure crossed 5% at 46.47 s, and the finger sensor first exceeded 0.2 N at 46.97 s. The forward replay passes the geometric timing test and fails the literal first-force-contact timing test by 0.50 s. The two checks answer different questions. A physical grasp can begin with the cube between the open fingers and register force later as a finger reaches its face. Changing the acceptance gate to permit that interval would require an explicit decision.

[Matched-state action comparisons](baseline-s42-gap.json) · [Baseline recorded score and jaw counterfactual](baseline-s42-recorded.json) · [Recorded temporal ensemble](ensemble-s42-recorded.json) · [Contact positive control](pilot-control-verified/result.json) · [Preregistered protocol](PROTOCOL.md) · [Rollout and ablation table](RESULTS.md)

## Independent checks pending approval

1. **Read-only bench shadow run.** Record untouched RGB8 camera frames and clock stamps, plus a receive-only 30003 stream, while the operator hand-guides and operates the jaw. Score saved requests and align the first sustained predicted closure to independently annotated cube entry into the fingers. A separately clocked witness video with two reviewers can establish visible timing. 30003 carries no jaw position or force, so visible annotations alone leave exact first contact and measured jaw travel unverified. Include small off-centre placements and a pass with the cube absent to distinguish timing from visual contact cues.
2. **Independent fixture survey.** Use a square and calipers or a portable metrology instrument referenced to the robot base and two fixed bench datums. Record cube and bowl centre XYZ, cube yaw, and repeatability. Repeat the identical simulated perturbation IDs with those centres to quantify sensitivity to the camera chain. The survey requires a separate approval before bench work.

## Reproduce offline

Run from the repository root using the existing local Python environments and the locally cached Isaac USDs and ImageNet weights. The original recordings, including the read-protected camera folders, must be readable. Commands perform offline file processing, training or simulation only. Headless Isaac needs access to its local runtime cache.

Source revisions were repository `d6812a8c0a38fca9b72c7ff524276e5a136bb57f`, editable LeRobot `a99f1f756d19ca61c472414720af7aedb748418d`, and Isaac Lab `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. The local lab fixture change and camera position file are part of the simulation inputs. The training environment uses torch 2.11.0+cu130, torchvision 0.26.0+cu130, PyAV 15.1.0, and datasets 4.8.5.

```powershell
$experiment = 'outputs/act/jaw-causality-01'
$act = '.venv/Scripts/python.exe'
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$kit = '--/app/extensions/registryEnabled=false --/app/telemetry/enabled=false'

& $act -u "$experiment/raw_audit.py" "$experiment/audit"
& $act -u "$experiment/raw_audit.py" "$experiment/reference-verified" --reference-only
& $act -u "$experiment/preflight.py"
& $act -u "$experiment/evaluate.py" prepare-matched
& $isaac -u "$experiment/sim.py" matched "$experiment/matched-isaac.npz" --visualizer none --kit_args $kit

# Optional bit-exact training cache. The preflight compares 96 actual dataset rows per camera.
& $act -u "$experiment/cache_decoded.py"
& $act -u "$experiment/sweep.py" --stages fit recorded --wait-active
& $act -u "$experiment/sweep.py" --queued-rollouts
& $act -u "$experiment/sweep.py" --summary-only
& $isaac -u "$experiment/plot_audit.py"

# Positive control using the independently reconstructed measured pilot trajectory.
& $isaac -u "$experiment/sim.py" pilot-control "$experiment/pilot-control-verified" --device cpu --visualizer none --kit_args $kit
& $act -u "$experiment/verify_bundle.py"
```

The sweep reuses the saved 5,000-step recipe checkpoint at seed 42 and trains the other weights locally. The temporal ensemble reuses the baseline weights of each seed. The simulator starts with the same first seven perturbations per seed and uses the same 20 fixed perturbation IDs for promotion tests. The trimmed fit removes redundant observation anchors from sampling while preserving contiguous future chunks. The jaw-masked checkpoint requires the normalized jaw mask at inference as used by `evaluate.py`.

The resumed seed-42 jaw mask fit restored optimizer and RNG state from step 2,000 and resumed the sampler at epoch 0, sample 16,000. It reads the cached PyAV RGB8 output for the remaining updates. The cache records its source video hashes and exact pixel verification for sampled rows. Raw-frame training uses the saved RGB8 arrays directly with the same per-row mapping and normalization.

The older rollout driver started an additional seed-42 mask trial at perturbation 11 after completing the seven-per-seed comparison. That extra trial was interrupted once the comparison and ineligibility were confirmed. The eleven completed seed-42 trials remain in the ledger. The interrupted trial is excluded from the rates.
