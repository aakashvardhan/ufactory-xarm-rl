# Retrain to the handoff budget, then closed-loop in the camera-positioned scene (2026-12-04)

Training: identical to `qualification-heldout-01` (same split, dataset, seed, ACT options) except `--steps=5000
--batch_size=8` (40K samples, about 1.7 epochs; was 2K, 0.09). Command in `train-command.txt`, log in `train.log`.
Final training L1 about 0.11-0.12 (was 0.209).

## Held-out (009 and 010, estimated jaw labels; `evaluation.json`, scored with qualification-heldout-01/run.py)

| Checkpoint | ACT joint MAE (rad) | Hold joint MAE | ACT jaw MAE | Hold jaw MAE |
|---|---|---|---|---|
| old 1000 / batch 2 | 0.0196 | 0.0023 | 0.0207 | 0.0019 |
| new 1000 / batch 8 | 0.0204 | 0.0023 | 0.0188 | 0.0019 |
| new 3000 | 0.0115 | 0.0023 | 0.0242 | 0.0019 |
| new 5000 | 0.0119 | 0.0023 | 0.0273 | 0.0019 |

(009 shown; 010 matches.) Joint error improved by about 40%, but holding the current state is still about 5x better.

## Jaw-input gate (`attribution-5000.json`, same ticks and inputs as lift-diagnosis-01)

- Predicted jaw with jaw input 0, real images: start -0.023, approach -0.033 (pass, < 0.05).
- Jaw gain (output change per input change): start 0.32 (pass), approach **1.15 (fail, needs < 1)**.
- Better than before: the jaw now closes from the images. At pre-grasp and closing it predicts 0.23 and 0.20 with jaw
  input 0 (old: 0.08). Matched-state joint error is 0.4-1.0 deg (old: 1.0-1.8). At the 10 s pose the sim-image joint error
  is 1.12 deg (old: 7.05).
- Starting push with sim images is unchanged: +0.017..0.020 at start, +0.044..0.048 at approach. It now comes from the
  Isaac **overhead** view (real overhead + Isaac wrist gives -0.013 / -0.003).

## Closed loop (`isaac-camera-fixtures-60s/`), fixture positions from `assets/calibration/fixture_positions.json`

Same start pose and 60 s as lift-diagnosis-01 rollout C, with the frame-0 fix (frame-0 MAE vs a correct frame 0.45 / 0.56).
Jaw closes in the air: >0.05 at 1.8 s, >0.3 at 7.4 s, 0.455 final. The arm skips the demo excursion, heads to the
grasp region and parks from about 10 s with the gripper above the cube (J2 37.4 vs 42-43 deg, J6 62 vs 51-54 deg at the
real grasp). Cube moved 0.0 mm. Same failure as before: a positive starting push from the sim images, then jaw
feedback with gain >= 1 near approach.

Conclusion: retraining alone does not remove the jaw-input shortcut. The next change should target the jaw
observation (drop it from the policy input or add heavy noise to it during training), since the images now carry
the closing cue.
