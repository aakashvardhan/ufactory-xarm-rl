# Pre-registered Causal Hypothesis and Disproof Criteria

Recorded **before** running any Isaac branching, sham, rescue, or reverse-injection experiment.

## 1. Causal Hypothesis

**The first correctable error causing the frozen real-only ACT policy (`baseline-s42/43/44`) to fail its grasp in Isaac is the sim-to-real visual observation mismatch (`S+S` Isaac renders replacing `R+R` real RGB8 frames) beginning at tick 0 (`t = 0.00 s`).**

Mechanism supported by the pre-intervention probes:
- At matched poses across the divergence window (`trial-00` and `trial-09`, ticks `0..70`, covering the active 10-tick action chunks), replacing `R+R` with `S+S` shifts the frozen policy's 7-joint predictions by `1.04°` (seed 42), `1.44°` (seed 43), and `1.70°` (seed 44), and flips seed 42's start-pose `J2` direction from `-0.61°` (upward `start_move`, matching GT `-0.57°`) to `+0.86°` (downward dive).
- Simultaneously, `S+S` injects a positive jaw bias at tick 0 (`-0.0192 -> +0.0154` on seed 42; `-0.0062 -> +0.0465`, max `+0.0580` on seed 44), which is amplified closed-loop by the jaw-input shortcut (`jaw_gain` 0.32–0.54) into mid-air jaw closure at ticks `0–58` (`0.00–1.93 s`), ~40 s before geometric cube entry (`tick 1257`, `41.90 s` in the positive control).
- Because both camera views exhibit structural/appearance/extrinsic mismatch (global training-set RGB affine color alignment worsens seed 42's start-sequence joint error from `0.88°` to `2.27°` and still collapses pre-close jaw prediction from `+0.2435` to `-0.0226`), the probe evidence does **not** support a purely pixel-statistics inference-time fix on the frozen real-only weights.
- Therefore, the single correction tested in Isaac is a **diagnostic rescue**: substituting time-aligned real pilot RGB8 frames (`R+R`) for the live Isaac renders (`S+S`) at the branch point (`tick 0`), while keeping all 7 joint angles and jaw closure **100% closed-loop from Isaac PhysX**. Because real reference frames are unavailable at Isaac inference, this intervention is pre-classified as a **diagnostic rescue** (not a deployable inference fix).

## 2. Experimental Branches (Isaac, branched at tick 0, `delta = 0` matching the positive control)

All branches start from the identical reset pose (`delta = 0`, matching `pilot-control-verified`), use the same frozen `baseline-s42` checkpoint (`outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model`), CPU PhysX at 120 Hz, 30 Hz control, and 3 Hz (`REPLAN = 10`) replanning:

1. **Unchanged branch (`unchanged`)**: Frozen `baseline-s42` closed-loop with live Isaac renders (`S+S`).
2. **Sham branch (`sham`)**: Identical branching wrapper and buffer round-trip as the rescue branch, but passes the live Isaac renders (`S+S`) through a lossless uint8 copy/no-op transform (leaving the sim-to-real visual gap intact).
3. **Correction branch — Diagnostic Rescue (`rescue_real_rgb`)**: Identical branching wrapper, but substitutes the time-aligned native real pilot RGB8 frames (`R+R` from `studio-jaw-pilot-01/cameras`, aligned to `trial-00.npz`) while keeping the 7-joint and jaw observations 100% closed-loop from Isaac PhysX.
4. **Reverse Injection (`reverse_inject`)**: Starts from the successful `pilot-control` replay (`trial-00` measured joints + jaw), and at every replan tick adds the exact frozen-policy sim-to-real visual error residual `delta_u(t) = pi(x_t, S+S(t)) - pi(x_t, R+R(t))` to the pilot's command chunk (`u_pilot + delta_u`).

We will also save raw Isaac RGB8 frames (overhead + wrist) around geometric entry and grasp on the rescue, positive-control, unchanged, and reverse-injection runs for independent blinded frame review.

## 3. Pre-registered Disproof Criteria (What Would Falsify This Hypothesis)

The causal hypothesis is **disproved** if **any** of the following occur:
1. **Unchanged failure to replicate**: The `unchanged` branch does not reproduce the original failure (early approach divergence `>5 mm` within `t <= 0.5 s`, early air-close before geometric entry, 0 force contact, 0 lift, 0 settle).
2. **Sham rescue**: The `sham` branch eliminates the early divergence (`tcp_div_5mm > 1.0 s` or no early air-close) or achieves cube contact/lift.
3. **Diagnostic rescue fails to fix the early divergence**: Under `rescue_real_rgb` (`R+R` frames with closed-loop Isaac proprioception), the arm **still** diverges `>10 mm` from the positive control within the first `2.0 s` (`t <= 2.0 s`) **or** issues a sustained close request (`jaw_cmd >= 0.05`) before `t = 40.0 s` (i.e., before geometric cube entry).
4. **Reverse injection fails to disrupt the positive control**: Adding the exact visual-error residual `delta_u(t) = pi(x_t, S+S(t)) - pi(x_t, R+R(t))` to the successful `pilot-control` replay **still** passes the proposed grasp-timing gate and settles the cube in the bowl for 1 s.

Note on partial rescue: If `rescue_real_rgb` **eliminates** the early tick `0–4` approach divergence and tick `58` air-close (and tracks the approach/descent cleanly) while final placement still fails later (e.g., due to closed-loop proprioceptive drift, jaw-input coupling at pre-close, or release/bowl alignment), that **supports** the hypothesis for the *first* correctable error and identifies the *next* failure downstream.
