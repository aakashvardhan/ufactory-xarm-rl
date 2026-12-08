# Why the 1000-step ACT checkpoint does not lift cube A in Isaac (2026-12-04)

Offline only. No bytes were sent to either arm. Checkpoint, start pose and repo scene were not changed. Moving the cube
was done only as a labelled counterfactual (B, C), via runtime overrides in this folder.

Checkpoint: `qualification-heldout-01/fit/checkpoints/001000/pretrained_model`. Reference: `studio-jaw-pilot-01/episode`
(30003 report joints, **measured** Studio jaw encoder 850 open / -4 closed). The other 7 training episodes and both
held-out episodes (009, 010) carry **estimated** jaw labels: the pilot trace copied between Blockly motion boundaries
(`qualification-heldout-01/split.json`). Their jaw curves are identical to the pilot's by construction.

## Files

| File | What it shows |
|---|---|
| `overlay-start.png` | Real vs Isaac views at matched start joints. Projected Isaac cube (red) vs demonstrated grasp location (green), using the Isaac camera matrices read back at this pose (`qualification-live-isaac-01/diagnosis/start-refreshed/pose-audit.json`). |
| `trace-jaw-cube.png` | Measured pilot jaw, replay A/B jaw, ACT predicted and measured sim jaw, cube height and J2/J6, all on one 30 Hz time axis. |
| `A-fixed-scene/` | Contact-enabled Isaac replay of the pilot (next measured state as target, measured jaw), repo scene. |
| `B-cube-at-grasp/` | Same replay, cube moved to the demonstrated grasp spot (counterfactual). |
| `C-policy-cube-at-grasp/` | One closed-loop ACT rollout, identical to `qualification-live-isaac-01/isaac-105s` except for the cube (60 s). |
| `attribution.json` | ACT predictions at 10 matched pilot ticks with image source and jaw input varied. |
| `check-replayA-frames.png` | Frame 0 of every Isaac playback is a stale default-pose render (rows 1 and 6 are the replay and the original rollout). |
| `replay_real.py`, `attribute.py`, `policy_cube_at_grasp.py`, `make_figures.py` | Reproduce everything (commands in each docstring). |

## Evidence

1. **The Isaac cube is not where the demonstrations grasped it.** The 30003 controller TCP at the pilot's grasp tick is
   (622.2, -58.2, 17.2) mm, identical in three separate recordings (pilot, q002, q009; distinct report hashes). The
   Isaac cube (`assets/calibration/tabletop_scan.json`, 2026-11-12) sits at (640.9, -219.8) mm in the same robot frame:
   **163 mm away**. Release TCP lands 15.5 mm from the scanned bowl, so the bowl is consistent. Candidate-001's
   reference photo shows cube A on its orange pickup outline. The empty blue corner marks are the old scan spot.
2. **Camera residuals near the grasp** (eyeballed against real cube and gripper, Isaac matrices). Wrist camera: the demonstrated
   grasp location projects onto real cube A within ~35 px, and the Isaac cube lands at the image edge on the blue marks.
   Overhead camera: the gripper and grasp location project ~110-120 px from their real positions (separate overhead
   extrinsic or base-yaw error). Overhead back-projection is therefore not used for placement.
3. **The reference motion cannot lift the Isaac cube (A).** Joints track the measured pilot to median 0.10 deg (max 0.43),
   jaw to within 0.05. The cube moves 0.0007 mm. The jaw closes on air.
4. **The reference motion does lift it when the cube is at the grasp spot (B).** TCP arrives 0.8 mm from the cube centre
   (independent check of the controller-TCP mapping). The measured jaw trace stalls on the 58 mm sim cube at 0.389 (real
   0.396). The cube rises 99 mm (>20 mm at 49.7 s), is carried 180 mm and ends in the bowl, 17 mm from its centre. Jaw
   mapping and contact physics are adequate.
5. **First divergence of ACT from the reference is tick 1 (t = 0.03 s).** J6 drops 1.3 deg while the reference holds still
   for 1.2 s. By 1-2 s J2 moves the opposite way (+6.8 deg toward the grasp, where the reference rises into its
   excursion). The jaw leaves 0 at 0.13 s, passes 0.1 at 2.1 s and plateaus at 0.42 by 7-8 s. The arm then freezes for the
   rest of the run, 2-4 deg per joint short of the grasp joints. The first chunk was predicted from the stale frame-0 render.
   With real images at the real start frame, the probe gives the same grasp-ward direction (joint MAE 1.79 deg vs hold
   0.00003). So the departure is a policy property, not caused by the sim images.
6. **What moves the prediction** (`attribution.json`, real state at each tick).
   - Geometry (A vs B, materials fixed): no effect, under 0.003 jaw and 0.16 deg. ACT ignores where the sim cube is.
   - Materials (B vs real, geometry about fixed): the largest image effect. At the 10 s excursion pose, joint MAE is
     7.05 deg with sim images vs 1.64 deg with real ones. The single-view swap puts it on the **Isaac wrist view**:
     real overhead + Isaac wrist gives 7.12, Isaac overhead + real wrist gives 1.74.
   - Jaw state input: the largest effect overall. With real images, jaw input 0 vs 0.41 changes the predicted jaw from
     0.005 to 0.22 at start and from 0.029 to 0.44 at approach. Images change it by at most 0.03. Near the grasp the
     output follows the input with gain >= 1, so a small closure seeded by the sim wrist bias (0.017-0.028 vs 0.005 real)
     keeps closing.
7. **Closed-loop control (C): correcting the cube alone changes nothing.** Over 60 s, C stays within 0.69 deg / 0.010 jaw
   of the original rollout. Same air-close (jaw >0.3 at 7.1 s, final 0.427) and freeze. The cube does not move.
8. **The checkpoint is barely trained.** `train.log`: 1000 steps of batch 2 is 2K samples, 0.09 of one epoch over 22,986
   frames, with final L1 0.209. On held-out (estimated jaw labels) its joint MAE is 0.0196 rad vs 0.0023 for hold-current-state.

## Conclusion

Two independent causes, each sufficient on its own:
- **Scene:** the Isaac cube is 163 mm from the demonstrated pickup spot, so even a perfect imitation closes on air (A vs B).
- **Policy:** the checkpoint (0.09 epoch) has learned jaw output ≈ jaw input. Its closed-loop jaw closes in the air
  within 7 s from a small image-seeded bias, then the arm settles at a fixed point. Cube position does not change
  this (C).

Uncertain:
- Whether the jaw runaway also happens with real images closed-loop. The seed bias is 3-5× smaller, but the gain is the
  same. Not tested: hardware rule.
- Whether more training removes the jaw-state shortcut or only reduces it.
- The cause of the ~110 px overhead residual (camera vs base yaw).
- The wrist residual (~35 px) is a visual estimate.
- Frame 0 of every Isaac playback is stale (default arm pose). This affected the first chunk of every rollout.

Next test (single highest value): retrain with the handoff budget (`--steps 5000 --batch-size 8`, about 1.7 epochs, same split).
Before any rollout, rerun `attribute.py` on the new checkpoint. Pass if, at the start and approach ticks, the predicted
jaw is under 0.05 with jaw input 0 and the jaw gain is below 1. Then repeat rollout C. Moving the repo's cube to
(0.1144, 0.0815) bench m is a validated precondition (B) that only the user can approve, since the scene is fixed.

## Follow-up: stale frame 0 fixed (TDD, 2026-12-04, uncommitted)

Root cause (`frame0_probe.json`): after `env.reset()` the joint state written to PhysX reaches the renderer only after a
physics step. Extra renders and forced sensor updates leave the creation pose (MAE ~10). One unheld step fixes the image
but moves the arm 1.5 deg. Fix: `xarm_twin/reset_render.py::settle_render_after_reset` holds the reset pose, takes one
rendered physics step and raises if the arm moved > 1 mrad. `Capture.begin()` calls it before frame 0, so every recording,
replay and policy rollout is covered. Tests: `tests/test_act_sim_reset_render.py` (4, each seen failing against a wrong
implementation). Suite 167 passed. In Isaac (`verify_frame0.json`): frame-0 MAE vs a correct frame 1.51 / 1.30
(was 10.33 / 10.00), arm moved 0.0 deg. Episodes recorded before this fix keep their stale frame 0. The fix adds one physics
substep (1/120 s) before frame 0.
