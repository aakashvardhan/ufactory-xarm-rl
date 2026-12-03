# xArm7 handoff: repeatability, real-to-sim, and ACT

**Paste into the next chat:** “Continue the xArm7 work from `docs/superpowers/handoffs/2026-12-03-xarm7-repeatability-and-act-handoff.md`. Read the repo instructions first, then resume the qualification setup and the agent harness.”

Date: December 3, 2026 (Pacific). Workspace: `C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl`. This handoff covers the newer bench results. Read it alongside [AGENTS.md](../../../AGENTS.md), [CLAUDE.md](../../../CLAUDE.md), the [previous handoff](2026-12-02-session-handoff.md), and [ACT_HANDOFF.md](../../../ACT_HANDOFF.md).

## Goal and current status

The Friday MVP is a repeatable physical **cube A to bowl B** cycle using native UFACTORY Studio Blockly. The user also wants to reuse the real data to close the real-to-sim gap, generate additional Isaac Lab data, and potentially co-train ACT. They asked for an agent harness for that workflow. The Blockly demo and any later ACT evaluation are separate.

- **One loaded automatic cycle succeeded.** `trial-loaded-001` reached all eight motion targets in 90.8 seconds. Both cameras show lift, carry, release, and the cube stationary in B at +1 and +4 seconds after retreat. The two-view video was rendered and decoded successfully. This development run predates the settings freeze and does not count toward qualification.
- **The empty dry run and automatic arm reset passed.** The operator confirmed the dry run cleared fixtures and cable. `trial-reset-001` reached all four targets in 41.9 seconds and finished at the tested approach above A. The normal reset was tested from above B. Recovery from an interrupted move was documented and has yet to be rehearsed.
- **Repeatability is prepared, with zero qualification attempts started.** Both archives are pinned and the live controller readback matched the pick-and-place settings. Stationary setup views from both cameras are saved. The overhead view shows cube A and its orientation by the orange pickup outline and bowl B partly obscured by the arm/cable. The wrist view shows the bowl and rim. The operator still needs to verify placement on the marks, physical camera mounts, lighting, and stop/recovery.
- **Harness implementation and ACT co-training are pending.** The recommended first scope is intake, audit, matched Isaac replay, and comparison using one recorded run. A measured jaw trace and a verified camera-to-report alignment for this setup remain dependencies for ACT ingestion. The [co-training design](../specs/2026-12-02-act-sim-real-cotraining-design.md) remains a draft.

## Files and bench references

Evidence root: [outputs/mvp-friday/20261202-200941](../../../outputs/mvp-friday/20261202-200941/). It is git-ignored. The following files are in that folder.

| Artifact | Path relative to the evidence root |
|---|---|
| Verified pick-and-place export | `program/development-003/blockly-mvp_cube_to_bowl_v01.tar.gz` |
| Separate tested arm reset | `program/reset-development-001/blockly-mvp_arm_reset_v01.tar.gz` |
| Candidate, checksums, and Studio readback | `qualification/candidate-001/candidate.json` and `studio-qualification-readback.jsonl` in the same folder |
| Operator setup and stop/recovery checklist | `qualification/candidate-001/bench-check.md` |
| Two setup reference views and assessment | `qualification/candidate-001/setup-camera-check-01/` |
| First loaded run, raw data and outcome | `trial-loaded-001/` with `cameras/`, `controller-report/`, `outcome.json`, and `review/synchronized.mp4` |
| Automatic dry run and normal reset | `trial-dry-001/`, `trial-reset-001/` |
| Trial log | `trials.csv` |

Last verified Studio arm state after the loaded run: **Normal / Position**, zero errors/warnings, retreat over B at TCP **[632.4, 92.2, 118.0, 175, 0.6, −2.9]** (mm, degrees). This is a past observation. Verify live position and whether the gripper is empty before any new movement. Later camera snapshots show cube A back on the table and B empty. The reset expects the verified B retreat posture and an empty open gripper, then returns to approach joints **[2.9, 33.8, −9.0, 101.4, 0, 67.4, −1.5]°**. From the approach, the pick-and-place program first performs the previously tested joint move to start.

Active unit: xArm7 `192.168.1.220`, firmware 2.7.1, Studio 2.7.0. Profile `gripperwristcam`: payload 0.962 kg, COM [4.95, 5.73, 57.75] mm, TCP [0, 0, 172, 0, 0, 0], zero base offset. The pick-and-place script reapplies 10 mm/s and 50 mm/s² Cartesian, 5°/s and 20°/s² joint. Reset uses 5 mm/s Cartesian. Jaw commands are 850 open, 300 grasp, 775 release at speed 1000 in Studio units. These are commands, not measured jaw positions. Overhead D435i: `134322070512`. Wrist D435i: `250122074608`. Raw recording is 640×480 RGB at 30 fps.

## Resume in this order

1. **Finish the physical check.** Use the saved camera references and have the operator confirm fixture marks, cube orientation, camera mounts and lighting. Rehearse Studio STOP with the empty arm moving in clear space under operator supervision. After a stop, log the interrupted attempt, resolve the cause, check the actual pose and any held cube, and return along an assessed route. Use the reset script only from its verified preconditions. Start a fresh run from the verified approach. The physical E-stop is for immediate danger or a failed software stop. Follow the lab's safe access procedure before reaching into the workspace.
2. **Freeze the qualification settings and collect ten attempts.** Keep the candidate program, settings, fixture marks, and cameras fixed. Use separate attempt directories and retain all attempts. Pass at **9/10 with the final 3 successful**. Success requires verified lift, placement, gripper clear, and the cube settled in B for at least one second. An interrupted attempt or missing evidence stays in the log. The draft session manifest and settings template still need final reconciliation, including a settings digest for qualification rows.
3. **Build the first harness slice against `trial-loaded-001`.** Reuse `scripts/act_pipeline.py`, `xarm_twin/act_report.py`, and the Isaac rendering/replay entry points. Register immutable raw inputs, audit timestamps, camera coverage and resets, then compare both rendered views and measured arm motion by phase. Save reproducible commands and trace derived records back to raw rows. Test geometry and timing on held-out data before tuning contacts or scaling sim. Keep hardware motion outside the harness. The receive-only controller report has no jaw value. Verify a measured jaw source or an independently validated image-based estimate before treating an episode as ACT-ready. Preserve command values separately. Avoid reusing earlier fixed-camera extrinsics without checking them because the overhead camera was moved.
4. **Evaluate displaced cubes in a separate block.** The [updated Friday plan](../plans/2026-12-02-friday-pick-place-mvp.md#follow-on-evaluate-displaced-cube-pickup) specifies the original pose plus four measured translation offsets, three attempts each, with rotation tested separately. Score a pickup when the cube clears the table and stays held for at least one second. Score placement separately. Use newly taught Blockly moves for supervised feasibility and sim comparison. Reserve entire poses or sessions for ACT evaluation without waypoint edits. Use a small sim pilot to validate export and replay first, then compare a sim-only baseline with any approved co-training run.

## Operating constraints and recorder notes

- The human operator controls Studio motion. Never command either arm without explicit user approval. Approved controller telemetry is receive-only on `.220:30003`. The Studio status read used in this session is observational. Port 502 and the other arm `.241` are outside the approved workflow. Do not use **Initial Position** as an unverified return route.
- Use the repo `.venv\Scripts\python.exe` and the existing camera SDK at `logs/camera_sdk`. Run the existing camera CLI with `--operator-start --operator-stop --seconds 300` in an interactive console and the controller report in a separate console. Wait for fresh frames and checked pose before the operator presses Play, then keep recording until after retreat and settling. Camera SDK and network access can require Windows sandbox escalation. See [the Friday plan's capture appendix](../plans/2026-12-02-friday-pick-place-mvp.md#appendix-b-capture-one-physical-trial).
- Keep all raw evidence and unsuccessful attempts. Never delete `outputs/`. Do not commit or push unless asked. Preserve the unrelated `My-Skills-on-Claude/` folder and do not copy code from the unlicensed `madang6/bpc` repository.
