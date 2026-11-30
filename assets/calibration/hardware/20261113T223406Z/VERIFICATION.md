# Hardware verification — 2026-11-13

Status: **partial verification; physical inspections and assembled-tool measurements remain pending**.

Controller capture: `2026-11-13T22:34:06Z` (approximately 14:34 Pacific). Gripper and camera checks followed
in the same session; these observations are not a simultaneous hardware snapshot.

## Live observations

| Item | Observed value | Verification boundary |
| --- | --- | --- |
| Physical controller | `192.168.1.220`, real-robot flag, connected | Controller-reported; physical nameplate cross-check pending |
| Robot | xArm7, seven axes, serial `XS130512J56A03` | Live identity report |
| Control box | Serial `AC130401A60008` | Live identity report; physical serial pairing not independently checked |
| Robot firmware | `2.7.1` | Controller reports separately identify Studio core as `2.7.0` |
| Mounting configuration | Angles `[0, 0]` degrees; gravity `[0, 0, -1]` | Upright configuration; actual level, rigidity and fasteners untested |
| Robot errors/warnings | `0 / 0` | Instantaneous report, not a functional or safety certification |
| Selected end effector | `gripper`; disabled; error `0` | Successful firmware and position reads establish communication |
| Gripper firmware | `5.2.1` | Live read, response code `0` |
| Gripper position | `553` in controller position units | Live read, response code `0`; jaw gap in millimetres unmeasured |
| Configured payload | `0.82 kg` | Setting read back; actual assembly not weighed |
| Configured COM | `[0, 0, 48] mm` | Flange-centred default tool frame; actual assembly COM unmeasured |
| Configured TCP | Translation `[0, 0, 172] mm`, RPY `[0, 0, 0]` degrees | Configuration agrees with project constant; independent TCP calibration pending |
| User/world offset | Six zeros | Controller setting |

The payload, COM and TCP exactly match UFactory's default Gripper preset. That is evidence of a configured
preset, not a measurement including the wrist camera, bracket, fasteners, adapters or held object.
UFactory defines payload as end-effector plus object and expresses COM relative to the default frame at
the flange centre. See [UFactory Studio settings](https://docs.ufactory.cc/user_manual/ufactoryStudio/7.settings.html).

`TCP_LOAD_KG` and `TCP_LOAD_COM` in `xarm_twin/assets.py` match the reported controller settings, but
the current project does not consume these constants elsewhere to author simulated mass properties.

## Cameras

| Serial | Model | Firmware | USB | Role evidence | Live frame check |
| --- | --- | --- | --- | --- | --- |
| `134322070512` | RealSense D435i | `5.17.0.10` | `3.2` | Inferred overhead from current wide view and prior tabletop scan | Passed |
| `250122074608` | RealSense D435i | `5.13.0.55` | `3.2` | Inferred wrist from current close view and historical bracket photograph | Passed |

Both probes used depth **848 × 480 Z16 at 30 FPS** and colour **1280 × 720 RGB8 at 30 FPS**.
Each received ten framesets. Profile-specific intrinsics, depth-to-colour extrinsics, depth scale,
frame numbers, timestamp domains, USB paths and sensor settings are saved in [cameras.json](cameras.json).
Some framesets reuse a frame from one stream; framesets are not claimed to be ten unique synchronized pairs.

The last raw depth frame had nonzero pixels covering approximately **88.5%** of the overhead view and
**69.2%** of the inferred wrist view. These fractions describe those views, not depth accuracy or pass thresholds.

The cameras have different firmware versions. Both operated with the existing workspace SDK during this
short check; long-duration simultaneous bandwidth, synchronization and firmware compatibility are not established.
No firmware update was performed. Role assignments await operator confirmation.

Current views: [overhead](134322070512_rgb.png), [inferred wrist](250122074608_rgb.png).

## Mounting, brackets and cables

Historical [IMG_2472](../../../photos/IMG_2472.jpeg) and
[IMG_2475](../../../photos/IMG_2475.jpeg) show the upright arm on a slotted mounting plate, a wrist camera
on a slotted metal bracket, a Tarion-branded articulated desk-clamp camera stand, and external/sleeved
cabling. The current overhead view also shows the wrist camera/bracket assembly.

Photographs establish visible presence and approximate arrangement. They do not establish bolt torque,
clamp preload, bracket rigidity, cable insulation condition, connector retention, strain relief or clearance
through the intended motion range. The authored scene base position `(0.701, 0) m` and yaw `180°` are
scene parameters and have not been independently surveyed in this task.

## Checks requiring physical evidence

- [ ] Cross-check physical arm/control-box labels and their pairing; record gripper model and serial.
- [ ] Inspect robot-to-plate and plate-to-bench attachment; verify base orientation and bench rigidity.
- [ ] Inspect gripper/flange and wrist-camera bracket fasteners; record play or adjustments.
- [ ] Inspect overhead clamp, stand joints and ball head for security and sag.
- [ ] Inspect cable/connectors, retention, insulation, strain relief and motion clearance.
- [ ] Measure or provide validated identification of the complete flange-carried tool mass, including camera and bracket.
- [ ] Determine its COM in flange coordinates, with method and uncertainty; distinguish loaded/unloaded conditions.
- [ ] Confirm serial-to-role camera assignments.

No physical checks are signed off yet. Automatic payload identification involves arm motion and was not run.

## Additional recorded observations

- Collision sensitivity is configured at **1**. The manufacturer recommends not lowering it below **3**;
  this is recorded for operator review and was left unchanged.
  [Manufacturer reference](https://docs.ufactory.cc/user_manual/ufactoryStudio/7.settings.html).
- Controller time was `2026-11-14 06:36:39`, while host receipt was on `2026-11-13` in UTC. The controller's
  timezone and clock offset are unverified. Both time sources are retained independently.

## Evidence and reproducibility

- [verification.json](verification.json): structured findings and pending checks.
- [controller.json](controller.json): named controller fields and device identity.
- [arm_reports.jsonl](arm_reports.jsonl): original timestamped Studio reports.
- [arm_capture_manifest.json](arm_capture_manifest.json): controller capture timing and provenance.
- [gripper.json](gripper.json): exact read queries and responses; automatic error clearing was false.
- [cameras.json](cameras.json): camera enumeration, sensor settings and frame probes.
- [checksums.json](checksums.json): SHA-256 hashes of machine-readable evidence and captured images.

Robot capture: `scripts/record_arm_trajectory.ps1 -Label hardware_inventory`.
Gripper reads: `scripts/diagnostics/read_gripper.ps1 -OutputFile <path>`.
Camera inventory: `scripts/diagnostics/inspect_cameras.py --sdk-path logs/camera_sdk --output <directory> --probe-frames`.

No robot or gripper motion commands, enables, error clears, payload changes, mounting changes or firmware
updates were issued. Camera streams were opened sequentially for the probe and stopped afterwards;
no sensor options were explicitly written. This is an inventory and limited operational check.
