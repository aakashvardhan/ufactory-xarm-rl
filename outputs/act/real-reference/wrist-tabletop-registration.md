# Wrist camera tabletop registration

The real pre-grasp tabletop appears **75–95 pixels lower** than Isaac Lab predicts at the recorded joint angles. This range is the span of the median vertical offsets across three reference images. The cube's visible lower edge is 76 pixels lower in the same pair of wrist frames. The parked capture has a median tabletop error of 20–26 pixels across two references.

The Isaac Lab camera pose and the independent projection from Studio's TCP reading use the same existing mount calibration. Their median point predictions differ by 7–9 pixels at pre-grasp and about 1–2 pixels at the parked pose. These checks locate the larger discrepancy in geometry shared by the two predictions or the bench reference. The bench points cover only part of the image, so the measurements establish the direction and scale of the discrepancy at the observed tabletop landmarks.

The [overlay](wrist-tabletop-registration.png) shows both poses using the same calibrated overhead RGB-D reference. The [pre-grasp audit](pregrasp-confirmed-20261129-203245/tabletop-registration/tabletop-audit.json) used four to six held-out correspondences per reference. The [parked audit](pregrasp-capture-20261129-202937/tabletop-registration/tabletop-audit.json) used four to seven. Each audit's directory contains CSV rows with the measured pixel, the two projections, and the correspondence checks.

The [cross-pose check](wrist-tabletop-mount-cross-check.json) fitted a rigid camera correction to one pose at a time using only training landmarks from the calibrated overhead reference. The parked correction left 89 pixels of median error at pre-grasp. The pre-grasp correction left 19 pixels at the parked pose. A calibration update should be tested across poses with known bench landmarks.

Run from the repository root in fresh output directories to reproduce the camera readbacks, overlays, and landmark audits.

```powershell
$real = 'outputs/act/real-reference'
$parked = Join-Path $real 'pregrasp-capture-20261129-202937'
$pregrasp = Join-Path $real 'pregrasp-confirmed-20261129-203245'
$isaac = 'C:/IsaacLab3/.venv/Scripts/python.exe'
$python = '.venv/Scripts/python.exe'
& $isaac scripts/diagnostics/render_studio_pose.py $parked (Join-Path $parked 'tabletop-render-copy') --fixed-cube
& $isaac scripts/diagnostics/render_studio_pose.py $pregrasp (Join-Path $pregrasp 'tabletop-render-copy') --fixed-cube
& $python scripts/diagnostics/check_wrist_tabletop.py (Join-Path $parked 'tabletop-render-copy') (Join-Path $parked 'tabletop-registration-copy')
& $python scripts/diagnostics/check_wrist_tabletop.py (Join-Path $pregrasp 'tabletop-render-copy') (Join-Path $pregrasp 'tabletop-registration-copy') --parked-top (Join-Path $parked 'tabletop-render-copy/top_cam-real-usb.png')
```
