# Hand-guided cube A to bowl B

Take 02 meets the visual success criterion. The gripper clears bowl B, and both views show the cube settled inside the bowl from 51 s through the end of the video at about 57 s. This establishes a physical visual reference. The files contain the two timestamped RGB streams. Measured joint positions, gripper feedback, and the exact instant of the jaw command cannot be established from this capture.

| Take | Visual outcome | Evidence |
| --- | --- | --- |
| 01 | Incomplete | Both views go dark early in the take. The overhead view still shows the cube on the table at 44 s. |
| 02 | Successful placement | The overhead view shows the cube traveling with the gripper and then resting in the bowl after retreat. |

| Phase | Approximate elapsed time in take 02 |
| --- | --- |
| Start pose visible before motion | 0–12 s |
| Approach and grasp pose | 14–22 s |
| Cube lifts and moves toward the bowl | 22–24 s |
| Placement and release window | 38–45 s |
| Retreat with bowl visible again | 46–51 s |
| Cube settled with gripper clear | 51–57 s |

The [phase comparison](../take-02-phase-comparison.jpg) uses frames from take 02 and the [successful Isaac Lab expert](../../camera-optics/production-pilot-evidence/synchronized.mp4). The real wrist sees cube A before the approach and throughout the carry. At the sampled simulated start and lift poses it sees mostly the table. The operator guides the real gripper back away from the bowl after releasing the cube. The simulated retreat lifts directly above the bowl and holds there. These observations identify the starting arm pose, grasp approach, and post-release waypoint as comparison targets. The paired frames compare task phases and do not provide metric pose or motion estimates.

The [camera audit](audit.json) records the offset from each video frame to its source row. The wrist is rotated 180° for playback. The native capture retains the original RGB orientation.

Run from the repository root to reproduce the synchronized video and audit in a fresh directory.

```powershell
.venv/Scripts/python.exe scripts/act_pipeline.py camera-evidence outputs/act/real-reference/capture-02 outputs/act/real-reference/take-02-review-copy
```
