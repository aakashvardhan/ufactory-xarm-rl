"""Compare ACT predictions with camera source varied at fixed arm states."""

import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[3]))
os.environ["HF_HUB_OFFLINE"] = "1"

from scripts.diagnostics.render_studio_pose import render, write_comparison
from xarm_twin.act_data import CAMERAS, RawEpisode

ACT = OUT.parent.parent
REAL = ACT / "qualification-e2e-01/episode-09"
SIM = OUT.parent / "isaac-105s/policy"
CHECKPOINT = ACT / "qualification-heldout-01/fit/checkpoints/001000/pretrained_model"
PREGRASP_INDEX = 1335  # 44.5 s, just before qualification 009's estimated jaw starts closing.


def render_pose():
    import torch  # Load before Kit.
    import h5py  # Load before Kit's HDF5 DLL on Windows.
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg
    from xarm_twin.act_sim import ActSimCfg, CAMERA_ENTITIES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["render", "render-start"])
    add_launcher_args(parser)
    args = parser.parse_args()

    real = RawEpisode(REAL)
    index = 0 if args.mode == "render-start" else PREGRASP_INDEX
    state = real.samples["state"][index]
    images = real.images(index)
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    for name in CAMERA_ENTITIES.values():
        getattr(cfg.scene, name).update_latest_camera_pose = True
    cfg.scene.object.spawn.collision_props = CollisionPropertiesCfg(collision_enabled=False)
    cfg.scene.object.spawn.rigid_props = RigidBodyPropertiesCfg(disable_gravity=True)
    with launch_simulation(cfg, args):
        simulated, report = render(cfg, state)
        if report["simulated_cube_motion_since_reset_mm"] > 0.1:
            raise ValueError("The fixed cube moved during the comparison.")
        report.update({"real_frame": index, "state": state.tolist(), "cube_fixed_at_surveyed_start": True})
        write_comparison(OUT / ("start-refreshed" if index == 0 else "pregrasp"), REAL, images, simulated, report)


def compare(policy, state, real_images, sim_images, expected, metadata):
    outputs = {}
    banks = {"real": real_images, "isaac": sim_images}
    for overhead, wrist in itertools.product(banks, repeat=2):
        images = {"top_cam": banks[overhead]["top_cam"], "gripper_cam": banks[wrist]["gripper_cam"]}
        chunk = policy.predict(state, images)
        outputs[f"{overhead}_overhead_{wrist}_wrist"] = {
            "predicted_closure_first": float(chunk[0, 7]),
            "predicted_closure_mean": float(chunk[:, 7].mean()),
            "joint_mae_deg": float(np.rad2deg(np.abs(chunk[:, :7] - expected[:, :7])).mean()),
            "predicted_actions": chunk.tolist(),
        }
    return {"state": state.tolist(), "expected_actions": expected.tolist(), **metadata, "trials": outputs}


def score():
    from PIL import Image
    from xarm_twin.act_runtime import Policy, REPLAN_STEPS

    real, sim = RawEpisode(REAL), RawEpisode(SIM)
    model = Policy(CHECKPOINT, "cuda")
    state = real.samples["state"]
    sim_state = sim.samples["state"]
    start_joint_error = np.rad2deg(np.abs(state[0, :7] - sim_state[0, :7])).max()
    if start_joint_error > 0.01:
        raise ValueError("The recorded and simulated initial joint poses are different.")
    start_real, start_sim = real.images(0), sim.images(0)
    write_comparison(OUT / "start", REAL, start_real, start_sim, {"max_joint_error_deg": float(start_joint_error)})
    pregrasp = json.loads((OUT / "pregrasp/pose-audit.json").read_text(encoding="utf-8"))
    pregrasp_images = {key: np.array(Image.open(OUT / "pregrasp" / f"{key}-isaac-lab.png")) for key in CAMERAS}
    results = {
        "start": compare(model, state[0], start_real, start_sim, state[1:1 + REPLAN_STEPS],
                         {"real_frame": 0, "isaac_frame": 0, "max_joint_error_deg": float(start_joint_error)}),
        "pregrasp": compare(model, state[PREGRASP_INDEX], real.images(PREGRASP_INDEX), pregrasp_images,
                            state[PREGRASP_INDEX + 1:PREGRASP_INDEX + 1 + REPLAN_STEPS],
                            {"real_frame": PREGRASP_INDEX, "max_joint_error_deg": max(map(abs, pregrasp["simulated_joint_error_deg"]))}),
    }

    # At closed-loop replans, compare the returned prediction to the saved simulator request.
    replans = []
    for index in (0, 30, 60, 70, 120, 240, 1340):
        chunk = model.predict(sim_state[index], sim.images(index))
        request = sim.samples["requested"][index + 1:index + 1 + REPLAN_STEPS].copy()
        request[:, 7] /= 0.85  # assets.py: drive_joint runs from 0 to 0.85 radians.
        normalized_chunk = chunk.copy()
        normalized_chunk[:, 7] = normalized_chunk[:, 7].clip(0, 1)
        np.testing.assert_allclose(normalized_chunk, request, rtol=0, atol=1e-4)
        anchor = int(np.argmin(np.linalg.norm(state[:PREGRASP_INDEX + 1, :7] - sim_state[index, :7], axis=1)))
        replans.append({"sim_frame": index, "sim_time_s": index / 30,
                        "measured_closure": float(sim_state[index, 7]),
                        "predicted_closure": float(chunk[:, 7].mean()),
                        "max_policy_to_request_error": float(np.abs(normalized_chunk - request).max()),
                        "closest_pregrasp_real_frame": anchor,
                        "mean_joint_distance_deg": float(np.rad2deg(np.abs(state[anchor, :7] - sim_state[index, :7])).mean())})
    results["closed_loop_replans"] = replans
    (OUT / "probe.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label in ("start", "pregrasp"):
        print(label, {key: round(row["predicted_closure_mean"], 4) for key, row in results[label]["trials"].items()})
    print(json.dumps(replans, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] in {"render", "render-start"}:
        render_pose()
    else:
        score()
