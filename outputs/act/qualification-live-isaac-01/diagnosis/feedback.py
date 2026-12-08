"""Isolate the effects of reset images and gripper feedback on ACT closure predictions."""

import json

import numpy as np
from PIL import Image

from probe import CAMERAS, CHECKPOINT, OUT, REAL, SIM, RawEpisode
from xarm_twin.act_runtime import Policy


def main():
    real, sim = RawEpisode(REAL), RawEpisode(SIM)
    policy = Policy(CHECKPOINT, "cuda")
    data = sim.samples["state"]
    original = sim.images(0)
    refreshed = {key: np.array(Image.open(OUT / "start-refreshed" / f"{key}-isaac-lab.png")) for key in CAMERAS}
    reset_effect = {
        "rollout_start_closure": float(policy.predict(data[0], original)[:, 7].mean()),
        "refreshed_start_closure": float(policy.predict(data[0], refreshed)[:, 7].mean()),
        "camera_rgb_mae_0_to_255": {key: float(np.abs(original[key].astype(float) - refreshed[key]).mean())
                                     for key in CAMERAS},
    }
    results = []
    for index in (0, 30, 60, 70, 120, 240, 1340):
        pose, images = data[index], sim.images(index)
        open_pose = pose.copy()
        open_pose[7] = 0
        original_prediction = policy.predict(pose, images)
        open_prediction = policy.predict(open_pose, images)
        results.append({"time_s": index / 30, "observed_closure": float(pose[7]),
                        "predicted_closure": float(original_prediction[:, 7].mean()),
                        "predicted_closure_with_open_feedback": float(open_prediction[:, 7].mean())})
    reference = []
    for index in (0, 30, 120, 600, 1000, 1130, 1190, 1280, 1335):
        states = real.samples["state"]
        prediction = policy.predict(states[index], real.images(index))
        reference.append({"time_s": index / 30, "recorded_closure": float(states[index, 7]),
                          "predicted_closure": float(prediction[:, 7].mean()),
                          "next_chunk_label_closure": float(states[index + 1:index + 11, 7].mean())})
    report = {"reset_image_check": reset_effect, "simulated_jaw_feedback_check": results,
              "qualification_009_reference": reference}
    (OUT / "feedback.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
