"""Independent inference on raw recorded RGB and matched Isaac camera views."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

from raw_audit import CAMERAS, OUT, read_json, rgb, trial_paths
from train import mask_jaw

REPLAN = 10
EARLY_CLOSE = .05
AUDIT = OUT / "audit"
STATE = "observation.state"


class Policy:
    def __init__(self, checkpoint, masked):
        os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        checkpoint = str(Path(checkpoint).resolve(strict=True))
        config = ACTPolicy.config_class.from_pretrained(checkpoint)
        config.pretrained_backbone_weights = None
        self.model = ACTPolicy.from_pretrained(checkpoint, config=config).to("cuda").eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": "cuda"}}
        )
        self.masked = masked
        self.torch = torch

    def predict(self, state, rgb8):
        torch = self.torch
        with torch.inference_mode():
            batch = {STATE: torch.as_tensor(np.asarray(state), dtype=torch.float32)}
            for name, frames in zip(CAMERAS, rgb8, strict=True):
                array = np.ascontiguousarray(np.asarray(frames))
                batch[f"observation.images.{name}"] = torch.from_numpy(array).permute(0, 3, 1, 2).float() / 255
            preprocessed = self.pre(batch)
            if self.masked:
                preprocessed = mask_jaw(preprocessed)
            result = self.post(self.model.predict_action_chunk(preprocessed)).cpu().numpy()
        if result.shape != (len(state), 100, 8) or not np.isfinite(result).all():
            raise ValueError(f"Invalid policy output shape or values: {result.shape}")
        return result


class Chunks:
    """Average predictions for the same absolute target tick, keeping the replan cadence fixed."""
    def __init__(self, ensemble):
        self.ensemble = ensemble
        self.history = []

    def next(self, tick, chunk):
        if not self.ensemble:
            return chunk[:REPLAN]
        self.history = [(start, value) for start, value in self.history if start + len(value) >= tick + REPLAN]
        self.history.append((tick, chunk))
        weight = np.exp(-.01 * np.arange(len(self.history)))
        aligned = np.stack([value[tick - start:tick - start + REPLAN] for start, value in self.history])
        return np.average(aligned, axis=0, weights=weight).astype(np.float32)


def sustained(condition):
    index = np.flatnonzero(np.convolve(np.asarray(condition, dtype=int), np.ones(3, dtype=int), "valid") == 3)
    return int(index[0]) if len(index) else None


def saved_inputs(n, indexes):
    with np.load(AUDIT / f"trial-{n:02d}.npz") as data:
        paired = data["camera_rows"][indexes]
    camera = trial_paths(n)[2]
    return [np.stack([rgb(camera, view, row) for row in paired[:, v]]) for v, view in enumerate(CAMERAS)]


def score_recording(policy, n, ensemble):
    with np.load(AUDIT / f"trial-{n:02d}.npz") as f:
        data = dict(f)
    q = data["joint"]
    closure = (850 - data["label"]) / 854
    states = np.column_stack((q, closure.clip(0, 1))).astype(np.float32)
    starts = np.arange(0, len(q) - REPLAN, REPLAN)
    actions = []
    chunks = Chunks(ensemble)
    for start in range(0, len(starts), 8):
        indices = starts[start:start + 8]
        out = policy.predict(states[indices], saved_inputs(n, indices))
        actions.extend(chunks.next(int(i), chunk) for i, chunk in zip(indices, out, strict=True))
    actions = np.concatenate(actions)
    # Requests are issued at the current camera tick. The supervised label is
    # one tick later, so keep the request clock and label sampling distinct.
    t = data["shown"][:len(actions)] - data["motion_t"][0, 0]
    motion = data["motion_t"] - data["motion_t"][0, 0]
    reference = (850 - data["program_ideal_at_previous_stop"][:len(actions)]) / 854
    labels = closure[1:len(actions) + 1]
    joint = q[1:len(actions) + 1]
    pred = actions[:, 7].clip(0, 1)
    onset = sustained((pred >= EARLY_CLOSE) & (t < motion[6, 1]))
    in_window = onset is not None and motion[3, 1] <= t[onset] <= motion[4, 0]
    window_gap = np.abs(t[:, None] - motion[[3, 6], 1]).min(axis=1)
    stable = (window_gap > 1.6) & (t > motion[1, 0])
    program_closed = (t >= motion[3, 1]) & (t < motion[6, 1])
    report = {
        "trial": n, "jaw_label_type": "pilot encoder" if n == 0 else "pilot-transferred estimate",
        "first_close_command_s": float(t[onset]) if onset is not None else None,
        "reference_close_window_s": [float(motion[3, 1]), float(motion[4, 0])],
        "first_close_inside_reference_window": bool(in_window),
        "program_stable_phase_accuracy_jaw_threshold_0_25": float(((pred > .25) == program_closed)[stable].mean()),
        "program_stable_target_mae_pulses": float(854 * np.abs(pred - reference)[stable].mean()),
        "recorded_label_mae_pulses": float(854 * np.abs(pred - labels).mean()),
        "measured_joint_target_mae_deg": float(np.rad2deg(np.abs(actions[:, :7] - joint)).mean()),
        "premature_command_ticks_above_0_05": int(((pred >= EARLY_CLOSE) & (t < motion[3, 1])).sum()),
    }
    # Change one observed scalar while holding both images and all seven joints fixed.
    times = data["shown"]
    anchors = [np.abs(times - stamp).argmin() for stamp in
               (data["motion_t"][0, 0], data["motion_t"][2, 0],
                data["motion_t"][3, 1] - .1, data["motion_t"][3, 1] + .7)]
    report["jaw_intervention"] = []
    for i in anchors:
        views = saved_inputs(n, [i] * 2)
        observations = states[[i, i]].copy()
        observations[:, -1] = [0, .41]
        outputs = policy.predict(observations, views)[:, :REPLAN, -1].mean(axis=1)
        report["jaw_intervention"].append({"t_s": float(times[i] - data["motion_t"][0, 0]),
                                           "jaw_mean_inputs_0_and_0_41": outputs.tolist(),
                                           "jaw_gain": float((outputs[1] - outputs[0]) / .41)})
    return report, np.column_stack((t, pred, reference, labels))


def prepare_matching(output):
    trials = []
    for n in (9, 10):
        with np.load(AUDIT / f"trial-{n:02d}.npz") as f:
            times, timeline = f["shown"], f["motion_t"]
            ticks = [timeline[0, 0], timeline[1, 0] + 1, *np.linspace(*timeline[2], 3),
                     *np.linspace(*timeline[3], 4)[:-1], timeline[3, 1] - .06]
            indices = [np.argmin(abs(times - t)) for t in ticks]
            state = np.column_stack((f["joint"][indices], ((850 - f["label"][indices]) / 854).clip(0, 1)))
            trials.append((state, saved_inputs(n, indices), np.c_[np.full(len(indices), n), indices]))
    np.savez_compressed(output, states=np.concatenate([t[0] for t in trials]),
                        metadata=np.concatenate([t[2] for t in trials]),
                        **{key: np.concatenate([t[1][i] for t in trials]) for i, key in enumerate(CAMERAS)})


def matched(policy, real, sim):
    with np.load(real) as f, np.load(sim) as g:
        states, meta = f["states"], f["metadata"]
        pose_diff = np.rad2deg(abs(g["states"][:, :7] - states[:, :7])).max(axis=1)
        if not np.array_equal(meta, g["metadata"]) or pose_diff.max() > .35:
            raise ValueError("Matched simulation and real pose IDs or seven-joint angles differ")
        outputs = {}
        for top_sim, wrist_sim in itertools.product((False, True), repeat=2):
            chunks = []
            for at in range(0, len(states), 8):
                sl = slice(at, at + 8)
                views = [(g if use_sim else f)[view][sl] for use_sim, view in
                         zip((top_sim, wrist_sim), CAMERAS, strict=True)]
                chunks.append(policy.predict(states[sl], views)[:, :REPLAN])
            outputs[top_sim, wrist_sim] = np.concatenate(chunks)
    baseline = outputs[False, False]
    report = {}
    for key, name in (((True, False), "overhead_only"), ((False, True), "wrist_only"), ((True, True), "both")):
        delta = outputs[key] - baseline
        joint = np.rad2deg(abs(delta[:, :, :7])).mean(axis=(1, 2))
        jaw = abs(delta[:, :, 7]).mean(axis=1)
        jaw_sign = delta[:, :, 7].mean(axis=1)
        flip = (baseline[:, :, 7].mean(axis=1) >= EARLY_CLOSE) != (
            outputs[key][:, :, 7].mean(axis=1) >= EARLY_CLOSE)
        report[name] = {"joint_p90_deg": float(np.percentile(joint, 90)),
                        "jaw_p90": float(np.percentile(jaw, 90)),
                        "per_pose": [{"trial_row": m.tolist(), "joint_abs_deg": float(j),
                                      "jaw_abs": float(a), "jaw_signed": float(s), "close_flip": bool(f)}
                                     for m, j, a, s, f in zip(meta, joint, jaw, jaw_sign, flip, strict=True)],
                        "passes": bool(np.percentile(joint, 90) <= 1 and np.percentile(jaw, 90) <= .05
                                       and not flip.any())}
    return {"joint_pose_max_error_deg": float(pose_diff.max()),
            "scope": "single matched observations and fresh unensembled chunks",
            "substitutions": report}


def worker(checkpoint, masked, ensemble):
    from contextlib import redirect_stdout

    input_stream, output_stream = sys.stdin.buffer, sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        model = Policy(checkpoint, masked)
        chunks = Chunks(ensemble)
        while code := input_stream.read(4):
            tick = int.from_bytes(code, "little", signed=True)
            if tick == -1:
                chunks = Chunks(ensemble)
                continue
            state = np.frombuffer(input_stream.read(32), dtype="<f4").copy()
            images = [np.frombuffer(input_stream.read(480 * 640 * 3), dtype=np.uint8).copy().reshape(1, 480, 640, 3)
                      for _ in CAMERAS]
            output_stream.write(chunks.next(tick, model.predict(state[None, :], images)[0]).astype("<f4").tobytes())
            output_stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("recorded", "prepare-matched", "matched", "worker"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--real", type=Path, default=OUT / "matched-real.npz")
    parser.add_argument("--sim", type=Path, default=OUT / "matched-isaac.npz")
    args = parser.parse_args()
    if args.mode == "prepare-matched":
        prepare_matching(args.output or args.real)
    elif args.mode == "worker":
        worker(args.checkpoint, args.variant == "mask-jaw", args.variant == "ensemble")
    else:
        policy = Policy(args.checkpoint, args.variant == "mask-jaw")
        if args.mode == "recorded":
            report = {}
            for n in (0, 9, 10):
                score, trace = score_recording(policy, n, args.variant == "ensemble")
                report[n] = score
                np.savetxt(args.output.with_suffix(f".trial-{n:02d}.csv"), trace, delimiter=",",
                           comments="", header="t_s,predicted_jaw,program_ideal_jaw,pilot_or_estimated_jaw")
        else:
            report = matched(policy, args.real, args.sim)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
