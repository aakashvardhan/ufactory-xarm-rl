"""Independent saved-data audit. No repository capture, ingest, or export imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import tarfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/mvp-friday/20261202-200941"
ACT = ROOT / "outputs/act"
PILOT = ACT / "studio-jaw-pilot-01"
ARCHIVE = BASE / "qualification/candidate-001/blockly-mvp_cube_to_bowl_v01.tar.gz"
CAMERAS = ("top_cam", "gripper_cam")
PHASES = ("start move", "move to approach", "move above cube", "descend",
          "lift", "carry", "lower over bowl", "retreat")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def reference():
    with tarfile.open(ARCHIVE) as archive:
        doc = ET.fromstring(archive.extractfile("./app.xml").read())
    block = doc.find("{*}block")
    blocks = []
    while block is not None:
        fields = {field.attrib["name"]: field.text for field in block.findall("{*}field")}
        blocks.append({"type": block.attrib["type"], "id": block.attrib["id"], "fields": fields})
        block = block.find("{*}next/{*}block")
    return blocks


def controller(directory):
    data = (directory / "report.bin").read_bytes()
    size, = struct.unpack_from(">I", data)
    count, remainder = divmod(len(data), size)
    if size < 87 or count < 400:
        raise ValueError(f"Unexpected report dimensions in {directory}")
    headers = np.ndarray(count, dtype=">u4", buffer=data, strides=(size,))
    if not np.all(headers == size):
        raise ValueError(f"Inconsistent packet sizes in {directory}")
    values = np.ndarray((count, 13), dtype="<f4", buffer=data, offset=7, strides=(size, 4)).copy()
    state = np.ndarray(count, dtype="u1", buffer=data, offset=4, strides=(size,)) & 15
    read = rows(directory / "report-recv.csv")
    offsets = np.array([int(row["byte_offset"]) for row in read])
    ends = offsets + [int(row["nbytes"]) for row in read]
    if offsets[0] or ends[-1] != len(data) or not np.array_equal(offsets[1:], ends[:-1]):
        raise ValueError(f"Receive index does not cover {directory}")
    ns = np.array([[int(row["host_mono_ns"]), int(row["host_unix_ns"])] for row in read])
    arrival = (ns[np.searchsorted(ends, size * np.arange(1, count + 1)), 0] - ns[0, 0]) / 1e9
    # Quantile fit to per-window earliest arrivals, independent of the repository's convex hull.
    index = np.arange(count)
    slope = (arrival[-1] - arrival[0]) / (count - 1)
    for _ in range(3):
        residual = arrival - slope * index
        earliest = np.array([start + residual[start:start + 200].argmin()
                             for start in range(0, count - 199, 200)])
        differences = np.diff(arrival[earliest], n=1) / np.diff(earliest)
        slope = np.median(differences)
    slope, linear_offset = np.polyfit(earliest, arrival[earliest], 1)
    # Interpolating the local arrival minima helps across long, idle runs.
    sample = slope * index + linear_offset
    sample += np.interp(index, earliest, arrival[earliest] - sample[earliest])
    if not .0095 < slope < .0106 or np.max(abs(differences - slope)) > .0005:
        raise ValueError(f"Unreliable receive-envelope fit in {directory}: {slope}")
    unix_anchor = (ns[0, 0] + np.median(ns[:, 1] - ns[:, 0])) / 1e9
    starts = np.flatnonzero((state[:-1] != 1) & (state[1:] == 1)) + 1
    stops = np.flatnonzero((state[:-1] == 1) & (state[1:] == 2)) + 1
    if len(starts) != 8 or len(stops) != 8 or np.any(starts >= stops):
        raise ValueError(f"Expected eight ordered motion blocks in {directory}")
    timing = {"packet_bytes": size, "packets": count, "tail_bytes": remainder,
              "period_ms": 1000 * slope,
              "local_clock_adjustment_range_ms": 1000 * np.ptp(arrival[earliest] - slope * earliest)}
    return sample + unix_anchor, values, np.column_stack((starts, stops)), timing


def pilot_jaw():
    log = rows(PILOT / "jaw-studio-raw.csv")
    good = [row for row in log if row["code"] == "0" and row["gripper_position"]]
    queries = np.array([[float(row[k]) for k in ("request_unix_ms", "response_unix_ms")]
                        for row in good]) / 1000
    jaw = np.array([int(row["gripper_position"]) for row in good])
    return queries.mean(axis=1), jaw, queries, len(log) - len(good)


def hold(times, values, query):
    return values[(np.searchsorted(times, query, side="right") - 1).clip(0, len(times) - 1)]


def camera_rows(directory):
    frames = read_json(directory / "capture.json")["frames"]
    times = []
    for view in CAMERAS:
        records = frames[view]
        if set(row[2] for row in records) != {"timestamp_domain.global_time"}:
            raise ValueError(f"Camera clock is not global time in {directory}")
        stamps = np.asarray([row[1] for row in records]) / 1000
        if not np.all(np.diff(stamps) > 0):
            raise ValueError(f"Camera clock is unordered in {directory}")
        times.append(stamps)
    return frames, times


def rgb(directory, view, index):
    frame = np.load(directory / view / f"{index:06d}.npy", allow_pickle=False)
    if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
        raise ValueError(f"Invalid RGB8 frame at {directory}/{view}/{index}")
    return np.ascontiguousarray(frame[::-1, ::-1]) if view == "gripper_cam" else frame


def encoder(device):
    import torch
    from torchvision.models import resnet18

    cached = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth"
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(cached, weights_only=True, map_location="cpu"))
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


def encode(model, directory, selected, device):
    import torch
    import torch.nn.functional as F

    outputs = []
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, len(selected), 32):
            block = selected[start:start + 32]
            frames = np.stack([rgb(directory, view, index) for pair in block
                               for view, index in zip(CAMERAS, pair, strict=True)])
            pixels = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
            pixels = F.interpolate(pixels, size=(224, 224), mode="bilinear", align_corners=False,
                                   antialias=True)
            outputs.append(F.normalize(model((pixels - mean) / std), dim=1).cpu().numpy().reshape(-1, 2, 512))
    return np.concatenate(outputs)


def trial_paths(number):
    if not number:
        return PILOT, PILOT / "controller-report", PILOT / "cameras"
    trial = BASE / f"qualification-{number:03d}"
    observed = read_json(trial / "start-observation.json")
    return trial, trial / observed.get("controller_recording", "controller-report"), trial / observed.get("camera_recording", "cameras")


def reconstruct(out, model, device, stride):
    blocks = reference()
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert digest == read_json(BASE / "qualification-result.json")["program_sha256"]
    motions = [block for block in blocks if block["type"] in ("move_joints", "move_cartesian")]
    expected = np.array([[float(m["fields"][x]) for x in "xyz"] for m in motions[2:]])
    expected_joint_deg = np.array([[float(m["fields"][x]) for x in "ijklmno"] for m in motions[:2]])
    jaw_t, jaw_p, queries, discarded = pilot_jaw()
    calibration = read_json(ACT / "studio-jaw-calibration-01/camera-report-timing.json")
    lag = calibration["camera_minus_report_s"]
    whole = {"archive_sha256": digest, "blocks": blocks, "lag_s_from_saved_timing_calibration": lag,
             "pilot_queries": len(jaw_t), "pilot_queries_discarded": discarded,
             "pilot_query_rtt_ms_p50_p95_max": (1000 * np.percentile(np.diff(queries, axis=1), [50, 95, 100])).tolist(),
             "trials": {}}
    for number in (0, *range(2, 11)):
        take, reports, cameras = trial_paths(number)
        t, values, intervals, diagnostics = controller(reports)
        timing = t[intervals]
        starts, stops = timing.T
        try:
            np.testing.assert_allclose(values[intervals[2:, 1], 7:10], expected, atol=.35, rtol=0)
            delta = np.rad2deg(values[intervals[:2, 1], :7]) - expected_joint_deg
            np.testing.assert_allclose((delta + 180) % 360 - 180, 0, atol=.35, rtol=0)
        except AssertionError as error:
            raise ValueError(f"Program Cartesian endpoints differ in {take}") from error
        diagnostics["time_origin_unix_s"] = float(starts[0])
        diagnostics["arm_motion_s"] = dict(zip(PHASES, (timing - starts[0]).tolist(), strict=True))
        diagnostics["gripper_command_windows_s"] = dict(zip(
            ("open_850", "close_300", "release_775"),
            (np.array([[stops[0], starts[1]], [stops[3], starts[4]], [stops[6], starts[7]]]) - starts[0]).tolist()))
        if not number:
            pilot_bounds = timing.ravel()
            jaw_windows = {}
            carry = (jaw_t > starts[4] + 1) & (jaw_t < stops[6] - 1)
            carry_position = float(np.median(jaw_p[carry]))
            diagnostics["pilot_carry_encoder_pulses_p05_median_p95"] = np.percentile(jaw_p[carry], [5, 50, 95]).tolist()
            for name, before, after, direction in (("close", 850, 300, -1), ("release", carry_position, 775, 1)):
                left, right = diagnostics["gripper_command_windows_s"]["close_300" if direction == -1 else "release_775"]
                which = np.flatnonzero((jaw_t > starts[0] + left - .2) & (jaw_t < starts[0] + right + .5))
                onset = which[(jaw_p[which] - before) * direction >= 25][0]
                near_target = which[(jaw_p[which] - after) * direction >= -25]
                jaw_windows[name] = {"first_25_pulse_change_s": float(jaw_t[onset] - starts[0]),
                                     "sample_request_reply_bounds_s": (queries[onset] - starts[0]).tolist(),
                                     "first_within_25_pulses_of_target_s": (float(jaw_t[near_target[0]] - starts[0])
                                                                            if len(near_target) else None),
                                     "local_min_max_pulses": [int(jaw_p[which].min()), int(jaw_p[which].max())]}
            diagnostics["pilot_measured"] = jaw_windows
        _, (top_t, wrist_t) = camera_rows(cameras)
        wrist = np.flatnonzero((wrist_t - lag >= max(t[0], starts[0] - 1)) &
                               (wrist_t - lag <= min(t[-1], stops[-1] + 4.2)))
        top_upper = np.searchsorted(top_t, wrist_t[wrist]).clip(1, len(top_t) - 1)
        top = top_upper - (abs(top_t[top_upper - 1] - wrist_t[wrist]) < abs(top_t[top_upper] - wrist_t[wrist]))
        delta = abs(top_t[top] - wrist_t[wrist])
        valid = delta <= 1 / 60
        diagnostics["camera_pair_max_ms"] = 1000 * delta[valid].max()
        diagnostics["unpaired_frames"] = int((~valid).sum())
        selected = np.column_stack((top[valid], wrist[valid]))
        wt = wrist_t[selected[:, 1]]
        shown = wt - lag
        joints = np.column_stack([np.interp(shown, t, q) for q in np.unwrap(values[:, :7], axis=0).T])
        program = np.select([shown >= stops[6], shown >= stops[3]], [775, 300], default=850)
        if not number:
            encoder_measured = hold(jaw_t, jaw_p, shown)
            deployed_labels = hold(jaw_t, jaw_p, wt)
        else:
            encoder_measured = np.full(len(wt), np.nan)
            estimated = rows(ACT / f"qualification-e2e-01/jaw-estimate-{number:02d}.csv")
            deployed_labels = hold(np.array([float(r["time_unix_s"]) for r in estimated]),
                                   np.array([float(r["gripper_position"]) for r in estimated]), wt)
            independently_warped = hold(jaw_t, jaw_p, np.interp(shown, timing.ravel(), pilot_bounds))
            diagnostics["label_vs_independent_pilot_warp_mae_pulses"] = float(np.abs(
                independently_warped - deployed_labels).mean())
        motion = (shown[:, None] >= starts) & (shown[:, None] < stops)
        prior = np.searchsorted(stops, shown, side="right")
        phase = np.array(["still " + ("before start" if p == 0 else "after " + PHASES[p - 1]) for p in prior])
        for flag, name in zip(motion.T, PHASES, strict=True):
            phase[flag] = name
        diagnostics["camera_paired_rows"] = len(selected)
        diagnostics["still_rows"] = int((~motion.any(axis=1)).sum())
        diagnostics["label_source"] = "estimated from pilot" if number else "pilot encoder"
        whole["trials"][str(number)] = diagnostics
        keep = np.arange(0, len(selected), stride)
        window = np.full(len(wt), "", dtype="U16")
        for name, i in (("near close", 3), ("near release", 6)):
            window[np.abs(shown - stops[i]) <= 1.0] = name
        save = dict(camera_rows=selected, camera_times=wt, shown=shown, joint=joints,
                    label=deployed_labels, measured=encoder_measured, program_ideal_at_previous_stop=program,
                    phase=phase, window=window, keep=keep, motion_t=timing)
        if model is not None and number <= 8:
            save["features"] = encode(model, cameras, selected[keep], device)
        np.savez_compressed(out / f"trial-{number:02d}.npz", **save)
        print(number, diagnostics["gripper_command_windows_s"], len(selected), flush=True)
    (out / "reference.json").write_text(json.dumps(whole, indent=2) + "\n", encoding="utf-8")


def ambiguity(out, device):
    import torch

    episodes = [np.load(out / f"trial-{n:02d}.npz") for n in (0, *range(2, 9))]
    horizons = (1, 10, 30, 100)
    selected = [ep["keep"] for ep in episodes]
    field = lambda name: np.concatenate([ep[name][keep] for ep, keep in zip(episodes, selected, strict=True)])
    trial = np.repeat([0, *range(2, 9)], [len(k) for k in selected])
    state = field("joint")
    label = field("label")
    features = np.concatenate([ep["features"][:len(k)] for ep, k in zip(episodes, selected, strict=True)])
    f = torch.as_tensor(features, device=device)
    q = torch.as_tensor(np.rad2deg(state), device=device, dtype=torch.float32)
    ids = torch.as_tensor(trial, device=device)
    final_row = np.repeat([len(ep["joint"]) for ep in episodes], [len(k) for k in selected])
    indices = np.concatenate(selected)
    eligible_by_horizon = {h: torch.as_tensor(indices + h < final_row, device=device) for h in horizons}
    matches = {h: [] for h in horizons}
    all_distances = {h: [] for h in horizons}
    for start in range(0, len(f), 256):
        sl = slice(start, start + 256)
        img = [(1 - f[sl, v] @ f[:, v].T).clamp_min(0) for v in (0, 1)]
        joint = torch.cdist(q[sl], q, p=float("inf"))
        distance = joint.square() + sum((d / .03).square() for d in img)
        distance.masked_fill_(ids[sl, None] == ids, torch.inf)
        for h, eligible in eligible_by_horizon.items():
            nearest = distance.masked_fill(~eligible, torch.inf).argmin(dim=1)
            row = torch.arange(len(nearest), device=device)
            matches[h].extend(nearest.cpu().tolist())
            all_distances[h].extend(torch.stack([d[row, nearest] for d in (joint, *img)], dim=1).cpu().tolist())
    zone = field("window")
    phase = field("phase")
    data = {"distance_metric": "squared max joint deg + sum squared per-view cosine distance / 0.03",
            "ambiguity_thresholds": {"jaw_pulses": 42.7, "joint_max_deg": 1.0},
            "scopes": {}}
    output = {"trial": trial, "row": indices, "phase": phase, "zone": zone}
    for horizon in horizons:
        match = np.asarray(matches[horizon])
        distances = np.asarray(all_distances[horizon])
        eligible_horizon = eligible_by_horizon[horizon].cpu().numpy()
        future = [np.minimum(k + horizon, len(ep["joint"]) - 1) for ep, k in zip(episodes, selected, strict=True)]
        target_label = np.concatenate([ep["label"][k] for ep, k in zip(episodes, future, strict=True)])
        target_joints = np.concatenate([ep["joint"][k] for ep, k in zip(episodes, future, strict=True)])
        jaw_gap = abs(target_label - target_label[match])
        jaw_delta_gap = abs((target_label - label) - (target_label - label)[match])
        observation_jaw_gap = abs(label - label[match])
        joint_delta = target_joints - state
        joint_gap = np.rad2deg(abs(joint_delta - joint_delta[match])).max(axis=1)
        metrics = {"neighbor_trial": trial[match], "neighbor_row": indices[match],
                   "joint_distance_deg": distances[:, 0], "overhead_cosine_distance": distances[:, 1],
                   "wrist_cosine_distance": distances[:, 2], "jaw_target_gap_pulses": jaw_gap,
                   "jaw_delta_gap_pulses": jaw_delta_gap, "jaw_input_gap_pulses": observation_jaw_gap,
                   "joint_delta_gap_deg": joint_gap}
        output.update({f"{horizon}_ticks_{key}": np.where(eligible_horizon, value, "")
                       for key, value in metrics.items()})
        for scope, eligible in {"all": np.ones(len(trial), bool), "near close": zone == "near close",
                                "near release": zone == "near release", "still": np.char.startswith(phase, "still"),
                                **{name: phase == name for name in np.unique(phase)}}.items():
            eligible &= eligible_horizon
            if not eligible.any():
                continue
            near = eligible & (distances[:, 0] <= 1) & (distances[:, 1:] <= .03).all(axis=1)
            strict = near & (distances[:, 0] <= .5) & (distances[:, 1:] <= .015).all(axis=1)
            same_jaw = near & (observation_jaw_gap <= 5)
            entry = {"anchors": int(eligible.sum()), "near_matches": int(near.sum()),
                     "stricter_matches": int(strict.sum()),
                     "near_different_jaw_target": int((near & (jaw_gap > 42.7)).sum()),
                     "near_different_jaw_delta": int((near & (jaw_delta_gap > 42.7)).sum()),
                     "near_different_joint_delta": int((near & (joint_gap > 1)).sum()),
                     "near_same_jaw_input": int(same_jaw.sum()),
                     "near_same_jaw_input_different_jaw_delta": int((same_jaw & (jaw_delta_gap > 42.7)).sum()),
                     "strict_different_jaw_delta": int((strict & (jaw_delta_gap > 42.7)).sum()),
                     "hold_jaw_mae_pulses": float(abs(target_label[eligible] - label[eligible]).mean()),
                     "hold_jaw_within_42_7_pulses": float((abs(target_label[eligible] - label[eligible]) <= 42.7).mean())}
            data["scopes"].setdefault(scope, {})[str(horizon)] = entry
    (out / "ambiguity.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with (out / "ambiguity-map.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(output)
        writer.writerows(zip(*output.values(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--ambiguity-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.ambiguity_only:
        reconstruct(args.out, None if args.reference_only else encoder(args.device), args.device, args.stride)
    if not args.reference_only:
        ambiguity(args.out, args.device)
