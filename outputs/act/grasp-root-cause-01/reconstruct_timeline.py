"""Independent grasp-timeline reconstruction with propagated clock uncertainty
and earliest sustained divergence analysis against the positive control.

Reads raw sources directly:
  1. app.xml inside qualification/candidate-001/blockly-mvp_cube_to_bowl_v01.tar.gz
  2. Native RGB8 .npy frames and original camera stamps (capture.json)
  3. report.bin and report-recv.csv
  4. jaw-studio-raw.csv
"""
import csv
import hashlib
import json
import struct
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/mvp-friday/20261202-200941"
ACT = ROOT / "outputs/act"
PILOT = ACT / "studio-jaw-pilot-01"
JAW_EXP = ACT / "jaw-causality-01"
ARCHIVE = BASE / "qualification/candidate-001/blockly-mvp_cube_to_bowl_v01.tar.gz"
CAMERAS = ("top_cam", "gripper_cam")
PHASES = (
    "start_move",
    "move_to_approach",
    "move_above_cube",
    "descend",
    "lift",
    "carry",
    "lower_over_bowl",
    "retreat",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_blockly():
    raw_bytes = ARCHIVE.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with tarfile.open(ARCHIVE) as tf:
        xml_bytes = tf.extractfile("./app.xml").read()
    root = ET.fromstring(xml_bytes)
    block = root.find("{*}block")
    blocks = []
    while block is not None:
        fields = {f.attrib["name"]: f.text for f in block.findall("{*}field")}
        blocks.append({"type": block.attrib["type"], "id": block.attrib["id"], "fields": fields})
        block = block.find("{*}next/{*}block")
    return sha256, blocks


def parse_report(report_dir: Path):
    data = (report_dir / "report.bin").read_bytes()
    (pkt_size,) = struct.unpack_from(">I", data)
    count, remainder = divmod(len(data), pkt_size)
    headers = np.ndarray(count, dtype=">u4", buffer=data, strides=(pkt_size,))
    if not np.all(headers == pkt_size):
        raise ValueError(f"Inconsistent packet sizes in {report_dir}")
    values = np.ndarray((count, 13), dtype="<f4", buffer=data, offset=7, strides=(pkt_size, 4)).copy()
    state = np.ndarray(count, dtype="u1", buffer=data, offset=4, strides=(pkt_size,)) & 15

    recv = read_csv_rows(report_dir / "report-recv.csv")
    offsets = np.array([int(r["byte_offset"]) for r in recv])
    ends = offsets + np.array([int(r["nbytes"]) for r in recv])
    if offsets[0] != 0 or ends[-1] != len(data) or not np.array_equal(offsets[1:], ends[:-1]):
        raise ValueError(f"Receive log mismatch in {report_dir}")
    ns = np.array([[int(r["host_mono_ns"]), int(r["host_unix_ns"])] for r in recv])
    arrival = (ns[np.searchsorted(ends, pkt_size * np.arange(1, count + 1)), 0] - ns[0, 0]) / 1e9

    idx = np.arange(count)
    slope = (arrival[-1] - arrival[0]) / (count - 1)
    for _ in range(3):
        resid = arrival - slope * idx
        earliest = np.array([s + resid[s : s + 200].argmin() for s in range(0, count - 199, 200)])
        slope = float(np.median(np.diff(arrival[earliest]) / np.diff(earliest)))
    slope, intercept = np.polyfit(earliest, arrival[earliest], 1)
    sample = slope * idx + intercept
    adj = arrival[earliest] - sample[earliest]
    sample += np.interp(idx, earliest, adj)

    # Arrival jitter uncertainty (half of local envelope ptp + 1 report tick)
    report_period_s = float(slope)
    envelope_ptp_s = float(np.ptp(arrival[earliest] - slope * earliest))
    report_unc_s = float(0.5 * report_period_s + 0.5 * envelope_ptp_s)

    unix_anchor = float((ns[0, 0] + np.median(ns[:, 1] - ns[:, 0])) / 1e9)
    t_unix = sample + unix_anchor

    starts = np.flatnonzero((state[:-1] != 1) & (state[1:] == 1)) + 1
    stops = np.flatnonzero((state[:-1] == 1) & (state[1:] == 2)) + 1
    if len(starts) != 8 or len(stops) != 8:
        raise ValueError(f"Expected 8 motion blocks in {report_dir}, got {len(starts)}/{len(stops)}")

    return {
        "t_unix": t_unix,
        "joints_rad": np.unwrap(values[:, :7], axis=0),
        "tcp_mm": values[:, 7:10],
        "intervals": np.column_stack((starts, stops)),
        "period_ms": 1000.0 * report_period_s,
        "envelope_ptp_ms": 1000.0 * envelope_ptp_s,
        "report_clock_unc_s": report_unc_s,
        "packets": count,
        "tail_bytes": remainder,
    }


def parse_pilot_jaw():
    rows = read_csv_rows(PILOT / "jaw-studio-raw.csv")
    good = [r for r in rows if r["code"] == "0" and r["gripper_position"]]
    req_s = np.array([float(r["request_unix_ms"]) for r in good]) / 1000.0
    rep_s = np.array([float(r["response_unix_ms"]) for r in good]) / 1000.0
    mid_s = 0.5 * (req_s + rep_s)
    pos = np.array([int(r["gripper_position"]) for r in good])
    rtt_s = rep_s - req_s
    return {
        "req_s": req_s,
        "rep_s": rep_s,
        "mid_s": mid_s,
        "pos": pos,
        "rtt_ms_p50_p95_max": [float(x) for x in np.percentile(1000.0 * rtt_s, [50, 95, 100])],
        "valid_queries": len(good),
        "discarded_queries": len(rows) - len(good),
    }


def parse_cameras(cam_dir: Path, verify_sample_npy=True):
    cap = read_json(cam_dir / "capture.json")["frames"]
    stamps = {}
    for view in CAMERAS:
        recs = cap[view]
        domains = {r[2] for r in recs}
        if domains != {"timestamp_domain.global_time"}:
            raise ValueError(f"Unexpected clock domain in {cam_dir}/{view}: {domains}")
        stamps[view] = np.array([r[1] for r in recs], dtype=np.float64) / 1000.0
        if verify_sample_npy:
            arr = np.load(cam_dir / view / "000000.npy", allow_pickle=False)
            if arr.shape != (480, 640, 3) or arr.dtype != np.uint8:
                raise ValueError(f"Bad native RGB8 shape/dtype in {cam_dir}/{view}: {arr.shape}, {arr.dtype}")
    return stamps


def trial_dirs(n: int):
    if n == 0:
        return PILOT, PILOT / "controller-report", PILOT / "cameras"
    d = BASE / f"qualification-{n:03d}"
    obs = read_json(d / "start-observation.json")
    return d, d / obs.get("controller_recording", "controller-report"), d / obs.get("camera_recording", "cameras")


def first_sustained(cond, k=3):
    cond = np.asarray(cond, dtype=int)
    if len(cond) < k:
        return None
    hit = np.flatnonzero(np.convolve(cond, np.ones(k, dtype=int), "valid") == k)
    return int(hit[0]) if len(hit) else None


def main():
    sha256, blocks = parse_blockly()
    cal = read_json(ACT / "studio-jaw-calibration-01/camera-report-timing.json")
    cam_minus_rep_s = float(cal["camera_minus_report_s"])
    # Uncertainty in camera-to-report offset:
    #   two-move difference = 2.25 ms (half-range 1.125 ms), plus subframe resolution (~0.5 * 33.3 ms = 16.7 ms conservative)
    #   plus session-01 vs jaw-cal note: we explicitly report both the calibration two-move half-range (1.125 ms)
    #   and the half-frame (16.67 ms) sampling resolution bound.
    two_move_half_s = 0.5 * float(cal["two_move_difference_ms"]) / 1000.0
    half_frame_s = 1.0 / 60.0  # 16.67 ms at 30 Hz

    jaw = parse_pilot_jaw()

    timeline = {
        "archive_sha256": sha256,
        "blockly_gripper_commands": [b for b in blocks if b["type"] == "gripper_set"],
        "clock_calibration": {
            "camera_minus_report_s": cam_minus_rep_s,
            "two_move_difference_ms": float(cal["two_move_difference_ms"]),
            "camera_frame_half_period_ms": 1000.0 * half_frame_s,
            "note": "Event timings carry explicit +/- uncertainty combining report clock jitter, jaw query RTT bounds (for encoder events), and camera-to-report + half-frame resolution (for camera-referenced events).",
        },
        "pilot_jaw_raw_stats": {
            "valid_queries": jaw["valid_queries"],
            "discarded_queries": jaw["discarded_queries"],
            "rtt_ms_p50_p95_max": jaw["rtt_ms_p50_p95_max"],
        },
        "recordings": {},
    }

    for n in (0, 9, 10):
        take_dir, rep_dir, cam_dir = trial_dirs(n)
        rep = parse_report(rep_dir)
        stamps = parse_cameras(cam_dir, verify_sample_npy=True)
        t0 = float(rep["t_unix"][rep["intervals"][0, 0]])
        timing = rep["t_unix"][rep["intervals"]] - t0
        rep_unc = rep["report_clock_unc_s"]

        # Pair cameras
        wt = stamps["gripper_cam"]
        tt = stamps["top_cam"]
        idx_hi = np.searchsorted(tt, wt).clip(1, len(tt) - 1)
        idx_top = idx_hi - (np.abs(tt[idx_hi - 1] - wt) < np.abs(tt[idx_hi] - wt))
        pair_skew_ms = float(1000.0 * np.max(np.abs(tt[idx_top] - wt)[np.abs(tt[idx_top] - wt) <= half_frame_s]))

        # Camera-referenced timing uncertainty (RSS of report_unc, half_frame, two_move_half)
        cam_unc_s = float(np.sqrt(rep_unc**2 + half_frame_s**2 + two_move_half_s**2))

        entry = {
            "trial_id": n,
            "jaw_provenance": "pilot_encoder_measured" if n == 0 else "transferred_from_pilot_estimate",
            "time_origin_unix_s": t0,
            "report_period_ms": rep["period_ms"],
            "report_envelope_ptp_ms": rep["envelope_ptp_ms"],
            "report_clock_unc_ms": 1000.0 * rep_unc,
            "camera_pair_max_skew_ms": pair_skew_ms,
            "camera_referenced_unc_ms": 1000.0 * cam_unc_s,
            "arm_motion_windows_s": {
                name: [float(a), float(b)] for name, (a, b) in zip(PHASES, timing)
            },
            "blockly_command_windows_s": {
                "open_850": {
                    "window_s": [float(timing[0, 1]), float(timing[1, 0])],
                    "unc_ms": 1000.0 * rep_unc,
                },
                "close_300": {
                    "window_s": [float(timing[3, 1]), float(timing[4, 0])],
                    "unc_ms": 1000.0 * rep_unc,
                },
                "release_775": {
                    "window_s": [float(timing[6, 1]), float(timing[7, 0])],
                    "unc_ms": 1000.0 * rep_unc,
                },
            },
        }

        if n == 0:
            # Pilot encoder measurements strictly distinct from Blockly command windows
            close_l, close_r = timing[3, 1], timing[4, 0]
            rel_l, rel_r = timing[6, 1], timing[7, 0]
            jaw_rel = jaw["mid_s"] - t0
            jaw_req = jaw["req_s"] - t0
            jaw_rep = jaw["rep_s"] - t0

            # First 25-pulse motion toward closed (from 850)
            in_close = np.flatnonzero((jaw_rel > close_l - 0.2) & (jaw_rel < close_r + 0.5))
            onset_c = in_close[(850 - jaw["pos"][in_close]) >= 25][0]
            # Carry plateau
            carry_mask = (jaw_rel > timing[4, 0] + 1.0) & (jaw_rel < timing[6, 1] - 1.0)
            carry_med = float(np.median(jaw["pos"][carry_mask]))
            # First 25-pulse motion toward open (from carry_med)
            in_rel = np.flatnonzero((jaw_rel > rel_l - 0.2) & (jaw_rel < rel_r + 0.5))
            onset_r = in_rel[(jaw["pos"][in_rel] - carry_med) >= 25][0]

            # Propagated uncertainty: [req - rep_unc, rep + rep_unc]
            entry["pilot_encoder_events"] = {
                "close_25pulse_onset_mid_s": float(jaw_rel[onset_c]),
                "close_25pulse_query_bounds_s": [float(jaw_req[onset_c]), float(jaw_rep[onset_c])],
                "close_25pulse_with_clock_unc_s": [
                    float(jaw_req[onset_c] - rep_unc),
                    float(jaw_rep[onset_c] + rep_unc),
                ],
                "close_delay_after_descend_stop_s": float(jaw_rel[onset_c] - close_l),
                "carry_encoder_pulses_p05_p50_p95": [
                    float(x) for x in np.percentile(jaw["pos"][carry_mask], [5, 50, 95])
                ],
                "release_25pulse_onset_mid_s": float(jaw_rel[onset_r]),
                "release_25pulse_query_bounds_s": [float(jaw_req[onset_r]), float(jaw_rep[onset_r])],
                "release_25pulse_with_clock_unc_s": [
                    float(jaw_req[onset_r] - rep_unc),
                    float(jaw_rep[onset_r] + rep_unc),
                ],
            }
        else:
            # Transferred jaw labels strictly distinct from measured encoder
            est_rows = read_csv_rows(ACT / f"qualification-e2e-01/jaw-estimate-{n:02d}.csv")
            est_t = np.array([float(r["time_unix_s"]) for r in est_rows]) - t0
            est_p = np.array([float(r["gripper_position"]) for r in est_rows])
            close_l, close_r = timing[3, 1], timing[4, 0]
            in_close = np.flatnonzero((est_t > close_l - 0.2) & (est_t < close_r + 0.5))
            onset_c = in_close[(850 - est_p[in_close]) >= 25][0]
            entry["transferred_jaw_label_events"] = {
                "provenance": f"jaw-estimate-{n:02d}.csv (time-warped from pilot jaw-studio-raw.csv; no live encoder measurement)",
                "transferred_close_25pulse_s": float(est_t[onset_c]),
                "transferred_close_unc_note": "Inherits pilot RTT/clock bounds plus piecewise-linear warp between Blockly motion boundaries",
            }
        timeline["recordings"][str(n)] = entry

    # Step 2: Positive control vs failing policy earliest sustained divergence & reachability
    pt = np.load(JAW_EXP / "pilot-control-verified/trace.npy")
    pj = read_json(JAW_EXP / "pilot-control-verified/result.json")
    # Note: trace columns:
    # 0:t_s, 1:jaw_cmd, 2:jaw_meas, 3:f_left, 4:f_right, 5:between, 6:released, 7:speed,
    # 8..10:cube_xyz, 11..13:tcp_xyz
    p_lift = int(np.flatnonzero(pt[:, 10] > pt[0, 10] + 0.020)[0])
    p_tcp = pt[:, 11:14]
    p_rel = p_tcp - p_tcp[0]

    div_summary = {
        "positive_control": {
            "source": str(JAW_EXP / "pilot-control-verified"),
            "success": bool(pj["success"]),
            "reason": pj["reason"],
            "steps": int(pj["steps"]),
            "first_geometric_entry_tick": pj["first_geometric_entry_tick"],
            "first_geometric_entry_s": pj["first_geometric_entry_tick"] / 30.0,
            "first_close_command_tick": pj["first_command_tick"],
            "first_close_command_s": pj["first_command_tick"] / 30.0,
            "first_measured_close_tick": pj["first_measured_close_tick"],
            "first_measured_close_s": pj["first_measured_close_tick"] / 30.0,
            "first_force_contact_tick": pj["first_force_contact_tick"],
            "first_force_contact_s": pj["first_force_contact_tick"] / 30.0,
            "first_lift_20mm_tick": p_lift,
            "first_lift_20mm_s": p_lift / 30.0,
            "proposed_gate_pass": (
                pj["first_geometric_entry_tick"] is not None
                and pj["first_command_tick"] > pj["first_geometric_entry_tick"]
                and pj["first_force_contact_tick"] is not None
                and pj["first_force_contact_tick"] < p_lift
            ),
            "original_force_first_pass": not pj["measured_early"],
        },
        "failing_baselines": {},
    }

    for seed in (42, 43, 44):
        rows_out = []
        for p_id in range(7):
            rj = read_json(JAW_EXP / f"rollouts-cpu-projected-cube/baseline-s{seed}/rollout-{p_id:02d}.json")
            rt = np.load(JAW_EXP / f"rollouts-cpu-projected-cube/baseline-s{seed}/rollout-{p_id:02d}.npy")
            n = min(len(rt), len(pt))
            b_rel = rt[:n, 11:14] - rt[0, 11:14]
            tcp_err_m = np.linalg.norm(b_rel - p_rel[:n], axis=1)
            div_tcp_5mm = first_sustained(tcp_err_m > 0.005, 3)
            div_tcp_10mm = first_sustained(tcp_err_m > 0.010, 3)
            jcmd_05 = first_sustained(rt[:, 1] >= 0.05, 3)
            jmeas_05 = first_sustained(rt[:, 2] >= rt[0, 2] + 0.05, 3)
            earliest = min(x for x in (div_tcp_5mm, jcmd_05, jmeas_05) if x is not None)
            # Check reachability & cube undisturbed at earliest divergence
            cube_disp_at_div_mm = float(1000.0 * np.linalg.norm(rt[earliest, 8:11] - rt[0, 8:11]))
            jaw_at_div = float(rt[earliest, 2])
            min_dist_mm = float(1000.0 * np.linalg.norm(rt[:, 11:14] - rt[:, 8:11], axis=1).min())
            rows_out.append({
                "perturbation": p_id,
                "tcp_div_5mm_tick": div_tcp_5mm,
                "tcp_div_10mm_tick": div_tcp_10mm,
                "first_close_cmd_tick": jcmd_05,
                "first_measured_close_tick": jmeas_05,
                "earliest_sustained_div_tick": earliest,
                "earliest_sustained_div_s": earliest / 30.0,
                "precedes_pilot_geom_entry_s": (pj["first_geometric_entry_tick"] - earliest) / 30.0,
                "cube_disp_at_div_mm": cube_disp_at_div_mm,
                "jaw_closure_at_div": jaw_at_div,
                "cube_reachable_at_div": bool(cube_disp_at_div_mm < 1.0 and jaw_at_div < 0.05),
                "min_tcp_to_cube_mm": min_dist_mm,
                "first_geom_entry_tick": rj["first_geometric_entry_tick"],
                "first_force_contact_tick": rj["first_force_contact_tick"],
                "success": bool(rj["success"]),
            })
        div_summary["failing_baselines"][f"seed_{seed}"] = rows_out

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timeline_and_divergence.json").write_text(json.dumps({"timeline": timeline, "divergence": div_summary}, indent=2) + "\n", encoding="utf-8")
    print("Wrote", OUT / "timeline_and_divergence.json")
    print("Pilot close window:", timeline["recordings"]["0"]["blockly_command_windows_s"]["close_300"])
    print("Pilot encoder close:", timeline["recordings"]["0"]["pilot_encoder_events"]["close_25pulse_with_clock_unc_s"])
    print("Positive control proposed gate:", div_summary["positive_control"]["proposed_gate_pass"],
          "| original force-first:", div_summary["positive_control"]["original_force_first_pass"])
    for seed in (42, 43, 44):
        rs = div_summary["failing_baselines"][f"seed_{seed}"]
        ticks = [r["earliest_sustained_div_tick"] for r in rs]
        reach = sum(r["cube_reachable_at_div"] for r in rs)
        print(f"Seed {seed}: earliest div ticks={ticks} ({min(ticks)/30:.2f}..{max(ticks)/30:.2f}s), reachable={reach}/{len(rs)}")


if __name__ == "__main__":
    main()
