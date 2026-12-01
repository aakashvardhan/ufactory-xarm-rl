r"""Pool the camera-to-report delay over every tap that passed its own checks, across timing takes.

Inputs (offline): one or more OUTPUT directories of analyze_timing_take.py (each with timing.json).

A take's pass rule needs two taps that agree within MAX_TAP_DISAGREEMENT_S; a take with one usable tap gives no
verdict but still one delay estimate. This collects every tap whose estimate exists (an estimate exists only when it
passed estimate_lag's peak-correlation and peak-ratio checks) and reports their mean, sample sd, standard error and
95% t-interval (stream_sync.pool_lags). Taps that gave no estimate are listed under `excluded` with the reason.
No threshold is applied or changed here: the sd is what one event's delay varies by, the interval how well the mean
delay is known. Takes must share one wrist timestamp domain: system_time stamps (arrival at the PC) and global_time
stamps (capture) measure different delays. Each tap records the wrist colour-sensor settings of its capture
(`exposure`, null for a capture taken before exposure was fixed, i.e. on auto-exposure).

Usage: .venv\Scripts\python.exe scripts\diagnostics\pool_timing_takes.py <analysis-dir> [...] --output pooled.json
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from xarm_twin.stream_sync import pool_lags  # noqa: E402

WRIST = "gripper_cam"


def pool(analysis_dirs) -> dict:
    taps, excluded, domains = [], [], set()
    for analysis in analysis_dirs:
        timing = json.loads((Path(analysis) / "timing.json").read_text(encoding="utf-8"))
        domains.add(tuple(timing["cameras"][WRIST]["timestamp_domains"]))
        capture = json.loads((Path(timing["capture_dir"]) / "cameras" / "capture.json").read_text(encoding="utf-8"))
        exposure = capture["report"].get("profiles", {}).get(WRIST, {}).get("colour_sensor")
        for tap in timing["taps"]:
            where = {"analysis": str(analysis), "window_s": tap["window_s"]}
            if tap.get("lag_s") is None:
                excluded.append({**where, "reason": tap.get("error", "no delay estimate")})
            else:
                taps.append({**where, "lag_s": tap["lag_s"], "peak_correlation": tap["peak_correlation"],
                             "exposure": exposure})
    if len(domains) != 1 or len(next(iter(domains))) != 1:
        raise ValueError(f"the takes' wrist timestamps are not in one domain: {sorted(domains)}")
    return {"schema": 1, "timestamp_domain": next(iter(domains))[0], "taps": taps, "excluded": excluded,
            **pool_lags([tap["lag_s"] for tap in taps])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("analyses", nargs="+", type=Path, help="analyze_timing_take.py output directories")
    parser.add_argument("--output", type=Path, required=True, help="pooled JSON to write")
    args = parser.parse_args(argv)
    result = pool(args.analyses)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for tap in result["taps"]:
        print(f"  {tap['lag_s'] * 1e3:7.1f} ms  corr {tap['peak_correlation']:.3f}  {tap['analysis']} {tap['window_s']}")
    for tap in result["excluded"]:
        print(f"  excluded: {tap['analysis']} {tap['window_s']}: {tap['reason']}")
    lo, hi = result["ci95_s"]
    print(f"camera minus report: {result['mean_s'] * 1e3:.1f} ms over {result['n']} taps "
          f"(sd {result['sd_s'] * 1e3:.1f} ms, 95% CI {lo * 1e3:.1f} .. {hi * 1e3:.1f} ms), {result['timestamp_domain']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
