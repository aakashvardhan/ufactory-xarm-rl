"""Pooling the camera-to-arm delay over every tap that passed its own checks, across timing takes."""
import json

import pytest

from xarm_twin.stream_sync import pool_lags


def test_pooled_delay_has_a_t_interval_from_the_sample_spread():
    # Hand-computed: mean -25 ms; squared deviations 2 x 225 + 2 x 25 = 500 (ms^2); sample variance 500 / 3;
    # sd 12.9099 ms; sem 6.45497 ms; t(0.975, df 3) = 3.182446 -> half-width 20.5426 ms.
    pooled = pool_lags([-0.010, -0.020, -0.030, -0.040])
    assert pooled["n"] == 4
    assert pooled["mean_s"] == pytest.approx(-0.025)
    assert pooled["sd_s"] == pytest.approx(0.0129099, abs=1e-7)
    assert pooled["sem_s"] == pytest.approx(0.00645497, abs=1e-8)
    assert pooled["ci95_s"] == pytest.approx([-0.0455426, -0.0044574], abs=1e-7)
    assert (pooled["min_s"], pooled["max_s"]) == (-0.040, -0.010)


def test_one_delay_has_no_spread_to_pool():
    with pytest.raises(ValueError, match="at least 2"):
        pool_lags([-0.030])


GLOBAL, SYSTEM = "timestamp_domain.global_time", "timestamp_domain.system_time"
FIXED = {"auto_exposure": False, "exposure": 78, "gain": 64}


def write_analysis(root, name, taps, domain=GLOBAL, colour_sensor=None):
    """An analyze_timing_take output directory (timing.json) and the capture it points at."""
    capture = root / f"capture-{name}"
    (capture / "cameras").mkdir(parents=True)
    profile = {"serial": "250122074608"} | ({"colour_sensor": colour_sensor} if colour_sensor else {})
    (capture / "cameras" / "capture.json").write_text(json.dumps(
        {"schema": 1, "report": {"profiles": {"gripper_cam": profile}}, "frames": {}}))
    analysis = root / f"analysis-{name}"
    analysis.mkdir()
    (analysis / "timing.json").write_text(json.dumps({
        "schema": 1, "capture_dir": str(capture),
        "cameras": {"gripper_cam": {"timestamp_domains": [domain]}, "top_cam": {"timestamp_domains": [domain]}},
        "taps": taps}))
    return analysis


def estimated(window, lag_s, correlation=0.99):
    return {"window_s": window, "frames": 61, "lag_s": lag_s, "peak_ratio": "inf", "peak_correlation": correlation,
            "samples": 60, "peak_ratio_ok": True, "peak_correlation_ok": True}


def test_every_estimated_tap_is_pooled_and_every_refused_one_is_listed(tmp_path):
    from scripts.diagnostics.pool_timing_takes import pool

    a = write_analysis(tmp_path, "a", [estimated([29.2, 31.2], -0.010), estimated([124.4, 126.4], -0.020)])
    b = write_analysis(tmp_path, "b", [estimated([28.4, 31.6], -0.030),
                                       {"window_s": [123.9, 126.1], "frames": 67, "error": "ambiguous correlation peak"}],
                       colour_sensor=FIXED)
    c = write_analysis(tmp_path, "c", [{"window_s": [29.2, 31.3], "frames": 64, "error": "ambiguous correlation peak"},
                                       estimated([124.5, 126.6], -0.040, correlation=0.887)], colour_sensor=FIXED)
    result = pool([a, b, c])
    assert [(tap["analysis"], tap["window_s"], tap["lag_s"]) for tap in result["taps"]] == [
        (str(a), [29.2, 31.2], -0.010), (str(a), [124.4, 126.4], -0.020),
        (str(b), [28.4, 31.6], -0.030), (str(c), [124.5, 126.6], -0.040)]
    assert [tap["exposure"] for tap in result["taps"]] == [None, None, FIXED, FIXED]  # None: auto-exposure
    assert [(tap["analysis"], tap["window_s"], tap["reason"]) for tap in result["excluded"]] == [
        (str(b), [123.9, 126.1], "ambiguous correlation peak"), (str(c), [29.2, 31.3], "ambiguous correlation peak")]
    assert result["timestamp_domain"] == GLOBAL
    assert result["n"] == 4 and result["mean_s"] == pytest.approx(-0.025)


def test_takes_stamped_in_different_domains_are_not_pooled(tmp_path):
    from scripts.diagnostics.pool_timing_takes import pool

    a = write_analysis(tmp_path, "a", [estimated([1, 2], -0.010), estimated([3, 4], -0.020)])
    b = write_analysis(tmp_path, "b", [estimated([1, 2], 0.050), estimated([3, 4], 0.060)], domain=SYSTEM)
    with pytest.raises(ValueError, match="domain"):
        pool([a, b])


def test_the_command_writes_the_pooled_result(tmp_path, capsys):
    from scripts.diagnostics.pool_timing_takes import main

    a = write_analysis(tmp_path, "a", [estimated([1, 2], -0.010), estimated([3, 4], -0.040)])
    output = tmp_path / "pooled.json"
    assert main([str(a), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["mean_s"] == pytest.approx(-0.025)
    assert "-25.0 ms" in capsys.readouterr().out
