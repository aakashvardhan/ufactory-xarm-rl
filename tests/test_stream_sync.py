import numpy as np
import pytest

from xarm_twin.stream_sync import estimate_lag, fit_clock, joints_at, stream_stats


def taps(t, at=(1.0, 4.0)):
    return sum(np.exp(-((t - a) / 0.02) ** 2) for a in at)


def test_stream_stats_reports_rate_and_gaps():
    t = np.r_[np.arange(0, 1, 0.01), np.arange(1.2, 2, 0.01)]
    stats = stream_stats(t, 0.010)
    assert stats["median_period_ms"] == pytest.approx(10.0)
    assert stats["max_gap_ms"] == pytest.approx(210.0, abs=0.1)
    assert len(stats["gaps"]) == 1


def test_clock_fit_recovers_offset_and_drift():
    device = np.arange(0, 60, 1 / 30)
    host = 2.5 + device * (1 + 40e-6) + np.random.default_rng(0).normal(0, 0.0005, device.size)
    fit = fit_clock(device, host)
    assert fit["offset_s"] == pytest.approx(2.5, abs=1e-3) and fit["drift_ppm"] == pytest.approx(40, abs=5)


def test_lag_estimate_recovers_a_known_delay_from_two_taps():
    t_arm = np.arange(0, 5, 0.01)
    t_cam = np.arange(0, 5, 1 / 30)
    result = estimate_lag(t_arm, taps(t_arm), t_cam, taps(t_cam - 0.047))
    assert result["lag_s"] == pytest.approx(0.047, abs=0.005)


def test_lag_estimate_refuses_an_ambiguous_peak():
    t = np.arange(0, 5, 0.01)
    periodic = np.sin(2 * np.pi * 10 * t)  # repeats every 100 ms, inside the ±300 ms search
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_lag(t, periodic, t, np.sin(2 * np.pi * 10 * (t - 0.02)))


def test_lag_estimate_refuses_unrelated_signals():
    rng = np.random.default_rng(1)  # without a correlation floor this seed gives a "distinct" peak at r = 0.21
    t_arm = np.arange(0, 5, 0.01)
    t_cam = np.arange(0, 5, 1 / 30)
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_lag(t_arm, rng.random(t_arm.size), t_cam, rng.random(t_cam.size))


def test_lag_estimate_refuses_a_delay_outside_the_window():
    rng = np.random.default_rng(1)  # 5% noise; without a correlation floor this seed gives lag 0.26 s at r = 0.15
    t_arm = np.arange(0, 5, 0.01)
    t_cam = np.arange(0, 5, 1 / 30)
    with pytest.raises(ValueError, match="ambiguous|edge"):
        estimate_lag(t_arm, taps(t_arm) + rng.normal(0, 0.05, t_arm.size),
                     t_cam, taps(t_cam - 0.5) + rng.normal(0, 0.05, t_cam.size))


def test_joint_lookup_refuses_to_interpolate_across_a_gap():
    t = np.r_[np.arange(0, 1, 0.01), np.arange(1.2, 2, 0.01)]
    joints = np.tile(t[:, None], (1, 7))
    np.testing.assert_allclose(joints_at(np.array([0.505]), t, joints)[0], 0.505)
    with pytest.raises(ValueError, match="gap"):
        joints_at(np.array([1.1]), t, joints)
    with pytest.raises(ValueError, match="outside"):
        joints_at(np.array([2.5]), t, joints)
