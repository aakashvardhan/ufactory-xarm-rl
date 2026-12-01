"""Timing of the recorded streams: rate and gaps, camera clock drift, and the camera-to-arm delay. numpy only.

The controller report (`controller_report.load_recording`) carries no device time, only the host time at which
each packet's bytes arrived. Each camera frame has a device timestamp (`timestamp_ms`; in either host-clock domain,
`act_cameras.HOST_CLOCK_DOMAINS`, this is on the host's system clock in ms) and the host `time.monotonic()` at
which `capture_cameras` received it. These functions measure how regular each stream is, how the camera clock
runs against the host, and how much later (or earlier) the wrist camera shows an arm motion than the report does,
so camera frames can be paired with joint readings without silent interpolation across dropouts.
"""
import numpy as np

GAP_FACTOR = 1.5  # an interval longer than GAP_FACTOR x nominal period counts as a gap
MAX_INTERPOLATION_GAP_S = 0.05  # joints_at never interpolates across a longer interval
LAG_SEARCH_S = 0.3  # estimate_lag searches lags within +-LAG_SEARCH_S
MIN_PEAK_RATIO = 1.2  # the correlation peak must beat any other local maximum >= PEAK_SEPARATION_S away by this
MIN_PEAK_CORRELATION = 0.5  # and its Pearson correlation must reach this (rejects unrelated signals / missed taps)
PEAK_SEPARATION_S = 0.030
GRID_S = 0.001

# Pass thresholds for a timing take (analyze_timing_take.py).
MAX_TAP_DISAGREEMENT_S = 0.010  # the delays measured at the two taps must agree within this
MAX_DRIFT_PPM = 100  # camera clock against the host clock
MAX_MOTION_GAP_MS = 100  # longest allowed interval in the report stream


def _times(times_s, name="times") -> np.ndarray:
    t = np.asarray(times_s, dtype=np.float64).ravel()
    if not np.all(np.isfinite(t)):
        raise ValueError(f"{name} contain non-finite values")
    if t.size > 1 and np.any(np.diff(t) < 0):
        raise ValueError(f"{name} are not in non-decreasing order")
    return t


def stream_stats(times_s, nominal_period_s: float) -> dict:
    """Rate and gaps of one stream from its sample times (seconds).

    Returns `count`, `median_period_ms`, `p99_period_ms`, `max_gap_ms` (the longest interval) and `gaps`, a list
    of `[start_s, duration_ms]` for every interval longer than GAP_FACTOR x `nominal_period_s` (start_s is the
    time of the sample before the gap). Equal consecutive times (several packets delivered by one socket read)
    count as zero-length intervals.
    """
    t = _times(times_s)
    if t.size < 2:
        raise ValueError(f"stream_stats needs at least 2 samples, got {t.size}")
    periods = np.diff(t)
    limit = GAP_FACTOR * nominal_period_s
    gaps = [[float(t[i]), float(periods[i] * 1e3)] for i in np.flatnonzero(periods > limit)]
    return {
        "count": int(t.size),
        "median_period_ms": float(np.median(periods) * 1e3),
        "p99_period_ms": float(np.percentile(periods, 99) * 1e3),
        "max_gap_ms": float(periods.max() * 1e3),
        "gaps": gaps,
    }


def fit_clock(device_s, host_s) -> dict:
    """Least-squares fit `host = offset + (1 + drift) x device`.

    Returns `offset_s`, `drift_ppm` (drift x 1e6), `residual_p99_ms` (99th percentile of |residual|) and `count`.
    For the cameras, device = `timestamp_ms / 1000` (system time) and host = the arrival `time.monotonic()`.
    Those two clocks have different origins, so `offset_s` only absorbs the origin difference and has no meaning
    on its own; `drift_ppm` (how fast the camera timestamps run against the host monotonic clock) and the
    residual (arrival jitter) are what matter. The fit is done on times relative to the first sample, so the
    large absolute values of unix time do not cost precision.
    """
    device = _times(device_s, "device times")
    host = np.asarray(host_s, dtype=np.float64).ravel()
    if device.size != host.size:
        raise ValueError(f"device and host times differ in length ({device.size} vs {host.size})")
    if device.size < 3 or device[-1] == device[0]:
        raise ValueError("fit_clock needs at least 3 samples spanning a nonzero interval")
    if not np.all(np.isfinite(host)):
        raise ValueError("host times contain non-finite values")
    x = device - device[0]
    y = (host - host[0]) - x  # = c + drift * x + noise
    drift, c = np.polyfit(x, y, 1)
    residual = y - (c + drift * x)
    offset = host[0] - device[0] + c - drift * device[0]
    return {
        "offset_s": float(offset),
        "drift_ppm": float(drift * 1e6),
        "residual_p99_ms": float(np.percentile(np.abs(residual), 99) * 1e3),
        "count": int(device.size),
    }


def frame_motion(gray_frames: np.ndarray) -> np.ndarray:
    """Per-frame image motion: mean absolute difference to the previous frame on frames downsampled x4.

    `gray_frames` is (N, H, W) uint8. The first value is 0. Downsampling is plain slicing ([::4, ::4]).
    """
    frames = np.asarray(gray_frames)
    if frames.ndim != 3:
        raise ValueError(f"frame_motion expects (N, H, W) frames, got shape {frames.shape}")
    small = frames[:, ::4, ::4].astype(np.float32)
    motion = np.zeros(len(small), dtype=np.float64)
    if len(small) > 1:
        motion[1:] = np.abs(small[1:] - small[:-1]).mean(axis=(1, 2))
    return motion


def _median_period(t: np.ndarray) -> float:
    return float(np.median(np.diff(t))) if t.size > 1 else np.inf


def estimate_lag(t_ref, s_ref, t_other, s_other, max_lag_s: float = LAG_SEARCH_S) -> dict:
    """Delay of `other` relative to `ref` from a normalised cross-correlation of the two signals.

    Lags run over a 1 ms grid within +-`max_lag_s`. For each lag L the correlation is the Pearson correlation
    (both sides z-scored) between the sparser signal's own samples and the denser signal linearly interpolated
    at the matching shifted times: corr(other(t_k), ref(t_k - L)) when `other` is the sparser one (ties: other),
    corr(ref(t_k), other(t_k + L)) otherwise. Only samples whose shifted lookups stay inside the denser signal for
    every lag are used, so every lag is scored on the same samples. The best peak is refined with a parabola
    through it and its two neighbours. `lag_s` is positive when `other` happens later than `ref`.

    Why not interpolate both signals onto the grid and np.correlate them: linear interpolation of a sharp tap
    sampled at 30 Hz moves its apparent centre by a sub-frame-phase-dependent amount; on a 20 ms tap that
    biased the delay by up to 6.6 ms (5.6 ms at a 47 ms delay). Scoring the sparse samples where they were
    actually taken removes that bias (about 1 ms worst case on the same signals).

    `peak_ratio` = best peak / best other local maximum at least 30 ms from it (within the search range); it is
    inf when there is no such local maximum or when that maximum is not positive. Raises ValueError containing
    "ambiguous" when the best peak's correlation (`peak_correlation`) is below MIN_PEAK_CORRELATION (checked
    first) or `peak_ratio < MIN_PEAK_RATIO`, and ValueError when the best peak lies on the edge of the search
    range (the true delay may lie outside it). peak_ratio alone does not reject unrelated signals: noise gives
    "distinct" peaks at r ~ 0.2.
    """
    t_ref, t_other = _times(t_ref, "reference times"), _times(t_other, "other times")
    s_ref = np.asarray(s_ref, dtype=np.float64).ravel()
    s_other = np.asarray(s_other, dtype=np.float64).ravel()
    if t_ref.size != s_ref.size or t_other.size != s_other.size:
        raise ValueError("each signal needs one value per time")
    if min(t_ref.size, t_other.size) < 2 or not (np.all(np.isfinite(s_ref)) and np.all(np.isfinite(s_other))):
        raise ValueError("each signal needs at least 2 finite samples")
    m = int(round(max_lag_s / GRID_S))
    lags = GRID_S * np.arange(-m, m + 1)
    if _median_period(t_other) >= _median_period(t_ref):
        t_sparse, s_sparse, t_dense, s_dense, sign = t_other, s_other, t_ref, s_ref, -1.0  # ref(t_k - L)
    else:
        t_sparse, s_sparse, t_dense, s_dense, sign = t_ref, s_ref, t_other, s_other, 1.0  # other(t_k + L)
    keep = (t_sparse >= t_dense[0] + lags[-1]) & (t_sparse <= t_dense[-1] - lags[-1])
    t_k, v = t_sparse[keep], s_sparse[keep] - s_sparse[keep].mean()
    if t_k.size < 3 or not np.any(v):
        raise ValueError(f"too few varying samples ({t_k.size}) overlap for a +-{max_lag_s} s search")
    dense = np.interp((t_k[None, :] + sign * lags[:, None]).ravel(), t_dense, s_dense).reshape(lags.size, t_k.size)
    dense -= dense.mean(axis=1, keepdims=True)
    norm = np.sqrt((dense * dense).sum(axis=1) * (v @ v))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(norm > 0, (dense @ v) / norm, 0.0)
    best = int(np.argmax(corr))
    peak = corr[best]
    if peak < MIN_PEAK_CORRELATION:
        raise ValueError(f"ambiguous: peak correlation {peak:.3f} < {MIN_PEAK_CORRELATION} "
                         "(signals unrelated, or the event is outside the window or the lag search)")
    if best == 0 or best == corr.size - 1:
        raise ValueError(f"correlation peak at the edge of the +-{max_lag_s} s search; the delay may lie outside it")
    interior = np.arange(1, corr.size - 1)
    local = interior[(corr[interior] > corr[interior - 1]) & (corr[interior] >= corr[interior + 1])]
    far = local[np.abs(local - best) * GRID_S >= PEAK_SEPARATION_S - 1e-9]
    second = corr[far].max() if far.size else -np.inf
    peak_ratio = float(peak / second) if second > 0 else float("inf")
    if peak_ratio < MIN_PEAK_RATIO:
        raise ValueError(f"ambiguous correlation peak: ratio {peak_ratio:.3f} < {MIN_PEAK_RATIO}")
    left, right = corr[best - 1], corr[best + 1]
    curvature = left - 2 * peak + right
    shift = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    return {
        "lag_s": float((best - m + shift) * GRID_S),
        "peak_ratio": peak_ratio,
        "peak_correlation": float(peak),
        "samples": int(t_k.size),
    }


def joints_at(query_s, report_t_s, joints, lag_s: float = 0.0) -> np.ndarray:
    """Joint values (M, 7) linearly interpolated from the report at `query_s - lag_s`.

    Raises ValueError containing "outside" if a shifted query is before the first or after the last report
    sample, and containing "gap" if it falls inside an interval between report samples longer than
    MAX_INTERPOLATION_GAP_S. A query exactly on a sample is never in a gap.
    """
    t = _times(report_t_s, "report times")
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[0] != t.size:
        raise ValueError(f"joints shape {joints.shape} does not match {t.size} report times")
    if t.size < 2:
        raise ValueError("joints_at needs at least 2 report samples")
    q = np.asarray(query_s, dtype=np.float64).ravel() - lag_s
    if np.any(~np.isfinite(q)) or np.any(q < t[0]) or np.any(q > t[-1]):
        raise ValueError(f"query outside the report ({t[0]:.3f} to {t[-1]:.3f} s)")
    upper = np.searchsorted(t, q, side="left").clip(1, t.size - 1)
    on_sample = (t[upper] == q) | (t[upper - 1] == q)
    span = t[upper] - t[upper - 1]
    bad = ~on_sample & (span > MAX_INTERPOLATION_GAP_S)
    if np.any(bad):
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"query {q[i]:.3f} s falls in a {span[i] * 1e3:.0f} ms gap in the report "
                         f"(> {MAX_INTERPOLATION_GAP_S * 1e3:.0f} ms)")
    return np.stack([np.interp(q, t, joints[:, k]) for k in range(joints.shape[1])], axis=1)


# Two-sided 95% Student t quantiles t(0.975, df), df = 1..30. Past 30 the df-30 value is used, which errs wide.
_T975 = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
         2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
         2.079614, 2.073873, 2.068658, 2.063899, 2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272)


def pool_lags(lags_s) -> dict:
    """Mean of independent delay estimates (s) with the sample sd, its standard error and a 95% t-interval.

    For taps from several timing takes: each is one draw of the camera-to-report delay, so the interval says how
    well their mean is known and `sd_s` how much one event's delay varies. Raises ValueError for fewer than 2.
    """
    lags = np.asarray(lags_s, dtype=np.float64).ravel()
    if lags.size < 2 or not np.all(np.isfinite(lags)):
        raise ValueError(f"pooling needs at least 2 finite delays, got {lags.size}")
    mean, sd = float(lags.mean()), float(lags.std(ddof=1))
    sem = sd / np.sqrt(lags.size)
    half = _T975[min(lags.size - 1, len(_T975)) - 1] * sem
    return {"n": int(lags.size), "mean_s": mean, "sd_s": sd, "sem_s": float(sem),
            "ci95_s": [mean - half, mean + half], "min_s": float(lags.min()), "max_s": float(lags.max())}
