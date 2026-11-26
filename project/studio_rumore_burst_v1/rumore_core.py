"""Numerical core for the local Poisson burst feasibility study.

The module deliberately depends only on NumPy and the Python standard library.
All scans use aggregate 100 ms spike counts.  A local window is compared with
both neighbouring flanks; either disagreement with a flank censors the score.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import zipfile

import numpy as np


SQRT2 = math.sqrt(2.0)
DEFAULT_WIDTHS_S = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0)


def _as_counts(counts):
    values = np.asarray(counts, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must be finite and non-negative")
    return values


def _prefix(values):
    return np.concatenate(
        [np.zeros((values.shape[0], 1), dtype=float), np.cumsum(values, axis=1)],
        axis=1,
    )


def poisson_deviance(c, b, m, nb):
    """One-sided two-sample Poisson deviance, zero when c/m <= b/nb."""
    c, b = np.broadcast_arrays(np.asarray(c, float), np.asarray(b, float))
    m = float(m)
    nb = float(nb)
    total = c + b
    expected_c = total * m / (m + nb)
    expected_b = total * nb / (m + nb)

    def term(x, expected):
        out = np.zeros_like(x)
        mask = x > 0
        out[mask] = x[mask] * np.log(x[mask] / expected[mask])
        return out

    deviance = 2.0 * (term(c, expected_c) + term(b, expected_b))
    return np.where(c * nb > b * m, np.maximum(deviance, 0.0), 0.0)


def poisson_window_scores(counts, starts, m, flank_bins, guard_bins):
    """Scores for the same window width at explicit starts."""
    values = _as_counts(counts)
    prefix = _prefix(values)
    starts = np.asarray(starts, dtype=int)
    if starts.ndim != 1 or starts.size == 0:
        raise ValueError("starts must be a non-empty one-dimensional array")
    if (starts < flank_bins + guard_bins).any():
        raise ValueError("window starts inside the left flank/guard")
    if (starts + m + guard_bins + flank_bins > values.shape[1]).any():
        raise ValueError("window starts inside the right flank/guard")
    window = prefix[:, starts + m] - prefix[:, starts]
    left = prefix[:, starts - guard_bins] - prefix[:, starts - guard_bins - flank_bins]
    right_start = starts + m + guard_bins
    right = prefix[:, right_start + flank_bins] - prefix[:, right_start]
    return np.minimum(
        poisson_deviance(window, left, m, flank_bins),
        poisson_deviance(window, right, m, flank_bins),
    )


def _window_bounds(n_samples, widths_bins, flank_bins, guard_bins):
    for m in widths_bins:
        last = n_samples - m - guard_bins - flank_bins
        starts = np.arange(flank_bins + guard_bins, last + 1, dtype=int)
        if starts.size:
            yield int(m), starts


def scan_poisson(
    counts,
    widths_s=DEFAULT_WIDTHS_S,
    dt_s=0.1,
    flank_s=5.0,
    guard_s=0.2,
    profile=False,
):
    """Maximum one-sided deviance over all positions and predeclared widths."""
    values = _as_counts(counts)
    n_rows, n_samples = values.shape
    flank_bins = int(round(flank_s / dt_s))
    guard_bins = int(round(guard_s / dt_s))
    widths_bins = [int(round(width / dt_s)) for width in widths_s]
    best_score = np.zeros(n_rows, dtype=float)
    best_records = [None] * n_rows
    curve = np.zeros(n_samples, dtype=float) if profile else None
    for m, starts in _window_bounds(n_samples, widths_bins, flank_bins, guard_bins):
        scores = poisson_window_scores(values, starts, m, flank_bins, guard_bins)
        row_max = scores.max(axis=1)
        better = row_max > best_score
        if better.any():
            local_arg = scores.argmax(axis=1)
            for row in np.flatnonzero(better):
                start = int(starts[local_arg[row]])
                best_score[row] = float(row_max[row])
                best_records[row] = {
                    "score": float(row_max[row]),
                    "start_bin": start,
                    "width_bins": int(m),
                    "start_s": start * dt_s,
                    "end_s": (start + m) * dt_s,
                    "width_s": m * dt_s,
                }
        if profile:
            centers = starts + m // 2
            np.maximum.at(curve, centers, scores.max(axis=0))
    return {
        "best_score": best_score,
        "best_scores": best_records,
        "profile": curve,
        "flank_bins": flank_bins,
        "guard_bins": guard_bins,
        "widths_bins": widths_bins,
    }


def poisson_interval_score(counts, start_bin, width_bins, flank_bins=50, guard_bins=2):
    values = _as_counts(counts)
    scores = poisson_window_scores(
        values, np.array([int(start_bin)]), int(width_bins), flank_bins, guard_bins
    )
    return float(scores[0, 0])


def variance_interval_score(counts, start_bin, width_bins, flank_bins=50, guard_bins=2, hac_lags=5):
    values = _as_counts(counts)
    scores = _variance_scores_for_width(
        values,
        np.array([int(start_bin)]),
        int(width_bins),
        flank_bins,
        guard_bins,
        hac_lags,
    )
    return float(scores[0, 0])


def _cross_prefixes(values, max_lag):
    prefixes = []
    for lag in range(1, max_lag + 1):
        cross = values[:, :-lag] * values[:, lag:]
        prefixes.append(_prefix(cross))
    return prefixes


def _hac_variance_of_mean(
    values,
    starts,
    length,
    means,
    prefix,
    prefix_square,
    cross_prefixes,
    hac_lags,
    minimum_variance,
):
    starts = np.asarray(starts, dtype=int)
    window_sum = prefix[:, starts + length] - prefix[:, starts]
    window_square = prefix_square[:, starts + length] - prefix_square[:, starts]
    if length >= 2:
        sample_variance = (window_square - window_sum * window_sum / length) / (length - 1)
    else:
        sample_variance = np.zeros_like(means)
    gamma0 = (window_square - window_sum * window_sum / length) / length
    accumulated = gamma0.copy()
    max_lag = min(int(hac_lags), max(0, length - 1))
    for lag in range(1, max_lag + 1):
        cross = (
            cross_prefixes[lag - 1][:, starts + length - lag]
            - cross_prefixes[lag - 1][:, starts]
        )
        first_sum = window_sum - (
            prefix[:, starts + length] - prefix[:, starts + length - lag]
        )
        second_sum = window_sum - (prefix[:, starts + lag] - prefix[:, starts])
        covariance = (
            cross
            - means * first_sum
            - means * second_sum
            + (length - lag) * means * means
        ) / length
        weight = 1.0 - lag / (max_lag + 1.0)
        accumulated = accumulated + 2.0 * weight * covariance
    hac_variance = accumulated / length
    regularized_increment = np.maximum(sample_variance, means) / length
    return np.maximum(np.maximum(hac_variance, regularized_increment), minimum_variance)


def _variance_scores_for_width(
    values,
    starts,
    m,
    flank_bins,
    guard_bins,
    hac_lags,
    minimum_variance=1e-09,
):
    n_rows, n_samples = values.shape
    prefix = _prefix(values)
    prefix_square = _prefix(values * values)
    max_lag_available = max(flank_bins - 1, m - 1, 1)
    cross_prefixes = _cross_prefixes(values, min(hac_lags, max_lag_available))

    window_sum = prefix[:, starts + m] - prefix[:, starts]
    mean_window = window_sum / m
    left_start = starts - guard_bins - flank_bins
    right_start = starts + m + guard_bins
    left_sum = prefix[:, starts - guard_bins] - prefix[:, left_start]
    right_sum = prefix[:, right_start + flank_bins] - prefix[:, right_start]
    mean_left = left_sum / flank_bins
    mean_right = right_sum / flank_bins

    if m >= 2:
        variance_window = _hac_variance_of_mean(
            values,
            starts,
            m,
            mean_window,
            prefix,
            prefix_square,
            cross_prefixes,
            hac_lags,
            minimum_variance,
        )
    else:
        left_square = prefix_square[:, starts - guard_bins] - prefix_square[:, left_start]
        right_square = (
            prefix_square[:, right_start + flank_bins] - prefix_square[:, right_start]
        )
        var_left_bin = np.maximum(
            (left_square - left_sum * left_sum / flank_bins) / (flank_bins - 1),
            mean_left,
        )
        var_right_bin = np.maximum(
            (right_square - right_sum * right_sum / flank_bins) / (flank_bins - 1),
            mean_right,
        )
        variance_window = np.maximum(
            0.5 * (var_left_bin + var_right_bin), minimum_variance
        )

    variance_left = _hac_variance_of_mean(
        values,
        left_start,
        flank_bins,
        mean_left,
        prefix,
        prefix_square,
        cross_prefixes,
        hac_lags,
        minimum_variance,
    )
    variance_right = _hac_variance_of_mean(
        values,
        right_start,
        flank_bins,
        mean_right,
        prefix,
        prefix_square,
        cross_prefixes,
        hac_lags,
        minimum_variance,
    )
    denominator_left = np.sqrt(variance_window + variance_left)
    denominator_right = np.sqrt(variance_window + variance_right)
    z_left = (mean_window - mean_left) / denominator_left
    z_right = (mean_window - mean_right) / denominator_right
    return np.maximum(np.minimum(z_left, z_right), 0.0)


def scan_variance(
    counts,
    widths_s=DEFAULT_WIDTHS_S,
    dt_s=0.1,
    flank_s=5.0,
    guard_s=0.2,
    hac_bandwidth_s=0.5,
    profile=False,
):
    """Maximum variance-aware local-mean z score over the complete scan."""
    values = _as_counts(counts)
    n_rows, n_samples = values.shape
    flank_bins = int(round(flank_s / dt_s))
    guard_bins = int(round(guard_s / dt_s))
    widths_bins = [int(round(width / dt_s)) for width in widths_s]
    hac_lags = max(0, int(math.floor(hac_bandwidth_s / dt_s + 1e-12)))
    best_score = np.zeros(n_rows, dtype=float)
    best_records = [None] * n_rows
    curve = np.zeros(n_samples, dtype=float) if profile else None
    for m, starts in _window_bounds(n_samples, widths_bins, flank_bins, guard_bins):
        scores = _variance_scores_for_width(
            values, starts, m, flank_bins, guard_bins, hac_lags
        )
        row_max = scores.max(axis=1)
        better = row_max > best_score
        if better.any():
            local_arg = scores.argmax(axis=1)
            for row in np.flatnonzero(better):
                start = int(starts[local_arg[row]])
                best_score[row] = float(row_max[row])
                best_records[row] = {
                    "score": float(row_max[row]),
                    "start_bin": start,
                    "width_bins": int(m),
                    "start_s": start * dt_s,
                    "end_s": (start + m) * dt_s,
                    "width_s": m * dt_s,
                }
        if profile:
            centers = starts + m // 2
            np.maximum.at(curve, centers, scores.max(axis=0))
    return {
        "best_score": best_score,
        "best_scores": best_records,
        "profile": curve,
        "flank_bins": flank_bins,
        "guard_bins": guard_bins,
        "widths_bins": widths_bins,
        "hac_lags": hac_lags,
    }


def empirical_cutoff(scores, alpha):
    values = np.sort(np.asarray(scores, dtype=float))
    if values.size == 0:
        raise ValueError("empty calibration sample")
    rank_zero_based = int(math.ceil((values.size + 1) * (1.0 - alpha))) - 1
    rank_zero_based = min(max(rank_zero_based, 0), values.size - 1)
    return float(values[rank_zero_based]), rank_zero_based + 1


def wilson_interval(successes, total, z=1.95996398454):
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def bin_spike_times(trains, duration_s, dt_s=0.1):
    n_bins = int(round(duration_s / dt_s))
    counts = np.zeros(n_bins, dtype=np.int64)
    for train in trains:
        values = np.asarray(train, dtype=float)
        if values.size == 0:
            continue
        indices = np.floor(values / dt_s).astype(int)
        indices = indices[(indices >= 0) & (indices < n_bins)]
        np.add.at(counts, indices, 1)
    return counts


def old_control_counts(
    seed,
    single,
    duration_s=120.0,
    dt_s=0.1,
    n_channels=60,
    n_extra=100,
):
    """The frozen raw-spike generator from the previous experiment.

    RNG order follows ``outputs/review_ibrido_fix_20261016/code/experiment.py``:
    one uniform draw per channel, then the optional single-channel packets.
    """
    rng = np.random.default_rng(int(seed))
    trains = []
    intervals = []
    for channel in range(n_channels):
        hz = 0.1 if single else 3.0
        train = np.sort(rng.uniform(0.0, duration_s, rng.poisson(hz * duration_s)))
        if single and channel == 0:
            packet_times = np.arange(5.0, duration_s - 5.0, 5.0)
            extra = np.concatenate(
                [rng.uniform(t, t + 0.5, n_extra) for t in packet_times]
            )
            train = np.sort(np.r_[train, extra])
            intervals = [(float(t), float(t + 0.5)) for t in packet_times]
        trains.append(train)
    return bin_spike_times(trains, duration_s, dt_s), intervals


def _ar1_lognormal_intensity(rng, n_bins, dt_s, mean, sigma, tau_s):
    rho = math.exp(-dt_s / float(tau_s))
    innovations = rng.normal(size=n_bins)
    latent = np.empty(n_bins, dtype=float)
    latent[0] = innovations[0]
    scale = math.sqrt(max(1.0 - rho * rho, 1e-12))
    for index in range(1, n_bins):
        latent[index] = rho * latent[index - 1] + scale * innovations[index]
    return mean * np.exp(sigma * latent - 0.5 * sigma * sigma)


def nuisance_counts(family, rng, n_bins, spec, dt_s=0.1):
    if family == "poisson_low":
        return rng.poisson(spec["mean"], n_bins).astype(float)
    if family == "poisson_high":
        return rng.poisson(spec["mean"], n_bins).astype(float)
    if family in ("nb_low", "nb_high"):
        mean = float(spec["mean"])
        dispersion = float(spec["dispersion"])
        probability = dispersion / (dispersion + mean)
        return rng.negative_binomial(dispersion, probability, n_bins).astype(float)
    if family == "cox_high":
        intensity = _ar1_lognormal_intensity(
            rng,
            n_bins,
            dt_s,
            float(spec["mean"]),
            float(spec["sigma"]),
            float(spec["tau_s"]),
        )
        return rng.poisson(intensity).astype(float)
    if family == "drift_high":
        intensity = np.linspace(
            float(spec["start_mean"]), float(spec["end_mean"]), n_bins
        )
        return rng.poisson(intensity).astype(float)
    if family == "step_high":
        step_bin = int(round(float(spec["step_s"]) / dt_s))
        intensity = np.full(n_bins, float(spec["low_mean"]))
        intensity[step_bin:] = float(spec["high_mean"])
        return rng.poisson(intensity).astype(float)
    if family == "adversarial_correlated_variance":
        intensity = _ar1_lognormal_intensity(
            rng,
            n_bins,
            dt_s,
            float(spec["mean"]),
            float(spec["sigma"]),
            float(spec["tau_s"]),
        )
        dispersion = float(spec["negative_binomial_dispersion"])
        probability = dispersion / (dispersion + intensity)
        return rng.negative_binomial(dispersion, probability, n_bins).astype(float)
    raise ValueError("unknown nuisance family: " + str(family))


def positive_counts(family, rng, seed, n_bins, spec, dt_s=0.1):
    duration_s = n_bins * dt_s
    if family == "strong_packet":
        counts, intervals = old_control_counts(
            seed,
            single=True,
            duration_s=duration_s,
            dt_s=dt_s,
            n_extra=int(spec["n_extra"]),
        )
        truth = np.full(n_bins, 0.6)
        packet_bins = max(1, int(round(float(spec["width_s"]) / dt_s)))
        for start, _ in intervals:
            start_bin = int(round(start / dt_s))
            truth[start_bin : start_bin + packet_bins] += spec["n_extra"] / packet_bins
        return counts.astype(float), intervals, truth
    if family == "weak_packet":
        counts, intervals = old_control_counts(
            seed,
            single=True,
            duration_s=duration_s,
            dt_s=dt_s,
            n_extra=int(spec["n_extra"]),
        )
        truth = np.full(n_bins, 0.6)
        packet_bins = max(1, int(round(float(spec["width_s"]) / dt_s)))
        for start, _ in intervals:
            start_bin = int(round(start / dt_s))
            truth[start_bin : start_bin + packet_bins] += spec["n_extra"] / packet_bins
        return counts.astype(float), intervals, truth

    base = float(spec["base_mean"])
    intensity = np.full(n_bins, base, dtype=float)
    intervals = []
    if family == "a11_like_plateau":
        width_bins = int(round(float(spec["width_s"]) / dt_s))
        for start_s in np.arange(6.0, duration_s - 6.0, float(spec["period_s"])):
            start_bin = int(round(start_s / dt_s))
            intensity[start_bin : start_bin + width_bins] += float(spec["excess_mean"])
            intervals.append((float(start_s), float(start_s + spec["width_s"])))
    elif family == "triangular":
        width_bins = int(round(float(spec["width_s"]) / dt_s))
        peak = float(spec["excess_peak"])
        shape = 1.0 - np.abs(np.linspace(-1.0, 1.0, width_bins))
        for start_s in np.arange(6.0, duration_s - 6.0, float(spec["period_s"])):
            start_bin = int(round(start_s / dt_s))
            intensity[start_bin : start_bin + width_bins] += peak * shape
            intervals.append((float(start_s), float(start_s + spec["width_s"])))
    elif family == "close_pairs":
        width_bins = int(round(float(spec["width_s"]) / dt_s))
        gap_bins = int(round(float(spec["gap_s"]) / dt_s))
        for start_s in np.arange(8.0, duration_s - 8.0, float(spec["period_s"])):
            first = int(round(start_s / dt_s))
            second = first + width_bins + gap_bins
            intensity[first : first + width_bins] += float(spec["excess_mean"])
            intensity[second : second + width_bins] += float(spec["excess_mean"])
            intervals.append((float(start_s), float(start_s + spec["width_s"])))
            second_s = (second) * dt_s
            intervals.append((second_s, second_s + spec["width_s"]))
    else:
        raise ValueError("unknown positive family: " + str(family))
    return rng.poisson(intensity).astype(float), intervals, intensity


_ANSCOMBE_TABLE = None


def expected_anscombe(lam, max_terms=10000):
    """E[2 sqrt(K+3/8)] for K ~ Poisson(lam), by truncated summation."""
    lam = float(lam)
    if lam < 0:
        raise ValueError("lambda must be non-negative")
    if lam == 0.0:
        return 2.0 * math.sqrt(0.375)
    cutoff = int(lam + 12.0 * math.sqrt(lam + 1.0) + 30.0)
    cutoff = min(cutoff, int(max_terms))
    k = np.arange(cutoff + 1, dtype=float)
    log_probability = -lam + k * math.log(lam) - np.array(
        [math.lgamma(value + 1.0) for value in k]
    )
    probability = np.exp(log_probability)
    probability /= probability.sum()
    return float(np.sum(probability * 2.0 * np.sqrt(k + 0.375)))


def anscombe_inverse_table(maximum=1000.0):
    """Monotone numerical inverse table for the mean Anscombe transform.

    The exact Poisson expectation is tabulated densely through lambda=20 and
    then on a 0.5-count grid through lambda=1000.  The latter extends far
    beyond the low-count regime, so the asymptotic branch is entered only where
    its error is negligible.
    """
    global _ANSCOMBE_TABLE
    if _ANSCOMBE_TABLE is not None and np.isclose(_ANSCOMBE_TABLE[-1, 0], maximum):
        return _ANSCOMBE_TABLE
    low = np.arange(0.0, 20.0001, 0.01)
    high = np.arange(20.5, maximum + 0.001, 0.5)
    grid = np.concatenate([low, high])
    values = np.array([expected_anscombe(value) for value in grid])
    _ANSCOMBE_TABLE = np.column_stack([grid, values])
    return _ANSCOMBE_TABLE


def anscombe_forward(counts):
    return 2.0 * np.sqrt(np.asarray(counts, dtype=float) + 0.375)


def _asymptotic_mean_inverse(transformed):
    """Mäkitalo/Foi-style mean inverse, used only in the far tail.

    D = 2 sqrt(K+3/8):
    lambda ~ D^2/4 + (1/4)sqrt(3/2)/D - (11/8)/D^2
             + (5/8)sqrt(3/2)/D^3 - 1/8.
    """
    d = np.maximum(np.asarray(transformed, dtype=float), 1e-12)
    return (
        d * d / 4.0
        + 0.25 * math.sqrt(1.5) / d
        - 1.375 / (d * d)
        + 0.625 * math.sqrt(1.5) / (d * d * d)
        - 0.125
    )


def anscombe_inverse(transformed, table=None):
    """Inverse of the mean Anscombe transform.

    The tabulated inverse is used through lambda=1000.  Beyond that point the
    asymptotic mean inverse is joined with a tiny, exponentially decaying
    continuity correction at the tabulated endpoint.
    """
    table = anscombe_inverse_table() if table is None else np.asarray(table, float)
    y = np.asarray(transformed, dtype=float)
    upper = table[-1, 1]
    recovered = np.interp(y, table[:, 1], table[:, 0], left=0.0, right=upper)
    large = y > upper
    recovered = np.array(recovered, dtype=float)
    if np.any(large):
        lambda_max = float(table[-1, 0])
        join_offset = float(_asymptotic_mean_inverse(upper) - lambda_max)
        scale = 10.0
        recovered[large] = np.maximum(
            _asymptotic_mean_inverse(y[large])
            - join_offset * np.exp(-(y[large] - upper) / scale),
            0.0,
        )
    return np.maximum(recovered, 0.0)


def haar_forward(values, levels):
    approximant = np.asarray(values, dtype=float).copy()
    if approximant.ndim != 1:
        raise ValueError("Haar transform expects a one-dimensional array")
    padding = (-approximant.size) % (2**levels)
    if padding:
        approximant = np.pad(approximant, (0, padding), mode="edge")
    details = []
    for _ in range(levels):
        even = approximant[0::2]
        odd = approximant[1::2]
        details.append((even - odd) / SQRT2)
        approximant = (even + odd) / SQRT2
    return approximant, details


def haar_inverse(approximant, details, original_length, levels):
    current = np.asarray(approximant, dtype=float).copy()
    if len(details) != levels:
        raise ValueError("detail count must equal the number of levels")
    for detail in reversed(details):
        even = (current + detail) / SQRT2
        odd = (current - detail) / SQRT2
        reconstructed = np.empty(2 * current.size, dtype=float)
        reconstructed[0::2] = even
        reconstructed[1::2] = odd
        current = reconstructed
    return current[:original_length]


def _soft_threshold(values, threshold):
    magnitude = np.maximum(np.abs(values) - threshold, 0.0)
    return np.sign(values) * magnitude


def denoise_anscombe_haar(counts, threshold=1.0, levels=2, cycles=4):
    """Fixed Haar detail shrinkage with cycle averaging and inverse Anscombe.

    Approximation coefficients are left untouched.  Shrinking them would
    suppress the positive DC/trend and create a downward bias that is an
    artefact of this implementation rather than a property of denoising.
    """
    transformed = anscombe_forward(counts)
    n_samples = transformed.size
    accumulated = np.zeros(n_samples, dtype=float)
    cycles = max(1, int(cycles))
    for shift in range(cycles):
        shifted = np.roll(transformed, shift)
        approximant, details = haar_forward(shifted, levels)
        details = [_soft_threshold(item, threshold) for item in details]
        reconstructed = haar_inverse(approximant, details, n_samples, levels)
        accumulated += np.roll(reconstructed, -shift)
    return anscombe_inverse(accumulated / cycles)


def moving_average(values, window_bins):
    values = np.asarray(values, dtype=float)
    window_bins = int(window_bins)
    if window_bins < 1:
        raise ValueError("window_bins must be positive")
    if window_bins % 2 == 0:
        window_bins += 1
    half = window_bins // 2
    output = np.empty_like(values)
    for index in range(values.size):
        low = max(0, index - half)
        high = min(values.size, index + half + 1)
        output[index] = float(values[low:high].mean())
    return output


def _safe_ratio(numerator, denominator):
    if denominator <= 0:
        return None
    return float(numerator / denominator)


def intensity_metrics(estimate, truth, baseline, isolated_event=False, dt_s=0.1):
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    error = estimate - truth
    event_mask = truth > baseline + 1e-12
    truth_excess = float(np.sum(np.maximum(truth - baseline, 0.0)[event_mask]))
    estimate_excess = float(
        np.sum(np.maximum(estimate - baseline, 0.0)[event_mask])
    )
    metrics = {
        "rmse": float(np.sqrt(np.mean(error * error))),
        "bias": float(np.mean(error)),
        "negative_fraction": float(np.mean(estimate < 0.0)),
    }
    if truth_excess > 0:
        peak_index = int(np.argmax(truth))
        peak_excess = float(max(truth[peak_index] - baseline, 1e-12))
        metrics["integrated_excess_ratio"] = _safe_ratio(
            estimate_excess, truth_excess
        )
        metrics["peak_ratio"] = float(
            (estimate[peak_index] - baseline) / peak_excess
        )
    else:
        metrics["integrated_excess_ratio"] = None
        metrics["peak_ratio"] = None
    boundary = min(5, estimate.size // 10)
    if boundary > 0:
        edge = np.r_[estimate[:boundary], estimate[-boundary:]]
        edge_truth = np.r_[truth[:boundary], truth[-boundary:]]
        metrics["boundary_rmse"] = float(np.sqrt(np.mean((edge - edge_truth) ** 2)))
        metrics["interior_rmse"] = float(
            np.sqrt(np.mean((error[boundary:-boundary]) ** 2))
        )
    else:
        metrics["boundary_rmse"] = None
        metrics["interior_rmse"] = None
    metrics["duration_error_s"] = None
    metrics["leading_edge_shift_s"] = None
    if isolated_event and truth_excess > 0 and event_mask.any():
        peak_index = int(np.argmax(truth))
        peak_excess = float(max(truth[peak_index] - baseline, 1e-12))
        threshold = baseline + 0.5 * peak_excess
        event_indices = np.flatnonzero(event_mask)
        if event_indices.size and np.all(np.diff(event_indices) == 1):
            margin = int(round(3.0 / dt_s))
            local_start = max(0, int(event_indices[0]) - margin)
            local_stop = min(estimate.size, int(event_indices[-1]) + margin + 1)
            local_truth = np.flatnonzero(truth[local_start:local_stop] >= threshold)
            local_estimate = np.flatnonzero(
                estimate[local_start:local_stop] >= threshold
            )
            if local_truth.size and local_estimate.size:
                local_truth += local_start
                local_estimate += local_start
                runs = np.split(
                    local_estimate,
                    np.flatnonzero(np.diff(local_estimate) > 1) + 1,
                )
                selected = next(
                    (
                        run
                        for run in runs
                        if int(run[0]) <= peak_index <= int(run[-1])
                    ),
                    None,
                )
                if selected is not None:
                    true_run = np.split(
                        local_truth,
                        np.flatnonzero(np.diff(local_truth) > 1) + 1,
                    )
                    true_selected = next(
                        (
                            run
                            for run in true_run
                            if int(run[0]) <= peak_index <= int(run[-1])
                        ),
                        None,
                    )
                    if true_selected is not None:
                        metrics["duration_error_s"] = float(
                            (selected.size - true_selected.size) * dt_s
                        )
                        metrics["leading_edge_shift_s"] = float(
                            (selected[0] - true_selected[0]) * dt_s
                        )
    return metrics


def summarize_metric_rows(rows):
    output = {}
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if not values:
            output[key] = {"n": 0, "mean": None, "sd": None, "ci95": None}
            continue
        array = np.asarray(values, dtype=float)
        mean = float(array.mean())
        sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
        half = 1.95996398454 * sd / math.sqrt(array.size)
        output[key] = {
            "n": int(array.size),
            "mean": mean,
            "sd": sd,
            "ci95": [mean - half, mean + half],
        }
    return output


def subtraction_control(rng, mean=18.0, samples=200000):
    """Literal independent subtraction and mean centring, with clipping."""
    counts = rng.poisson(mean, samples).astype(float)
    background = rng.poisson(mean, samples).astype(float)
    difference = counts - background
    centered = counts - mean
    clipped = np.maximum(difference, 0.0)
    return {
        "samples": int(samples),
        "mean_per_bin": float(mean),
        "raw_variance": float(np.var(counts, ddof=1)),
        "expected_poisson_variance": float(mean),
        "mean_centered_variance": float(np.var(centered, ddof=1)),
        "independent_subtraction_variance": float(np.var(difference, ddof=1)),
        "expected_independent_subtraction_variance": float(2.0 * mean),
        "variance_ratio_subtraction_over_raw": float(
            np.var(difference, ddof=1) / np.var(counts, ddof=1)
        ),
        "mean_difference": float(np.mean(difference)),
        "mean_clipped_difference": float(np.mean(clipped)),
        "clipped_fraction": float(np.mean(difference < 0.0)),
        "interpretation": (
            "Independent subtraction doubles Poisson variance; subtracting only "
            "the expected background leaves the variance unchanged; clipping "
            "negative residuals introduces positive bias."
        ),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_archive_manifest(root):
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if (
            "__pycache__" in relative
            or relative.endswith(".zip")
            or Path(relative).name == "ARCHIVE_MANIFEST.json"
        ):
            continue
        files[relative] = sha256_file(path)
    return {"root": root.name, "files": files}


def write_archive(root, zip_path, manifest):
    root = Path(root)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in sorted(manifest["files"]):
            source = root / relative
            archive.write(source, arcname=(Path(manifest["root"]) / relative).as_posix())
        manifest_path = root / "ARCHIVE_MANIFEST.json"
        if manifest_path.is_file():
            archive.write(
                manifest_path,
                arcname=(Path(manifest["root"]) / "ARCHIVE_MANIFEST.json").as_posix(),
            )
    return zip_path


def verify_archive(zip_path, manifest):
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            names = set(archive.namelist())
            for relative, expected in manifest["files"].items():
                member = (Path(manifest["root"]) / relative).as_posix()
                if member not in names:
                    return False
                if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                    return False
        return True
    except (OSError, zipfile.BadZipFile, KeyError):
        return False
