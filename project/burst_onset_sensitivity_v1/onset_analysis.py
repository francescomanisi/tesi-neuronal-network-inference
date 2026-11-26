"""Sensitivity analysis on saved population rates and unchanged detected peaks."""
from pathlib import Path
import itertools
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
if not VENDOR.is_dir():
    VENDOR = HERE.parent / "round_mirato_v1"
sys.path.insert(0, str(VENDOR))
import legacy_core as old
import quality_core as qc
import round_protocol as rp
import shape_features as sf
import feature_contract as fc

MODES = ("historical", "peak_quiet", "onset_quiet")
GRID = old.GRID
DT = old.DT


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def estimate_onset(t, rate, smoothed, peak, previous_peak, start):
    lower = max(start, peak - 10.0)
    lo = max(np.searchsorted(t, lower), np.searchsorted(t, previous_peak, side="right"))
    hi = min(len(t), np.searchsorted(t, peak, side="right"))
    if hi - lo < 551:
        return None, "short_search"
    section = smoothed[lo:hi]
    low = float(np.percentile(section, 10))
    high = float(np.interp(peak, t, smoothed))
    if high <= low:
        return None, "no_positive_excursion"
    for a, b in reversed(runs(section <= low + .1 * (high - low))):
        if b - a < 500:
            continue
        bounds = slice(lo + b - 500, lo + b)
        raw = rate[bounds]
        baseline = float(np.median(raw))
        sigma = float(1.4826 * np.median(abs(raw - baseline)))
        if high <= baseline:
            continue
        level = baseline + max(.1 * (high - baseline), 5 * sigma)
        if high <= level or np.any(smoothed[bounds] >= level):
            continue
        above = section[b - 1:] > level
        lasting = next((i for i, j in runs(above) if j - i >= 50), None)
        if lasting is None:
            continue
        if any(j - i >= 500 for i, j in runs(~above[lasting:])):
            continue
        right = lo + b - 1 + lasting
        left = right - 1
        onset = float(t[left] + DT * (level - smoothed[left]) / (smoothed[right] - smoothed[left]))
        return {"onset_s": onset, "delay_s": peak - onset, "quiet_baseline": baseline,
                "quiet_sigma": sigma, "quiet_start_s": float(t[bounds.start]),
                "quiet_end_s": float(t[bounds.stop - 1]), "onset_level": level}, None
    return None, "quiet_or_connected_rise_unavailable"


def load_smoothed(rate):
    return np.convolve(np.pad(rate, (12, 12), mode="edge"), np.full(25, 1 / 25), "valid")


def window(t, rate, peaks, p, anchor):
    if anchor + GRID[0] < old.START or anchor + GRID[-1] >= old.END or anchor + GRID[-1] > t[-1]:
        return None, "incomplete_epoch"
    if np.any((peaks != p) & (peaks >= anchor + GRID[0]) & (peaks <= anchor + GRID[-1])):
        return None, "other_detected_peak_in_epoch"
    if not anchor + GRID[0] <= p < anchor + GRID[-1]:
        return None, "peak_outside_profile"
    return np.interp(anchor + GRID, t, rate), None


def corrected_epoch(y, peak_offset, height, estimate):
    baseline = estimate["quiet_baseline"]
    sigma = estimate["quiet_sigma"]
    amplitude = height - baseline
    exclusions = qc.flags(amplitude, height, sigma)
    if exclusions:
        return None, None, ",".join(exclusions)
    normalized = (y - baseline) / amplitude
    # Insert the exact detected peak if onset is between samples. Crossings
    # use the grid relative to that peak, while profile windows use the anchor.
    idx = int(np.searchsorted(GRID, peak_offset))
    if idx < len(GRID) and abs(GRID[idx] - peak_offset) < 1e-10:
        gx, nx = GRID - GRID[idx], normalized.copy()
        nx[idx] = 1.0
    elif 0 < idx < len(GRID):
        gx = np.insert(GRID, idx, peak_offset) - peak_offset
        nx = np.insert(normalized, idx, 1.0)
    else:
        return None, None, "peak_outside_profile"
    crossing = {(side, level): old.crossing(gx, nx, level, side)
                for side, level in itertools.product(("left", "right"), (.1, .5, .9))}
    integrate = getattr(np, "trapezoid", None) or np.trapz
    def area(lo, hi):
        mask = (GRID >= lo) & (GRID <= hi)
        return float(integrate(np.maximum(0, normalized[mask]), GRID[mask]))

    full_area = area(0, 3)
    first = (GRID >= 0) & (GRID < 1)
    post = (GRID >= 0) & (GRID < 3)
    result = {
        "peak_rate": height, "baseline_rate": baseline, "amplitude_above_baseline": amplitude,
        "rise_10_90_s": crossing["left", .9] - crossing["left", .1],
        "decay_90_10_s": crossing["right", .1] - crossing["right", .9],
        "width_50_s": crossing["right", .5] - crossing["left", .5],
        "width_10_s": crossing["right", .1] - crossing["left", .1],
        "area_1_3": area(1, 3), "area_0_3": full_area,
        "late_area_fraction": area(1, 3) / full_area if full_area > 0 else None,
        "occupancy80_first_second": float((normalized[first] >= .8).mean()),
        "time_above50_postpeak_s": float((normalized[post] >= .5).sum() * DT),
        "tail_level_2p5_3": float(np.median(normalized[(GRID >= 2.5) & (GRID <= 3)])),
    }
    return result, normalized, None


def onset_reverberations(profile):
    maxima = set(sf._local_maxima(profile))
    positive = np.flatnonzero((GRID >= 0) & (GRID <= 3))
    main = int(positive[np.argmax(profile[positive])])
    # The median profile can have a flat maximum. Exclude its whole plateau.
    a, b = main, main
    while a > positive[0] and profile[a - 1] == profile[main]:
        a -= 1
    while b < positive[-1] and profile[b + 1] == profile[main]:
        b += 1
    spec = rp.REVERB
    lo, hi = spec["window_s"]
    candidates = [(float(GRID[i]), float(profile[i])) for i in maxima
                  if not a <= i <= b and lo <= GRID[i] <= hi
                  and profile[i] > spec["min_height"]
                  and sf._prominence(profile, i) >= spec["min_prominence"]]
    selected = []
    for item in sorted(candidates, key=lambda x: (-x[1], x[0])):
        if all(abs(item[0] - other[0]) >= spec["min_separation_s"] for other in selected):
            selected.append(item)
    selected.sort()
    positions = [x[0] for x in selected]
    return {"count": len(selected), "positions_s": positions, "heights": [x[1] for x in selected],
            "spacings_s": np.diff(positions).tolist()}


def finite(value):
    return value is not None and np.isfinite(value)


def summarize(rows, profiles, bands, mode):
    keys = set(rp.SHAPE_KEYS) | {"width_10_s", "area_1_3", "area_0_3",
                                 "peak_rate", "baseline_rate", "amplitude_above_baseline"}
    shape, n_finite = {}, {}
    for key in sorted(keys):
        values = [row[key] for row in rows if finite(row.get(key))]
        n_finite[key] = len(values)
        shape[key] = float(np.median(values)) if values else None
    profile = np.median(profiles, axis=0) if len(profiles) else None
    reverb = None
    if profile is not None:
        reverb = (onset_reverberations(profile) if mode == "onset_quiet"
                  else sf.find_reverberations(GRID, profile))
    flat = sf.flatten_new_features({"shape": shape, "bands": bands, "reverb": reverb})
    return {"epochs_used": len(rows), "shape": shape, "per_feature_n": n_finite,
            "flat": flat, "reverberations": reverb}, profile


def analyze(t, rate, peaks, label):
    t, rate = old.validate_rate(t, rate)
    if np.any(rate < 0) or peaks.ndim != 1 or not np.isfinite(peaks).all() or np.any(np.diff(peaks) <= 0):
        raise ValueError("invalid rate or saved peaks")
    bands, _, band_error = sf.spectral_features(t, rate)
    legacy, legacy_rows, legacy_profiles, _, _ = qc.analyze(
        {"t_ds": t, "avgpop_rate": rate}, {"burst_times": peaks}, label)
    legacy_events = {row["peak_time_s"]: row for row in legacy_rows}
    smoothed = load_smoothed(rate)
    rows = {mode: [] for mode in MODES}
    profiles = {mode: [] for mode in MODES}
    epoch_results = []
    for i, p in enumerate(peaks):
        if not old.START <= p < old.END:
            continue
        event = legacy_events[p]
        height = float(np.interp(p, t, rate))
        historic = event.get("baseline_rate")
        if event["qc_accepted"]:
            rows["historical"].append(event)
        estimate, reason = estimate_onset(t, rate, smoothed, p, peaks[i - 1] if i else -np.inf, old.START)
        peak_window = p - 1 >= old.START and p + 3 < old.END and p + 3 <= t[-1]
        # Include pre-QC epochs with a geometrically available window in the
        # diagnosis, even if the historical QC discarded a neighboring peak.
        if peak_window:
            mask = (GRID >= -1) & (GRID <= -.5)
            historic = float(np.median(np.interp(p + GRID[mask], t, rate)))
        category = None
        if estimate is not None and peak_window:
            delay = estimate["delay_s"]
            category = "full" if delay >= 1 else "partial" if delay > .5 else "outside"
        result = {"peak_s": float(p), "peak_rate": height, "legacy_window_available": peak_window,
                  "historical_qc_accepted": event["qc_accepted"], "historical_qc_reasons": event["qc_reasons"],
                  "baseline_relative_to_onset": category, "historical_baseline": historic,
                  "historical_baseline_over_peak": historic / height if historic is not None and height > 0 else None,
                  "onset_reason": reason, **(estimate or {})}
        branch_results = {}
        for mode in MODES[1:]:
            if estimate is None:
                branch_results[mode] = {"usable": False, "reason": reason}
                continue
            anchor = p if mode == "peak_quiet" else estimate["onset_s"]
            y, error = window(t, rate, peaks, p, anchor)
            if y is None:
                branch_results[mode] = {"usable": False, "reason": error}
                continue
            metrics, profile, error = corrected_epoch(y, p - anchor, height, estimate)
            branch_results[mode] = {"usable": metrics is not None, "reason": error, **(metrics or {})}
            if metrics is not None:
                rows[mode].append(metrics)
                profiles[mode].append(profile)
        result["branches"] = branch_results
        epoch_results.append(result)
    summary, median = {}, {}
    # Reuse the exact historical median produced by quality_core.
    for mode in MODES:
        summary[mode], median[mode] = summarize(rows[mode], profiles[mode], bands, mode)
    median["historical"] = legacy_profiles.get("normalized_median")
    if median["historical"] is not None:
        reverb = sf.find_reverberations(GRID, median["historical"])
        summary["historical"]["reverberations"] = reverb
        summary["historical"]["flat"] = sf.flatten_new_features({
            "shape": summary["historical"]["shape"], "bands": bands, "reverb": reverb})
    return summary, median, epoch_results, {"historical_qc_state": legacy["state"], "band_error": band_error}


def temporal_distance(values, target):
    try:
        a = np.asarray([[values[key] for key in fc.FEATURES_4]], dtype=float)
        b = np.asarray([target[key] for key in fc.FEATURES_4], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(a).all() or np.any(a <= 0) or not np.isfinite(b).all() or np.any(b <= 0):
        return None
    return float(fc.screening_error(a, list(fc.FEATURES_4), b).max())


def shape_distance(a, b):
    scales = rp.DISTANCE["scales"]
    if not all(finite(a.get(k)) and finite(b.get(k)) for k in scales):
        return None
    return float(np.mean([abs(a[k] - b[k]) / v for k, v in scales.items()]))
