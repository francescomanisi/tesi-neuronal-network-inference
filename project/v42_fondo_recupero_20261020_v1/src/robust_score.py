"""Frozen background-variance contrast and short-packet recovery.

NumPy-only implementation of the contract in
docs/agent-work/v42_fondo_recupero_20261020/PLAN.md.
"""
from __future__ import annotations

import math

import numpy as np


DT = 0.1
DURATION = 120.0
N_BINS = 1200
WIDTHS = (0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0)
FLANK_S = 5.0
GUARD_S = 0.2
FLANK_BINS = 50
GUARD_BINS = 2
HAC_LAGS = 5
BARTLETT_DENOMINATOR = 6.0
WINSOR_QUANTILES = (0.1, 0.9)
VARIANCE_FLOOR = 0.25
ALPHA = 0.95
CALIBRATION_N = 128
POISSON_CUTOFF = 16.74731110491667
MAX_RECOVERY_WIDTH_S = 1.2
SMOOTH_SIGMA_S = 0.1
PEAK_TOLERANCE_S = 0.2
BASELINE_FRACTION = 0.2
RESET_FRACTION = 0.2
RESET_BINS = 2


def _prefix(values):
    return np.concatenate([[0.0], np.cumsum(np.asarray(values, float))])


def validate_counts(counts):
    values = np.asarray(counts)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("counts must be a non-empty one-dimensional array")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must be finite and non-negative")
    if not np.array_equal(values, np.round(values)):
        raise ValueError("aggregate counts must be integer-valued")
    return values.astype(np.int64)


def _winsor_flank(windows):
    low, high = np.quantile(np.asarray(windows, dtype=float),
                            WINSOR_QUANTILES, axis=1)
    values = np.clip(np.asarray(windows, dtype=float),
                     low[:, None], high[:, None])
    n = values.shape[1]
    mean = values.mean(axis=1)
    centered = values - mean[:, None]
    gamma0 = np.sum(centered * centered, axis=1) / n
    bartlett = gamma0.copy()
    for lag in range(1, HAC_LAGS + 1):
        if lag >= n:
            break
        gamma = np.sum(centered[:, :-lag] * centered[:, lag:],
                       axis=1) / n
        bartlett += 2.0 * (1.0 - lag / BARTLETT_DENOMINATOR) * gamma
    variance = np.maximum.reduce(
        [mean, gamma0, bartlett, np.full_like(mean, VARIANCE_FLOOR)])
    return mean, gamma0, bartlett, variance


def _window_arrays(counts, width_s):
    n = counts.size
    width_bins = int(round(float(width_s) / DT))
    if width_bins < 1 or not np.isclose(width_bins * DT, width_s):
        raise ValueError("width does not map to an integer bin count")
    first = FLANK_BINS + GUARD_BINS
    last = n - width_bins - FLANK_BINS - GUARD_BINS
    starts = np.arange(first, last + 1, dtype=np.int64)
    if starts.size == 0:
        raise ValueError("recording too short for this width")
    flank_view = np.lib.stride_tricks.sliding_window_view(
        counts, FLANK_BINS)
    left = flank_view[starts - FLANK_BINS - GUARD_BINS]
    right = flank_view[starts + width_bins + GUARD_BINS]
    b_left, g0_left, lrv_left, v_left = _winsor_flank(left)
    b_right, g0_right, lrv_right, v_right = _winsor_flank(right)
    prefix = _prefix(counts)
    central_sum = prefix[starts + width_bins] - prefix[starts]
    central_mean = central_sum / width_bins
    denominator_left = np.sqrt(
        v_left * (1.0 / width_bins + 1.0 / FLANK_BINS))
    denominator_right = np.sqrt(
        v_right * (1.0 / width_bins + 1.0 / FLANK_BINS))
    r_left = (central_mean - b_left) / denominator_left
    r_right = (central_mean - b_right) / denominator_right
    score = np.maximum(0.0, np.minimum(r_left, r_right))
    centers = (starts + width_bins / 2.0) * DT
    return dict(
        width_s=float(width_s), width_bins=int(width_bins),
        starts=starts, starts_s=starts * DT, centers_s=centers,
        r=score, r_left=r_left, r_right=r_right,
        central_mean=central_mean, b_left=b_left, b_right=b_right,
        gamma0_left=g0_left, gamma0_right=g0_right,
        lrv_left=lrv_left, lrv_right=lrv_right,
        v_left=v_left, v_right=v_right,
    )


def scan_robust(counts, include_poisson=False, poisson_core=None):
    """Scan all eight widths and valid centre positions.

    Parameters
    ----------
    counts : 1-D integer aggregate counts at 0.1 s.
    include_poisson : attach the frozen same-window Poisson deviance to each
        width. The core is passed explicitly to avoid a hidden dependency.
    poisson_core : module exposing ``poisson_window_scores``.
    """
    values = validate_counts(counts)
    widths = []
    for width_s in WIDTHS:
        row = _window_arrays(values, width_s)
        if include_poisson:
            if poisson_core is None:
                raise ValueError("poisson_core is required for Poisson scores")
            row["poisson"] = poisson_core.poisson_window_scores(
                values[None, :], row["starts"], row["width_bins"],
                FLANK_BINS, GUARD_BINS)[0]
        widths.append(row)
    flat_r = np.concatenate([row["r"] for row in widths])
    flat_widths = np.concatenate([
        np.full(row["r"].size, index, dtype=np.int64)
        for index, row in enumerate(widths)])
    flat_centers = np.concatenate([row["centers_s"] for row in widths])
    flat_starts = np.concatenate([row["starts"] for row in widths])
    max_r = float(flat_r.max())
    tied = np.flatnonzero(flat_r == max_r)
    order = sorted(tied.tolist(), key=lambda index: (
        widths[flat_widths[index]]["width_s"],
        flat_centers[index], flat_starts[index]))
    best = int(order[0]) if order else int(np.argmax(flat_r))
    best_row = widths[flat_widths[best]]
    offset = best - sum(widths[i]["r"].size for i in range(flat_widths[best]))
    return dict(
        counts=values, widths=widths, flat_r=flat_r,
        flat_width_indices=flat_widths, max_r=max_r,
        best_window=_record(best_row, offset),
        validity={
            "first_start_bin": FLANK_BINS + GUARD_BINS,
            "per_width": [dict(width_s=row["width_s"],
                               first_start_bin=int(row["starts"][0]),
                               last_start_bin=int(row["starts"][-1]),
                               first_center_s=float(row["centers_s"][0]),
                               last_center_s=float(row["centers_s"][-1]))
                          for row in widths],
            "no_truncated_flanks": True,
        },
    )


def _record(row, index):
    fields = (
        "start_s", "center_s", "width_s", "r", "r_left", "r_right",
        "central_mean", "b_left", "b_right", "gamma0_left", "gamma0_right",
        "lrv_left", "lrv_right", "v_left", "v_right",
    )
    record = {
        "start_s": float(row["starts_s"][index]),
        "center_s": float(row["centers_s"][index]),
        "width_s": float(row["width_s"]),
        "r": float(row["r"][index]),
        "r_left": float(row["r_left"][index]),
        "r_right": float(row["r_right"][index]),
        "central_mean": float(row["central_mean"][index]),
        "b_left": float(row["b_left"][index]),
        "b_right": float(row["b_right"][index]),
        "gamma0_left": float(row["gamma0_left"][index]),
        "gamma0_right": float(row["gamma0_right"][index]),
        "lrv_left": float(row["lrv_left"][index]),
        "lrv_right": float(row["lrv_right"][index]),
        "v_left": float(row["v_left"][index]),
        "v_right": float(row["v_right"][index]),
    }
    if "poisson" in row:
        record["poisson"] = float(row["poisson"][index])
    return record


def calibration_threshold(maxima_by_family, alpha=ALPHA, n=128):
    """Return one-based order rank, per-family q, and final q."""
    rank = int(math.ceil((n + 1) * alpha))
    index = min(max(rank - 1, 0), n - 1)
    q_by_family = {}
    for family, values in maxima_by_family.items():
        ordered = np.sort(np.asarray(values, dtype=float))
        if ordered.size != n:
            raise ValueError("expected %d maxima for %s" % (n, family))
        q_by_family[family] = float(ordered[index])
    final_q = max(q_by_family.values())
    return dict(
        alpha=alpha, n_per_family=n, one_based_rank=rank,
        zero_based_index=index, q_by_family=q_by_family,
        q=final_q, strict_rule="R > q",
        family_q_is_max=True,
    )


def query_near_peak(scan, peak_s, tolerance=PEAK_TOLERANCE_S):
    """Best valid window whose centre is within tolerance of a physical peak."""
    candidates = []
    for width_index, row in enumerate(scan["widths"]):
        mask = np.abs(row["centers_s"] - float(peak_s)) <= tolerance + 1e-12
        for index in np.flatnonzero(mask):
            record = _record(row, int(index))
            record["width_index"] = width_index
            record["window_start_bin"] = int(row["starts"][index])
            candidates.append(record)
    if not candidates:
        return dict(status="untestable", reason="no_valid_flank_near_peak",
                    peak_s=float(peak_s), tolerance_s=tolerance)
    candidates.sort(key=lambda row: (
        -row["r"], row["width_s"], row["center_s"], row["start_s"]))
    best = candidates[0]
    best["candidate_count"] = len(candidates)
    best["status"] = "valid"
    return best


def _local_peaks(smoothed):
    values = np.asarray(smoothed, float)
    if values.size < 3:
        return np.zeros(0, dtype=np.int64)
    interior = np.flatnonzero(
        (values[1:-1] > values[:-2])
        & (values[1:-1] >= values[2:])) + 1
    return interior.astype(np.int64)


def _longest_run(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.max(ends - starts, initial=0))


def _support_around(smoothed, peak_bin, baseline):
    peak_value = float(smoothed[peak_bin])
    if peak_value <= baseline:
        return peak_bin, peak_bin + 1, baseline
    level = baseline + BASELINE_FRACTION * (peak_value - baseline)
    left = peak_bin
    while left > 0 and smoothed[left - 1] > level:
        left -= 1
    right = peak_bin
    while right + 1 < smoothed.size and smoothed[right + 1] > level:
        right += 1
    return int(left), int(right + 1), float(level)


def recover_short(counts, q, poisson_cutoff=POISSON_CUTOFF,
                  per_channel_counts=None, poisson_core=None,
                  smoothed=None):
    """Verified short recovery and reset-supported grouping."""
    values = validate_counts(counts)
    if poisson_core is None:
        raise ValueError("poisson_core is required for same-window deviance")
    scan = scan_robust(values, include_poisson=True, poisson_core=poisson_core)
    if smoothed is None:
        # Reflection convention, identical to the frozen v4 helper.
        import detector_v4
        smoothed = detector_v4.gauss(values, SMOOTH_SIGMA_S, DT)
    smoothed = np.asarray(smoothed, float)
    peaks = _local_peaks(smoothed)
    passing = []
    for width_index, row in enumerate(scan["widths"]):
        if row["width_s"] > MAX_RECOVERY_WIDTH_S + 1e-12:
            continue
        mask = (row["r"] > q) & (row["poisson"] > poisson_cutoff)
        for index in np.flatnonzero(mask):
            record = _record(row, int(index))
            record.update(width_index=width_index,
                          window_start_bin=int(row["starts"][index]),
                          window_end_bin=int(row["starts"][index]
                                             + row["width_bins"]),
                          poisson=float(row["poisson"][index]))
            passing.append(record)

    chosen = {}
    for peak_bin in peaks:
        peak_s = (int(peak_bin) + 0.5) * DT
        options = []
        for record in passing:
            if not (record["start_s"] <= peak_s
                    < record["start_s"] + record["width_s"]):
                continue
            if abs(record["center_s"] - peak_s) > PEAK_TOLERANCE_S + 1e-12:
                continue
            options.append(record)
        if not options:
            continue
        options.sort(key=lambda row: (
            -row["r"], row["width_s"], row["center_s"], row["start_s"]))
        best = dict(options[0])
        baseline = max(best["b_left"], best["b_right"])
        if smoothed[int(peak_bin)] <= baseline:
            continue
        left, right, level = _support_around(smoothed, int(peak_bin), baseline)
        best.update(
            peak_bin=int(peak_bin), peak_s=float(peak_s),
            support_start_bin=int(left), support_end_bin=int(right),
            support_start_s=float(left * DT),
            support_end_s=float(right * DT),
            support_level=float(level),
            smoothed_peak=float(smoothed[int(peak_bin)]),
            candidate_count=len(options),
        )
        chosen[int(peak_bin)] = best

    selected = sorted(chosen.values(), key=lambda row: row["peak_s"])
    groups, merge_decisions = [], []
    for peak in selected:
        if not groups:
            groups.append([peak])
            continue
        previous = groups[-1][-1]
        b1, b2 = max(previous["b_left"], previous["b_right"]), max(
            peak["b_left"], peak["b_right"])
        b = max(b1, b2)
        smaller_excess = min(previous["smoothed_peak"] - b1,
                             peak["smoothed_peak"] - b2)
        threshold = b + RESET_FRACTION * max(0.0, smaller_excess)
        a = previous["peak_bin"] + 1
        z = peak["peak_bin"]
        run = _longest_run(values[a:z] < threshold) if z > a else 0
        overlaps = (peak["support_start_bin"] < max(
            item["support_end_bin"] for item in groups[-1]))
        separate = not overlaps or run >= RESET_BINS
        merge_decisions.append(dict(
            left_peak_s=previous["peak_s"], right_peak_s=peak["peak_s"],
            baseline=b, reset_threshold=threshold,
            reset_duration_s=run * DT, separated=bool(separate),
            reason=("disjoint_supports" if not overlaps else
                    "sustained_raw_reset" if separate
                    else "no_sustained_raw_reset")))
        if separate:
            groups.append([peak])
        else:
            groups[-1].append(peak)

    events = []
    for members in groups:
        representative = max(
            members, key=lambda row: (row["smoothed_peak"], -row["peak_s"]))
        left = min(row["support_start_bin"] for row in members)
        right = max(row["support_end_bin"] for row in members)
        tag = _support_tag(per_channel_counts, left, right)
        events.append(dict(
            peak_s=float(representative["peak_s"]),
            start_s=float(left * DT), end_s=float(right * DT),
            start_bin=int(left), end_bin=int(right),
            members=[dict(peak_s=row["peak_s"], r=row["r"],
                          width_s=row["width_s"],
                          poisson=row["poisson"],
                          support_start_s=row["support_start_s"],
                          support_end_s=row["support_end_s"])
                     for row in members],
            member_peaks_s=[row["peak_s"] for row in members],
            representative=representative,
            tag=tag,
            r=representative["r"],
            width_s=representative["width_s"],
            poisson=representative["poisson"],
            b_left=representative["b_left"],
            b_right=representative["b_right"],
            v_left=representative["v_left"],
            v_right=representative["v_right"],
            evidence="verified_short_recovery",
        ))
    return dict(
        q=float(q), poisson_cutoff=float(poisson_cutoff),
        peaks=[int(x) for x in peaks.tolist()],
        selected_peaks=selected, passing_windows=passing,
        groups=events, merge_decisions=merge_decisions,
        group_decisions=merge_decisions,
        scan=scan, smoothed=smoothed,
        discarded_duplicates=[],
    )


def _support_tag(per_channel_counts, start_bin, end_bin):
    if per_channel_counts is None:
        return "unknown_aggregate_only"
    matrix = np.asarray(per_channel_counts)
    if matrix.ndim != 2:
        return "unknown_invalid_matrix"
    if end_bin <= start_bin:
        return "single_channel" if matrix.shape[0] == 1 else "unknown"
    occupancy = (matrix[:, start_bin:end_bin] > 0).any(axis=1)
    count = int(occupancy.sum())
    return "single_channel" if count <= 1 else "multichannel"


def recovery_split(events, recovery_groups, parent_label="base", counts=None):
    """Split a parent episode only with >=2 reset-supported children."""
    coverage = []
    for child in recovery_groups:
        owners = {
            index for index, parent in enumerate(events)
            if parent.get("evidence") != "verified_recovery_only"
            and parent["start_s"] <= child["peak_s"] < parent["end_s"]
        }
        coverage.append(owners)
    children = []
    used = set()
    assigned_children = set()
    split_records = []
    for index, parent in enumerate(events):
        if parent.get("evidence") == "verified_recovery_only":
            continue
        # A child covered by two different base supports is ambiguous. Do not
        # duplicate it into two structural splits; retain the base episodes.
        exclusive = [
            child_index for child_index, owners in enumerate(coverage)
            if owners == {index} and child_index not in assigned_children
        ]
        exclusive.sort(key=lambda j: recovery_groups[j]["peak_s"])
        reset_checks = []
        for left_index, right_index in zip(exclusive, exclusive[1:]):
            left, right = recovery_groups[left_index], recovery_groups[right_index]
            if counts is None:
                reset_checks.append(False)
                continue
            a = int(round(left["peak_s"] / DT - .5)) + 1
            z = int(round(right["peak_s"] / DT - .5))
            bl = max(left["b_left"], left["b_right"])
            br = max(right["b_left"], right["b_right"])
            smaller = min(left["representative"]["smoothed_peak"] - bl,
                          right["representative"]["smoothed_peak"] - br)
            level = max(bl, br) + RESET_FRACTION * max(0., smaller)
            reset_checks.append(_longest_run(
                np.asarray(counts)[max(0, a):z] < level) >= RESET_BINS)
        if len(exclusive) >= 2 and all(reset_checks):
            for child_index in exclusive:
                child = dict(recovery_groups[child_index])
                child["evidence"] = "structural_split_child"
                child["parent"] = dict(
                    peak_s=parent.get("peak_s"),
                    start_s=parent.get("start_s"),
                    end_s=parent.get("end_s"),
                    parent_label=parent_label)
                children.append(child)
                assigned_children.add(child_index)
            used.add(index)
            split_records.append(dict(
                parent_label=parent_label,
                parent_peak_s=parent.get("peak_s"),
                child_peaks_s=[recovery_groups[child_index]["peak_s"]
                               for child_index in exclusive],
                split=True))
    result = []
    for index, parent in enumerate(events):
        if index not in used:
            result.append(dict(parent))
    result.extend(children)
    result.sort(key=lambda event: event["peak_s"])
    return result, split_records


def merge_recovery_and_base(base_events, recovery_groups):
    """Ordinary recovery merge: base peak/support wins on overlap."""
    result = []
    remaining = list(recovery_groups)
    for base in base_events:
        matching = [
            child for child in remaining
            if base["start_s"] < child["end_s"]
            and child["start_s"] < base["end_s"]
        ]
        merged = dict(base)
        if matching:
            merged["evidence"] = "base_plus_verified_recovery"
            merged["recovered_members"] = [
                dict(peak_s=child["peak_s"], r=child["r"],
                     width_s=child["width_s"], poisson=child["poisson"])
                for child in matching
            ]
            matched_ids = {id(child) for child in matching}
            remaining = [child for child in remaining
                         if id(child) not in matched_ids]
        result.append(merged)
    result.extend(dict(child, evidence="verified_recovery_only")
                  for child in remaining)
    result.sort(key=lambda event: event["peak_s"])
    return result


def gate_events(events, scan, q):
    """Verify a base event using the best window near its original peak."""
    accepted, rejected, untestable = [], [], []
    for event in events:
        query = query_near_peak(scan, event["peak_s"])
        row = dict(event)
        row["verification"] = query
        if query.get("status") != "valid":
            row["status"] = "untestable"
            untestable.append(row)
        elif query["r"] > q:
            row["status"] = "accepted"
            row["r"] = query["r"]
            row["seen_before_masking"] = True
            accepted.append(row)
        else:
            row["status"] = "rejected_background_variance"
            row["r"] = query["r"]
            rejected.append(row)
    return dict(accepted=accepted, rejected=rejected,
                untestable=untestable)

