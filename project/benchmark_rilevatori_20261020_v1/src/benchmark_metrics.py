"""Common-mask matching, uncertainty, and status-aware family summaries."""
from __future__ import annotations

import math

import numpy as np

from benchmark_core import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    COMMON_START,
    COMMON_STOP,
    MATCH_TOLERANCE_S,
    METHOD_LABELS,
    METHODS,
)


def match_events(prediction_times, truth_windows,
                 tolerance=MATCH_TOLERANCE_S,
                 common=(COMMON_START, COMMON_STOP)):
    """Maximum-cardinality one-to-one matching inside the common interval.

    Predictions outside the common representative-time range are unavailable,
    not false positives. Truth windows that touch or leave that range are
    censored; an unmatched prediction inside a censored window's support is
    ignored rather than counted as a false positive.
    """
    low, high = float(common[0]), float(common[1])
    predictions = [float(x) for x in prediction_times]
    inside = [(index, time) for index, time in enumerate(predictions)
              if low <= time < high]
    outside = [time for time in predictions if not (low <= time < high)]
    eligible, censored = [], []
    for window in truth_windows:
        start, end = float(window["start_s"]), float(window["end_s"])
        row = dict(window, start_s=start, end_s=end)
        if start < low or end > high:
            censored.append(row)
        else:
            eligible.append(row)
    eligible.sort(key=lambda window: (window["start_s"], window["end_s"]))
    ordered = sorted(inside, key=lambda item: (item[1], item[0]))
    adjacency = []
    for truth in eligible:
        center = 0.5 * (truth["start_s"] + truth["end_s"])
        options = [position for position, (_, time) in enumerate(ordered)
                   if truth["start_s"] - tolerance <= time
                   <= truth["end_s"] + tolerance]
        options.sort(key=lambda pos: (abs(ordered[pos][1] - center),
                                      ordered[pos][1], ordered[pos][0]))
        adjacency.append(options)

    match_of_truth = [-1] * len(eligible)
    owner_of_prediction = [-1] * len(ordered)

    def augment(truth_index, seen):
        for position in adjacency[truth_index]:
            if position in seen:
                continue
            seen.add(position)
            previous = owner_of_prediction[position]
            if previous == -1 or augment(previous, seen):
                owner_of_prediction[position] = truth_index
                match_of_truth[truth_index] = position
                return True
        return False

    for truth_index in range(len(eligible)):
        augment(truth_index, set())

    pairs = []
    matched_original = set()
    for truth_index, position in enumerate(match_of_truth):
        if position >= 0:
            original, time = ordered[position]
            matched_original.add(original)
            window = eligible[truth_index]
            pairs.append(dict(
                truth=window,
                prediction_s=time,
                offset_s=float(time - 0.5 * (window["start_s"]
                                             + window["end_s"])),
            ))
    ignored, false_positive_times = [], []
    for original, time in inside:
        if original in matched_original:
            continue
        if any(window["start_s"] - tolerance <= time
               <= window["end_s"] + tolerance for window in censored):
            ignored.append(time)
        else:
            false_positive_times.append(time)
    tp = len(pairs)
    fn = len(eligible) - tp
    fp = len(false_positive_times)
    return dict(
        tp=tp, fp=fp, fn=fn,
        precision=(tp / (tp + fp)) if (tp + fp) else None,
        recall=(tp / (tp + fn)) if (tp + fn) else None,
        f1=(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) else None,
        precision_state=("defined" if (tp + fp)
                         else "undefined_no_predictions"),
        recall_state=("defined" if (tp + fn)
                      else "undefined_no_eligible_truth"),
        pairs=pairs,
        false_positive_s=sorted(false_positive_times),
        ignored_censored_predictions_s=sorted(ignored),
        predictions_outside_common_s=sorted(outside),
        eligible_truth=eligible,
        censored_truth=censored,
        n_predictions_common=len(inside),
        n_predictions_full=len(predictions),
    )


def wilson_interval(successes, total, z=1.95996398454):
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (z * math.sqrt(p * (1.0 - p) / total
                          + z * z / (4.0 * total * total)) / denominator)
    return max(0.0, center - half), min(1.0, center + half)


def percentile_interval(values):
    clean = [float(x) for x in values
             if x is not None and math.isfinite(float(x))]
    if not clean:
        return dict(low=None, high=None, defined_replicates=0)
    return dict(low=float(np.percentile(clean, 2.5)),
                high=float(np.percentile(clean, 97.5)),
                defined_replicates=len(clean))


def bootstrap_family(rows, seed, replicates=BOOTSTRAP_REPLICATES):
    rng = np.random.default_rng(seed)
    tp = np.array([row["tp"] for row in rows], dtype=float)
    fp = np.array([row["fp"] for row in rows], dtype=float)
    fn = np.array([row["fn"] for row in rows], dtype=float)
    n = len(rows)
    precision, recall, f1 = [], [], []
    for _ in range(int(replicates)):
        index = rng.integers(0, n, n)
        a = float(tp[index].sum())
        b = float(fp[index].sum())
        c = float(fn[index].sum())
        precision.append(a / (a + b) if (a + b) else None)
        recall.append(a / (a + c) if (a + c) else None)
        f1.append(2.0 * a / (2.0 * a + b + c) if (2.0 * a + b + c) else None)
    return dict(
        precision=percentile_interval(precision),
        recall=percentile_interval(recall),
        f1=percentile_interval(f1),
        unit="recording (case) resampling",
        replicates=int(replicates),
        seed=int(seed),
        small_sample_warning="wide pilot interval, not a population guarantee",
    )


def summarise_family(family, method, case_rows):
    complete = [row for row in case_rows if row["status"] == "complete"]
    pending = [row for row in case_rows if row["status"] == "pending"]
    errors = [row for row in case_rows if row["status"] == "error"]
    base = dict(
        family=family["key"], family_id=family["id"], group=family["group"],
        method=method, label=METHOD_LABELS[method],
        cases_total=len(case_rows), cases_complete=len(complete),
        cases_pending=len(pending), cases_error=len(errors),
        pending_reasons=sorted({row.get("reason", "") for row in pending}),
        error_reasons=sorted({row.get("reason", "") for row in errors}),
    )
    if not complete:
        state = ("pending" if pending and not errors
                 else "error" if errors else "unavailable")
        base.update(status=state,
                    detail="no complete case; never zero-filled")
        return base
    if family["group"] == "nuisance":
        flagged = sum(1 for row in complete if row["n_predictions_common"] > 0)
        total = len(complete)
        low, high = wilson_interval(flagged, total)
        minutes = total * (COMMON_STOP - COMMON_START) / 60.0
        candidates = sum(row["n_predictions_common"] for row in complete)
        base.update(
            status="complete" if not errors and not pending else "partial",
            any_flag_cases=int(flagged), any_flag_total=int(total),
            any_flag_probability=flagged / total,
            any_flag_wilson95=[low, high],
            fp_per_min_common=float(candidates / minutes),
            candidates_common=int(candidates),
            evaluable_minutes=float(minutes),
            mean_candidates_full=float(np.mean(
                [row["n_predictions_full"] for row in complete])),
            mean_candidates_common=float(np.mean(
                [row["n_predictions_common"] for row in complete])),
            caveat=("ANY-flag probability is not the same quantity as a "
                    "matching false-positive rate or a per-event nominal rate."),
        )
        return base
    tp = int(sum(row["tp"] for row in complete))
    fp = int(sum(row["fp"] for row in complete))
    fn = int(sum(row["fn"] for row in complete))
    base.update(
        status="complete" if not errors and not pending else "partial",
        tp=tp, fp=fp, fn=fn,
        precision=(tp / (tp + fp)) if (tp + fp) else None,
        recall=(tp / (tp + fn)) if (tp + fn) else None,
        f1=(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) else None,
        precision_state=("defined" if (tp + fp)
                         else "undefined_no_predictions"),
        recall_state=("defined" if (tp + fn)
                      else "undefined_no_eligible_truth"),
        eligible_truth=int(sum(len(row["eligible_truth"])
                               for row in complete)),
        censored_truth=int(sum(len(row["censored_truth"])
                               for row in complete)),
        ignored_censored_predictions=int(sum(
            len(row["ignored_censored_predictions_s"]) for row in complete)),
        mean_candidates_full=float(np.mean(
            [row["n_predictions_full"] for row in complete])),
        mean_candidates_common=float(np.mean(
            [row["n_predictions_common"] for row in complete])),
    )
    seed = BOOTSTRAP_SEED + family["id"] * 100 + METHODS.index(method)
    base["bootstrap95"] = bootstrap_family(complete, seed)
    if family["group"] == "ambiguity":
        base["reporting"] = ("separate ambiguity convention; not pooled into "
                             "a universal positive score")
    return base


def metric_case_row(method_row):
    """Convert one saved method result to the row shape used by summaries."""
    if method_row.get("status") != "complete":
        return dict(status=method_row.get("status", "unavailable"),
                    reason=method_row.get("reason", ""))
    match = method_row["matching"]
    return dict(
        status="complete", tp=match["tp"], fp=match["fp"], fn=match["fn"],
        n_predictions_full=match["n_predictions_full"],
        n_predictions_common=match["n_predictions_common"],
        eligible_truth=match["eligible_truth"],
        censored_truth=match["censored_truth"],
        ignored_censored_predictions_s=
        match["ignored_censored_predictions_s"],
    )


def legacy_regression(expected, methods, method_order):
    """Compare measured legacy counts with the frozen regression targets."""
    measured = {}
    mismatches = []
    for method in method_order:
        row = methods.get(method, {})
        if row.get("status") == "complete":
            measured[method] = len(row.get("candidates", []))
        else:
            measured[method] = None
        if measured[method] != int(expected[method]):
            mismatches.append(dict(
                method=method, expected=int(expected[method]),
                measured=measured[method], status=row.get("status")))
    return dict(
        status="pass" if not mismatches else "fail",
        expected={key: int(value) for key, value in expected.items()},
        measured=measured, mismatches=mismatches,
        role=("development adapter regression only; NOT a new scientific "
              "result and NOT part of fresh metrics"),
    )


def coverage_block():
    return dict(
        common_representative_range_s=[COMMON_START, COMMON_STOP],
        common_evaluable_minutes=float((COMMON_STOP - COMMON_START) / 60.0),
        event_support_tolerance_s=MATCH_TOLERANCE_S,
        prediction_rule=("a prediction is available only when its "
                         "representative time is in [%.2f, %.2f)"
                         % (COMMON_START, COMMON_STOP)),
        truth_rule=("a truth window is eligible only if fully inside the "
                    "common range; touching or outside windows are censored"),
        censored_prediction_rule=("an unmatched prediction within the 0.2 s "
                                  "tolerance support of a censored truth "
                                  "window is ignored, not a false positive"),
        matching=("maximum-cardinality one-to-one bipartite matching with a "
                  "deterministic augmenting-path order; overlapping tolerance "
                  "windows cannot share a prediction"),
        wider_windows=("wider scan windows have larger unavailable edge "
                       "regions; zero evidence there does not establish absence"),
    )

