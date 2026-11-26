"""Instrumented, read-only view of frozen v4.1/v4.2 count detectors.

The frozen modules are imported without modification. The wrapper only calls
their public functions and exposes intermediate decisions already computed by
those functions; it does not change detector arithmetic or thresholds.
"""
from __future__ import annotations

import math

import numpy as np

import detector_v4
import detector_v41
import detector_v42


def _basic_signature(event):
    return tuple(float(event[key]) for key in (
        "peak_s", "start_s", "end_s"))


def _event_tag(occ, event, config=detector_v41.CONFIG):
    peak = float(event["peak_s"])
    half = int(round(config["activity_halfwindow_s"] / config["bin_s"]))
    center = min(occ.size - 1, max(0, int(math.floor(peak / config["bin_s"]))))
    support = int(occ[max(0, center - half):min(occ.size, center + half + 1)].max())
    return dict(
        peak_occupancy=int(occ[center]),
        support_occupancy=support,
        tag="single_channel" if support < 2 else "multichannel",
        peak_raw_counts=float(event.get("peak_raw_counts", np.nan)),
    )


def detect_v41(counts, duration):
    return detector_v41.detect_counts(np.asarray(counts, dtype=np.int32),
                                      float(duration))


def detect_v42(counts, duration):
    return detector_v42.detect_counts(np.asarray(counts, dtype=np.int32),
                                      float(duration))


def diagnose(counts, duration):
    counts = np.asarray(counts, dtype=np.int32)
    if counts.ndim != 2 or counts.shape[1] != int(round(duration / 0.1)):
        raise ValueError("count matrix/duration mismatch")
    aggregate = counts.sum(axis=0)
    occ = (counts > 0).sum(axis=0).astype(float)
    v41 = detect_v41(counts, duration)
    v42 = detect_v42(counts, duration)

    short_config = detector_v42.CONFIG["short"]
    short = detector_v41.detect_counts(counts, duration, short_config)
    # v4.2 cannot remove a frozen v4.1 short event.
    if len(short["events"]) != len(v41["events"]):
        raise AssertionError("v42 short branch differs from frozen v41 count")
    for left, right in zip(short["events"], v41["events"]):
        if _basic_signature(left) != _basic_signature(right):
            raise AssertionError("v42 short event differs from frozen v41")
    short_from_v42 = [event for event in v42["events"]
                      if event.get("scale") == "breve"]
    if len(short_from_v42) != len(short["events"]):
        raise AssertionError("v42 removed a short event")
    for left, right in zip(short_from_v42, short["events"]):
        if _basic_signature(left) != _basic_signature(right):
            raise AssertionError("v42 short event not contained exactly")

    long_config = detector_v42.CONFIG["long"]
    long_ = detector_v41.detect_counts(counts, duration, long_config)
    minimum = detector_v42.CONFIG["long_min_recruited_fraction"] * short["summary"][
        "active_channels"]
    big = [event for event in long_["events"]
           if event["representative_P"] * event["noise"] >= minimum]
    added = [event for event in big
             if not detector_v42.overlaps(event, short["events"])]
    added_from_v42 = [event for event in v42["events"]
                      if event.get("scale") == "lunga"]
    if len(added) != len(added_from_v42):
        raise AssertionError("v42 long-added count differs from wrapper")
    for left, right in zip(added, added_from_v42):
        if _basic_signature(left) != _basic_signature(right):
            raise AssertionError("v42 long-added event differs from wrapper")
    overlap_rejections = [dict(
        peak_s=event["peak_s"], start_s=event["start_s"],
        end_s=event["end_s"], reason="overlaps_short_event",
        representative_P=event["representative_P"], noise=event["noise"])
        for event in big if detector_v42.overlaps(event, short["events"])]
    recruitment_rejections = [dict(
        peak_s=event["peak_s"], start_s=event["start_s"],
        end_s=event["end_s"], reason="below_long_recruitment_fraction",
        recruited=event["representative_P"] * event["noise"],
        minimum=minimum) for event in long_["events"] if event not in big]

    cand = detector_v4.peaks(occ, detector_v41.CONFIG, None)
    pre_config = dict(detector_v41.CONFIG, min_separation_s=0.1)
    pre_distance = detector_v4.peaks(occ, pre_config, None)
    grouped, cand_again, noise, gate_rejected = detector_v41.episodes(
        occ, detector_v41.CONFIG)
    selected = [dict(
        peak_s=float((row["representative"]["idx"] + 0.5) * 0.1),
        start_s=float(row["start_idx"] * 0.1),
        end_s=float(row["end_idx"] * 0.1),
        P=float(row["P"]),
        members=[dict(
            peak_s=float((member["idx"] + 0.5) * 0.1),
            P=float(member["P"]),
            support_s=[float(member["start_idx"] * 0.1),
                       float(member["end_idx"] * 0.1)],
        ) for member in row["members"]],
    ) for row in grouped]
    below = [dict(row, stage="below_episode_threshold")
             for row in v41["rejected"]
             if row.get("reason") == "below_episode_threshold"]
    gate = [dict(row, stage="activity_gate") for row in gate_rejected]
    all_decision_rows = []
    for row in selected:
        all_decision_rows.append(dict(
            decision="selected",
            peak_s=row["peak_s"], P=row["P"],
            tag=_event_tag(occ, row)["tag"],
            peak_occupancy=_event_tag(occ, row)["peak_occupancy"],
            support_occupancy=_event_tag(occ, row)["support_occupancy"],
            raw_aggregate_at_peak=float(aggregate[
                min(aggregate.size - 1, int(round(row["peak_s"] / 0.1)))]),
        ))
    for row in gate:
        all_decision_rows.append(dict(
            decision="gate_rejected", peak_s=row.get("peak_s"),
            reason=row.get("reason"), tag="single_channel"
            if row.get("reason") == "insufficient_channel_activity"
            else "unknown", peak_occupancy=row.get("support_channels"),
            raw_aggregate_at_peak=(float(aggregate[
                min(aggregate.size - 1,
                    int(round(row.get("peak_s", 0.0) / 0.1)))])
                if row.get("peak_s") is not None else None)))
    for row in below:
        all_decision_rows.append(dict(
            decision="below_surrogate_threshold",
            peak_s=row.get("peak_s"), P=row.get("P"),
            representative_P=row.get("representative_P"),
            peak_occupancy=row.get("peak_active_channels"),
            tag="single_channel" if row.get("peak_active_channels", 0) < 2
            else "multichannel",
            support_occupancy=row.get("peak_active_channels")))
    pre_rows = []
    for index, peak_bin in enumerate(pre_distance["idx"]):
        peak_s = float((int(peak_bin) + .5) * .1)
        pre_rows.append(dict(
            peak_s=peak_s, P=float(pre_distance["P"][index]),
            prominence=float(pre_distance["prom"][index]),
            peak_occupancy=int(occ[int(peak_bin)]),
            raw_aggregate_at_peak=float(aggregate[int(peak_bin)]),
            tag="single_channel" if int(occ[int(peak_bin)]) < 2
            else "multichannel"))

    close_pair = dict(
        pre_maxima=len(cand["idx"]),
        grouped_maxima=len(selected),
        candidate_rows=selected,
        gate_rejections=gate,
        below_surrogate=below,
        merged_maxima=sum(len(row["members"]) - 1 for row in selected),
        long_overlap_rejections=overlap_rejections,
        long_recruitment_rejections=recruitment_rejections,
        decision_rows=all_decision_rows,
    )
    return dict(
        v41=dict(
            n_events=len(v41["events"]), events=v41["events"],
            summary=v41["summary"], rejected=v41["rejected"]),
        v42=dict(
            n_events=len(v42["events"]), events=v42["events"],
            summary=v42["summary"], long_added=len(added)),
        short_containment=True,
        short_events=short["events"],
        long_added=added,
        long_overlap_rejections=overlap_rejections,
        long_recruitment_rejections=recruitment_rejections,
        pre_maxima=int(len(cand["idx"])),
        pre_distance_maxima=len(pre_distance["idx"]),
        pre_distance_rows=pre_rows,
        selected_maxima=selected,
        gate_rejections=gate,
        below_surrogate_threshold=below,
        occupancy_compression=close_pair,
        aggregate_counts=aggregate.tolist(),
        occupancy=occ.tolist(),
    )

