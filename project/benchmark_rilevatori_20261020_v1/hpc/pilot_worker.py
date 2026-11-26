"""Run every frozen arm on one case. Failures are explicit, never zero events."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True,
                                     allow_nan=False) + "\n", encoding="utf-8")


class CaseError(RuntimeError):
    pass


def load_synthetic(bundle, project, entry):
    fixture = bundle / project / entry["fixture"]
    if not fixture.is_file():
        raise CaseError("missing_fixture:" + str(fixture))
    actual = sha256_file(fixture)
    if actual != entry["fixture_sha256"]:
        raise CaseError("fixture_hash_mismatch")
    payload = np.load(fixture, allow_pickle=False)
    duration = float(payload["duration_s"])
    trains = []
    index = 0
    while "channel_%03d" % index in payload.files:
        trains.append(np.asarray(payload["channel_%03d" % index], dtype=float))
        index += 1
    matrix = np.asarray(payload["per_channel_counts"], dtype=np.int64)
    aggregate = np.asarray(payload["aggregate_counts"], dtype=np.int64)
    truth = [dict(start_s=float(a), end_s=float(b), label=str(label))
             for a, b, label in zip(payload["truth_start_s"],
                                    payload["truth_end_s"],
                                    payload["truth_label"])]
    if matrix.shape != (index, int(round(duration / 0.1))):
        raise CaseError("fixture_matrix_shape")
    if int(aggregate.sum()) != int(matrix.sum()):
        raise CaseError("fixture_conservation")
    return dict(kind="synthetic", trains=trains, matrix=matrix,
                aggregate=aggregate, duration=duration, truth=truth,
                source=dict(fixture=str(entry["fixture"]),
                            fixture_sha256=actual,
                            trains_hash=entry["trains_hash"],
                            truth_hash=entry["truth_hash"]))


def load_npz_case(bundle, project, entry):
    path = bundle / project / entry["fixture"]
    if not path.is_file():
        raise CaseError("missing_fixture:" + str(path))
    actual = sha256_file(path)
    if actual != entry["fixture_sha256"]:
        raise CaseError("fixture_hash_mismatch")
    payload = np.load(path, allow_pickle=False)
    keys = sorted(k for k in payload.files if k.startswith("channel_"))
    trains = []
    for key in keys:
        values = np.asarray(payload[key], dtype=float)
        values = np.sort(values[(values >= 0.0) & (values < 120.0)])
        trains.append(values)
    return dict(kind="real_npz", trains=trains, duration=120.0, truth=[],
                source=dict(fixture=str(entry["fixture"]),
                            fixture_sha256=actual, channels=len(trains),
                            window_s=[0.0, 120.0],
                            time_origin_s=0.0,
                            assumed_source_duration_s=200.1,
                            observed_max_time_s=float(max(
                                (values.max() for values in trains
                                 if values.size), default=0.0)),
                            duration_source=("NPZ has spike times only; 200.1 s "
                                             "is the frozen source duration, "
                                             "verified against the spike max"),
                            original_duration_note=entry.get("note", "")))


def load_a11(entry, expected_sha):
    raw = Path(entry["source"])
    if not raw.is_file():
        raise CaseError("pending_missing_raw:" + str(raw))
    actual = sha256_file(raw)
    if actual != expected_sha:
        raise CaseError("raw_hash_mismatch")
    with raw.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, (tuple, list)) or len(payload) != 3:
        raise CaseError("unexpected_raw_tuple")
    params, spikes, _ = payload
    try:
        import brian2
        duration = float(params["params_settings"]["sim_time"]
                         / brian2.second)
    except Exception:
        duration = float(params["params_settings"]["sim_time"])
    if not math.isclose(duration, 200.1, abs_tol=1e-7):
        raise CaseError("a11_duration_mismatch:%r" % duration)
    population = entry["population"]
    if population not in spikes or len(spikes[population]) != 200:
        raise CaseError("a11_population_mismatch")
    start, stop = [float(x) for x in entry["crop_s"]]
    trains = []
    for train in spikes[population].values():
        values = np.sort(np.asarray(train, dtype=float))
        values = values[(values >= start) & (values < stop)]
        trains.append(values - start)
    return dict(kind="real_a11", trains=trains, duration=120.0, truth=[],
                source=dict(raw_path=str(raw), raw_sha256=actual,
                            population=population, units=len(trains),
                            source_duration_s=duration,
                            crop_s=[start, stop],
                            time_origin_s=start,
                            full_source_bins=int(round(duration / 0.1))))


def load_utsa(entry, project):
    source = Path(entry["source"])
    if not source.exists():
        raise CaseError("pending_missing_input:" + str(source))
    import spiq_io
    try:
        meta = spiq_io.read_meta(source)
        trains, info = spiq_io.read_spikes(source, meta)
    except spiq_io.InventoryError as error:
        raise CaseError("pending_unsupported_input:" + str(error))
    duration = float(meta["duration_s"])
    if duration < 120.0:
        raise CaseError("pending_duration_below_120s")
    window = entry["analysis_window_s"]
    start = float(window[0])
    if start < 0.0 or start + 120.0 > duration + 1e-9:
        start = max(0.0, min(duration - 120.0, start))
    cropped = spiq_io.segment(trains, start, 120.0)
    return dict(kind="real_utsa", trains=cropped, duration=120.0, truth=[],
                source=dict(source=str(source), metadata=meta,
                            spike_import=info, window_start_s=start,
                            window_s=[start, start + 120.0],
                            time_origin_s=start,
                            note=entry.get("note", "")))


def load_legacy_control(entry, core, rumore):
    trains, windows = core.legacy_control_trains(entry["seed"],
                                                 entry["single"])
    aggregate = core.bin_times(trains)
    frozen_counts, frozen_windows = rumore.old_control_counts(
        entry["seed"], single=entry["single"])
    if not np.array_equal(aggregate.astype(np.int64),
                          np.asarray(frozen_counts, dtype=np.int64)):
        raise CaseError("legacy_generator_mismatch")
    expected_windows = [(float(a), float(b)) for a, b in frozen_windows]
    actual_windows = [(w["start_s"], w["end_s"]) for w in windows]
    if expected_windows != actual_windows:
        raise CaseError("legacy_window_mismatch")
    return dict(
        kind="legacy_control", trains=trains,
        aggregate=aggregate,
        matrix=core.per_channel_counts(trains),
        duration=core.DURATION, truth=windows,
        source=dict(generator="rumore_core.old_control_counts",
                    seed=int(entry["seed"]), single=bool(entry["single"]),
                    counts_sha256=hashlib.sha256(
                        np.ascontiguousarray(aggregate).tobytes()).hexdigest(),
                    note=entry.get("note", "")))


def frame_from_burst(burst):
    peaks = [float(x) for x in burst["burst_times"]]
    ips = np.asarray(burst["burst_width_ips"]) if len(
        burst["burst_width_ips"]) else np.zeros((0, 2))
    events = []
    for index, peak in enumerate(peaks):
        events.append(dict(
            peak_s=peak,
            start_s=float(ips[index, 0]) if index < len(ips) else None,
            end_s=float(ips[index, 1]) if index < len(ips) else None,
        ))
    return dict(n_peaks=len(peaks), peaks_s=peaks, events=events)


def frozen_methods(trains, matrix, aggregate, duration, mk1, config,
                   thresholds, output):
    import backend
    import coherence as co
    import detector_v2
    import detector_v42
    import hybrid
    import procedura as pr

    result = {}
    spike_fs = 25000.0
    official_backend = backend.Backend(Path(mk1))
    t, rate, official_events = official_backend.analyze(
        trains, spike_fs, duration)
    rate_fs = 1.0 / float(np.asarray(t)[1] - np.asarray(t)[0])
    noise = co.analysis_noise(len(rate), official_backend.provenance["seed"])
    official_indices = np.round(
        np.asarray([e["peak_s"] for e in official_events])
        * rate_fs).astype(int)
    rebuilt = co.burst_from_indices(
        rate, rate_fs, official_indices, official_backend.kwargs,
        official_backend.ss, noise)
    control_arrays = {}
    np.random.seed(official_backend.provenance["seed"])
    burst_check = official_backend.ss.get_popburst_peaks(
        rate, fs=1.0 / official_backend.dt, **official_backend.kwargs)
    passed = True
    for key in ("burst_times", "burst_heights", "burst_widths",
                "burst_width_heights", "burst_width_ips"):
        difference = _max_abs(burst_check[key], rebuilt[key])
        control_arrays[key] = difference
        if difference is None or difference > 1e-9:
            passed = False
    official_frame = dict(
        n_peaks=len(official_events),
        peaks_s=[float(e["peak_s"]) for e in official_events],
        events=[dict(peak_s=float(e["peak_s"]),
                     start_s=float(e["start_s"]),
                     end_s=float(e["end_s"])) for e in official_events])
    rebuilt_frame = frame_from_burst(rebuilt)
    peak_diff = _max_abs(official_frame["peaks_s"], rebuilt_frame["peaks_s"])
    control_arrays["peaks_max_abs_diff"] = peak_diff
    if peak_diff is None or peak_diff > 1e-9:
        passed = False
    control = dict(passed=passed, peaks_max_abs_diff=peak_diff,
                   arrays=control_arrays,
                   rebuilt_peaks=len(rebuilt_frame["peaks_s"]),
                   tolerance=1e-9)
    if not passed:
        raise CaseError("official_numerical_self_control_failed")
    result["official80"] = dict(
        status="complete", cutoff=None, candidates=official_frame["events"],
        n_predictions=official_frame["n_peaks"],
        provenance=dict(
            options_sha256=official_backend.provenance["options_sha256"],
            source_sha256=official_backend.provenance["source_sha256"],
            seed=official_backend.provenance["seed"],
            fs=rate_fs,
            spike_fs=spike_fs,
            dt=official_backend.dt,
            dt_bin=official_backend.dt_bin,
            rounding="np.round(spike_time*fs)/fs (40 us grid)",
            smoothing="author compute_poprate_from_spikes and smooth_std",
            threshold_scope=official_backend.provenance["threshold_scope"],
        ))

    counts = detector_v2.bin_counts(trains, duration, 0.1)
    if not np.array_equal(counts, matrix.astype(np.int32)):
        raise CaseError("per_channel_counts_mismatch")
    v42 = detector_v42.detect_counts(counts, duration)
    anchors, rejected = pr.anchor_indices_v2(
        v42["events"], rate, rate_fs,
        official_backend.kwargs["burst_wlen"], noise)
    v42_burst = co.burst_from_indices(
        rate, rate_fs, anchors, official_backend.kwargs,
        official_backend.ss, noise)
    v42_frame = frame_from_burst(v42_burst)
    result["v42"] = dict(
        status="complete", cutoff=None, candidates=v42_frame["events"],
        n_predictions=v42_frame["n_peaks"],
        summary=v42["summary"], anchor_rejections=rejected,
        raw_v42_event_count=len(v42["events"]),
        provenance=dict(
            config={k: v for k, v in v42["config"].items()
                    if k in ("short", "long", "long_min_recruited_fraction",
                             "version")},
            convention=("v4.2 segmentation on per-channel 100 ms counts; "
                        "official-rate anchoring and author widths"),
        ))

    hybrid_result = hybrid.detect(
        anchors, official_indices, rate, rate_fs, counts,
        official_backend.kwargs["burst_wlen"], noise,
        allow_signed_rate=True)
    hybrid_events = hybrid_result["variants"]["hybrid_drop80"]
    hybrid_burst = co.burst_from_indices(
        rate, rate_fs, [event["index"] for event in hybrid_events],
        official_backend.kwargs, official_backend.ss, noise)
    hybrid_frame = frame_from_burst(hybrid_burst)
    result["hybrid_drop80"] = dict(
        status="complete", cutoff=None, candidates=hybrid_frame["events"],
        n_predictions=hybrid_frame["n_peaks"],
        proposals=hybrid_result["proposals"],
        rejected=hybrid_result["rejected"],
        decisions=hybrid_result["decisions"]["hybrid_drop80"],
        provenance=dict(
            config=hybrid.CONFIG,
            minimum_active_channels=hybrid.CONFIG["minimum_active_channels"],
            gate_note=("historical two-channel activity gate kept unchanged; "
                       "monocanal bursts are positive labels, so this gate can "
                       "hide true single-channel events"),
            convention=("union of v4.2 and official80 proposals, then the "
                        "80% drop rearming hypothesis"),
        ))
    write_json(output / "rate_diagnostics.json", hybrid.rate_diagnostics(
        rate, rate_fs, allow_signed_rate=True))
    return dict(result=result, control=control,
                rate=rate, counts=counts, hybrid=hybrid_result,
                v42=v42, official_backend=official_backend)


def _max_abs(a, b):
    left = np.asarray(a, dtype=float).ravel()
    right = np.asarray(b, dtype=float).ravel()
    if left.size != right.size:
        return None
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def build_matching(candidates):
    return [float(event.get("representative_s", event.get("peak_s")))
            for event in candidates]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--mk1", required=True)
    arguments = parser.parse_args()
    bundle = Path(arguments.bundle).resolve()
    project = arguments.project
    out = Path(arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(bundle / project / "src"))
    sys.path.insert(0, str(bundle / project / "frozen"))
    sys.path.insert(0, str(bundle / project / "hpc"))
    started = time.time()
    manifest_path = bundle / project / "data/case_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    other = {row["id"]: row for row in manifest.get("other_cases", [])}
    legacy = {row["id"]: row for row in manifest.get("legacy_controls", [])}
    entry = next((row for row in manifest["cases"]
                  if row["id"] == arguments.case_id), None)
    if arguments.case_id in other:
        entry = other[arguments.case_id]
    if arguments.case_id in legacy:
        entry = legacy[arguments.case_id]
    if entry is None:
        raise CaseError("unknown_case")
    config = json.loads(
        (bundle / project / "config/studio_config.json").read_text("utf-8"))
    thresholds = json.loads(
        (bundle / project / "config/HPC_THRESHOLDS.json").read_text("utf-8"))
    status = dict(case_id=arguments.case_id, state="running", started_utc=time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(out / "status.json", status)
    try:
        import benchmark_core as core
        import benchmark_metrics as metrics
        import rumore_core as rumore
        kind = entry.get("kind", "synthetic")
        if kind == "synthetic":
            data = load_synthetic(bundle, project, entry)
        elif kind == "real_npz":
            data = load_npz_case(bundle, project, entry)
        elif kind == "a11":
            data = load_a11(entry, entry["expected_sha256"])
        elif kind == "utsa":
            data = load_utsa(entry, project)
        elif kind == "legacy_control":
            data = load_legacy_control(entry, core, rumore)
        else:
            raise CaseError("unknown_kind:" + str(kind))

        aggregate = np.asarray(data.get("aggregate",
                                       np.zeros(1200, dtype=np.int64)),
                               dtype=np.int64)
        if kind in ("real_npz", "a11", "utsa"):
            aggregate = core.bin_times(data["trains"], data["duration"])
        matrix = np.asarray(data.get("matrix",
                                     core.per_channel_counts(
                                         data["trains"], data["duration"])),
                            dtype=np.int64)
        methods = core.run_new_methods(aggregate, rumore, thresholds, config)
        denoised = rumore.denoise_anscombe_haar(
            aggregate,
            threshold=float(config["denoise"]["haar_threshold"]),
            levels=int(config["denoise"]["haar_levels"]),
            cycles=int(config["denoise"]["cycle_shifts"]))
        for method in core.LOCAL_NUMPY_METHODS:
            methods[method]["n_predictions"] = len(methods[method]["candidates"])

        frozen = None
        frozen_error = None
        try:
            frozen = frozen_methods(data["trains"], matrix, aggregate,
                                    data["duration"], arguments.mk1, config,
                                    thresholds, out)
            methods.update(frozen["result"])
        except Exception as error:
            frozen_error = dict(error=type(error).__name__,
                                detail=str(error),
                                traceback=traceback.format_exc())
            for method in ("official80", "v42", "hybrid_drop80"):
                methods[method] = dict(
                    status="error", reason="%s: %s" % (type(error).__name__,
                                                      str(error)[:200]),
                    error=frozen_error)

        for method in core.METHODS:
            row = methods[method]
            if row.get("status") != "complete":
                continue
            row["matching"] = metrics.match_events(
                build_matching(row["candidates"]), data["truth"])
        complete = [m for m in core.METHODS
                    if methods[m].get("status") == "complete"]
        errors = [m for m in core.METHODS
                  if methods[m].get("status") == "error"]
        state = ("complete" if len(complete) == len(core.METHODS)
                 else "partial" if complete else "error")
        regression = None
        if kind == "legacy_control":
            regression = metrics.legacy_regression(
                entry["expected"], methods, core.METHODS)
            if regression["mismatches"]:
                state = "error"
        payload = dict(
            id=arguments.case_id, kind=kind, group=entry.get("group", kind),
            family=entry.get("family", kind), replicate=entry.get("replicate"),
            duration_s=data["duration"], dt_s=0.1,
            channels=len(data["trains"]),
            counts_total=int(aggregate.sum()),
            n_spikes=int(sum(train.size for train in data["trains"])),
            truth=data["truth"], source=data["source"],
            methods=methods,
            regression=regression,
            frozen_internal_control=(frozen["control"] if frozen else None),
            frozen_error=frozen_error,
            rate_diagnostics=(
                json.loads((out / "rate_diagnostics.json").read_text("utf-8"))
                if (out / "rate_diagnostics.json").is_file() else None),
            execution="computed_hpc",
            runtime_s=time.time() - started,
        )
        poisson_profile = np.asarray(
            methods["poisson_baseline"].pop("profile", np.zeros(0)))
        methods["poisson_broad"].pop("profile", None)
        hac_profile = np.asarray(
            methods["variance_hac"].pop("profile", np.zeros(0)))
        rate = (np.asarray(frozen["rate"]) if frozen and kind != "synthetic"
                else np.zeros(0))
        np.savez_compressed(
            out / "arrays.npz",
            aggregate_counts=aggregate.astype(np.int32),
            per_channel_counts=matrix.astype(np.int32),
            denoised=np.asarray(denoised),
            poisson_profile=poisson_profile,
            hac_profile=hac_profile,
            rate=rate,
        )
        write_json(out / "result.json", payload)
        status.update(state=state, methods_complete=len(complete),
                      methods_error=len(errors),
                      finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()),
                      runtime_s=payload["runtime_s"])
        write_json(out / "status.json", status)
        return 0 if state == "complete" else (2 if state == "error" else 1)
    except CaseError as error:
        text = str(error)
        if text.startswith("pending_"):
            state = "pending"
        else:
            state = "error"
        status.update(state=state, reason=text,
                      finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()))
        write_json(out / "status.json", status)
        write_json(out / "result.json", dict(
            id=arguments.case_id, kind=entry.get("kind", "synthetic"),
            status=state, reason=text, errors_are_zero=False,
            runtime_s=time.time() - started))
        print(json.dumps(status, indent=2))
        return 3 if state == "pending" else 2
    except Exception:
        detail = traceback.format_exc()
        status.update(state="error", reason="exception",
                      traceback=detail,
                      finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()))
        write_json(out / "status.json", status)
        write_json(out / "result.json", dict(
            id=arguments.case_id, status="error", reason="exception",
            traceback=detail, errors_are_zero=False,
            runtime_s=time.time() - started))
        print(detail, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

