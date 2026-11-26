"""Run one v4.2 recovery-pilot case on HPC or locally."""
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


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
for path in (PROJECT / "src", PROJECT / "frozen", PROJECT / "hpc"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import arms
import metrics
import prior_benchmark_core as prior
import robust_score as rs
import rumore_core
import v42_diagnostics


class CaseError(RuntimeError):
    pass


class DependencyMissing(RuntimeError):
    pass


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    def safe(item):
        if isinstance(item, dict):
            return {str(k): safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item
    Path(path).write_text(json.dumps(safe(value), indent=2,
                                     ensure_ascii=True, allow_nan=False)
                          + "\n", encoding="utf-8")


def _load_npz(path):
    payload = np.load(path, allow_pickle=False)
    trains = []
    index = 0
    while "channel_%03d" % index in payload.files:
        trains.append(np.asarray(payload["channel_%03d" % index], float))
        index += 1
    if "aggregate_counts" not in payload.files:
        trains = [np.sort(t[(t >= 0.) & (t < 120.)]) for t in trains]
        matrix = prior.per_channel_counts(trains)
        return matrix.sum(axis=0), matrix, [], trains
    truth = [dict(start_s=float(a), end_s=float(b), label=str(label))
             for a, b, label in zip(payload["truth_start_s"],
                                    payload["truth_end_s"],
                                    payload["truth_label"])]
    return (np.asarray(payload["aggregate_counts"], np.int64),
            np.asarray(payload["per_channel_counts"], np.int64),
            truth, trains)


def load_task(task):
    kind = task["kind"]
    if kind in ("fresh", "development", "real_npz"):
        fixture = PROJECT / task["fixture"]
        if not fixture.is_file():
            raise CaseError("missing_fixture:" + str(fixture))
        if task.get("fixture_sha256") and digest(fixture) != task["fixture_sha256"]:
            raise CaseError("fixture_hash_mismatch")
        aggregate, matrix, truth, trains = _load_npz(fixture)
        if kind == "real_npz":
            truth = []
        return dict(kind=kind, aggregate=aggregate, matrix=matrix,
                    truth=truth, trains=trains, duration=120.0,
                    source=dict(fixture=task["fixture"],
                                fixture_sha256=digest(fixture),
                                window_s=[0.0, 120.0]))
    if kind == "legacy":
        trains, windows = prior.legacy_control_trains(
            int(task["seed"]), bool(task["single_channel"]))
        matrix = prior.per_channel_counts(trains)
        return dict(kind=kind, aggregate=matrix.sum(axis=0), matrix=matrix,
                    truth=windows, trains=trains, duration=120.0,
                    source=dict(generator="prior_benchmark_core.legacy_control_trains",
                                seed=int(task["seed"]),
                                single_channel=bool(task["single_channel"])))
    if kind == "a11":
        raw = Path(task["raw_path"])
        if not raw.is_file():
            raise CaseError("pending_missing_raw:" + str(raw))
        actual = digest(raw)
        if actual != task["expected_sha256"]:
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
            raise CaseError("a11_duration_mismatch")
        if task["population"] not in spikes or len(
                spikes[task["population"]]) != 200:
            raise CaseError("a11_population_mismatch")
        start, stop = task["crop_s"]
        trains = []
        for train in spikes[task["population"]].values():
            values = np.sort(np.asarray(train, float))
            values = values[(values >= start) & (values < stop)] - start
            trains.append(values)
        matrix = prior.per_channel_counts(trains)
        return dict(kind=kind, aggregate=matrix.sum(axis=0), matrix=matrix,
                    truth=[], trains=trains, duration=120.0,
                    source=dict(raw_path=str(raw), raw_sha256=actual,
                                population=task["population"],
                                crop_s=task["crop_s"], source_duration_s=duration))
    if kind == "demo2":
        raw = Path(task["spikes_path"])
        if not raw.is_file():
            raise CaseError("pending_missing_raw:" + str(raw))
        actual = digest(raw)
        if actual != task["spikes_sha256"]:
            raise CaseError("raw_hash_mismatch")
        with raw.open("rb") as handle:
            payload = pickle.load(handle)
        # The frozen demo_prepare accepts the previously produced spike dictionary.
        import demo_prepare
        data, trains, info = demo_prepare.prepare(payload, 250.0)
        if info["actual_duration_s"] < 120.0:
            raise CaseError("pending_duration_below_120s")
        trains = [np.asarray(t, float) for t in trains]
        trains = [t[(t >= 0) & (t < 120.0)] for t in trains]
        matrix = prior.per_channel_counts(trains)
        return dict(kind=kind, aggregate=matrix.sum(axis=0), matrix=matrix,
                    truth=[], trains=trains, duration=120.0,
                    source=dict(spikes_path=str(raw), spikes_sha256=actual,
                                crop=info, window_s=[0.0, 120.0]))
    if kind == "utsa":
        source = Path(task["source"])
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
        start = float(task["analysis_window_s"][0])
        start = max(0.0, min(duration - 120.0, start))
        trains = spiq_io.segment(trains, start, 120.0)
        matrix = prior.per_channel_counts(trains)
        return dict(kind=kind, aggregate=matrix.sum(axis=0), matrix=matrix,
                    truth=[], trains=trains, duration=120.0,
                    source=dict(source=str(source), metadata=meta,
                                spike_import=info, window_start_s=start,
                                window_s=[start, start + 120.0]))
    raise CaseError("unknown_kind:" + kind)


def _max_abs(a, b):
    left = np.asarray(a, float).ravel()
    right = np.asarray(b, float).ravel()
    if left.size != right.size:
        return None
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def author_hybrid(trains, matrix, duration, mk1):
    try:
        import backend
        import coherence as co
        import detector_v42
        import hybrid
        import procedura
    except Exception as error:
        raise DependencyMissing(type(error).__name__ + ": " + str(error))
    spike_fs = 25000.0
    backend_obj = backend.Backend(Path(mk1))
    t, rate, official_events = backend_obj.analyze(trains, spike_fs, duration)
    rate_fs = 1.0 / float(np.asarray(t)[1] - np.asarray(t)[0])
    noise = co.analysis_noise(len(rate), backend_obj.provenance["seed"])
    official_indices = np.round(
        np.asarray([event["peak_s"] for event in official_events])
        * rate_fs).astype(int)
    control = co.burst_from_indices(
        rate, rate_fs, official_indices, backend_obj.kwargs, backend_obj.ss,
        noise)
    # v4.2 direct events remain the base arm; only hybrid receives anchors.
    direct = detector_v42.detect_counts(matrix.astype(np.int32), duration)
    anchors, rejected = procedura.anchor_indices_v2(
        direct["events"], rate, rate_fs,
        backend_obj.kwargs["burst_wlen"], noise)
    hybrid_result = hybrid.detect(
        anchors, official_indices, rate, rate_fs,
        matrix.astype(np.int32), backend_obj.kwargs["burst_wlen"], noise,
        allow_signed_rate=True)
    hybrid_events = hybrid_result["variants"]["hybrid_drop80"]
    hybrid_burst = co.burst_from_indices(
        rate, rate_fs, [event["index"] for event in hybrid_events],
        backend_obj.kwargs, backend_obj.ss, noise)
    hybrid_indices = [event["index"] for event in hybrid_events]
    hybrid_ips = (np.asarray(hybrid_burst["burst_width_ips"], float)
                  if len(hybrid_burst["burst_width_ips"]) else
                  np.zeros((0, 2)))
    hybrid_events_frame = []
    for index, peak_index in enumerate(hybrid_indices):
        hybrid_events_frame.append(dict(
            peak_s=float(peak_index / rate_fs),
            start_s=(float(hybrid_ips[index, 0])
                     if index < len(hybrid_ips) else float(peak_index / rate_fs)),
            end_s=(float(hybrid_ips[index, 1])
                   if index < len(hybrid_ips) else float(peak_index / rate_fs))))
    return dict(
        official80=dict(
            status="complete",
            events=[dict(peak_s=float(event["peak_s"]),
                         start_s=float(event["start_s"]),
                         end_s=float(event["end_s"]))
                    for event in official_events],
            provenance=dict(fs=rate_fs, spike_fs=spike_fs,
                            options_sha256=backend_obj.provenance[
                                "options_sha256"],
                            source_sha256=backend_obj.provenance[
                                "source_sha256"],
                            rounding="40 us spike grid; rate fs from t")),
        hybrid_drop80=dict(
            status="complete",
            events=hybrid_events_frame,
            provenance=dict(
                minimum_active_channels=hybrid.CONFIG[
                    "minimum_active_channels"],
                gate_note="historical two-channel gate kept unchanged",
                rejected_anchor_count=len(rejected))),
        diagnostics=dict(rate_fs=rate_fs, spike_fs=spike_fs,
                         official_control=dict(
                             rebuilt_peaks=len(control.get("burst_times", []))),
                         v42_anchors=len(anchors),
                         v42_anchor_rejections=rejected),
    )


def _profile(scan, key):
    profile = np.zeros(scan["counts"].size)
    for row in scan["widths"]:
        if key not in row:
            continue
        indices = np.clip(np.round(row["centers_s"] / 0.1).astype(int),
                          0, profile.size - 1)
        np.maximum.at(profile, indices, row[key])
    return profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mk1", required=True)
    parser.add_argument("--q", required=True, type=float)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    task = json.loads(Path(args.task).read_text("utf-8"))
    started = time.time()
    status = dict(case_id=task["id"], state="running")
    write_json(out / "status.json", status)
    try:
        data = load_task(task)
        aggregate = np.asarray(data["aggregate"], np.int64)
        matrix = np.asarray(data["matrix"], np.int64)
        scan = rs.scan_robust(aggregate)
        recovery = rs.recover_short(aggregate, q=args.q,
                                    per_channel_counts=matrix,
                                    poisson_core=rumore_core)
        diagnostics = v42_diagnostics.diagnose(matrix, data["duration"])
        external = {}
        external_error = None
        try:
            external = author_hybrid(data["trains"], matrix, data["duration"],
                                     args.mk1)
        except DependencyMissing as error:
            external_error = dict(kind="dependency_missing", detail=str(error))
        except Exception as error:
            external_error = dict(kind="backend_error", detail=str(error),
                                  traceback=traceback.format_exc())
        if external_error:
            external = {
                "official80": dict(status="error",
                                   reason=external_error["kind"] + ": "
                                          + external_error["detail"][:200],
                                   events=[]),
                "hybrid_drop80": dict(status="error",
                                      reason=external_error["kind"] + ": "
                                             + external_error["detail"][:200],
                                      events=[]),
            }
        rows = arms.build_arms(diagnostics, scan, recovery, args.q,
                               external=external)
        for method, row in rows.items():
            if row.get("status") == "complete":
                row["matching"] = metrics.match_events(
                    [event["peak_s"] for event in row.get("events", [])],
                    data["truth"], common=(8.0, 112.0))
        direct_complete = all(rows[m].get("status") == "complete"
                              for m in ("v41", "v42", "v42_guard",
                                        "v42_recover", "v42_guard_recover",
                                        "v42_guard_recover_split",
                                        "standalone_recovery"))
        external_complete = all(rows[m].get("status") == "complete"
                                for m in ("hybrid_drop80", "official80"))
        state = ("complete" if direct_complete and external_complete
                 else "partial" if direct_complete else "error")
        legacy_regression = None
        if task.get("legacy_expected_v42") is not None:
            measured = len(rows["v42"]["events"])
            expected = int(task["legacy_expected_v42"])
            external_checks = {}
            for method, key in (
                ("official80", "legacy_expected_official"),
                ("hybrid_drop80", "legacy_expected_hybrid"),
            ):
                wanted = task.get(key)
                if wanted is None:
                    external_checks[method] = dict(
                        expected=None, measured=None, match=None,
                        state=rows[method].get("status"))
                elif rows[method].get("status") == "complete":
                    got = len(rows[method]["events"])
                    external_checks[method] = dict(
                        expected=int(wanted), measured=got,
                        match=(got == int(wanted)), state="complete")
                else:
                    external_checks[method] = dict(
                        expected=int(wanted), measured=None, match=None,
                        state=rows[method].get("status"))
            legacy_regression = dict(
                direct_v42_count=measured, expected_v42_count=expected,
                count_match=(measured == expected),
                peak_s=[event["peak_s"] for event in rows["v42"]["events"]],
                anchored_cached=task.get("legacy_cached_official_peaks", []),
                external=external_checks,
                note="count regression; anchored and physical peaks are separate")
            if measured != expected or any(
                    value.get("match") is False
                    for value in external_checks.values()):
                state = "error"
        arrays = dict(
            aggregate_counts=aggregate.astype(np.int32),
            per_channel_counts=matrix.astype(np.int32),
            robust_profile=_profile(scan, "r"),
            poisson_profile=_profile(recovery["scan"], "poisson"),
        )
        np.savez_compressed(out / "arrays.npz", **arrays)
        payload = dict(
            id=task["id"], kind=data["kind"], family=task.get("family"),
            group=task.get("group"), replicate=task.get("replicate"),
            channels=len(data["trains"]), counts_total=int(aggregate.sum()),
            truth=data["truth"], source=data["source"],
            methods=rows, legacy_regression=legacy_regression,
            external_error=external_error, q=args.q,
            runtime_s=time.time() - started, execution="computed_hpc")
        write_json(out / "result.json", payload)
        status.update(state=state, methods_complete=sum(
            row.get("status") == "complete" for row in rows.values()),
            methods_pending=sum(row.get("status") == "pending"
                                for row in rows.values()),
            methods_error=sum(row.get("status") == "error"
                              for row in rows.values()),
            finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            runtime_s=payload["runtime_s"])
        write_json(out / "status.json", status)
        return 0 if state == "complete" else (1 if state == "partial" else 2)
    except CaseError as error:
        state = "pending" if str(error).startswith("pending_") else "error"
        status.update(state=state, reason=str(error),
                      finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()))
        write_json(out / "status.json", status)
        write_json(out / "result.json", dict(
            id=task["id"], state=state, reason=str(error),
            errors_are_zero=False))
        return 3 if state == "pending" else 2
    except Exception:
        detail = traceback.format_exc()
        status.update(state="error", reason="exception", traceback=detail)
        write_json(out / "status.json", status)
        write_json(out / "result.json", dict(
            id=task["id"], state="error", reason="exception",
            traceback=detail, errors_are_zero=False))
        print(detail, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

