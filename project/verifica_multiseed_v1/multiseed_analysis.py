#!/usr/bin/env python3
"""Metriche multi-seme in STREAMING, con le definizioni congelate riusate.

Punti fermi:

- viene prodotta UNA riga per OGNI task del piano (33), anche quando la traccia
  manca o il task non e' mai partito: in quei casi la riga porta stato, motivo e
  le sole metriche ufficiali disponibili. Nessun task viene scartato, cosi' i
  denominatori non si restringono e le gallerie restano a 10 slot fissi;
- le definizioni scientifiche non sono ridefinite: 6 feature ufficiali, 4 errori
  temporali, distanza di forma (Job 1), background/gap e stabilita' per evento
  (Job 1B);
- le statistiche di evento PRIMARIE sono per-seme (n/mediana/IQR) e onorano il QC
  (`qc_comparable` con >= 3 epoche); i valori a basso QC sono in un blocco
  separato e il pooling fra semi e' solo un istogramma SECONDARIO dichiarato;
- un valore mancante resta `null` con motivo, mai zero.

Memoria: le tracce complete non vengono trattenute; si conservano solo la traccia
sottocampionata (per le viste per-seme) e la mediana/quartili normalizzati.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import joint_tradeoff as jt
import json_safe
import round_protocol as rp
import shape_features as sf
import trace_audit
import trace_utils

MAX_PLOT_POINTS = 6000
TECHNICAL = ("simulation_error", "simulator_empty_return", "duration_mismatch",
             "duration_contract_mismatch", "missing_features",
             "features_out_of_domain")
DEFINITIVE = ("analyzed", "insufficient_bursts", "early_stopped")


class AnalysisError(ValueError):
    """Dati insufficienti per una metrica (motivo esplicito)."""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values):
    """mediana/IQR/min/max su valori FINITI con n esplicito (mai zero inventato)."""
    array = np.asarray([np.nan if value is None else value for value in values],
                       dtype=float)
    finite = array[np.isfinite(array)]
    if not finite.size:
        return {"n": 0, "median": None, "q25": None, "q75": None, "min": None,
                "max": None}
    return {"n": int(finite.size), "median": float(np.median(finite)),
            "q25": float(np.percentile(finite, 25)),
            "q75": float(np.percentile(finite, 75)),
            "min": float(finite.min()), "max": float(finite.max())}


def _count_histogram(counts):
    counts = [int(value) for value in counts]
    return {"n_epochs": len(counts),
            "n_with_0": sum(1 for value in counts if value == 0),
            "n_with_1": sum(1 for value in counts if value == 1),
            "n_with_2": sum(1 for value in counts if value == 2),
            "n_with_3plus": sum(1 for value in counts if value >= 3),
            "total_peaks": int(sum(counts))}


def _downsample(t, rate, max_points=MAX_PLOT_POINTS):
    return trace_utils.downsample_for_plot(t, rate, max_points=max_points)


def _plot_payload(t, rate, peaks, heights, event_detail, background):
    """Solo gli array limitati che servono alle figure (mai la traccia completa)."""
    payload = {"trace_t": None, "trace_rate": None, "zoom_rel": None,
               "zoom_rate": None, "median_norm": None, "q25": None, "q75": None,
               "profile_grid": None, "peak_time_s": None, "reverb_positions_s": [],
               "gap_t": None, "gap_rate": None, "duty_fraction": None,
               "gap_duration_s": None, "gap_median_over_peak": None}
    if t is None or rate is None:
        return payload
    try:
        plot_t, plot_rate = _downsample(t, rate)
        payload["trace_t"] = [float(value) for value in plot_t]
        payload["trace_rate"] = [float(value) for value in plot_rate]
    except Exception:
        pass
    peak = trace_utils.rank_peak(peaks, heights)
    if peak is not None:
        rel, window = trace_utils.window_around(t, rate, peak,
                                                pre_s=trace_utils.EPOCH_PRE_S,
                                                post_s=trace_utils.EPOCH_POST_S)
        if window is not None:
            payload["zoom_rel"] = [float(value) for value in rel]
            payload["zoom_rate"] = [float(value) for value in window]
            payload["peak_time_s"] = float(peak)
    if event_detail and event_detail.get("median_norm") is not None:
        grid = event_detail.get("grid")
        if grid is None:
            grid = trace_utils.profile_grid()
        payload["profile_grid"] = [float(value) for value in grid]
        payload["median_norm"] = [float(value) for value in event_detail["median_norm"]]
        if event_detail.get("q25") is not None:
            payload["q25"] = [float(value) for value in event_detail["q25"]]
            payload["q75"] = [float(value) for value in event_detail["q75"]]
        for item in event_detail.get("per_event_reverb", []):
            payload["reverb_positions_s"].extend(
                item["reverb"].get("positions_s") or [])
    if background is not None and background.get("window_t") is not None:
        window_t = np.asarray(background.get("window_t"), dtype=float)
        masked = np.asarray(background.get("masked_rate"), dtype=float)
        if window_t.size and masked.size == window_t.size:
            step = max(1, int(np.ceil(window_t.size / float(MAX_PLOT_POINTS))))
            payload["gap_t"] = [float(value) for value in window_t[::step]]
            payload["gap_rate"] = [float(value) for value in masked[::step]]
        payload["duty_fraction"] = background.get("duty_fraction")
        payload["gap_duration_s"] = background.get("gap_duration_s")
        payload["gap_median_over_peak"] = background.get("gap_median_over_peak")
    return payload


def event_stability_safe(t, rate, peaks, heights, label, reference_median):
    """Import locale di `event_stability`: il QC resta quello congelato del Job 1."""
    import event_stability
    try:
        return event_stability.event_audit(t, rate, peaks, heights, label,
                                           reference_median=reference_median)
    except Exception as exc:  # pragma: no cover - difesa in profondita'
        return ({"label": label, "state": "event_audit_failed",
                 "reasons": [type(exc).__name__ + ": " + str(exc)],
                 "aggregate": None}, None)


def load_features_record(run_dir, task):
    return read_json(Path(run_dir) / "features" / (str(task) + ".json"))


def attempt_flags(task_dir, pool_state=None):
    """Stato di tentativo del task, letto dai file salvati (mai inventato)."""
    task_dir = Path(task_dir)
    status = read_json(task_dir / "status.json") or {}
    analysis = read_json(task_dir / "analysis.json") or {}
    timeout = read_json(task_dir / "timeout.json") or {}
    prepared = ((task_dir / "params_input.pickle").is_file()
                and (task_dir / "task.json").is_file())
    worker_state = analysis.get("state") or status.get("state")
    attempted = bool(status or analysis or timeout or pool_state
                     or (task_dir / "worker.log").is_file())
    timed_out = bool(timeout) or pool_state == "timeout" or (
        worker_state in ("starting", "simulating", "analysing") and not analysis)
    return {"prepared": prepared, "attempted": attempted, "timeout": timed_out,
            "pool_state": pool_state, "worker_state": worker_state,
            "has_analysis": (task_dir / "analysis.json").is_file(),
            "has_trace": (task_dir / "rate_trace.npz").is_file()}


def _axes(record):
    temporal = all(record["screening_error"].get(name) is not None
                   and np.isfinite(record["screening_error"].get(name) or np.nan)
                   for name in fc.FEATURES_4)
    shape = record.get("shape_distance") is not None
    event = record.get("event") or {}
    event_qc = (event.get("qc_state") == "qc_comparable"
                and (event.get("n_epochs_with_recomputed_profile") or 0) >= 3)
    background = ((record.get("background") or {}).get("gap_metrics_state") == "ok")
    return {"temporal": bool(temporal), "shape": bool(shape),
            "joint": bool(temporal and shape), "event_qc": bool(event_qc),
            "background_gap": bool(background)}


def task_metric_record(plan_task, features_record, trace, reference_flat,
                       reference_median, reference_background, flags=None, label=None,
                       source_run=None):
    """Metriche di UN task: ritorna SEMPRE una riga, anche senza traccia."""
    task = plan_task["task"]
    flags = flags or {}
    record = {
        "task": task, "config_task": plan_task["config_task"],
        "role": plan_task.get("role"), "label": label or plan_task.get("label"),
        "seed_index": plan_task.get("seed_index"),
        "random_seed": plan_task.get("random_seed"),
        "batch_seed": plan_task.get("batch_seed"),
        "group": plan_task.get("group"), "stratum": plan_task.get("stratum"),
        "official": {name: (features_record or {}).get("official", {}).get(name)
                     for name in fc.FEATURES_6},
        "screening_error": (features_record or {}).get("screening_error") or {},
        "worst_screening_error": (features_record or {}).get("worst_screening_error"),
        "prepared": bool(flags.get("prepared")),
        "worker_attempted": bool(flags.get("attempted")),
        "timeout": bool(flags.get("timeout")),
        "pool_state": flags.get("pool_state"),
        "analysis_state": flags.get("worker_state"),
        "has_analysis": bool(flags.get("has_analysis")),
        "has_trace": bool(flags.get("has_trace")),
    }
    if trace is None:
        record["state"] = record["analysis_state"] or (
            "missing_trace" if record["worker_attempted"] else "not_attempted")
        record["trace_available"] = False
        record["trace_error"] = ("rate_trace.npz assente o illeggibile nella cartella "
                                 "del task")
    else:
        record["state"] = record["analysis_state"] or "traced"
        record["trace_available"] = True
        record["trace_error"] = None
    flat = (features_record or {}).get("flat") or {}
    if not flat and trace is not None:
        try:
            new = sf.features_from_folder(Path(plan_task["_task_dir"]), task)
            flat = sf.flatten_new_features(new)
            record["flat_source"] = "ricalcolata_da_traccia"
        except Exception as exc:  # pragma: no cover - difesa in profondita'
            flat = {}
            record["flat_source"] = "unavailable: " + type(exc).__name__
    elif flat:
        record["flat_source"] = "features/<task>.json"
    else:
        record["flat_source"] = "unavailable (nessuna traccia e nessun flat salvato)"
    record["flat"] = {key: flat.get(key) for key in rp.NEW_FEATURE_KEYS}
    shape_distance, missing = jt.distance_from_flat(record["flat"], reference_flat)
    temporal_value, temporal_missing = jt.temporal_max(record["screening_error"])
    record["shape_distance"] = shape_distance
    record["shape_missing_features"] = missing
    record["temporal_max"] = temporal_value
    record["temporal_missing"] = temporal_missing
    record["flags"] = jt.flags(shape_distance, temporal_value)
    if trace is None:
        record["background"] = {"state": "missing_trace",
                                "reasons": [record["trace_error"]],
                                "gap_metrics_state": "missing_trace"}
        record["background_discrepancy"] = None
        record["event"] = {"label": task, "state": "missing_trace",
                           "reasons": [record["trace_error"]], "aggregate": None}
        record["plot"] = _plot_payload(None, None, [], [], None, None)
    else:
        t, rate, peaks, heights = trace
        background = trace_audit.background_metrics(t, rate, peaks, label=task)
        record["background"] = trace_audit.json_view(background)
        record["background_discrepancy"] = trace_audit.discrepancy(
            background, reference_background)
        event_summary, event_detail = event_stability_safe(t, rate, peaks, heights,
                                                           task, reference_median)
        record["event"] = event_summary
        record["plot"] = _plot_payload(t, rate, peaks, heights, event_detail,
                                       background)
    record["axes"] = _axes(record)
    if plan_task.get("features_csv"):
        record["training_csv_reproduction"] = _training_csv_reproduction(
            plan_task["features_csv"], record["official"])
    if record["label"] == "replay" and source_run is not None:
        record["replay_vs_source"] = replay_comparison(
            Path(source_run), record, plan_task, trace)
    return record


def _training_csv_reproduction(features_csv, features_sim):
    """Confronto con le feature CSV di training (SECONDARIO, non la sorgente)."""
    diffs = {}
    for name in fc.FEATURES_6:
        csv_value = features_csv.get(name)
        sim_value = features_sim.get(name)
        if csv_value is None or sim_value is None:
            diffs[name] = None
            continue
        diffs[name] = abs(float(sim_value) - float(csv_value))
    values = [value for value in diffs.values() if value is not None]
    return {"state": "compared",
            "note": ("feature CSV dello staging di training: possono essere medie "
                     "del centro o statistiche della riga, NON la sorgente della "
                     "risimulazione originale. Confronto secondario."),
            "per_feature_absolute_diff": diffs,
            "max_absolute_diff": float(max(values)) if values else None}


def replay_comparison(source_run, record, plan_task, replay_trace):
    """Confronto DESCRITTIVO replay vs ORIGINALE del run sorgente.

    Sorgente primaria: `features/<id>.json` del run originale (le 6 feature
    ufficiali risimulate dal Job 1); ripiego: `tasks/<id>/analysis.json`.
    Se la traccia originale salvata esiste, si confrontano anche le due tracce
    con le STESSE metriche preprocessate. Nessuna promessa di uguaglianza bit a
    bit; un dato assente e' dichiarato.
    """
    task = record["config_task"]
    out = {"state": "compared", "source_run": str(source_run), "task": task,
           "replay_task": record["task"], "provenance": {}, "differences": {},
           "trace_comparison": None, "note": ("confronto descrittivo, non una "
                                              "promessa di uguaglianza bit a bit")}
    source_official = None
    source_features = Path(source_run) / "features" / (task + ".json")
    source_analysis = Path(source_run) / "tasks" / task / "analysis.json"
    if source_features.is_file():
        payload = read_json(source_features) or {}
        source_official = payload.get("official")
        out["provenance"] = {"source": "features/<id>.json",
                             "path": str(source_features),
                             "sha256": sha256_file(source_features),
                             "state": payload.get("state")}
    elif source_analysis.is_file():
        payload = read_json(source_analysis) or {}
        source_official = payload.get("features")
        out["provenance"] = {"source": "tasks/<id>/analysis.json",
                             "path": str(source_analysis),
                             "sha256": sha256_file(source_analysis),
                             "state": payload.get("state")}
    else:
        out["state"] = "unavailable"
        out["provenance"] = {"source": None,
                             "reason": ("nessuna features/<id>.json ne' "
                                        "tasks/<id>/analysis.json nel run sorgente")}
    if source_official:
        for name in fc.FEATURES_6:
            source_value = source_official.get(name)
            replay_value = record["official"].get(name)
            out["differences"][name] = {
                "source": source_value, "replay": replay_value,
                "absolute_difference": (abs(float(replay_value) - float(source_value))
                                        if source_value is not None and
                                        replay_value is not None else None)}
    else:
        out["differences"] = {name: {"source": None,
                                     "replay": record["official"].get(name),
                                     "absolute_difference": None}
                              for name in fc.FEATURES_6}
    source_trace_dir = Path(source_run) / "tasks" / task
    if (source_trace_dir / "rate_trace.npz").is_file() and replay_trace is not None:
        out["trace_comparison"] = _compare_traces(source_trace_dir, replay_trace)
    else:
        out["trace_comparison"] = {
            "state": "unavailable",
            "reason": ("traccia originale assente (le tracce del Job 1 possono "
                       "restare sull'HPC) o replay senza traccia")}
    return out


def _compare_traces(source_trace_dir, replay_trace):
    """Confronto delle due tracce con la STESSA pipeline (griglia 1 ms comune)."""
    try:
        source = trace_audit.load_rate_trace(source_trace_dir)
    except trace_audit.TraceAuditError as exc:
        return {"state": "unavailable", "reason": str(exc)}
    t_src, rate_src, _peaks_src, _h_src = source
    t_rep, rate_rep, _peaks_rep, _h_rep = replay_trace
    result = {"state": "compared", "source_samples": int(len(t_src)),
              "replay_samples": int(len(t_rep))}
    if len(t_src) != len(t_rep) or not np.allclose(np.diff(t_src), np.diff(t_rep),
                                                   rtol=0, atol=1e-9):
        result.update({"state": "grid_mismatch",
                       "note": ("griglie diverse: nessun confronto punto-a-punto, "
                                "restano le metriche preprocessate")})
        return result
    difference = np.abs(np.asarray(rate_src, dtype=float) -
                        np.asarray(rate_rep, dtype=float))
    scale = float(np.max(np.abs(rate_src))) if len(rate_src) else 0.0
    with np.errstate(invalid="ignore"):
        correlation = float(np.corrcoef(rate_src, rate_rep)[0, 1])
    result.update({
        "max_absolute_difference": float(np.max(difference)) if difference.size
        else None,
        "rms_difference": float(np.sqrt(np.mean(difference ** 2)))
        if difference.size else None,
        "max_relative_difference": (float(np.max(difference)) / scale
                                    if scale > 0 else None),
        "pearson_r": correlation if np.isfinite(correlation) else None,
        "note": ("stessa griglia e stessa unita': differenze descrittive; il replay "
                 "NON e' promesso bit-identico")})
    return result


def reference_bundle(reference_run):
    """Traccia del riferimento, profilo mediano ricalcolato e background."""
    t, rate, peaks, heights = trace_audit.reference_trace(reference_run)
    background = trace_audit.background_metrics(t, rate, peaks, label="riferimento")
    event_summary, event_detail = event_stability_safe(t, rate, peaks, heights,
                                                       "riferimento", None)
    reference_flat = {}
    reference_features = Path(reference_run) / "target"
    try:
        record = sf.reference_features(reference_features)
        reference_flat = sf.flatten_new_features(record)
    except Exception:
        reference_flat = {}
    official = {}
    target_json = reference_features / "target.json"
    if target_json.is_file():
        official = (read_json(target_json) or {}).get("target") or {}
    return {
        "trace": {"t": t, "rate": rate, "burst_times": peaks,
                  "burst_heights": heights},
        "background": background, "event": event_summary, "detail": event_detail,
        "flat": reference_flat,
        "official": {name: official.get(name) for name in fc.FEATURES_6},
        "plot": _plot_payload(t, rate, peaks, heights, event_detail, background),
    }


# --------------------------------------------------------------------------- #
# Riassunti per configurazione (solo i 10 semi nuovi; replay a parte)
# --------------------------------------------------------------------------- #
def _denominators(records):
    counts = {"planned": len(records), "prepared": 0, "attempted": 0,
              "analyzed": 0, "insufficient_bursts": 0, "early_stopped": 0,
              "failed": 0, "timeout": 0, "missing": 0, "other": 0}
    for record in records:
        counts["prepared"] += int(bool(record.get("prepared")))
        counts["attempted"] += int(bool(record.get("worker_attempted")))
        state = record.get("state")
        if state in ("analyzed", "insufficient_bursts", "early_stopped"):
            counts[state] += 1
            continue
        if state in TECHNICAL:
            counts["failed"] += 1
            continue
        if record.get("timeout") or state in ("starting", "simulating", "analysing"):
            counts["timeout"] += 1
            continue
        if state in ("missing_trace", "not_attempted", None) or \
                not record.get("worker_attempted"):
            counts["missing"] += 1
            continue
        counts["other"] += 1
    counts["completed_definitive"] = counts["analyzed"] + counts["insufficient_bursts"]
    counts["missing_trace"] = sum(
        1 for record in records
        if not record.get("trace_available") and record.get("worker_attempted")
        and record.get("state") not in ("early_stopped", "not_attempted"))
    counts["never_attempted"] = sum(
        1 for record in records if not record.get("worker_attempted"))
    return counts


def _fraction(numerator, denominator):
    if not denominator:
        return {"n": int(numerator), "denominator": 0, "value": None}
    return {"n": int(numerator), "denominator": int(denominator),
            "value": float(numerator) / denominator}


def summarize_configuration(records, reference):
    """Riassunto di una configurazione sui 10 semi NUOVI; il replay e' a parte."""
    new = [record for record in records if record.get("label") == "new"]
    replay = [record for record in records if record.get("label") == "replay"]
    denominators = _denominators(new)
    temporal_axis = [record for record in new if record["axes"]["temporal"]]
    shape_axis = [record for record in new if record["axes"]["shape"]]
    joint_axis = [record for record in new if record["axes"]["joint"]]
    event_axis = [record for record in new if record["axes"]["event_qc"]]
    background_axis = [record for record in new if record["axes"]["background_gap"]]
    denominators.update({
        "qc_comparable": len(event_axis),
        "low_qc_or_missing_event": len(new) - len(event_axis),
        "evaluable_temporal": len(temporal_axis),
        "evaluable_shape": len(shape_axis),
        "evaluable_joint": len(joint_axis),
        "evaluable_background_gap": len(background_axis)})
    summary = {
        "task": records[0]["config_task"] if records else None,
        "role": records[0].get("role") if records else None,
        "denominators": denominators,
        "primary_success": {
            "n_analyzed": denominators["analyzed"], "denominator": len(new),
            "value": (float(denominators["analyzed"]) / len(new) if new else None),
            "note": ("conteggio primario: task `analyzed` sui 10 semi NUOVI (il "
                     "replay e' escluso)")},
        "axis_evaluable": {
            "planned": len(new), "temporal": len(temporal_axis),
            "shape": len(shape_axis), "joint": len(joint_axis),
            "event_qc": len(event_axis), "background_gap": len(background_axis),
            "note": ("ogni asse ha il suo denominatore: la frazione temporale NON "
                     "dipende dalla disponibilita' morfologica e viceversa")},
        "fractions": {
            "temporal_compatible_all_planned": _fraction(
                sum(bool(r["flags"].get("temporal_compatible")) for r in temporal_axis), len(new)),
            "shape_close_all_planned": _fraction(
                sum(bool(r["flags"].get("shape_close")) for r in shape_axis), len(new)),
            "joint_compatible_all_planned": _fraction(
                sum(bool(r["flags"].get("joint_compatible")) for r in joint_axis), len(new)),
            "temporal_compatible": _fraction(
                sum(1 for record in temporal_axis
                    if record["flags"].get("temporal_compatible")), len(temporal_axis)),
            "shape_close": _fraction(
                sum(1 for record in shape_axis if record["flags"].get("shape_close")),
                len(shape_axis)),
            "joint_compatible": _fraction(
                sum(1 for record in joint_axis
                    if record["flags"].get("joint_compatible")), len(joint_axis)),
            "note": ("con 10 semi NON si prova la significativita' statistica; "
                     "ogni frazione riporta il proprio denominatore per asse"),
        },
        "temporal_error_per_feature": {
            name: _stats([(record.get("screening_error") or {}).get(name)
                          for record in new]) for name in fc.FEATURES_4},
        "temporal_max": _stats([record.get("temporal_max") for record in temporal_axis]),
        "temporal_max_all_planned": _stats([record.get("temporal_max")
                                            for record in new]),
        "shape_distance": _stats([record.get("shape_distance")
                                  for record in shape_axis]),
        "official_features": {name: _stats([(record.get("official") or {}).get(name)
                                            for record in new])
                              for name in fc.FEATURES_6},
        "new_features": {key: _stats([(record.get("flat") or {}).get(key)
                                      for record in new])
                         for key in rp.NEW_FEATURE_KEYS},
        "event_rmse_vs_reference": _stats([
            (record["event"].get("aggregate") or {}).get(
                "event_rmse_vs_reference", {}).get("median") for record in event_axis]),
        "accepted_epochs": _stats([
            record["event"].get("n_epochs_with_recomputed_profile")
            for record in event_axis]),
        "median_profile_reverb": _reverb_summary(event_axis),
        "event_per_seed": _event_per_seed(event_axis),
        "event_low_qc": _event_low_qc(new, event_axis),
        "event_pooled_secondary": _event_pooled_secondary(event_axis),
        "background": _background_summary(new, background_axis),
        "reference": {
            "median_profile_reverb_count": (reference.get("event") or {}).get(
                "aggregate", {}).get("median_profile_reverb", {}).get("count"),
            "accepted_epochs": (reference.get("event") or {}).get(
                "n_epochs_with_recomputed_profile"),
            "event_state": (reference.get("event") or {}).get("state"),
            "qc_state": (reference.get("event") or {}).get("qc_state"),
            "duty_fraction": (reference.get("background") or {}).get("duty_fraction"),
            "gap_median_over_peak": (reference.get("background") or {}).get(
                "gap_median_over_peak"),
        },
        "note": ("il riferimento e' descrittivo e NON una decima realizzazione "
                 "indipendente: nessuna pseudo-replicazione fra semi"),
    }
    if replay:
        summary["replay"] = _describe_single(replay[0])
    return summary


def _reverb_summary(records):
    """Conteggi sulla MEDIANA delle epoche accettate, solo eventi comparabili."""
    counts = []
    for record in records:
        value = (((record.get("event") or {}).get("aggregate") or {}).get(
            "median_profile_reverb") or {}).get("count")
        counts.append(value)
    values = [value for value in counts if value is not None]
    numerator = sum(1 for value in values if value >= 1)
    return {
        "n_evaluable": len(values), "n_missing": len(counts) - len(values),
        "n_with_reverb": int(numerator),
        "fraction_with_reverb": _fraction(numerator, len(values)),
        "count_stats": _stats(values),
        "histogram": _count_histogram(values),
        "note": ("riverberazione = conteggio sulla MEDIANA delle epoche accettate, "
                 "solo task con evento `qc_comparable` e >= 3 epoche; un conteggio 0 "
                 "e' un valore valido (dato calcolato), non un mancante"),
    }


def _event_per_seed(records):
    """Statistiche di evento PRIMARIE per-seme (n/mediana/IQR), senza pooling."""
    per_seed_rmse, per_seed_counts = [], []
    per_seed_positions, per_seed_spacings = [], []
    for record in records:
        aggregate = (record.get("event") or {}).get("aggregate") or {}
        counts = [int(value) for value in (aggregate.get("count_values") or [])]
        if counts:
            per_seed_counts.append(float(np.median(counts)))
        rmse = (aggregate.get("event_rmse_vs_reference") or {}).get("median")
        if rmse is not None:
            per_seed_rmse.append(rmse)
        positions = (aggregate.get("positions_stats_s") or {}).get("median")
        if positions is not None:
            per_seed_positions.append(positions)
        spacings = (aggregate.get("spacings_stats_s") or {}).get("median")
        if spacings is not None:
            per_seed_spacings.append(spacings)
    return {
        "n_seeds_comparable": len(records),
        "per_seed_median_event_count": _stats(per_seed_counts),
        "per_seed_rmse_median": _stats(per_seed_rmse),
        "per_seed_reverb_position_median": _stats(per_seed_positions),
        "per_seed_reverb_spacing_median": _stats(per_seed_spacings),
        "note": ("una statistica per seme, poi mediana/IQR fra i semi: nessun "
                 "pooling di epoche che darebbe piu' peso ai semi con piu' burst"),
    }


def _event_low_qc(new_records, comparable_records):
    """Valori a basso QC: descrittivi, MAI mescolati con le statistiche primarie."""
    comparable = {record["task"] for record in comparable_records}
    rows = []
    for record in new_records:
        if record["task"] in comparable:
            continue
        event = record.get("event") or {}
        rows.append({"task": record["task"], "state": event.get("state"),
                     "qc_state": event.get("qc_state"),
                     "accepted_epochs": event.get("n_epochs_with_recomputed_profile"),
                     "reasons": event.get("reasons"),
                     "trace_available": record.get("trace_available")})
    return {"n": len(rows), "rows": rows,
            "note": ("descrittivo: meno di 3 epoche accettate o evento non "
                     "comparabile; NON entra in RMSE/mediana primari")}


def _event_pooled_secondary(comparable_records):
    """Istogramma pooled fra semi: SECONDARIO e dichiarato (pesa i semi burst-rich)."""
    pooled = []
    for record in comparable_records:
        aggregate = (record.get("event") or {}).get("aggregate") or {}
        pooled.extend(int(value) for value in (aggregate.get("count_values") or []))
    return {"histogram": _count_histogram(pooled), "n_epochs": len(pooled),
            "note": ("SECONDARIO: epoche raggruppate fra semi; un seme con piu' "
                     "epoche pesa di piu'. Le statistiche primarie restano quelle "
                     "per-seme qui sopra")}


def _background_summary(records, gap_records):
    states = {}
    for record in records:
        state = ((record.get("background") or {}).get("gap_metrics_state")
                 or (record.get("background") or {}).get("state"))
        states[state] = states.get(state, 0) + 1
    return {
        "states": states, "n_with_gap_metrics": len(gap_records),
        "duty_fraction": _stats([(record.get("background") or {}).get("duty_fraction")
                                 for record in records]),
        "gap_median_over_peak": _stats(
            [(record.get("background") or {}).get("gap_median_over_peak")
             for record in gap_records]),
        "gap_q90_over_peak": _stats(
            [(record.get("background") or {}).get("gap_q90_over_peak")
             for record in gap_records]),
        "gap_duration_s": _stats(
            [(record.get("background") or {}).get("gap_duration_s")
             for record in records]),
        "note": ("gap < 5 s od escursione non valida -> metriche di gap null con "
                 "motivo, MAI zero"),
    }


def _describe_single(record):
    return {
        "task": record.get("task"), "state": record.get("state"),
        "random_seed": record.get("random_seed"),
        "batch_seed": record.get("batch_seed"),
        "temporal_max": record.get("temporal_max"),
        "shape_distance": record.get("shape_distance"),
        "flags": record.get("flags"),
        "accepted_epochs": (record.get("event") or {}).get(
            "n_epochs_with_recomputed_profile"),
        "median_profile_reverb_count": (
            ((record.get("event") or {}).get("aggregate") or {}).get(
                "median_profile_reverb") or {}).get("count"),
        "duty_fraction": (record.get("background") or {}).get("duty_fraction"),
        "gap_median_over_peak": (record.get("background") or {}).get(
            "gap_median_over_peak"),
        "replay_vs_source": record.get("replay_vs_source"),
        "training_csv_reproduction": record.get("training_csv_reproduction"),
        "note": ("replay: semi ESATTAMENTE originali; confronto descrittivo, non "
                 "una promessa di uguaglianza bit a bit"),
    }


def analyze_run(run_dir, tasks, reference, pool_states=None, source_run=None, log=None):
    """Streaming: UNA riga per OGNI task del piano (33), anche se la traccia manca."""
    run_dir = Path(run_dir)
    pool_states = pool_states or {}
    records, errors = [], []
    reference_flat = reference.get("flat") or {}
    reference_median = (reference.get("detail") or {}).get("median_norm")
    for index, plan_task in enumerate(tasks, start=1):
        task = plan_task["task"]
        task_dir = run_dir / "tasks" / task
        flags = attempt_flags(task_dir, pool_state=pool_states.get(task))
        trace = None
        if (task_dir / "rate_trace.npz").is_file():
            try:
                trace = trace_audit.load_rate_trace(task_dir)
            except trace_audit.TraceAuditError as exc:
                errors.append({"task": task, "error": str(exc)})
                trace = None
        features_record = load_features_record(run_dir, task)
        enriched = dict(plan_task, _task_dir=str(task_dir))
        record = task_metric_record(enriched, features_record, trace, reference_flat,
                                    reference_median, reference.get("background"),
                                    flags=flags, source_run=source_run)
        json_safe.write_json(task_dir / "metrics.json",
                             {key: value for key, value in record.items()
                              if key != "plot"})
        records.append(record)
        if log and index % 11 == 0:
            log("metriche: %d/%d task" % (index, len(tasks)))
    return records, errors
