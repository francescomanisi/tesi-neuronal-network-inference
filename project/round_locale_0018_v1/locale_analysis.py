#!/usr/bin/env python3
"""Metriche del round locale in STREAMING, con le definizioni congelate riusate.

Adattato da `project/verifica_multiseed_v1/multiseed_analysis.py`: le definizioni
scientifiche (6 feature ufficiali, 4 errori temporali, distanza di forma,
background/gap, stabilita' per evento) NON sono ridefinite qui, ma importate dai
contratti congelati `round_protocol`, `audit_contract` e `feature_contract`.

Punti fermi:

- viene prodotta UNA riga per OGNI task del piano, anche quando la traccia manca
  o il task non e' mai partito: nessun task viene scartato, cosi' i denominatori
  non si restringono e le gallerie restano a slot fissi;
- le statistiche di evento PRIMARIE sono per-seme (n/mediana/IQR) e onorano il QC
  (`qc_comparable` con >= 3 epoche); il pooling fra semi e' un istogramma
  SECONDARIO dichiarato;
- un valore mancante resta `null` con motivo, mai zero.

I cinque componenti di selezione (T, S, L, G, D) sono definiti in
`locale_protocol.SELECTION`; T e S sono le metriche congelate del Job 1, L/G/D
sono scarti assoluti rispetto al riferimento divisi per le scale esplorative
dichiarate prima del run.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import joint_tradeoff as jt
import json_safe
import locale_protocol as lp
import round_protocol as rp
import shape_features as sf
import trace_audit
import trace_utils

MAX_PLOT_POINTS = 6000
TECHNICAL = ("simulation_error", "simulator_empty_return", "duration_mismatch",
             "duration_contract_mismatch", "missing_features",
             "features_out_of_domain")
DEFINITIVE = ("analyzed", "insufficient_bursts", "early_stopped")
RETRYABLE_STATES = tuple(lp.ANALYSIS["retry_policy"]["retryable"])
DEFINITIVE_FAILURES = tuple(lp.ANALYSIS["retry_policy"]["definitive"])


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


def _finite(value):
    """True solo per un numero finito: None e' mancante, 0.0 e' un valore valido."""
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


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


def task_is_definitive(task_dir):
    """Un esito DEFINITIVO non viene mai rieseguito (policy del protocollo).

    Il solo `status.json` non basta: uno stato definitivo viene creduto solo se la
    prova su disco esiste (`analysis.json` per analyzed/insufficient_bursts/
    missing_features/features_out_of_domain; `analysis.json` o `status.json` per
    early_stopped). Un `status.json` che dichiara `analyzed` mentre
    `analysis.json` e' assente e' un tentativo incompleto: viene ritentato, cosi'
    errori ed esiti definitivi non si mescolano in silenzio.
    """
    task_dir = Path(task_dir)
    state, _status, _analysis = task_state(task_dir)
    has_analysis = (task_dir / "analysis.json").is_file()
    if state in ("analyzed", "insufficient_bursts", "missing_features",
                 "features_out_of_domain"):
        return has_analysis
    if state == "early_stopped":
        return has_analysis or (task_dir / "status.json").is_file()
    return False


def task_state(folder):
    folder = Path(folder)
    status = read_json(folder / "status.json", {}) or {}
    analysis = read_json(folder / "analysis.json", {}) or {}
    state = analysis.get("state") or status.get("state")
    return state, status, analysis


def _axes(record):
    # Un errore temporale ESATTAMENTE 0 e' un valore valido: la validazione e'
    # esplicita (None e' mancante, nan/inf non sono finiti) e non passa da
    # `value or np.nan`, che tratterebbe lo zero come mancante.
    temporal = all(_finite(record["screening_error"].get(name))
                   for name in fc.FEATURES_4)
    shape = record.get("shape_distance") is not None
    event = record.get("event") or {}
    event_qc = (event.get("qc_state") == "qc_comparable"
                and (event.get("n_epochs_with_recomputed_profile") or 0) >= 3)
    background = ((record.get("background") or {}).get("gap_metrics_state") == "ok")
    return {"temporal": bool(temporal), "shape": bool(shape),
            "joint": bool(temporal and shape), "event_qc": bool(event_qc),
            "background_gap": bool(background)}


def axis_components(record, reference):
    """T, S, L, G, D per UN record; None se un componente e' indeterminato."""
    reference_flat = (reference or {}).get("flat") or {}
    reference_background = ((reference or {}).get("background") or {})
    flat = record.get("flat") or {}
    components = {"T": record.get("temporal_max"), "S": record.get("shape_distance"),
                  "L": None, "G": None, "D": None}
    late = flat.get("late_area_fraction")
    reference_late = reference_flat.get("late_area_fraction")
    if _finite(late) and _finite(reference_late):
        components["L"] = abs(float(late) - float(reference_late)) / 0.1
    gap = (record.get("background") or {}).get("gap_median_over_peak")
    reference_gap = reference_background.get("gap_median_over_peak")
    if _finite(gap) and _finite(reference_gap):
        components["G"] = abs(float(gap) - float(reference_gap)) / 0.05
    duty = (record.get("background") or {}).get("duty_fraction")
    reference_duty = reference_background.get("duty_fraction")
    if _finite(duty) and _finite(reference_duty):
        components["D"] = abs(float(duty) - float(reference_duty)) / 0.05
    for key, value in components.items():
        if value is not None and not _finite(value):
            components[key] = None
    return components


def task_metric_record(plan_task, features_record, trace, reference_flat,
                       reference_median, reference_background, reference=None,
                       flags=None, label=None):
    """Metriche di UN task: ritorna SEMPRE una riga, anche senza traccia."""
    task = plan_task["task"]
    flags = flags or {}
    record = {
        "task": task, "config_id": plan_task["config_id"],
        "source_task": plan_task.get("source_task"),
        "kind": plan_task.get("kind"), "role": plan_task.get("role"),
        "label": label or plan_task.get("label"),
        "seed_index": plan_task.get("seed_index"),
        "dimension_index": plan_task.get("dimension_index"),
        "dimension_name": plan_task.get("dimension_name"),
        "direction": plan_task.get("direction"),
        "actual_delta": plan_task.get("actual_delta"),
        "clamped": plan_task.get("clamped"),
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
    record["components"] = axis_components(record, reference)
    return record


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
# Riassunti per stadio e per configurazione
# --------------------------------------------------------------------------- #
def denominators(records):
    counts = {"planned": len(records), "prepared": 0, "attempted": 0,
              "analyzed": 0, "insufficient_bursts": 0, "early_stopped": 0,
              "failed": 0, "timeout": 0, "missing": 0, "other": 0}
    for record in records:
        counts["prepared"] += int(bool(record.get("prepared")))
        counts["attempted"] += int(bool(record.get("worker_attempted")))
        state = record.get("state")
        if state in DEFINITIVE:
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


def summarize_records(records, reference, same_seed_group="screening"):
    """Riassunto di un gruppo di record (una configurazione, un solo stadio)."""
    denominators_block = denominators(records)
    temporal_axis = [record for record in records if record["axes"]["temporal"]]
    shape_axis = [record for record in records if record["axes"]["shape"]]
    joint_axis = [record for record in records if record["axes"]["joint"]]
    event_axis = [record for record in records if record["axes"]["event_qc"]]
    background_axis = [record for record in records if record["axes"]["background_gap"]]
    denominators_block.update({
        "qc_comparable": len(event_axis),
        "low_qc_or_missing_event": len(records) - len(event_axis),
        "evaluable_temporal": len(temporal_axis),
        "evaluable_shape": len(shape_axis),
        "evaluable_joint": len(joint_axis),
        "evaluable_background_gap": len(background_axis)})
    summary = {
        "config_id": records[0]["config_id"] if records else None,
        "kind": records[0].get("kind") if records else None,
        "role": records[0].get("role") if records else None,
        "label": records[0].get("label") if records else None,
        "seed_group": same_seed_group,
        "denominators": denominators_block,
        "primary_success": {
            "n_analyzed": denominators_block["analyzed"],
            "denominator": len(records),
            "value": (float(denominators_block["analyzed"]) / len(records)
                      if records else None),
            "note": ("conteggio primario: task `analyzed` sui task pianificati di "
                     "questo stadio")},
        "axis_evaluable": {
            "planned": len(records), "temporal": len(temporal_axis),
            "shape": len(shape_axis), "joint": len(joint_axis),
            "event_qc": len(event_axis), "background_gap": len(background_axis),
            "note": ("ogni asse ha il suo denominatore: la frazione temporale NON "
                     "dipende dalla disponibilita' morfologica e viceversa")},
        "fractions": {
            "temporal_compatible_all_planned": _fraction(
                sum(bool(r["flags"].get("temporal_compatible"))
                    for r in temporal_axis), len(records)),
            "shape_close_all_planned": _fraction(
                sum(bool(r["flags"].get("shape_close")) for r in shape_axis),
                len(records)),
            "joint_compatible_all_planned": _fraction(
                sum(bool(r["flags"].get("joint_compatible")) for r in joint_axis),
                len(records)),
            "note": ("fra separata per asse; un task mancante resta nel "
                     "denominatore e non e' un successo")},
        "temporal_error_per_feature": {
            name: _stats([(record.get("screening_error") or {}).get(name)
                          for record in records]) for name in fc.FEATURES_4},
        "temporal_max": _stats([record.get("temporal_max") for record in temporal_axis]),
        "shape_distance": _stats([record.get("shape_distance")
                                  for record in shape_axis]),
        "official_features": {name: _stats([(record.get("official") or {}).get(name)
                                            for record in records])
                              for name in fc.FEATURES_6},
        "new_features": {key: _stats([(record.get("flat") or {}).get(key)
                                      for record in records])
                         for key in rp.NEW_FEATURE_KEYS},
        "selection_components": {
            key: _stats([(record.get("components") or {}).get(key)
                         for record in records]) for key in lp.SELECTION["axes"]},
        "event_rmse_vs_reference": _stats([
            ((record.get("event") or {}).get("aggregate") or {}).get(
                "event_rmse_vs_reference", {}).get("median") for record in event_axis]),
        "accepted_epochs": _stats([
            (record.get("event") or {}).get("n_epochs_with_recomputed_profile")
            for record in event_axis]),
        "median_profile_reverb": _reverb_summary(event_axis),
        "event_per_seed": _event_per_seed(event_axis),
        "event_low_qc": _event_low_qc(records, event_axis),
        "event_pooled_secondary": _event_pooled_secondary(event_axis),
        "background": _background_summary(records, background_axis),
        "reference": {
            "median_profile_reverb_count": ((reference.get("event") or {}).get(
                "aggregate") or {}).get("median_profile_reverb", {}).get("count"),
            "accepted_epochs": (reference.get("event") or {}).get(
                "n_epochs_with_recomputed_profile"),
            "event_state": (reference.get("event") or {}).get("state"),
            "qc_state": (reference.get("event") or {}).get("qc_state"),
            "duty_fraction": (reference.get("background") or {}).get("duty_fraction"),
            "gap_median_over_peak": (reference.get("background") or {}).get(
                "gap_median_over_peak"),
            "late_area_fraction": (reference.get("flat") or {}).get(
                "late_area_fraction"),
        },
        "note": ("il riferimento e' descrittivo e NON una realizzazione indipendente: "
                 "nessuna pseudo-replicazione fra semi"),
    }
    return summary


def _reverb_summary(records):
    counts = []
    for record in records:
        value = (((record.get("event") or {}).get("aggregate") or {}).get(
            "median_profile_reverb") or {}).get("count")
        counts.append(value)
    values = [value for value in counts if value is not None]
    numerator = sum(1 for value in values if value >= 1)
    return {"n_evaluable": len(values), "n_missing": len(counts) - len(values),
            "n_with_reverb": int(numerator),
            "fraction_with_reverb": _fraction(numerator, len(values)),
            "count_stats": _stats(values),
            "histogram": _count_histogram(values),
            "note": ("riverberazione = conteggio sulla MEDIANA delle epoche "
                     "accettate, solo task con evento `qc_comparable` e >= 3 epoche; "
                     "un conteggio 0 e' un valore valido, non un mancante")}


def _event_per_seed(records):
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
    return {"n_seeds_comparable": len(records),
            "per_seed_median_event_count": _stats(per_seed_counts),
            "per_seed_rmse_median": _stats(per_seed_rmse),
            "per_seed_reverb_position_median": _stats(per_seed_positions),
            "per_seed_reverb_spacing_median": _stats(per_seed_spacings),
            "note": ("una statistica per seme, poi mediana/IQR fra i semi: nessun "
                     "pooling di epoche che darebbe piu' peso ai semi burst-rich")}


def _event_low_qc(all_records, comparable_records):
    comparable = {record["task"] for record in comparable_records}
    rows = []
    for record in all_records:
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
    pooled = []
    for record in comparable_records:
        aggregate = (record.get("event") or {}).get("aggregate") or {}
        pooled.extend(int(value) for value in (aggregate.get("count_values") or []))
    return {"histogram": _count_histogram(pooled), "n_epochs": len(pooled),
            "note": ("SECONDARIO: epoche raggruppate fra semi; un seme con piu' "
                     "epoche pesa di piu'. Le statistiche primarie restano "
                     "per-seme")}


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


def analyze_run(run_dir, tasks, reference, pool_states=None, log=None):
    """Streaming: UNA riga per OGNI task del piano, anche se la traccia manca."""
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
        features_record = read_json(run_dir / "features" / (task + ".json"))
        enriched = dict(plan_task, _task_dir=str(task_dir))
        record = task_metric_record(
            enriched, features_record, trace, reference_flat, reference_median,
            reference.get("background"), reference=reference, flags=flags)
        json_safe.write_json(task_dir / "metrics.json",
                             {key: value for key, value in record.items()
                              if key != "plot"})
        records.append(record)
        if log and index % 25 == 0:
            log("metriche: %d/%d task" % (index, len(tasks)))
    return records, errors
