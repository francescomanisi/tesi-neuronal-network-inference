#!/usr/bin/env python3
"""Stabilita' a livello di evento con `quality_core.analyze` NON modificato.

Pipeline (identica a quella del Job 1, stessa funzione):

1. `quality_core.analyze` sulle epoche accettate dal QC morfologico;
2. i profili normalizzati delle epoche accettate sono RICALCOLATI con la stessa
   funzione (`quality_core.epoch_metrics`), con i valori positivi e negativi
   conservati: nessun clipping degli artefatti negativi;
3. il rilevatore di riverberazione CONGELATO del Job 1
   (`shape_features.find_reverberations`) e' applicato a OGNI epoca accettata e
   al profilo mediano ricalcolato;
4. aggregati (conteggi, tempi, spaziature, RMSE per evento, variabilita' di area
   tardiva e decadimento) con il numero di supporto n esplicito.

Con meno di `min_accepted_epochs` epoche accettate lo stato e'
`qc_insufficient_epochs` e nessun aggregato viene inventato. Un profilo salvato
in precedenza non viene usato come valore: la mediana e' sempre quella
ricalcolata (corregge il disallineamento vecchio salvato/calcolato).
"""
import numpy as np

import audit_contract as ac
import legacy_core as old
import quality_core
import shape_features as sf
import trace_utils


class EventStabilityError(ValueError):
    """Epoche non utilizzabili per l'audit a livello di evento."""


def _stats(values):
    """mediana/IQR/min/max con n esplicito (n = supporto, mai zero inventato)."""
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
    return {"n_epochs": len(counts), "n_with_0": sum(1 for c in counts if c == 0),
            "n_with_1": sum(1 for c in counts if c == 1),
            "n_with_2": sum(1 for c in counts if c == 2),
            "n_with_3plus": sum(1 for c in counts if c >= 3),
            "total_peaks": int(sum(counts))}


def event_audit(t, rate, burst_times, burst_heights, label,
                reference_median=None, reference_label="riferimento"):
    """(summary JSON-safe, detail con array NumPy) per una traccia."""
    summary = {"label": label, "state": "ok", "reasons": [],
               "pipeline": ac.EVENT["pipeline"],
               "min_accepted_epochs": ac.EVENT["min_accepted_epochs"],
               "reference_label": reference_label if reference_median is not None
               else None}
    detail = {"grid": None, "norms": [], "epoch_peak_times": [],
              "per_event_reverb": [], "median_norm": None, "q25": None, "q75": None,
              "reference_median": (np.asarray(reference_median, dtype=float)
                                   if reference_median is not None else None)}
    rates = {"t_ds": np.asarray(t, dtype=float),
             "avgpop_rate": np.asarray(rate, dtype=float)}
    bursts = {"burst_times": np.asarray(burst_times, dtype=float),
              "burst_heights": np.asarray(burst_heights, dtype=float)}
    try:
        qc_summary, rows, profiles, epochs, accepted = quality_core.analyze(
            rates, bursts, label)
    except Exception as exc:
        summary["state"] = "quality_analysis_failed"
        summary["reasons"].append(type(exc).__name__ + ": " + str(exc))
        return summary, detail
    accepted_rows = [row for row in rows if row.get("qc_accepted")]
    summary["qc_state"] = qc_summary.get("state")
    summary["peaks_common_window"] = qc_summary.get("peaks_common_window")
    summary["qc_accepted_epochs"] = int(qc_summary.get("qc_accepted_epochs") or 0)
    summary["qc_rejected_epochs"] = int(qc_summary.get("qc_rejected_epochs") or 0)
    summary["qc_reasons"] = qc_summary.get("reasons") or {}
    grid = trace_utils.profile_grid()
    detail["grid"] = grid
    norms, peak_times, per_event = [], [], []
    for index, row in enumerate(accepted_rows):
        epoch_index = row.get("saved_epoch_index")
        if epoch_index is None or not (0 <= int(epoch_index) < len(epochs)):
            continue
        epoch = np.asarray(epochs[int(epoch_index)], dtype=float)
        try:
            metrics, norm = quality_core.epoch_metrics(epoch)
        except Exception as exc:
            summary["state"] = "epoch_recompute_failed"
            summary["reasons"].append(type(exc).__name__ + ": " + str(exc))
            continue
        if norm is None or np.asarray(norm).shape != grid.shape:
            continue
        norm = np.asarray(norm, dtype=float)
        norms.append(norm)
        peak_times.append(float(row.get("peak_time_s")))
        reverb = sf.find_reverberations(grid, norm)
        per_event.append({"peak_time_s": float(row.get("peak_time_s")),
                          "reverb": reverb,
                          "late_area_fraction": metrics.get("late_area_fraction"),
                          "decay_90_10_s": metrics.get("decay_90_10_s"),
                          "width_50_s": metrics.get("width_50_s")})
    n_events = len(norms)
    summary["n_epochs_with_recomputed_profile"] = n_events
    summary["n_epochs_recomputed_failed"] = (len(accepted_rows) - n_events)
    if n_events == 0:
        summary["state"] = "qc_insufficient_epochs"
        summary["reasons"].append("nessuna epoca accettata con profilo ricalcolabile")
        summary["aggregate"] = None
        return summary, detail
    stack = np.vstack(norms)
    median = np.median(stack, axis=0)
    detail.update({"norms": norms, "epoch_peak_times": peak_times,
                   "per_event_reverb": per_event, "median_norm": median,
                   "q25": np.percentile(stack, 25, axis=0),
                   "q75": np.percentile(stack, 75, axis=0)})
    median_reverb = sf.find_reverberations(grid, median)
    counts = [int(item["reverb"]["count"]) for item in per_event]
    positions = [position for item in per_event
                 for position in item["reverb"]["positions_s"]]
    spacings = [spacing for item in per_event
                for spacing in item["reverb"]["spacings_s"]]
    rmse = None
    if reference_median is not None:
        reference_median = np.asarray(reference_median, dtype=float).reshape(-1)
        if reference_median.shape == grid.shape:
            rmse = [float(np.sqrt(np.mean((curve - reference_median) ** 2)))
                    for curve in norms]
    aggregate = {
        "median_profile_reverb": median_reverb,
        "counts": _count_histogram(counts),
        "count_values": counts,
        "positions_stats_s": _stats(positions),
        "spacings_stats_s": _stats(spacings),
        "event_rmse_vs_reference": _stats(rmse) if rmse is not None else {
            "n": 0, "median": None, "q25": None, "q75": None, "min": None,
            "max": None},
        "late_area_fraction": _stats([item["late_area_fraction"]
                                      for item in per_event]),
        "decay_90_10_s": _stats([item["decay_90_10_s"] for item in per_event]),
        "width_50_s": _stats([item["width_50_s"] for item in per_event]),
        "negative_values_preserved": bool((stack < 0).any()),
        "min_profile_value": float(stack.min()),
    }
    summary["aggregate"] = aggregate
    if n_events < ac.EVENT["min_accepted_epochs"]:
        summary["state"] = "qc_insufficient_epochs"
        summary["reasons"].append(
            "%d epoche accettate < %d richieste: aggregato non comparabile"
            % (n_events, ac.EVENT["min_accepted_epochs"]))
    return summary, detail


def audit_task_events(task_dir, label, reference_median=None,
                      reference_label="riferimento"):
    """Audit per evento di un task a partire dalla traccia salvata."""
    from pathlib import Path
    import trace_audit
    try:
        t, rate, peaks, heights = trace_audit.load_rate_trace(Path(task_dir))
    except trace_audit.TraceAuditError as exc:
        return ({"label": label, "state": "missing_or_corrupt_trace",
                 "reasons": [str(exc)], "aggregate": None}, None)
    return event_audit(t, rate, peaks, heights, label,
                       reference_median=reference_median,
                       reference_label=reference_label)
