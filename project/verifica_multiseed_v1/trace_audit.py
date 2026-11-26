#!/usr/bin/env python3
"""Audit del background delle tracce di rate, con la STESSA funzione per
riferimento e candidati.

Definizioni congelate in `AUDIT_CONTRACT.json` (sezione `background`):

- finestra comune 5.1-200.0 s;
- pavimento q10, picco q99, escursione q99-q10 (deve essere finito e > 0);
- frazione di servizio sopra pavimento + 0.2 * escursione;
- maschera fuori-burst = unione delle finestre [-1, +3] s dei picchi rilevati che
  cadono interamente dentro l'intervallo di analisi;
- durata mascherata, durata di gap, copertura, mediana/q90 del gap divisi per il
  picco (e per l'escursione), frazione del gap sotto pavimento + 0.1 * escursione;
- gap < 5 s od escursione non valida: metriche di gap `null` + motivo, mai zero.

Le maschere dipendono dal rilevatore di picchi del Job 1 e i rapporti non
calibrano le ampiezze native MEA/modello: sono misure descrittive complementari,
senza soglia biologica post-hoc.
"""
from pathlib import Path

import numpy as np

import audit_contract as ac
import trace_utils


class TraceAuditError(ValueError):
    """Traccia non utilizzabile per l'audit del background."""


def _quantile(values, q):
    values = np.asarray(values, dtype=float)
    return float(np.percentile(values, 100.0 * q)) if values.size else None


def load_rate_trace(folder, filename="rate_trace.npz"):
    """(t, rate, burst_times, burst_heights) da un .npz di traccia salvato."""
    path = Path(folder) / filename
    if not path.is_file():
        raise TraceAuditError(str(filename) + " assente in " + str(folder))
    try:
        with np.load(path) as archive:
            if "t" not in archive.files or "rate" not in archive.files:
                raise TraceAuditError(str(filename) + " senza t/rate")
            t = np.asarray(archive["t"], dtype=float)
            rate = np.asarray(archive["rate"], dtype=float)
            peaks = (np.asarray(archive["burst_times"], dtype=float)
                     if "burst_times" in archive.files
                     else np.zeros(0, dtype=float))
            heights = (np.asarray(archive["burst_heights"], dtype=float)
                       if "burst_heights" in archive.files
                       else np.zeros(0, dtype=float))
    except (OSError, ValueError) as exc:
        raise TraceAuditError(str(filename) + " illeggibile: " + str(exc))
    return t, rate, peaks, heights


def reference_trace(reference_run, filename="reference_trace.npz"):
    """Traccia del riferimento (`target/` del run di ricostruzione)."""
    run = Path(reference_run)
    for candidate in (run / "target" / filename, run / filename):
        if candidate.is_file():
            return load_rate_trace(candidate.parent, candidate.name)
    raise TraceAuditError("traccia del riferimento assente in " + str(run))


def _mask_union(t, peaks):
    """Maschera fuori-burst: True fuori dall'unione delle finestre [-1,+3] s."""
    window = ac.BACKGROUND["burst_mask_window_s"]
    pre, post = float(window[0]), float(window[1])
    excluded = np.zeros(t.shape, dtype=bool)
    used, skipped = [], []
    for peak in np.asarray(peaks, dtype=float):
        if not np.isfinite(peak):
            skipped.append(float(peak))
            continue
        low, high = peak + pre, peak + post
        if low < t[0] or high > t[-1]:
            # Epoca incompleta: non escludibile in modo pulito, resta registrata.
            skipped.append(float(peak))
            continue
        excluded |= (t >= low) & (t <= high)
        used.append(float(peak))
    return ~excluded, used, skipped


def background_metrics(t, rate, burst_times, label=None, validate=True):
    """Metriche di background di UNA traccia (funzione unica per i due rami)."""
    window = [float(value) for value in ac.BACKGROUND["window_s"]]
    result = {
        "label": label,
        "state": "ok",
        "reasons": [],
        "window_s": window,
        "floor_quantile": ac.BACKGROUND["floor_quantile"],
        "peak_quantile": ac.BACKGROUND["peak_quantile"],
    }
    try:
        t = np.asarray(t, dtype=float).reshape(-1)
        rate = np.asarray(rate, dtype=float).reshape(-1)
        if validate:
            t, rate = trace_utils.validate_trace(t, rate)
    except (trace_utils.TraceError, ValueError) as exc:
        result["state"] = "invalid_trace"
        result["reasons"].append(type(exc).__name__ + ": " + str(exc))
        return {**result, "t": None, "rate": None, "gap_mask": None}
    select = (t >= window[0]) & (t <= window[1])
    values = rate[select]
    result["n_samples_window"] = int(values.size)
    if values.size < 2:
        result["state"] = "invalid_trace"
        result["reasons"].append("meno di 2 campioni nella finestra comune")
        return {**result, "t": t, "rate": rate, "gap_mask": None}
    floor = _quantile(values, ac.BACKGROUND["floor_quantile"])
    peak = _quantile(values, ac.BACKGROUND["peak_quantile"])
    excursion = peak - floor
    result.update({"floor": floor, "peak": peak, "excursion": excursion})
    if not (np.isfinite(floor) and np.isfinite(peak) and np.isfinite(excursion)) \
            or excursion <= 0:
        result["state"] = "invalid_excursion"
        result["reasons"].append(
            "escursione q99-q10 non finita o non positiva: " + str(excursion))
    else:
        duty_threshold = floor + ac.BACKGROUND["duty_ratio"] * excursion
        result["duty_threshold"] = float(duty_threshold)
        result["duty_fraction"] = float(np.mean(values > duty_threshold))
    dt = float(np.mean(np.diff(t)))
    gap_mask, used, skipped = _mask_union(t[select], burst_times)
    t_window = t[select]
    result["n_peaks_used_in_mask"] = len(used)
    result["n_peaks_skipped_partial_epoch"] = len(skipped)
    result["masked_duration_s"] = float(np.sum(~gap_mask) * dt)
    result["gap_duration_s"] = float(np.sum(gap_mask) * dt)
    result["window_duration_s"] = float(values.size * dt)
    result["gap_coverage"] = (result["gap_duration_s"] / result["window_duration_s"]
                              if result["window_duration_s"] > 0 else None)
    gap_values = values[gap_mask]
    result["n_samples_gap"] = int(gap_values.size)
    low_threshold = None
    if np.isfinite(floor) and np.isfinite(excursion) and excursion > 0:
        low_threshold = floor + ac.BACKGROUND["gap_ratio_low"] * excursion
        result["gap_low_threshold"] = float(low_threshold)
    if result["state"] != "ok":
        result["gap_metrics_state"] = "invalid_excursion"
    elif result["gap_duration_s"] < ac.BACKGROUND["min_gap_s"]:
        result["gap_metrics_state"] = "insufficient_gap"
        result["reasons"].append(
            "gap di %.6g s < %g s: metriche di gap non calcolate"
            % (result["gap_duration_s"], ac.BACKGROUND["min_gap_s"]))
    else:
        result["gap_metrics_state"] = "ok"
    if result["gap_metrics_state"] == "ok":
        gap_median = float(np.median(gap_values))
        gap_q90 = float(np.percentile(gap_values, 90))
        result.update({
            "gap_median": gap_median, "gap_q90": gap_q90,
            "gap_median_over_peak": (gap_median / peak if peak > 0 else None),
            "gap_q90_over_peak": (gap_q90 / peak if peak > 0 else None),
            "gap_median_over_excursion": gap_median / excursion,
            "gap_q90_over_excursion": gap_q90 / excursion,
            "gap_fraction_below_low_threshold": float(np.mean(
                gap_values < low_threshold)),
        })
    else:
        result.update({"gap_median": None, "gap_q90": None,
                       "gap_median_over_peak": None, "gap_q90_over_peak": None,
                       "gap_median_over_excursion": None,
                       "gap_q90_over_excursion": None,
                       "gap_fraction_below_low_threshold": None})
    result["gap_metrics_reason"] = (
        None if result["gap_metrics_state"] == "ok"
        else "metriche di gap null: " + result["gap_metrics_state"])
    masked_rate = np.where(gap_mask, values, np.nan)
    return {**result, "t": t, "rate": rate, "gap_mask": gap_mask,
            "window_t": t_window, "window_rate": values,
            "masked_rate": masked_rate,
            "gap_t": t_window[gap_mask], "gap_rate": gap_values}


def audit_task_trace(task_dir, label=None):
    """Metriche di background del task a partire dalla sua cartella salvata."""
    task_dir = Path(task_dir)
    try:
        t, rate, peaks, _heights = load_rate_trace(task_dir)
    except TraceAuditError as exc:
        return {"label": label, "state": "missing_or_corrupt_trace",
                "reasons": [str(exc)], "t": None, "rate": None, "gap_mask": None}
    return background_metrics(t, rate, peaks, label=label)


BACKGROUND_COMPONENTS = ("duty_fraction", "gap_median_over_peak",
                         "gap_fraction_below_low_threshold", "gap_coverage")

# Chiavi che contengono array NumPy e non vanno scritte nel JSON per task.
ARRAY_KEYS = ("t", "rate", "gap_mask", "window_t", "window_rate", "gap_t",
              "gap_rate", "masked_rate")


def json_view(metrics):
    """Vista JSON-safe delle metriche (gli array restano in memoria per le figure)."""
    if metrics is None:
        return None
    return {key: value for key, value in metrics.items() if key not in ARRAY_KEYS}


def discrepancy(candidate, reference):
    """Discrepanza descrittiva candidato-riferimento (vettore + massimo assoluto).

    Il massimo assoluto e' usato SOLO come colore/asse separato nelle figure: non
    e' una soglia di successo e non entra in nessun flag.
    """
    out = {"components": {}, "max_abs_difference": None,
           "state": "computed", "note": (
               "differenze assolute su metriche descrittive di background; il "
               "massimo non e' un criterio di successo ne' una probabilita'")}
    differences = []
    for key in BACKGROUND_COMPONENTS:
        left = (candidate or {}).get(key)
        right = (reference or {}).get(key)
        if left is None or right is None or not np.isfinite([left, right]).all():
            out["components"][key] = None
            continue
        difference = float(abs(float(left) - float(right)))
        out["components"][key] = difference
        differences.append(difference)
    if not differences:
        out["state"] = "incomplete"
        return out
    out["max_abs_difference"] = float(max(differences))
    return out
