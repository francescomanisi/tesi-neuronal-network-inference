"""Statistiche dopo 20 s, valori per-burst e regola degli esiti (dichiarate prima del lancio).

La misura di base e quella del job 147140 (`compare_extract.measure_both`): tutte
le unita exc native, formato a 25 kHz, v4.2 + ancoraggio v2 e rilevatore
ufficiale AutoMIND. Qui si aggiungono solo calcoli descrittivi sui tempi dei
burst gia ancorati; nessuna soglia del rilevatore viene toccata.
"""
from pathlib import Path

import numpy as np

LATE_S = 20.0
FEATURES_4 = ("burst_interval_mean", "burst_interval_cv", "burst_width_mean",
              "burst_offset_time_mean")


def _finite(value):
    return value is not None and np.isfinite(float(value))


def late_stats(times, start=LATE_S):
    """IBI, CV (ddof=0) e CV2 locale dei burst con picco >= start."""
    t = np.sort(np.asarray(times, dtype=float))
    late = t[t >= float(start)]
    d = np.diff(late)
    out = {"start_s": float(start), "n_total": int(len(t)), "n_late": int(len(late)),
           "ibi_late": None, "cv_late": None, "cv2_late": None,
           "first_late_s": float(late[0]) if len(late) else None}
    if len(d) >= 1:
        out["ibi_late"] = float(d.mean())
    if len(d) >= 2 and d.mean() > 0:
        out["cv_late"] = float(d.std() / d.mean())
        out["cv2_late"] = float(np.mean(2.0 * np.abs(np.diff(d)) / (d[1:] + d[:-1])))
    out["few_late_bursts"] = bool(len(late) < 4)
    return out


def d_late(ibi_late, cv_late, width, offset, target):
    """Somma |log10(sim/reale)| su IBI dopo 20 s, CV dopo 20 s, larghezza, offset."""
    values = [ibi_late, cv_late, width, offset]
    refs = [target["ibi"], target["cv_after20"], target["width"], target["offset"]]
    if any(not _finite(v) or float(v) <= 0 for v in values):
        return None
    return float(sum(abs(np.log10(float(v) / float(r))) for v, r in zip(values, refs)))


def restricted_means(times, widths, offsets, start=LATE_S):
    """Medie dei valori per-burst limitate ai burst con picco >= start."""
    times = np.asarray(times, dtype=float)
    widths = np.asarray(widths, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    keep = times >= float(start)
    return {"n": int(keep.sum()),
            "width_after20": float(widths[keep].mean()) if keep.any() else None,
            "offset_after20": float(offsets[keep].mean()) if keep.any() else None}


def per_burst_values(trace, backend, features, mk1_backend, start=LATE_S):
    """Ricostruisce larghezze/offset per-burst con le stesse formule del backend.

    Usa la traccia v4.2 salvata (rate a segno, tempi ancorati), lo stesso rumore
    di misura e `mk1_backend.burst_from_indices`. Le medie su tutti i burst devono
    riprodurre le statistiche ufficiali (rtol 1e-9); altrimenti le versioni
    ristrette non vengono riportate.
    """
    t = np.asarray(trace["t"], dtype=float)
    rate = np.asarray(trace["rate"], dtype=float)
    times = np.sort(np.asarray(trace["burst_times"], dtype=float))
    result = {"computed": False, "check_ok": False, "n": int(len(times)),
              "width_after20": None, "offset_after20": None, "n_after20": None}
    if len(times) < 1 or len(t) < 2:
        result["reason"] = "nessun burst ancorato"
        return result
    fs = 1.0 / float(t[1] - t[0])
    anchors = np.rint(times * fs).astype(int)
    if not np.allclose(anchors / fs, times, rtol=0, atol=1e-9):
        result["reason"] = "tempi dei burst non sulla griglia del rate"
        return result
    noise = mk1_backend.analysis_noise(len(rate))
    burst = mk1_backend.burst_from_indices(rate, fs, anchors, backend.kwargs, backend.ss, noise)
    widths = np.asarray(burst["burst_widths"], dtype=float)
    ips = np.asarray(burst["burst_width_ips"], dtype=float)
    if ips.ndim != 2 or ips.shape != (len(times), 2):
        result["reason"] = "intervalli di larghezza non disponibili"
        return result
    offsets = ips[:, 1] - np.asarray(burst["burst_times"], dtype=float)
    result.update(computed=True, times_s=[float(x) for x in burst["burst_times"]],
                  widths_s=[float(x) for x in widths], offsets_s=[float(x) for x in offsets],
                  width_all=float(widths.mean()), offset_all=float(offsets.mean()))
    features = features or {}
    checks = []
    for key, value in (("burst_width_mean", result["width_all"]),
                       ("burst_offset_time_mean", result["offset_all"])):
        reference = features.get(key)
        checks.append(_finite(reference) and np.isclose(value, float(reference), rtol=1e-9, atol=1e-12))
    result["check_ok"] = bool(all(checks))
    if result["check_ok"]:
        restricted = restricted_means(burst["burst_times"], widths, offsets, start)
        result.update(width_after20=restricted["width_after20"],
                      offset_after20=restricted["offset_after20"], n_after20=restricted["n"])
    else:
        result["reason"] = "le medie per-burst non riproducono le statistiche ufficiali"
    return result


def outcome_label(cv_values, rule):
    """Etichetta pre-dichiarata dai CV dopo 20 s dei semi nuovi."""
    valid = [float(v) for v in cv_values if _finite(v)]
    if sum(v >= rule["irregular_threshold"] for v in valid) >= rule["min_seeds"]:
        return "irregolare riproducibile"
    if sum(v <= rule["metronome_threshold"] for v in valid) >= rule["min_seeds"]:
        return "metronomo"
    return "dipende dal seme"


def measure_native(trains, fs, duration, template, folder, options_path, targets):
    """Misura del job 147140 + statistiche dopo 20 s. Richiede lo stack HPC."""
    import compare_extract
    import mk1_backend
    folder = Path(folder)
    records = compare_extract.measure_both(trains, fs, duration, template,
                                           folder / "measurements", options_path)
    v42, original = records["v42"], records["originale"]
    times = (v42.get("burst") or {}).get("times_s") or []
    late = late_stats(times)
    with np.load(folder / "measurements" / "v42" / "rate_trace.npz", allow_pickle=False) as z:
        trace = {key: np.asarray(z[key]) for key in z.files}
    try:
        backend = mk1_backend.Backend(options_path)
        per_burst = per_burst_values(trace, backend, v42.get("features"), mk1_backend)
    except Exception as exc:  # descrittivo: non blocca la misura principale
        per_burst = {"computed": False, "check_ok": False,
                     "reason": type(exc).__name__ + ": " + str(exc)}
    features = v42.get("features") or {}
    distances = {tid: d_late(late["ibi_late"], late["cv_late"], features.get("burst_width_mean"),
                             features.get("burst_offset_time_mean"), target)
                 for tid, target in targets.items()}
    return {"measurements": records, "late": late, "per_burst": per_burst,
            "D_late": distances, "unit_count": len(trains), "spike_fs_hz": float(fs),
            "duration_s": float(duration),
            "measurement_path": "compare_extract.measure_both (job 147140), unita exc native"}


def state_from(records):
    """Stato del task dalla misura v4.2 (come nel job 147140, senza nuove soglie)."""
    v42 = records["v42"]
    if int(v42.get("detected") or 0) == 0:
        return "no_bursts_legitimate"
    state = v42.get("state")
    return "analyzed" if state == "measured" else state
