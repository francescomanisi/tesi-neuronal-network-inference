"""Misura nativa con il rilevatore v4.3: stesso backend MK1, solo gli eventi cambiano.

`BackendV43` eredita da `mk1_backend.Backend` (congelato, non modificato) e sostituisce SOLO il
metodo `events`: detector_v43 al posto di detector_v42, con lo stesso seme globale. Rate ufficiale a
segno, ancoraggio v2, rumore 1e-7, formule MK1 ufficiali e altezza (compare_extract.add_height) sono
gli stessi della misura v4.2 del job 147140/147745. Qui ci sono anche i confronti descrittivi fra
gli eventi v4.2 e v4.3 di una traccia.
"""
from pathlib import Path

import numpy as np

import compare_extract
import detector_v43
import json_safe
import misure_dopo20 as md
import mk1_backend

DETECTOR_LABEL = ("v4.3 esplorativo = v4.2 + pavimento max(1, sqrt(fondo lento)) "
                  "(breve 0.1/min + lunga 0.025/min)")


class BackendV43(mk1_backend.Backend):
    """Backend MK1 congelato con gli eventi di detector_v43."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.provenance = dict(self.provenance)
        self.provenance["detection"] = {"detector": DETECTOR_LABEL, "module": "detector_v43",
                                        "bin_s": detector_v43.CONFIG["short"]["bin_s"],
                                        "seed": mk1_backend.DETECTION_SEED,
                                        "version": detector_v43.CONFIG["version"]}

    def events(self, trains, duration):
        np.random.seed(int(mk1_backend.DETECTION_SEED))
        return detector_v43.detect(trains, float(duration))


def measure_v43(trains, fs, duration, options_path, folder, reference_trace=None, save_rate=False):
    """Estrazione v4.3; se `reference_trace` (rate v4.2) e dato, il rate deve essere identico."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record, trace = BackendV43(options_path).extract(trains, fs, duration)
    if reference_trace is not None:
        if (np.shape(reference_trace["t"]) != np.shape(trace["t"])
                or not np.array_equal(reference_trace["t"], trace["t"])
                or not np.array_equal(reference_trace["rate"], trace["rate"])):
            raise ValueError("Il rate della misura v4.3 non e identico a quello v4.2: confronto interrotto")
        record["same_rate_as_v42"] = True
    detection = record.get("detection") or {}
    if "v42_total" in detection:  # nome della chiave nel backend congelato; qui conta eventi v4.3
        detection["v43_total"] = detection.pop("v42_total")
    record["detector"] = "v4.3"
    record = compare_extract.add_height(record, trace)
    arrays = {"burst_times": np.asarray(trace["burst_times"], float),
              "burst_heights": np.asarray(trace["burst_heights"], float)}
    if save_rate:
        arrays.update(t=trace["t"], rate=trace["rate"])
    np.savez_compressed(folder / ("rate_trace.npz" if save_rate else "events.npz"), **arrays)
    json_safe.write_json(folder / "measurement.json", record)
    return record, trace


def match_events(times_a, times_b, tolerance_s):
    """Accoppiamento uno a uno dal |dt| piu piccolo; restituisce (coppie, solo_a, solo_b) come indici."""
    a = np.asarray(times_a, float)
    b = np.asarray(times_b, float)
    candidates = sorted((abs(float(x) - float(y)), i, j) for i, x in enumerate(a) for j, y in enumerate(b)
                        if abs(float(x) - float(y)) <= tolerance_s + 1e-12)
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    only_a = [i for i in range(len(a)) if i not in used_a]
    only_b = [j for j in range(len(b)) if j not in used_b]
    return sorted(pairs), only_a, only_b


def compare_events(times42, heights42, times43, heights43, tolerance_s, small_fraction):
    """Burst tolti/aggiunti da v4.3 rispetto a v4.2, con le altezze del rate (descrittivo)."""
    t42, h42 = np.asarray(times42, float), np.asarray(heights42, float)
    t43, h43 = np.asarray(times43, float), np.asarray(heights43, float)
    pairs, removed, added = match_events(t42, t43, tolerance_s)
    median42 = float(np.median(h42)) if len(h42) else None
    small = [i for i in removed if median42 is not None and len(h42) == len(t42)
             and h42[i] < small_fraction * median42]
    return {"tolerance_s": float(tolerance_s), "n_v42": int(len(t42)), "n_v43": int(len(t43)),
            "n_both": len(pairs), "n_removed": len(removed), "n_added": len(added),
            "both_times_s": [float(t43[j]) for _, j in pairs],
            "both_heights": [float(h43[j]) for _, j in pairs] if len(h43) == len(t43) else [],
            "removed_times_s": [float(t42[i]) for i in removed],
            "removed_heights": [float(h42[i]) for i in removed] if len(h42) == len(t42) else [],
            "added_times_s": [float(t43[j]) for j in added],
            "added_heights": [float(h43[j]) for j in added] if len(h43) == len(t43) else [],
            "median_height_v42": median42, "small_height_fraction": float(small_fraction),
            "removed_small_height_count": len(small),
            "removed_small_height_fraction": (len(small) / len(removed)) if removed else None}


def detector_summary(record, trace_t, trace_rate, backend, targets, start=md.LATE_S):
    """Statistiche dopo 20 s, valori per-burst e D_late per un rilevatore (stesse definizioni del 147745)."""
    times = list(((record.get("burst") or {}).get("times_s")) or [])
    late = md.late_stats(times, start)
    features = record.get("features") or {}
    per_burst = {"computed": False, "check_ok": False, "reason": "traccia di rate assente"}
    if trace_t is not None and backend is not None:
        try:
            trace = {"t": trace_t, "rate": trace_rate, "burst_times": np.asarray(times, float)}
            per_burst = md.per_burst_values(trace, backend, features, mk1_backend, start)
        except Exception as exc:  # descrittivo: non blocca la misura principale
            per_burst = {"computed": False, "check_ok": False, "reason": type(exc).__name__ + ": " + str(exc)}
    distances = {tid: md.d_late(late["ibi_late"], late["cv_late"], features.get("burst_width_mean"),
                                features.get("burst_offset_time_mean"), target)
                 for tid, target in targets.items()}
    return {"state": record.get("state"), "anchored": (record.get("burst") or {}).get("anchored"),
            "times_s": times, "heights": list(((record.get("burst") or {}).get("heights")) or []),
            "features": features, "late": late, "per_burst": per_burst, "D_late": distances}
