#!/usr/bin/env python3
"""Specifiche delle figure: SOLO dati, nessuna libreria grafica.

Separare la specifica dal disegno serve a due cose concrete:

- i contenuti (quali tracce, quali pannelli, quali finestre, quali etichette)
  sono verificabili con test che non richiedono matplotlib;
- la stessa specifica puo essere resa dal backend matplotlib sull'HPC e, quando
  matplotlib non e disponibile, da un rasterizzatore minimo per la sola QA
  locale delle figure (dichiarato nel report, mai spacciato per il rendering
  finale).

Regola non negoziabile: ogni circuito e ogni seme con dati produce la propria
figura. Nessuna figura "del migliore".
"""
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import trace_utils

REFERENCE_COLOR = "#111111"
ARM_COLORS = {"controllo_ufficiale": "#1f6feb", "nsf6_ricostruito": "#c0392b"}
ARM_LABELS = {"controllo_ufficiale": "Controllo ufficiale (5065886)",
              "nsf6_ricostruito": "NSF6 ricostruito"}


def _list(values):
    return [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def reference_artifacts(target_dir):
    target_dir = Path(target_dir)
    with np.load(target_dir / "reference_trace.npz") as archive:
        artifacts = {key: archive[key] for key in archive.files}
    profiles = {}
    path = target_dir / "quality_profiles.npz"
    if path.is_file():
        with np.load(path) as archive:
            profiles = {key: archive[key] for key in archive.files}
    summary = read_json(target_dir / "quality_summary.json", {}) or {}
    artifacts.update({"profiles": profiles,
                      "quality_state": (summary.get("summary") or {}).get("state"),
                      "quality_summary": summary.get("summary") or {},
                      "target": read_json(target_dir / "target.json", {}) or {}})
    return artifacts


def candidate_artifacts(folder):
    folder = Path(folder)
    artifacts = {"status": read_json(folder / "status.json", {}) or {},
                 "analysis": read_json(folder / "analysis.json", {}) or {}}
    trace_path = folder / "rate_trace.npz"
    if trace_path.is_file():
        with np.load(trace_path) as archive:
            artifacts.update({key: archive[key] for key in archive.files})
    profiles = {}
    profile_path = folder / "quality_profiles.npz"
    if profile_path.is_file():
        with np.load(profile_path) as archive:
            profiles = {key: archive[key] for key in archive.files}
    artifacts["profiles"] = profiles
    return artifacts


def _trace_panel(identifier, title, t, rate, note):
    t, rate = trace_utils.downsample_for_plot(t, rate)
    return {"type": "lines", "id": identifier, "title": title, "xlabel": "Tempo (s)",
            "ylabel": "Rate (unita native, non calibrate)",
            "x": _list(t), "series": [{"label": title, "y": _list(rate),
                                       "color": REFERENCE_COLOR, "lw": 0.8}],
            "bands": [], "note": note}


def _zoom_panel(reference, candidate, arm_label):
    ref_peak = trace_utils.rank_peak(reference.get("burst_times", []),
                                     reference.get("burst_heights", []))
    cand_peak = trace_utils.rank_peak(candidate.get("burst_times", []),
                                      candidate.get("burst_heights", []))
    series, notes = [], []
    ref_rel, ref_window = trace_utils.window_around(
        reference.get("t", []), reference.get("rate", []), ref_peak)
    if ref_window is not None:
        series.append({"label": "Riferimento", "y": _list(ref_window),
                       "color": REFERENCE_COLOR, "lw": 1.0})
    else:
        notes.append("finestra del riferimento non disponibile")
    cand_rel, cand_window = trace_utils.window_around(
        candidate.get("t", []), candidate.get("rate", []), cand_peak)
    if cand_window is not None:
        series.append({"label": arm_label, "y": _list(cand_window),
                       "color": ARM_COLORS.get(arm_label, ARM_COLORS["nsf6_ricostruito"]),
                       "lw": 1.0})
    else:
        notes.append("finestra della simulazione non disponibile (nessun burst rilevato)")
    x = _list(ref_rel if ref_rel is not None else
              (cand_rel if cand_rel is not None else trace_utils.zoom_grid()))
    notes.append("picchi scelti per rango (altezza mediana), mai per somiglianza")
    notes.append("scale native: le ampiezze non sono calibrate")
    return {"type": "lines", "id": "burst_zoom", "title": "Zoom di burst (unita native)",
            "xlabel": "Tempo dal picco (s)", "ylabel": "Rate (unita native)",
            "x": x, "series": series, "bands": [], "note": "; ".join(notes)}


def _profile_panel(reference, candidate, arm_label):
    series, bands, notes = [], [], []
    ref_band = trace_utils.profile_band(reference.get("profiles", {}))
    if ref_band is not None:
        series.append({"label": "Riferimento", "y": _list(ref_band[1]),
                       "color": REFERENCE_COLOR, "lw": 1.6})
        bands.append({"label": "Riferimento q25-q75", "q25": _list(ref_band[0]),
                      "q75": _list(ref_band[2]), "color": REFERENCE_COLOR})
    else:
        notes.append("profilo normalizzato del riferimento non disponibile")
    cand_band = trace_utils.profile_band(candidate.get("profiles", {}))
    if cand_band is not None:
        series.append({"label": arm_label, "y": _list(cand_band[1]),
                       "color": ARM_COLORS.get(arm_label, ARM_COLORS["nsf6_ricostruito"]),
                       "lw": 1.6})
        bands.append({"label": arm_label + " q25-q75", "q25": _list(cand_band[0]),
                      "q75": _list(cand_band[2]),
                      "color": ARM_COLORS.get(arm_label,
                                              ARM_COLORS["nsf6_ricostruito"])})
    else:
        state = (candidate.get("analysis", {}).get("quality") or {}).get("state",
                                                                        "non confrontabile")
        notes.append("profilo normalizzato non disponibile: " + str(state))
    return {"type": "lines", "id": "burst_profile",
            "title": "Profilo di burst normalizzato e allineato al picco",
            "xlabel": "Tempo dal picco (s)",
            "ylabel": "(rate - baseline) / ampiezza del picco",
            "x": _list(trace_utils.zoom_grid()), "series": series, "bands": bands,
            "note": "; ".join(notes)}


def candidate_spec(record, reference, candidate):
    """Figura per UN circuito e UN seme: tracce complete separate + zoom + profilo."""
    arm = record["arm"]
    arm_label = ARM_LABELS.get(arm, arm)
    key = record["task"]
    quality = (candidate.get("analysis", {}).get("quality") or {})
    comparison = quality.get("comparison") or {}
    features = (candidate.get("analysis", {}).get("features") or {})
    lines = ["circuito %03d | replica %d | seme simulazione %d" %
             (record["circuit"], record["replicate"], record["seed"]),
             "stato: " + str(candidate.get("status", {}).get("state", "?"))]
    if features:
        lines.append("feature: " + ", ".join(
            "%s=%.4g" % (name, features[name]) for name in fc.FEATURES_6
            if name in features))
    if comparison:
        lines.append("confronto morfologico: " + str(comparison.get("state")) +
                     (" (RMSE profilo %.4g)" % comparison["normalized_profile_rmse"]
                      if comparison.get("normalized_profile_rmse") is not None else ""))
    if record.get("worst_screening_error") is not None:
        lines.append("errore di screening peggiore: %.4g" %
                     record["worst_screening_error"])
    panels = []
    ref_t, ref_rate = reference.get("t"), reference.get("rate")
    if ref_t is not None:
        panels.append(_trace_panel(
            "reference_trace", "Riferimento Demo 2, primi 200.1 s (scala propria)",
            ref_t, ref_rate, "asse y proprio del riferimento"))
    if candidate.get("t") is not None:
        panels.append(_trace_panel(
            "simulation_trace", arm_label + ": simulazione (scala propria)",
            candidate["t"], candidate["rate"],
            "asse y proprio della simulazione"))
    panels.append(_zoom_panel(reference, candidate, arm))
    panels.append(_profile_panel(reference, candidate, arm))
    return {"kind": "candidate", "key": key, "arm": arm,
            "title": arm_label + " | " + key.replace("_", " "),
            "subtitle": " | ".join(lines), "panels": panels,
            "notes": ["Ampiezze native: il riferimento e la simulazione non sono "
                      "calibrati fra loro.",
                      "I burst spontanei non devono coincidere nel tempo con il "
                      "riferimento: si confrontano distribuzione e forma."]}


def gallery_spec(records, reference, arm):
    cells = []
    ref_band = trace_utils.profile_band(reference.get("profiles", {}))
    for record in records:
        candidate = record["candidate"]
        band = trace_utils.profile_band(candidate.get("profiles", {}))
        series = []
        if ref_band is not None:
            series.append({"label": "Riferimento", "y": _list(ref_band[1]),
                           "color": REFERENCE_COLOR, "lw": 1.0})
        if band is not None:
            series.append({"label": ARM_LABELS.get(arm, arm), "y": _list(band[1]),
                           "color": ARM_COLORS.get(arm, "#c0392b"), "lw": 1.0})
        state = candidate.get("status", {}).get("state", "?")
        cells.append({"title": "c%03d s%d %s" % (record["circuit"], record["replicate"],
                                                 state if band is None else "ok"),
                      "x": _list(trace_utils.zoom_grid()), "series": series})
    return {"kind": "grid", "key": "galleria_" + arm,
            "title": ARM_LABELS.get(arm, arm) + ": tutti i circuiti e i semi",
            "xlabel": "Tempo dal picco (s)",
            "ylabel": "(rate - baseline) / ampiezza",
            "columns": 6, "cells": cells,
            "notes": ["Nero = riferimento. Nessuna selezione dei circuiti migliori."]}


def compare_spec(records, reference):
    panels = []
    ref_band = trace_utils.profile_band(reference.get("profiles", {}))
    for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
        curves = [trace_utils.profile_band(record["candidate"].get("profiles", {}))[1]
                  for record in records
                  if record["arm"] == arm and
                  trace_utils.profile_band(record["candidate"].get("profiles", {}))
                  is not None]
        series, bands = [], []
        if ref_band is not None:
            series.append({"label": "Riferimento", "y": _list(ref_band[1]),
                           "color": REFERENCE_COLOR, "lw": 1.8})
        if curves:
            array = np.vstack(curves)
            series.append({"label": ARM_LABELS[arm] + " mediana (%d)" % len(curves),
                           "y": _list(np.median(array, axis=0)),
                           "color": ARM_COLORS[arm], "lw": 1.8})
            bands.append({"label": "q25-q75", "q25": _list(np.percentile(array, 25, axis=0)),
                          "q75": _list(np.percentile(array, 75, axis=0)),
                          "color": ARM_COLORS[arm]})
        panels.append({"type": "lines", "id": arm,
                       "title": ARM_LABELS[arm] + ": %d profili confrontabili" % len(curves),
                       "xlabel": "Tempo dal picco (s)",
                       "ylabel": "(rate - baseline) / ampiezza",
                       "x": _list(trace_utils.zoom_grid()), "series": series, "bands": bands,
                       "note": "mediana e quartili descrittivi, non intervalli di confidenza"})
    return {"kind": "lines_multi", "key": "confronto_profili",
            "title": "Profilo di burst normalizzato: riferimento contro i due rami",
            "panels": panels, "notes": ["Nessuna soglia di successo: confronto descrittivo."]}


def features_spec(records, reference):
    target = (reference.get("target") or {}).get("target", {})
    panels = []
    for name in fc.FEATURES_6:
        series = []
        for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
            values = [record["candidate"].get("analysis", {}).get("features", {}).get(name)
                      for record in records if record["arm"] == arm]
            values = [float(value) for value in values if value is not None]
            series.append({"label": ARM_LABELS[arm], "color": ARM_COLORS[arm],
                           "x": list(range(len(values))), "y": values})
        panels.append({"type": "scatter", "id": name, "title": name,
                       "xlabel": "circuito x seme (ordine di piano)",
                       "ylabel": "valore", "series": series,
                       "hlines": [{"y": float(target[name]), "label": "Riferimento"}]
                       if name in target else []})
    return {"kind": "panels", "key": "sei_caratteristiche", "panels": panels,
            "grid": [2, 3], "title": "Le 4 feature temporali e le 2 morfologiche",
            "notes": ["Linea nera = valore del riferimento armonizzato."]}


METRIC_KEYS = ("normalized_profile_rmse", "late_area_fraction_difference",
               "occupancy80_first_second_difference",
               "time_above50_postpeak_s_difference", "width_50_s_difference")


def metrics_spec(records):
    panels = []
    for key in METRIC_KEYS:
        series = []
        for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
            values = []
            for record in records:
                if record["arm"] != arm:
                    continue
                comparison = ((record["candidate"].get("analysis", {}).get("quality") or
                               {}).get("comparison") or {})
                value = comparison.get(key)
                if value is not None:
                    values.append(float(value))
            series.append({"label": ARM_LABELS[arm], "color": ARM_COLORS[arm],
                           "x": list(range(len(values))), "y": values})
        panels.append({"type": "scatter", "id": key, "title": key.replace("_", " "),
                       "xlabel": "candidato confrontabile", "ylabel": "differenza",
                       "series": series, "hlines": [{"y": 0.0, "label": "nessuna differenza"}]})
    return {"kind": "panels", "key": "metriche_morfologiche", "panels": panels,
            "grid": [1, 5], "title": "Metriche di forma (solo candidati confrontabili)",
            "notes": ["Differenze descrittive: piu vicine a zero = piu simili al "
                      "riferimento, senza soglia di successo."]}


def states_spec(records, plan):
    states = sorted({record["state"] for record in records})
    panels = []
    for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
        group = [record for record in records if record["arm"] == arm]
        panels.append({"type": "bars", "id": arm, "title": ARM_LABELS[arm],
                       "xlabel": "stato", "ylabel": "numero di simulazioni",
                       "labels": states,
                       "values": [sum(1 for record in group if record["state"] == state)
                                  for state in states],
                       "note": "denominatore %d (nessuna esclusione silenziosa)" %
                               max(1, sum(1 for item in plan if item["arm"] == arm))})
    return {"kind": "panels", "key": "stati", "panels": panels, "grid": [1, 2],
            "title": "Stati delle 120 simulazioni", "notes": ["I fallimenti contano."]}
