#!/usr/bin/env python3
"""Specifiche delle figure: SOLO dati, nessuna libreria grafica.

Separare la specifica dal disegno serve a due cose concrete:

- i contenuti (quali tracce, quali pannelli, quali finestre, quali etichette)
  sono verificabili con test che non richiedono matplotlib;
- la stessa specifica puo essere resa dal backend matplotlib sull'HPC e, quando
  matplotlib non e disponibile, da un rasterizzatore minimo per la sola QA
  locale delle figure (dichiarato nel report, mai spacciato per il rendering
  finale).

Regola non negoziabile: ogni circuito e ogni seme ha la propria figura, anche
quando i dati mancano (in quel caso i pannelli dicono PERCHE mancano). Nessuna
figura "del migliore".

Correzioni di `nsf_recupero_v1` (dettagli in MODIFICHE.md):

- i profili normalizzati sono disegnati sulla LORO griglia (`profile_grid()`,
  -1..+3 s, 4001 campioni = `legacy_core.GRID`): in v1 l'asse era -1..+1 s
  (2001 campioni) e il renderer scartava tutte le curve -> pannelli vuoti;
- lo zoom nativo copre la stessa finestra dell'epoca (-1..+3 s), con
  riferimento e simulazione su pannelli separati (scale native diverse);
- feature e metriche di forma sono posizionate per (circuito, seme) nel piano:
  la stessa x indica lo stesso circuito e lo stesso seme nei due rami, e i
  valori mancanti restano buchi visibili (in v1 i punti erano compattati e
  uniti da linee, per cui la stessa x indicava circuiti diversi);
- nuova figura di valutazione congiunta tempi + forma (descrittiva, nessuna
  soglia di successo).
"""
import json
import textwrap
from pathlib import Path

import numpy as np

import feature_contract as fc
import trace_utils

REFERENCE_COLOR = "#111111"
ARM_COLORS = {"controllo_ufficiale": "#1f6feb", "nsf6_ricostruito": "#c0392b"}
ARM_LABELS = {"controllo_ufficiale": "Controllo ufficiale (5065886)",
              "nsf6_ricostruito": "NSF6 ricostruito"}
ARMS = ("controllo_ufficiale", "nsf6_ricostruito")
LOG_FEATURES = tuple(name for name in fc.FEATURES_6
                     if fc.TRANSFORMS[name]["kind"] == "log10")

METRIC_KEYS = ("normalized_profile_rmse", "late_area_fraction_difference",
               "occupancy80_first_second_difference",
               "time_above50_postpeak_s_difference", "width_50_s_difference")
METRIC_LABELS = {
    "normalized_profile_rmse": "RMSE del profilo normalizzato",
    "late_area_fraction_difference": "frazione di area tardiva (1-3 s)",
    "occupancy80_first_second_difference": "occupazione >=80% nel primo secondo",
    "time_above50_postpeak_s_difference": "tempo sopra il 50% dopo il picco (s)",
    "width_50_s_difference": "larghezza a meta altezza (s)",
}


def _list(values):
    return [float(value) if np.isfinite(value) else None
            for value in np.asarray(values, dtype=float).reshape(-1)]


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _load_npz(path):
    path = Path(path)
    if not path.is_file():
        return {}
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def reference_artifacts(target_dir):
    target_dir = Path(target_dir)
    artifacts = _load_npz(target_dir / "reference_trace.npz")
    summary = read_json(target_dir / "quality_summary.json", {}) or {}
    artifacts.update({"profiles": _load_npz(target_dir / "quality_profiles.npz"),
                      "quality_state": (summary.get("summary") or {}).get("state"),
                      "quality_summary": summary.get("summary") or {},
                      "target": read_json(target_dir / "target.json", {}) or {}})
    return artifacts


def candidate_artifacts(folder, fallback_folder=None):
    """Artefatti di un candidato; `fallback_folder` = cartella originale del run.

    Il recupero scrive in una cartella nuova: per ogni file si usa la copia
    recuperata se esiste, altrimenti quella originale. La provenienza di ogni
    file e registrata in `sources`.
    """
    folders = [Path(folder)] + ([Path(fallback_folder)] if fallback_folder else [])

    def pick(name):
        for item in folders:
            if (item / name).is_file():
                return item / name
        return None

    sources = {}
    artifacts = {}
    for name, key in (("status.json", "status"), ("analysis.json", "analysis")):
        path = pick(name)
        sources[name] = str(path) if path else None
        artifacts[key] = (read_json(path, {}) or {}) if path else {}
    path = pick("rate_trace.npz")
    sources["rate_trace.npz"] = str(path) if path else None
    if path:
        artifacts.update(_load_npz(path))
    path = pick("quality_profiles.npz")
    sources["quality_profiles.npz"] = str(path) if path else None
    artifacts["profiles"] = _load_npz(path) if path else {}
    artifacts["sources"] = sources
    return artifacts


def _wrap(text, width):
    return textwrap.wrap(str(text), width=width) or [""]


def _state_of(candidate, record=None):
    state = (candidate.get("status") or {}).get("state")
    if state is None and record is not None:
        state = record.get("state")
    return state or "?"


def _profile_band(profiles):
    """Banda del profilo sulla griglia corretta, o (None, motivo)."""
    try:
        band = trace_utils.profile_band(profiles, grid=trace_utils.profile_grid())
    except trace_utils.ProfileGridError as exc:
        return None, "profilo su griglia incompatibile: " + str(exc)
    if band is None:
        return None, "profilo normalizzato non salvato"
    return band, None


def profile_unavailable_reason(candidate, record=None):
    """Motivo esplicito per cui un candidato non ha il profilo normalizzato."""
    band, reason = _profile_band(candidate.get("profiles", {}))
    if band is not None:
        return None
    state = _state_of(candidate, record)
    quality = (candidate.get("analysis") or {}).get("quality") or {}
    if state != "analyzed":
        return "stato " + state
    if quality.get("state") and quality.get("state") != "qc_comparable":
        return "QC morfologico: " + str(quality.get("state"))
    return reason


# --------------------------------------------------------------------------- #
# Figura per candidato
# --------------------------------------------------------------------------- #
def _trace_panel(identifier, title, t, rate, note, color=REFERENCE_COLOR):
    if t is None or rate is None or len(t) == 0:
        return {"type": "lines", "id": identifier, "title": title, "xlabel": "Tempo (s)",
                "ylabel": "Rate (unita native)", "x": [], "series": [], "bands": [],
                "xlim": [0.0, trace_utils.T_END], "empty_reason": note, "note": note}
    t, rate = trace_utils.downsample_for_plot(t, rate)
    return {"type": "lines", "id": identifier, "title": title, "xlabel": "Tempo (s)",
            "ylabel": "Rate (unita native)",
            "x": _list(t), "series": [{"label": None, "y": _list(rate),
                                       "color": color, "lw": 0.7}],
            "bands": [], "xlim": [0.0, trace_utils.T_END], "note": note}


def _zoom_panel(identifier, title, artifacts, color, missing_note):
    grid = trace_utils.epoch_grid()
    peak = trace_utils.rank_peak(artifacts.get("burst_times", []),
                                 artifacts.get("burst_heights", []))
    base = {"type": "lines", "id": identifier, "title": title,
            "xlabel": "Tempo dal picco (s)", "ylabel": "Rate (unita native)",
            "x": _list(grid), "bands": [], "xlim": [float(grid[0]), float(grid[-1])],
            "vlines": [0.0]}
    if artifacts.get("t") is None:
        return {**base, "series": [], "empty_reason": missing_note, "note": missing_note}
    if peak is None:
        reason = "nessun picco rilevato dal rilevatore ufficiale"
        return {**base, "series": [], "empty_reason": reason, "note": reason}
    rel, window = trace_utils.window_around(
        artifacts.get("t", []), artifacts.get("rate", []), peak,
        pre_s=trace_utils.EPOCH_PRE_S, post_s=trace_utils.EPOCH_POST_S)
    if window is None:
        reason = "picco di rango mediano troppo vicino al bordo della traccia"
        return {**base, "series": [], "empty_reason": reason, "note": reason}
    note = "picco di altezza mediana a t=%.2f s (scelto per rango, non per somiglianza)" % peak
    return {**base, "series": [{"label": None, "y": _list(window), "color": color,
                                "lw": 1.0}], "note": note}


def _profile_panel(reference, candidate, arm, record=None):
    grid = trace_utils.profile_grid()
    series, bands, notes = [], [], []
    ref_band, ref_reason = _profile_band(reference.get("profiles", {}))
    if ref_band is not None:
        series.append({"label": "Riferimento", "y": _list(ref_band[1]),
                       "color": REFERENCE_COLOR, "lw": 1.6})
        bands.append({"label": None, "q25": _list(ref_band[0]),
                      "q75": _list(ref_band[2]), "color": REFERENCE_COLOR})
    else:
        notes.append("riferimento: " + str(ref_reason))
    cand_band, _ = _profile_band(candidate.get("profiles", {}))
    if cand_band is not None:
        series.append({"label": ARM_LABELS.get(arm, arm), "y": _list(cand_band[1]),
                       "color": ARM_COLORS.get(arm, "#c0392b"), "lw": 1.6})
        bands.append({"label": None, "q25": _list(cand_band[0]),
                      "q75": _list(cand_band[2]),
                      "color": ARM_COLORS.get(arm, "#c0392b")})
    else:
        notes.append("simulazione: profilo non disponibile (" +
                     str(profile_unavailable_reason(candidate, record)) + ")")
    notes.append("mediana e quartili delle epoche accettate dal QC")
    panel = {"type": "lines", "id": "burst_profile",
             "title": "Profilo normalizzato allineato al picco",
             "xlabel": "Tempo dal picco (s)",
             "ylabel": "(rate - baseline) / ampiezza",
             "x": _list(grid), "series": series, "bands": bands,
             "xlim": [float(grid[0]), float(grid[-1])], "hlines_light": [0.0, 1.0],
             "vlines": [0.0], "note": "; ".join(notes)}
    if cand_band is None:
        panel["empty_reason"] = notes[-2] if len(notes) > 1 else notes[0]
    return panel


def _fmt(value, digits=4):
    if value is None:
        return "n/d"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return "n/d"
    return "%.*g" % (digits, value)


def _table_panel(record, reference, candidate):
    analysis = candidate.get("analysis") or {}
    features = analysis.get("features") or {}
    errors = analysis.get("screening_error_per_feature") or {}
    target = (reference.get("target") or {}).get("target", {})
    comparison = ((analysis.get("quality") or {}).get("comparison") or {})
    rows = [["feature", "riferimento", "simulazione", "errore di screening"]]
    for name in fc.FEATURES_6:
        group = "T" if name in fc.FEATURES_4 else "M"
        rows.append(["[%s] %s" % (group, name), _fmt(target.get(name)),
                     _fmt(features.get(name)), _fmt(errors.get(name), 3)])
    shape = [["metrica di forma", "differenza dal riferimento"]]
    for key in METRIC_KEYS:
        shape.append([METRIC_LABELS[key], _fmt(comparison.get(key), 3)])
    lines = ["stato: " + _state_of(candidate, record),
             "confronto morfologico: " + str(comparison.get("state", "non eseguito"))]
    recovery = (candidate.get("status") or {}).get("recovery") or {}
    if recovery:
        lines.append("RECUPERATO da " + str(recovery.get("source")) +
                     " (stato originale: " + str(recovery.get("original_state")) + ")")
    non_finite = (analysis.get("non_finite_fields") or {}).get("count")
    if non_finite:
        lines.append("%d valori non finiti registrati come null (non zeri)" % non_finite)
    return {"type": "table", "id": "numbers", "title": "Valori del candidato",
            "rows": rows, "rows2": shape, "lines": lines,
            "note": "T = temporale, M = morfologica; errore di screening sulle scale "
                    "congelate del contratto (non e una probabilita)"}


def candidate_spec(record, reference, candidate):
    """Figura per UN circuito e UN seme, anche senza dati (motivi dichiarati)."""
    arm = record["arm"]
    arm_label = ARM_LABELS.get(arm, arm)
    color = ARM_COLORS.get(arm, "#c0392b")
    state = _state_of(candidate, record)
    header = ["circuito %03d | replica %d | seme di simulazione %d | stato: %s" %
              (record["circuit"], record["replicate"], record["seed"], state)]
    if record.get("worst_screening_error") is not None:
        header.append("errore di screening peggiore: %s" %
                      _fmt(record["worst_screening_error"], 3))
    missing_trace = ("traccia di rate non disponibile (stato " + state + ")")
    panels = [
        _trace_panel("reference_trace", "Riferimento Demo 2: traccia completa 0-200.1 s",
                     reference.get("t"), reference.get("rate"),
                     "scala y propria del riferimento"),
        _trace_panel("simulation_trace", arm_label + ": traccia completa 0-200.1 s",
                     candidate.get("t"), candidate.get("rate"),
                     "scala y propria della simulazione" if candidate.get("t") is not None
                     else missing_trace, color=color),
        _zoom_panel("reference_zoom", "Riferimento: zoom di burst (-1..+3 s)",
                    reference, REFERENCE_COLOR, "traccia del riferimento non disponibile"),
        _zoom_panel("simulation_zoom", arm_label + ": zoom di burst (-1..+3 s)",
                    candidate, color, missing_trace),
        _profile_panel(reference, candidate, arm, record),
        _table_panel(record, reference, candidate),
    ]
    return {"kind": "candidate", "key": record["task"], "arm": arm, "grid": [3, 2],
            "title": arm_label + " | circuito %03d | seme %d" % (record["circuit"],
                                                                record["replicate"]),
            "subtitle_lines": header, "subtitle": " | ".join(header), "panels": panels,
            "notes": ["Ampiezze native non calibrate fra riferimento e simulazione: "
                      "si confrontano forma e distribuzione, non l'ampiezza assoluta.",
                      "I burst spontanei non devono coincidere nel tempo con il "
                      "riferimento: il confronto e statistico, non di fase."]}


# --------------------------------------------------------------------------- #
# Figure di gruppo
# --------------------------------------------------------------------------- #
def gallery_spec(records, reference, arm):
    grid = trace_utils.profile_grid()
    ref_band, _ = _profile_band(reference.get("profiles", {}))
    cells, available = [], 0
    for record in records:
        candidate = record["candidate"]
        band, _ = _profile_band(candidate.get("profiles", {}))
        series = []
        if ref_band is not None:
            series.append({"label": None, "y": _list(ref_band[1]),
                           "color": REFERENCE_COLOR, "lw": 0.9})
        state = _state_of(candidate, record)
        if band is not None:
            available += 1
            series.append({"label": None, "y": _list(band[1]),
                           "color": ARM_COLORS.get(arm, "#c0392b"), "lw": 1.1})
            subtitle = state
        else:
            subtitle = "profilo n/d: " + str(profile_unavailable_reason(candidate, record))
        cells.append({"title": "c%03d s%d" % (record["circuit"], record["replicate"]),
                      "subtitle": subtitle, "has_data": band is not None,
                      "x": _list(grid), "series": series})
    return {"kind": "grid", "key": arm + "_galleria",
            "title": ARM_LABELS.get(arm, arm) + ": profilo normalizzato di ogni "
                     "circuito e seme (%d/%d disponibili)" % (available, len(records)),
            "xlabel": "Tempo dal picco (s)", "ylabel": "normalizzato",
            "xlim": [float(grid[0]), float(grid[-1])],
            "columns": 6, "cells": cells,
            "notes": ["Nero = riferimento; colore = simulazione (mediana delle epoche "
                      "accettate). Celle grigie: profilo non disponibile, motivo nel "
                      "sottotitolo. Nessuna selezione dei circuiti migliori."]}


def _missing_breakdown(records, arm):
    reasons = {}
    for record in records:
        if record["arm"] != arm:
            continue
        reason = profile_unavailable_reason(record["candidate"], record)
        if reason is not None:
            reasons[reason] = reasons.get(reason, 0) + 1
    return reasons


def compare_spec(records, reference):
    grid = trace_utils.profile_grid()
    panels = []
    ref_band, ref_reason = _profile_band(reference.get("profiles", {}))
    for arm in ARMS:
        group = [record for record in records if record["arm"] == arm]
        curves = []
        for record in group:
            band, _ = _profile_band(record["candidate"].get("profiles", {}))
            if band is not None:
                curves.append(band[1])
        series, bands = [], []
        if ref_band is not None:
            series.append({"label": "Riferimento (mediana)", "y": _list(ref_band[1]),
                           "color": REFERENCE_COLOR, "lw": 1.8})
            bands.append({"label": None, "q25": _list(ref_band[0]),
                          "q75": _list(ref_band[2]), "color": REFERENCE_COLOR})
        if curves:
            array = np.vstack(curves)
            series.append({"label": "mediana delle %d simulazioni" % len(curves),
                           "y": _list(np.median(array, axis=0)),
                           "color": ARM_COLORS[arm], "lw": 1.8})
            bands.append({"label": "q25-q75 fra simulazioni",
                          "q25": _list(np.percentile(array, 25, axis=0)),
                          "q75": _list(np.percentile(array, 75, axis=0)),
                          "color": ARM_COLORS[arm]})
        missing = _missing_breakdown(records, arm)
        note = "profili disponibili %d/%d" % (len(curves), len(group))
        if missing:
            note += "; mancanti: " + ", ".join("%s (%d)" % item
                                               for item in sorted(missing.items()))
        panel = {"type": "lines", "id": arm,
                 "title": ARM_LABELS[arm], "xlabel": "Tempo dal picco (s)",
                 "ylabel": "(rate - baseline) / ampiezza",
                 "x": _list(grid), "series": series, "bands": bands,
                 "xlim": [float(grid[0]), float(grid[-1])], "hlines_light": [0.0, 1.0],
                 "vlines": [0.0], "note": note}
        if not curves:
            panel["empty_reason"] = "nessun profilo disponibile per questo ramo"
        panels.append(panel)
    notes = ["Mediana e quartili descrittivi fra simulazioni, non intervalli di "
             "confidenza. Nessuna soglia di successo."]
    if ref_band is None:
        notes.append("Profilo del riferimento non disponibile: " + str(ref_reason))
    return {"kind": "lines_multi", "key": "confronto_profili",
            "title": "Profilo di burst normalizzato: riferimento contro i due rami",
            "panels": panels, "notes": notes}


def plan_positions(plan):
    """x di ogni task: stessa posizione per lo stesso (circuito, replica) nei due rami."""
    keys = sorted({(item["circuit"], item["replicate"]) for item in plan})
    return {key: index for index, key in enumerate(keys)}, keys


def _points_series(records, positions, value_of):
    series, counts = [], {}
    offsets = {"controllo_ufficiale": -0.18, "nsf6_ricostruito": 0.18}
    for arm in ARMS:
        xs, ys = [], []
        total = 0
        for record in records:
            if record["arm"] != arm:
                continue
            total += 1
            value = value_of(record)
            if value is None or not np.isfinite(value):
                continue
            xs.append(positions[(record["circuit"], record["replicate"])] + offsets[arm])
            ys.append(float(value))
        counts[arm] = (len(ys), total)
        series.append({"label": "%s (%d/%d)" % (ARM_LABELS[arm], len(ys), total),
                       "color": ARM_COLORS[arm], "x": xs, "y": ys})
    return series, counts


def _circuit_ticks(keys):
    ticks, labels = [], []
    for index, (circuit, replicate) in enumerate(keys):
        if replicate == 0:
            ticks.append(index + 1.0)
            labels.append("c%02d" % circuit)
    return ticks, labels


def features_spec(records, reference, plan=None):
    plan = plan or records
    positions, keys = plan_positions(plan)
    ticks, labels = _circuit_ticks(keys)
    target = (reference.get("target") or {}).get("target", {})
    panels = []
    for name in fc.FEATURES_6:
        series, _ = _points_series(
            records, positions,
            lambda record, name=name: ((record["candidate"].get("analysis") or {})
                                       .get("features") or {}).get(name))
        group = "temporale" if name in fc.FEATURES_4 else "morfologica"
        panels.append({"type": "points", "id": name, "title": name + " (" + group + ")",
                       "xlabel": "circuito (3 semi per circuito)", "ylabel": "valore",
                       "series": series, "yscale": "log" if name in LOG_FEATURES else
                       "linear", "xticks": ticks, "xticklabels": labels,
                       "xlim": [-0.6, len(keys) - 0.4],
                       "hlines": [{"y": float(target[name]), "label": "riferimento"}]
                       if name in target else []})
    return {"kind": "panels", "key": "sei_caratteristiche", "panels": panels,
            "grid": [3, 2], "title": "Le 4 feature temporali e le 2 morfologiche, "
                                     "per circuito e seme",
            "notes": ["Linea nera = riferimento armonizzato. Stessa x = stesso circuito "
                      "e stesso seme nei due rami; buchi = feature non disponibile "
                      "(stato diverso da analyzed). Assi log per le feature log10 del "
                      "contratto."]}


def _comparison_value(record, key):
    comparison = (((record["candidate"].get("analysis") or {}).get("quality") or {})
                  .get("comparison") or {})
    if comparison.get("state") != "compared":
        return None
    return comparison.get(key)


def metrics_spec(records, plan=None):
    plan = plan or records
    positions, keys = plan_positions(plan)
    ticks, labels = _circuit_ticks(keys)
    panels = []
    for key in METRIC_KEYS:
        series, _ = _points_series(records, positions,
                                   lambda record, key=key: _comparison_value(record, key))
        panels.append({"type": "points", "id": key, "title": METRIC_LABELS[key],
                       "xlabel": "circuito (3 semi per circuito)",
                       "ylabel": "RMSE" if key == "normalized_profile_rmse"
                       else "simulazione - riferimento",
                       "series": series, "xticks": ticks, "xticklabels": labels,
                       "xlim": [-0.6, len(keys) - 0.4],
                       "hlines": [{"y": 0.0, "label": "nessuna differenza"}]})
    return {"kind": "panels", "key": "metriche_morfologiche", "panels": panels,
            "grid": [3, 2], "title": "Metriche di forma (solo candidati con confronto "
                                     "morfologico eseguito)",
            "notes": ["Piu vicino a zero = piu simile al riferimento; nessuna soglia di "
                      "successo. Il numero fra parentesi e confrontati/simulazioni del "
                      "ramo: gli esclusi restano nel denominatore."]}


def states_spec(records, plan):
    states = sorted({record["state"] for record in records})
    panels = []
    for arm in ARMS:
        group = [record for record in records if record["arm"] == arm]
        panels.append({"type": "bars", "id": arm, "title": ARM_LABELS[arm],
                       "xlabel": "stato", "ylabel": "numero di simulazioni",
                       "labels": states,
                       "values": [sum(1 for record in group if record["state"] == state)
                                  for state in states],
                       "color": ARM_COLORS[arm],
                       "note": "denominatore %d (nessuna esclusione silenziosa)" %
                               max(1, sum(1 for item in plan if item["arm"] == arm))})
    return {"kind": "panels", "key": "stati", "panels": panels, "grid": [1, 2],
            "title": "Stati delle %d simulazioni" % len(plan),
            "notes": ["I fallimenti contano: nessuna simulazione e esclusa dal "
                      "denominatore."]}


def joint_spec(evaluation):
    """Valutazione congiunta tempi + forma, dai riassunti di `joint_eval`."""
    panels = []
    for block, title, ylabel in (
            ("feature_errors", "Errore di screening per feature (mediana e q25-q75)",
             "errore di screening"),
            ("shape_abs", "Metriche di forma: |differenza| dal riferimento "
                          "(mediana e q25-q75)", "|differenza|")):
        categories = evaluation["categories"][block]
        series = []
        for offset, arm in zip((-0.15, 0.15), ARMS):
            stats = evaluation["arms"][arm][block]
            series.append({"label": ARM_LABELS[arm], "color": ARM_COLORS[arm],
                           "offset": offset,
                           "median": [stats[name]["median"] for name in categories],
                           "q25": [stats[name]["q25"] for name in categories],
                           "q75": [stats[name]["q75"] for name in categories],
                           "n": [stats[name]["n"] for name in categories]})
        panels.append({"type": "dots_iqr", "id": block, "title": title,
                       "ylabel": ylabel, "categories": categories,
                       "category_labels": [evaluation["labels"].get(name, name)
                                           for name in categories], "series": series})
    panels.append({"type": "bars_grouped", "id": "outcomes",
                   "title": "Esiti sul denominatore completo di ogni ramo",
                   "ylabel": "numero di simulazioni",
                   "categories": evaluation["categories"]["outcomes"],
                   "series": [{"label": ARM_LABELS[arm], "color": ARM_COLORS[arm],
                               "values": [evaluation["arms"][arm]["outcomes"].get(name, 0)
                                          for name in
                                          evaluation["categories"]["outcomes"]]}
                              for arm in ARMS]})
    return {"kind": "panels", "key": "valutazione_congiunta", "panels": panels,
            "grid": [3, 1], "title": "Valutazione congiunta: tempi, forma ed esiti",
            "notes": ["Riassunti descrittivi senza soglie di successo. Sotto ogni "
                      "categoria: n = controllo | NSF6 (candidati con il valore). Le "
                      "simulazioni senza dati restano negli esiti."]}
