#!/usr/bin/env python3
"""Figure del Job 1B: riproduzione, background, Pareto e esempi ricalcolati.

Il rendering usa `plot_figures.render`, lo stesso renderer del Job 1:

- matplotlib (Agg) sul HPC produce PNG+PDF;
- il rasterizzatore Pillow e' usato SOLO quando matplotlib manca (QA locale) e
  disegna solo i pannelli di linee: quale backend ha reso ogni figura e' scritto
  in `figures_index.json` e una figura non resa resta dichiarata, mai finta.

I pannelli di profilo usano la mediana e i quartili RICALCOLATI con
`quality_core` (non quelli salvati) e verificano la griglia -1..+3 s (4001
campioni), la stessa correzione del Job 1.
"""
import traceback
from pathlib import Path

import numpy as np

import audit_contract as ac
import json_safe
import plot_figures
import trace_utils

GROUP_COLORS = {
    "training_with_subpeaks": "#1f6feb",
    "training_without_subpeaks": "#7f7f7f",
    "perturbazione_sigma_005": "#e45756",
    "perturbazione_sigma_010": "#f2a541",
}
REFERENCE_COLOR = "#111111"
CANDIDATE_COLOR = "#c0392b"

MANDATORY_FIGURES = ("riproduzione_errori", "background_tracce",
                     "pareto_compromessi", "galleria_rappresentanti")


def _list(values):
    return [float(value) if np.isfinite(value) else None
            for value in np.asarray(values, dtype=float).reshape(-1)]


def reproduction_spec(histograms):
    """6 feature x 2 misure: istogrammi in linea per strato (errore assoluto e
    scostamento sulla scala congelata del contratto)."""
    cells = []
    for name in ac.REPRODUCTION["features"]:
        entry = (histograms or {}).get(name) or {}
        for metric in ("abs_error", "screening_error_contract"):
            data = entry.get(metric) or {}
            edges = list(data.get("bin_edges") or [])
            centers = [0.5 * (edges[index] + edges[index + 1])
                       for index in range(len(edges) - 1)]
            series = []
            for group, counts in sorted((data.get("by_group") or {}).items()):
                if len(counts) != len(centers):
                    continue
                series.append({"label": group, "x": centers,
                               "y": [float(value) for value in counts],
                               "color": GROUP_COLORS.get(group, "#4c78a8"),
                               "lw": 1.2})
            cells.append({
                "title": "%s | %s" % (name, metric),
                "subtitle": "n = %d | originali vicini a zero = %d | mancanti = %d"
                            % (data.get("n", 0), entry.get("n_near_zero", 0),
                               entry.get("n_missing", 0)),
                "x": centers, "series": series, "bands": [],
                "has_data": bool(series)})
    return {"kind": "grid", "key": "riproduzione_errori", "columns": 4,
            "title": "Riproduzione delle 6 feature: distribuzioni per strato "
                     "(istogrammi in linea; asse x log)",
            "xlabel": "valore dell'errore (scala log)", "ylabel": "numero di task",
            "cells": cells,
            "notes": ["Errore assoluto e scostamento sulla scala CONGELATA del "
                      "contratto, tenuti separati: un rapporto esploso su un "
                      "originale vicino a zero non e' un errore assoluto grande.",
                      "Il riferimento non ha un errore di riproduzione (le sue "
                      "feature ufficiali SONO il confronto): compare nelle figure "
                      "di profilo, background e galleria.",
                      "Barre/colori = strato di provenienza; nessuna soglia di "
                      "successo nuova, restano le tolleranze del Job 1 (1e-6 e 5%)."]}


def _points_panel(identifier, title, xlabel, ylabel, series, xlim=None,
                  ylim=None, hlines=None, vlines=None, note=None,
                  empty_reason="nessun valore finito"):
    return {"type": "points", "id": identifier, "title": title, "xlabel": xlabel,
            "ylabel": ylabel, "series": series, "xlim": xlim, "ylim": ylim,
            "hlines": hlines or [], "vlines": vlines or [], "note": note,
            "empty_reason": empty_reason}


def background_spec(records, reference_background):
    """Background: servizio/gap per strato + discrepanza rispetto al riferimento."""
    by_group = {}
    for record in records:
        background = record.get("background") or {}
        if background.get("gap_metrics_state") != "ok":
            continue
        by_group.setdefault(record["group_label"], []).append(background)
    series = []
    for group in sorted(by_group):
        items = by_group[group]
        series.append({"label": group, "color": GROUP_COLORS.get(group, "#4c78a8"),
                       "x": [item["duty_fraction"] for item in items],
                       "y": [item["gap_median_over_peak"] for item in items]})
    reference_point = {}
    if reference_background and reference_background.get("gap_metrics_state") == "ok":
        reference_point = {"x": reference_background.get("duty_fraction"),
                           "y": reference_background.get("gap_median_over_peak")}
    discrepancy_series = []
    for record in records:
        joint = record.get("background_discrepancy") or {}
        if record.get("shape_distance") is None or \
                joint.get("max_abs_difference") is None:
            continue
        discrepancy_series.append({"label": record["group_label"],
                                   "color": GROUP_COLORS.get(
                                       record["group_label"], "#4c78a8"),
                                   "x": [record["shape_distance"]],
                                   "y": [joint["max_abs_difference"]]})
    counts = {}
    for record in records:
        background = record.get("background") or {}
        state = background.get("gap_metrics_state") or background.get("state")
        counts[state] = counts.get(state, 0) + 1
    panels = [
        _points_panel("background_scatter",
                      "Frazione di servizio (duty) contro gap mediano/picco",
                      "frazione di campioni sopra pavimento + 0.2*escursione",
                      "mediana del gap / picco globale", series,
                      hlines=([{"y": float(reference_point["y"]),
                                "label": "riferimento"}]
                              if reference_point.get("y") is not None else []),
                      vlines=([float(reference_point["x"])]
                              if reference_point.get("x") is not None else []),
                      note="valori finiti con gap >= 5 s; stato per task: %s"
                           % ", ".join("%s=%d" % item for item in sorted(
                               counts.items(), key=lambda item: str(item[0])))),
        _points_panel("pareto_background",
                      "Discrepanza di background (asse separato) contro distanza "
                      "di forma",
                      "distanza di forma (scale Job 1)",
                      "max |differenza| sulle metriche di background",
                      discrepancy_series,
                      note=("asse separato, NON una soglia: il massimo assoluto "
                            "serve solo a colorare i compromessi")),
    ]
    return {"kind": "panels", "key": "background_tracce", "panels": panels,
            "grid": [1, 2],
            "title": "Background tra i burst: metriche condivise riferimento/"
                     "candidati (matplotlib)",
            "notes": ["Le maschere fuori-burst dipendono dal rilevatore di picchi "
                      "del Job 1 e i rapporti non calibrano le ampiezze native "
                      "MEA/modello.", "Nessuna soglia biologica post-hoc."]}


def pareto_spec(joint):
    """(distanza di forma, errore temporale massimo) con il fronte evidenziato."""
    rows = [row for row in joint["rows"] if row["shape_distance"] is not None
            and row["temporal_max"] is not None]
    series, frontier_series = [], []
    for group in sorted({row["group_label"] for row in rows}):
        points = [row for row in rows if row["group_label"] == group]
        series.append({"label": group, "color": GROUP_COLORS.get(group, "#4c78a8"),
                       "x": [row["shape_distance"] for row in points],
                       "y": [row["temporal_max"] for row in points]})
    frontier_ids = {item["task"] for item in joint["frontier"]}
    frontier_rows = [row for row in rows if row["task"] in frontier_ids]
    if frontier_rows:
        frontier_series.append({"label": "fronte di Pareto",
                                "color": REFERENCE_COLOR,
                                "x": [row["shape_distance"] for row in frontier_rows],
                                "y": [row["temporal_max"] for row in frontier_rows]})
    thresholds = joint["thresholds"]
    panels = [
        _points_panel("pareto_forma_tempi",
                      "Compromesso forma/tempi (soglie congelate del Job 1)",
                      "distanza di forma", "errore temporale massimo",
                      series + frontier_series,
                      hlines=[{"y": thresholds["temporal_threshold"],
                               "label": "soglia temporale Job 1"}],
                      vlines=[thresholds["shape_distance_threshold"]],
                      note=("%d sul fronte, %d valutabili, %d esclusi: i pari merito "
                            "restano sul fronte"
                            % (joint["n_frontier"], joint["denominators"]["n_evaluable"],
                               joint["denominators"]["n_excluded"]))),
        {"type": "table", "id": "rappresentanti",
         "title": "Rappresentanti mostrati nelle figure (unione dichiarata)",
         "rows": [["task", "motivo", "immagine"]]
                 + [[item["task"], " + ".join(item["reasons"]),
                     "figure/esempi/%s.png" % item["task"]]
                    for item in joint["representatives"]],
         "rows2": [["distanza di forma", "errore temporale massimo"],
                   ["< 1.0 (Job 1)", "< 1.0 (Job 1)"]],
         "lines": ["Il primo in classifica non e' il miglior circuito biologico: "
                   "le scale sono descrittive.",
                   "Ogni riga punta al PNG dell'esempio corrispondente."]},
    ]
    return {"kind": "panels", "key": "pareto_compromessi", "panels": panels,
            "grid": [1, 2],
            "title": "Compromessi forma/tempi e discrepanza di background",
            "notes": ["Nessun nuovo criterio di successo: il fronte descrive il "
                      "campione, non prova il supporto congiunto."]}


def _trace_panel(identifier, title, t, rate, note, color=CANDIDATE_COLOR):
    panel = {"type": "lines", "id": identifier, "title": title,
             "xlabel": "Tempo (s)", "ylabel": "Rate (unita native)",
             "x": [], "series": [], "bands": [],
             "xlim": [0.0, trace_utils.T_END], "note": note}
    if t is None or rate is None or not len(t):
        panel["empty_reason"] = note
        return panel
    t, rate = trace_utils.downsample_for_plot(t, rate)
    panel["x"] = _list(t)
    panel["series"] = [{"label": None, "y": _list(rate), "color": color, "lw": 0.7}]
    return panel


def _zoom_panel(identifier, title, artifacts, color, missing_note):
    grid = trace_utils.epoch_grid()
    panel = {"type": "lines", "id": identifier, "title": title,
             "xlabel": "Tempo dal picco (s)", "ylabel": "Rate (unita native)",
             "x": _list(grid), "series": [], "bands": [],
             "xlim": [float(grid[0]), float(grid[-1])], "vlines": [0.0]}
    peaks = artifacts.get("burst_times")
    heights = artifacts.get("burst_heights")
    peak = trace_utils.rank_peak(peaks if peaks is not None else [],
                                 heights if heights is not None else [])
    if artifacts.get("t") is None or peak is None:
        panel["empty_reason"] = missing_note if peak is None else "traccia assente"
        return panel
    rel, window = trace_utils.window_around(artifacts["t"], artifacts["rate"], peak,
                                            pre_s=trace_utils.EPOCH_PRE_S,
                                            post_s=trace_utils.EPOCH_POST_S)
    if window is None:
        panel["empty_reason"] = "picco di rango mediano troppo vicino al bordo"
        return panel
    panel["series"] = [{"label": None, "y": _list(window), "color": color, "lw": 1.0}]
    panel["note"] = "picco di altezza mediana a t=%.2f s" % peak
    return panel


def _profile_panel(detail, reference_detail, label):
    grid = trace_utils.profile_grid()
    series, bands, notes = [], [], []
    if reference_detail and reference_detail.get("median_norm") is not None:
        ref = np.asarray(reference_detail["median_norm"], dtype=float)
        if ref.shape == grid.shape:
            series.append({"label": "Riferimento", "y": _list(ref),
                           "color": REFERENCE_COLOR, "lw": 1.6})
            if reference_detail.get("q25") is not None:
                bands.append({"label": None,
                              "q25": _list(reference_detail["q25"]),
                              "q75": _list(reference_detail["q75"]),
                              "color": REFERENCE_COLOR})
    if detail and detail.get("median_norm") is not None:
        median = np.asarray(detail["median_norm"], dtype=float)
        series.append({"label": label, "y": _list(median), "color": CANDIDATE_COLOR,
                       "lw": 1.6})
        bands.append({"label": None, "q25": _list(detail["q25"]),
                      "q75": _list(detail["q75"]), "color": CANDIDATE_COLOR})
        reverb = (detail.get("reverb") or {}).get("positions_s") or []
        notes.append("riverberazioni sulla mediana ricalcolata: %d" % len(reverb))
    else:
        notes.append("profilo ricalcolato non disponibile")
    notes.append("mediana e quartili delle epoche accettate dal QC (ricalcolati)")
    return {"type": "lines", "id": "profilo_ricalcolato",
            "title": "Profilo normalizzato ricalcolato (-1..+3 s)",
            "xlabel": "Tempo dal picco (s)",
            "ylabel": "(rate - baseline) / ampiezza",
            "x": _list(grid), "series": series, "bands": bands,
            "xlim": [float(grid[0]), float(grid[-1])],
            "hlines_light": [0.0, 1.0], "vlines": [0.0], "note": "; ".join(notes)}


def _per_event_panel(detail, label):
    grid = trace_utils.profile_grid()
    series, vlines = [], []
    if detail and detail.get("norms"):
        norms = detail["norms"]
        for position, curve in enumerate(norms[:12]):
            series.append({"label": None, "y": _list(curve), "color": "#9ecae1",
                           "lw": 0.5})
        series.append({"label": "mediana", "y": _list(detail["median_norm"]),
                       "color": CANDIDATE_COLOR, "lw": 1.6})
        for item in detail.get("per_event_reverb", []):
            vlines.extend(item["reverb"].get("positions_s") or [])
    note = ("%d epoche accettate ricalcolate; linee verticali = picchi accettati "
            "dalla regola congelata" % len(detail.get("norms") or [])
            if detail else "nessuna epoca ricalcolata")
    return {"type": "lines", "id": "riverberazioni_per_evento",
            "title": "Riverberazioni per epoca accettata (%s)" % label,
            "xlabel": "Tempo dal picco (s)", "ylabel": "normalizzato",
            "x": _list(grid), "series": series, "bands": [],
            "xlim": [float(grid[0]), float(grid[-1])],
            "hlines_light": [0.0, 1.0], "vlines": vlines[:120],
            "note": note, "empty_reason": note}


def _gap_panel(background, reference_background):
    panel = {"type": "lines", "id": "background_gap",
             "title": "Background fuori-burst (finestra 5.1-200.0 s)",
             "xlabel": "Tempo (s)", "ylabel": "Rate (unita native)",
             "x": [], "series": [], "bands": [], "xlim": [5.1, 200.0]}
    if not background or background.get("window_t") is None \
            or not len(background.get("window_t")):
        panel["empty_reason"] = ("metriche di gap non calcolate: "
                                 + str((background or {}).get("gap_metrics_reason")
                                       or (background or {}).get("state")))
        return panel
    panel["x"] = _list(background["window_t"])
    panel["series"] = [{"label": "candidato (fuori-burst)",
                        "x": _list(background["window_t"]),
                        "y": _list(background["masked_rate"]),
                        "color": CANDIDATE_COLOR, "lw": 0.7}]
    if reference_background and reference_background.get("window_t") is not None:
        panel["series"].append({"label": "riferimento (segmenti di gap)",
                                "x": _list(reference_background["window_t"]),
                                "y": _list(reference_background["masked_rate"]),
                                "color": REFERENCE_COLOR, "lw": 0.7})
    panel["note"] = ("duty %.4g | gap %.4g s | gap/picco %.4g"
                     % (background.get("duty_fraction") or float("nan"),
                        background.get("gap_duration_s") or float("nan"),
                        background.get("gap_median_over_peak") or float("nan")))
    return panel


def _summary_table(record, reference_background):
    row = record
    rows = [["grandezza", "valore"]]
    rows.append(["stato", str(row.get("state"))])
    rows.append(["distanza di forma (Job 1)", _fmt(row.get("shape_distance"))])
    rows.append(["errore temporale massimo (Job 1)", _fmt(row.get("temporal_max"))])
    rows.append(["compatibile temporale", str(row.get("temporal_compatible"))])
    rows.append(["vicino sulla forma", str(row.get("shape_close"))])
    rows.append(["compatibile congiunto", str(row.get("joint_compatible"))])
    rows.append(["epoche accettate ric.", _fmt(
        ((row.get("event") or {}).get("n_epochs_with_recomputed_profile")))])
    rows.append(["riverberazioni (mediana ric.)", _fmt(
        (((row.get("event") or {}).get("aggregate") or {}).get(
            "median_profile_reverb") or {}).get("count"))])
    rows2 = [["background", "valore"]]
    background = row.get("background") or {}
    rows2.append(["frazione di servizio", _fmt(background.get("duty_fraction"))])
    rows2.append(["gap (s)", _fmt(background.get("gap_duration_s"))])
    rows2.append(["gap mediano/picco", _fmt(background.get("gap_median_over_peak"))])
    lines = ["riferimento: duty %s | gap/picco %s" % (
        _fmt((reference_background or {}).get("duty_fraction")),
        _fmt((reference_background or {}).get("gap_median_over_peak"))),
        "valori non finiti -> null, mai zero",
        "immagine: figure/esempi/%s.png" % row.get("task")]
    return {"type": "table", "id": "numeri", "title": "Valori dell'esempio",
            "rows": rows, "rows2": rows2,
            "lines": lines,
            "note": "T = temporale, M = morfologica; nessuna probabilita'"}


def _fmt(value, digits=4):
    if value is None:
        return "n/d"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "n/d" if not np.isfinite(value) else "%.*g" % (digits, value)


def example_spec(record, reference_artifacts):
    task = record["task"]
    artifacts = record.get("trace_artifacts") or {}
    reference_trace = reference_artifacts.get("trace") or {}
    label = record.get("group_label") or "candidato"
    panels = [
        _trace_panel("traccia_candidato", "%s: traccia completa 0-200.1 s" % task,
                     artifacts.get("t"), artifacts.get("rate"),
                     "scala y propria della traccia",
                     color=GROUP_COLORS.get(label, CANDIDATE_COLOR)),
        _trace_panel("traccia_riferimento", "Riferimento: traccia completa",
                     reference_trace.get("t"), reference_trace.get("rate"),
                     "scala y propria del riferimento", color=REFERENCE_COLOR),
        _zoom_panel("zoom_candidato", "%s: zoom di burst (-1..+3 s)" % task,
                    artifacts, GROUP_COLORS.get(label, CANDIDATE_COLOR),
                    "traccia non disponibile"),
        _zoom_panel("zoom_riferimento", "Riferimento: zoom di burst",
                    reference_trace, REFERENCE_COLOR, "traccia non disponibile"),
        _profile_panel(record.get("event_detail"), reference_artifacts.get("detail"),
                       label),
        _per_event_panel(record.get("event_detail"), label),
        _gap_panel(record.get("background"), reference_artifacts.get("background")),
        _summary_table(record, reference_artifacts.get("background")),
    ]
    return {"kind": "candidate", "key": "esempio_" + task, "arm": label,
            "grid": [4, 2], "title": "Esempio %s | %s" % (task, label),
            "subtitle": ("profilo ricalcolato con quality_core e riverberazioni "
                         "congelate del Job 1"),
            "panels": panels,
            "notes": ["Ampiezze native non calibrate fra riferimento e candidato: "
                      "si confrontano forma e distribuzione, non l'ampiezza assoluta.",
                      "I burst spontanei non devono coincidere nel tempo: il "
                      "confronto e' statistico, non di fase."]}


def gallery_spec(records, reference_artifacts):
    grid = trace_utils.profile_grid()
    reference_detail = reference_artifacts.get("detail") or {}
    cells, available = [], 0
    for record in records:
        detail = record.get("event_detail") or {}
        series = []
        if reference_detail.get("median_norm") is not None:
            series.append({"label": None, "y": _list(reference_detail["median_norm"]),
                           "color": REFERENCE_COLOR, "lw": 0.9})
        if detail.get("median_norm") is not None:
            available += 1
            series.append({"label": None, "y": _list(detail["median_norm"]),
                           "color": GROUP_COLORS.get(record.get("group_label"),
                                                     CANDIDATE_COLOR),
                           "lw": 1.2})
            subtitle = record.get("group_label")
        else:
            subtitle = "profilo ricalcolato n/d: " + str(
                (record.get("event") or {}).get("state"))
        cells.append({"title": record["task"], "subtitle": subtitle,
                      "has_data": detail.get("median_norm") is not None,
                      "x": _list(grid), "series": series})
    return {"kind": "grid", "key": "galleria_rappresentanti", "columns": 5,
            "title": "Rappresentanti (%d/%d con profilo ricalcolato): mediana "
                     "normalizzata contro il riferimento" % (available, len(records)),
            "xlabel": "Tempo dal picco (s)", "ylabel": "normalizzato",
            "xlim": [float(grid[0]), float(grid[-1])],
            "cells": cells,
            "notes": ["Nero = riferimento; colore = gruppo; profili RICALCOLATI "
                      "(non salvati).",
                      "L'unione dei rappresentanti e' dichiarata nel contratto: non "
                      "e' una selezione dei circuiti migliori."]}


def make_all(out, records, joint, reference_artifacts, examples,
             histograms=None):
    """Genera tutte le figure e registra backend/pannelli in figures_index.json."""
    out = Path(out)
    figures_dir = out / "figure"
    figures_dir.mkdir(parents=True, exist_ok=True)
    index = {"renderer_available": ("matplotlib" if plot_figures.matplotlib_available()
                                    else "pillow_fallback"),
             "figures": [], "skipped": [], "requested": [], "problems": []}

    def render_into(spec, png, pdf, extra):
        index["requested"].append(extra["figure_id"])
        try:
            info = plot_figures.render(spec, png, pdf)
        except plot_figures.RenderUnavailable as exc:
            index["skipped"].append({**extra, "reason": str(exc),
                                     "traceback": traceback.format_exc()})
            return None
        except Exception as exc:  # pragma: no cover - difesa in profondita'
            index["skipped"].append({**extra,
                                     "reason": type(exc).__name__ + ": " + str(exc),
                                     "traceback": traceback.format_exc()})
            return None
        info.update(extra)
        if info.get("spec_problems"):
            index["problems"].append({"figure_id": extra["figure_id"],
                                      "spec_problems": info["spec_problems"]})
        index["figures"].append(info)
        return info

    spec = reproduction_spec(histograms)
    render_into(spec, figures_dir / "riproduzione_errori.png",
                figures_dir / "riproduzione_errori.pdf",
                {"kind": spec["kind"], "key": spec["key"],
                 "figure_id": spec["key"]})
    spec = background_spec(records, reference_artifacts.get("background") or {})
    render_into(spec, figures_dir / "background_tracce.png",
                figures_dir / "background_tracce.pdf",
                {"kind": spec["kind"], "key": spec["key"],
                 "figure_id": spec["key"]})
    spec = pareto_spec(joint)
    render_into(spec, figures_dir / "pareto_compromessi.png",
                figures_dir / "pareto_compromessi.pdf",
                {"kind": spec["kind"], "key": spec["key"],
                 "figure_id": spec["key"]})
    by_task = {record["task"]: record for record in records}
    union_records = []
    for item in joint["representatives"]:
        record = by_task.get(item["task"])
        if record is None or item["task"] not in examples:
            continue
        union_records.append({**record, **examples[item["task"]]})
    for record in union_records:
        spec = example_spec(record, reference_artifacts)
        render_into(spec, figures_dir / "esempi" / (record["task"] + ".png"),
                    figures_dir / "esempi" / (record["task"] + ".pdf"),
                    {"kind": "candidate", "task": record["task"],
                     "figure_id": "esempio:" + record["task"],
                     "reasons": next((item["reasons"] for item in
                                      joint["representatives"]
                                      if item["task"] == record["task"]), [])})
    if union_records:
        spec = gallery_spec(union_records, reference_artifacts)
        render_into(spec, figures_dir / "galleria_rappresentanti.png",
                    figures_dir / "galleria_rappresentanti.pdf",
                    {"kind": "grid", "key": spec["key"],
                     "figure_id": "galleria_rappresentanti"})
    else:
        index["skipped"].append({"figure_id": "galleria_rappresentanti",
                                 "reason": "nessun rappresentante con profilo",
                                 "traceback": ""})
    rendered_ids = {item["figure_id"] for item in index["figures"]}
    missing_mandatory = [key for key in MANDATORY_FIGURES if key not in rendered_ids]
    problems = sum(len(item.get("spec_problems") or []) for item in index["figures"])
    index["missing_mandatory"] = missing_mandatory
    index["spec_problem_count"] = problems
    json_safe.write_json(out / "figures_index.json", index)
    return {"index": str(out / "figures_index.json"), "rendered": len(index["figures"]),
            "skipped": len(index["skipped"]), "spec_problems": problems,
            "backend": index["renderer_available"],
            "figures": [item.get("png") for item in index["figures"]],
            "requested": index["requested"], "mandatory": list(MANDATORY_FIGURES),
            "missing_mandatory": missing_mandatory,
            "skipped_details": [{key: item.get(key) for key in
                                 ("figure_id", "kind", "task", "reason", "traceback")}
                                for item in index["skipped"]],
            "problem_details": index["problems"]}


def flatten_record(record):
    """Dizionario piatto per CSV/report (riusa la forma del Job 1)."""
    background = record.get("background") or {}
    event = record.get("event") or {}
    aggregate = event.get("aggregate") or {}
    flat = {
        "task": record.get("task"), "group_label": record.get("group_label"),
        "stratum": record.get("stratum"), "state": record.get("state"),
        "shape_distance": record.get("shape_distance"),
        "temporal_max": record.get("temporal_max"),
        "temporal_compatible": record.get("temporal_compatible"),
        "shape_close": record.get("shape_close"),
        "joint_compatible": record.get("joint_compatible"),
        "background_state": background.get("state"),
        "background_gap_state": background.get("gap_metrics_state"),
        "duty_fraction": background.get("duty_fraction"),
        "floor": background.get("floor"), "peak": background.get("peak"),
        "excursion": background.get("excursion"),
        "gap_duration_s": background.get("gap_duration_s"),
        "gap_coverage": background.get("gap_coverage"),
        "gap_median_over_peak": background.get("gap_median_over_peak"),
        "gap_q90_over_peak": background.get("gap_q90_over_peak"),
        "gap_fraction_below_low_threshold": background.get(
            "gap_fraction_below_low_threshold"),
        "background_discrepancy": (record.get("background_discrepancy") or {}).get(
            "max_abs_difference"),
        "event_state": event.get("state"),
        "event_epochs": event.get("n_epochs_with_recomputed_profile"),
        "event_median_reverb_count": (
            aggregate.get("median_profile_reverb") or {}).get("count"),
    }
    return flat


def write_flat_csv(path, records):
    """CSV piatto per task con background, evento e compromessi."""
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [flatten_record(record) for record in records]
    columns = ["task", "group_label", "stratum", "state", "shape_distance",
               "temporal_max", "temporal_compatible", "shape_close",
               "joint_compatible", "background_state", "background_gap_state",
               "duty_fraction", "floor", "peak", "excursion", "gap_duration_s",
               "gap_coverage", "gap_median_over_peak", "gap_q90_over_peak",
               "gap_fraction_below_low_threshold", "background_discrepancy",
               "event_state", "event_epochs", "event_median_reverb_count"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path, rows
