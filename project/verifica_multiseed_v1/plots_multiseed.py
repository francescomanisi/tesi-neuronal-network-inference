#!/usr/bin/env python3
"""Figure multi-seme con SLOT FISSI a 10 semi e pannelli mancanti espliciti.

Regole:

- ogni galleria per-configurazione ha ESATTAMENTE 10 slot (i 10 semi nuovi
  pianificati), indipendentemente da tracce mancanti: uno slot senza dati resta
  un pannello grigio con il motivo dichiarato, mai un buco silenzioso;
- sono disponibili le viste per-seme della TRACCIA COMPLETA e dello ZOOM di burst
  (oltre alla galleria dei profili normalizzati);
- il conteggio delle riverberazioni mostrato e' quello sulla MEDIANA delle epoche
  accettate, con gli STESSI numeri della tabella (uno zero resta "0");
- i valori non finiti diventano `null` con motivo; i flag senza un asse finito
  restano `None` (esclusi).

Il rendering usa `plot_figures.render` (matplotlib sull'HPC, Pillow solo per la
QA locale) e registra backend e pannelli in `figures_index.json`.
"""
import traceback
from pathlib import Path

import json_safe
import plot_figures
import report_multiseed as report
import trace_utils

CONFIG_COLORS = {
    "pert_c05_s005_0013": "#1f6feb",
    "pert_c06_s010_0018": "#e45756",
    "tr_row0887497": "#2e7d32",
}
REFERENCE_COLOR = "#111111"
CANDIDATE_COLOR = "#c0392b"
N_SEEDS = 10

MANDATORY_FIGURES = tuple(
    ["esempio_" + task for task in CONFIG_COLORS] +
    ["galleria_seed_" + task for task in CONFIG_COLORS] +
    ["tracce_seed_" + task for task in CONFIG_COLORS] +
    ["zoom_seed_" + task for task in CONFIG_COLORS] +
    ["distribuzioni_metriche", "riverberazioni", "denominatori"])

METRIC_CELLS = (
    ("temporal_max", "errore temporale massimo (Job 1)"),
    ("shape_distance", "distanza di forma (Job 1)"),
    ("event_rmse", "RMSE per evento vs riferimento"),
    ("median_reverb", "riverberazioni sulla mediana"),
    ("duty_fraction", "frazione di servizio (duty)"),
    ("gap_median_over_peak", "gap mediano / picco"),
)


def _color(record):
    return CONFIG_COLORS.get(record.get("config_task"), CANDIDATE_COLOR)


def _line_panel(identifier, title, x, series, note, xlabel="", ylabel="",
                xlim=None, hlines_light=None, extra=None):
    panel = {"type": "lines", "id": identifier, "title": title, "xlabel": xlabel,
             "ylabel": ylabel, "x": list(x), "series": series, "bands": [],
             "xlim": xlim, "note": note, "hlines_light": hlines_light or []}
    if extra:
        panel.update(extra)
    return panel


def _trace_panel(identifier, title, plot, note, color):
    return _line_panel(identifier, title, plot.get("trace_t") or [], [
        {"label": None, "y": plot.get("trace_rate") or [], "color": color, "lw": 0.7}],
        note, xlabel="Tempo (s)", ylabel="Rate (unita native)",
        xlim=[0.0, trace_utils.T_END])


def _zoom_panel(identifier, title, plot, note, color):
    return _line_panel(identifier, title, plot.get("zoom_rel") or [], [
        {"label": None, "y": plot.get("zoom_rate") or [], "color": color, "lw": 1.0}],
        note, xlabel="Tempo dal picco (s)", ylabel="Rate (unita native)",
        xlim=[-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S])


def _profile_panel(identifier, title, plot, reference_plot, label, note_prefix=""):
    grid = plot.get("profile_grid") or reference_plot.get("profile_grid") or []
    series, bands, notes = [], [], []
    if reference_plot.get("median_norm") is not None:
        series.append({"label": "Riferimento",
                       "y": list(reference_plot["median_norm"]),
                       "color": REFERENCE_COLOR, "lw": 1.5})
        if reference_plot.get("q25") is not None:
            bands.append({"label": None, "q25": list(reference_plot["q25"]),
                          "q75": list(reference_plot["q75"]),
                          "color": REFERENCE_COLOR})
    if plot.get("median_norm") is not None:
        series.append({"label": label, "y": list(plot["median_norm"]),
                       "color": CANDIDATE_COLOR, "lw": 1.6})
        if plot.get("q25") is not None:
            bands.append({"label": "banda intra-seme (q25-q75)",
                          "q25": list(plot["q25"]), "q75": list(plot["q75"]),
                          "color": CANDIDATE_COLOR})
        notes.append("riverberazioni per epoca accettata: "
                     + report.fmt(len(plot.get("reverb_positions_s") or [])))
    note = (note_prefix + " " + "; ".join(notes)).strip()
    panel = _line_panel(identifier, title, grid, series, note,
                        xlabel="Tempo dal picco (s)",
                        ylabel="(rate - baseline) / ampiezza",
                        xlim=[-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S],
                        hlines_light=[0.0, 1.0])
    panel["bands"] = bands
    return panel


def _gap_panel(identifier, title, plot, reference_plot, note):
    series = []
    if plot.get("gap_t"):
        series.append({"label": "candidato (fuori-burst)", "x": list(plot["gap_t"]),
                       "y": list(plot["gap_rate"]), "color": CANDIDATE_COLOR,
                       "lw": 0.7})
    if reference_plot.get("gap_t"):
        series.append({"label": "riferimento (fuori-burst)",
                       "x": list(reference_plot["gap_t"]),
                       "y": list(reference_plot["gap_rate"]), "color": REFERENCE_COLOR,
                       "lw": 0.7})
    return _line_panel(identifier, title, list(plot.get("gap_t") or []), series, note,
                       xlabel="Tempo (s)", ylabel="Rate (unita native)",
                       xlim=[5.1, 200.0])


def _summary_table(record, summary):
    flags = record.get("flags") or {}
    aggregate = (record.get("event") or {}).get("aggregate") or {}
    background = record.get("background") or {}
    rows = [
        ["grandezza", "valore"],
        ["configurazione", record.get("config_task")],
        ["seme (label)", "%s %s" % (record.get("label"),
                                    report.fmt(record.get("seed_index")))],
        ["stato", str(record.get("state"))],
        ["random_seed", report.fmt(record.get("random_seed"))],
        ["batch_seed", report.fmt(record.get("batch_seed"))],
        ["errore temporale massimo", report.fmt(record.get("temporal_max"))],
        ["distanza di forma", report.fmt(record.get("shape_distance"))],
        ["compatibile temporale", report.compatibility_label(
            flags.get("temporal_compatible"))],
        ["vicino sulla forma", report.compatibility_label(flags.get("shape_close"))],
        ["compatibile congiunto", report.compatibility_label(
            flags.get("joint_compatible"))],
    ]
    rows2 = [
        ["background", "valore"],
        ["frazione di servizio", report.fmt(background.get("duty_fraction"))],
        ["gap mediano / picco", report.fmt(background.get("gap_median_over_peak"))],
        ["riverberazioni (mediana)", report.reverb_count_label(
            (aggregate.get("median_profile_reverb") or {}).get("count"))],
    ]
    lines = ["conteggio riverberazioni sulla MEDIANA delle epoche accettate: "
             + report.reverb_median_label(summary),
             "valori non finiti -> n/d, mai zero inventato"]
    return {"type": "table", "id": "numeri", "title": "Valori dell'esempio",
            "rows": rows, "rows2": rows2, "lines": lines, "note": ""}


def _empty_record(config_task, seed_index, reason):
    return {"task": "%s__new%02d" % (config_task, seed_index),
            "config_task": config_task, "label": "new", "seed_index": seed_index,
            "state": "missing", "plot": {}, "flags": {}, "official": {},
            "screening_error": {}, "background": {}, "event": {},
            "trace_available": False, "trace_error": reason, "flat": {}}


def slots(records, config_task, reasons):
    """10 slot FISSI (seed 1..10) per configurazione; mancanti dichiarati."""
    by_index = {}
    for record in records:
        if record.get("config_task") == config_task and record.get("label") == "new":
            by_index[int(record.get("seed_index") or 0)] = record
    ordered = []
    for index in range(1, N_SEEDS + 1):
        record = by_index.get(index)
        if record is None:
            record = _empty_record(config_task, index,
                                   reasons.get(config_task, "task non presente "
                                                               "fra le metriche"))
        ordered.append(record)
    return ordered


def example_spec(record, reference, summary):
    label = record.get("config_task")
    reference_plot = reference.get("plot") or {}
    missing = not record.get("plot") or (
        record["plot"].get("trace_t") is None and
        record["plot"].get("median_norm") is None)
    subtitle = ("seme scelto dalla METRICA dichiarata (distanza di forma mediana "
                "dei 10 semi), non il migliore")
    if missing:
        subtitle = ("esempio non disponibile: nessuno dei 10 semi ha dati "
                    "utilizzabili (" + str(record.get("trace_error") or
                                           record.get("state")) + ")")
    panels = [
        _trace_panel("traccia_candidato", "%s: traccia completa 0-200.1 s" % label,
                     record.get("plot") or {}, "scala y propria della traccia",
                     _color(record)),
        _trace_panel("traccia_riferimento", "Riferimento: traccia completa",
                     reference_plot, "scala y propria del riferimento",
                     REFERENCE_COLOR),
        _zoom_panel("zoom_candidato", "%s: zoom di burst (-1..+3 s)" % label,
                    record.get("plot") or {}, "picco di altezza mediana",
                    _color(record)),
        _zoom_panel("zoom_riferimento", "Riferimento: zoom di burst",
                    reference_plot, "picco di altezza mediana", REFERENCE_COLOR),
        _profile_panel("profilo_normalizzato",
                       "%s: profilo normalizzato con banda intra-seme" % label,
                       record.get("plot") or {}, reference_plot, label),
        _gap_panel("background_gap", "%s: background fuori-burst 5.1-200 s" % label,
                   record.get("plot") or {}, reference_plot,
                   "duty %s | gap/picco %s" % (
                       report.fmt((record.get("background") or {}).get("duty_fraction")),
                       report.fmt((record.get("background") or {}).get(
                           "gap_median_over_peak")))),
        _summary_table(record, summary),
        _line_panel("riverberazioni_evento", "%s: riverberazioni per evento" % label,
                    (record.get("plot") or {}).get("profile_grid") or [],
                    [{"label": "mediana ricalcolata",
                      "y": (record.get("plot") or {}).get("median_norm") or [],
                      "color": CANDIDATE_COLOR, "lw": 1.5}],
                    "linee verticali = picchi accettati per epoca",
                    xlabel="Tempo dal picco (s)", ylabel="normalizzato",
                    xlim=[-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S],
                    hlines_light=[0.0, 1.0]),
    ]
    panels[7]["vlines"] = [float(value) for value in
                           (record.get("plot") or {}).get("reverb_positions_s")
                           or []][:120]
    return {"kind": "candidate", "key": "esempio_" + label, "arm": label, "grid": [4, 2],
            "title": "Esempio %s | %s" % (label, record.get("task")),
            "subtitle": subtitle, "panels": panels,
            "notes": ["Ampiezze native non calibrate fra riferimento e candidato: si "
                      "confrontano forma e distribuzione, non l'ampiezza assoluta.",
                      "I burst spontanei non devono coincidere nel tempo: confronto "
                      "statistico, non di fase."]}


def _slot_series(record, key_x, key_y):
    plot = record.get("plot") or {}
    x = plot.get(key_x)
    y = plot.get(key_y)
    if x is None or y is None:
        return [], []
    return list(x), list(y)


def _cell_for(record, x, series, reference_color=None, has_data=None,
              subtitle=None):
    return {"title": record.get("task") or record.get("config_task"),
            "subtitle": subtitle if subtitle is not None else (
                "seme %s | stato %s | distanza %s" % (
                    report.fmt(record.get("seed_index")), record.get("state"),
                    report.fmt(record.get("shape_distance")))),
            "has_data": bool(has_data if has_data is not None else series),
            "x": x, "series": series}


def trace_gallery_spec(slot_records, reference, summary):
    """Vista per-seme della TRACCIA COMPLETA (10 slot fissi + riferimento)."""
    reference_plot = reference.get("plot") or {}
    ref_x, ref_y = _slot_series({"plot": reference_plot}, "trace_t", "trace_rate")
    cells = [_cell_for({"task": "riferimento", "config_task": "riferimento",
                        "plot": reference_plot},
                       ref_x,
                       [{"label": None, "y": ref_y, "color": REFERENCE_COLOR,
                         "lw": 0.7}] if ref_x else [],
                       subtitle="riferimento (traccia completa, scala propria)")]
    for record in slot_records:
        x, y = _slot_series(record, "trace_t", "trace_rate")
        series = ([{"label": None, "y": y, "color": _color(record), "lw": 0.7}]
                  if x else [])
        subtitle = ("seme %s | stato %s" % (report.fmt(record.get("seed_index")),
                                            record.get("state"))
                    if x else "SEME MANCANTE: " + str(record.get("trace_error") or
                                                      record.get("state")))
        cells.append(_cell_for(record, x, series, subtitle=subtitle))
    return {"kind": "grid", "key": "tracce_seed_" + summary["task"], "columns": 4,
            "title": ("%s: tracce complete per-seme (10 slot fissi + riferimento)"
                      % summary["task"]),
            "xlabel": "Tempo (s)", "ylabel": "Rate (unita native)",
            "xlim": [0.0, trace_utils.T_END], "cells": cells,
            "notes": ["Ampiezze native non calibrate; i pannelli grigi sono slot "
                      "senza traccia con il motivo dichiarato."]}


def zoom_gallery_spec(slot_records, reference, summary):
    """Vista per-seme dello ZOOM di burst (10 slot fissi + riferimento)."""
    reference_plot = reference.get("plot") or {}
    ref_x, ref_y = _slot_series({"plot": reference_plot}, "zoom_rel", "zoom_rate")
    cells = [_cell_for({"task": "riferimento", "config_task": "riferimento",
                        "plot": reference_plot},
                       ref_x,
                       [{"label": None, "y": ref_y, "color": REFERENCE_COLOR,
                         "lw": 1.0}] if ref_x else [],
                       subtitle="riferimento (zoom di burst)")]
    for record in slot_records:
        x, y = _slot_series(record, "zoom_rel", "zoom_rate")
        series = ([{"label": None, "y": y, "color": _color(record), "lw": 1.0}]
                  if x else [])
        subtitle = ("seme %s | picco t=%s s" % (
            report.fmt(record.get("seed_index")),
            report.fmt((record.get("plot") or {}).get("peak_time_s")))
            if x else "SEME MANCANTE: " + str(record.get("trace_error") or
                                              record.get("state")))
        cells.append(_cell_for(record, x, series, subtitle=subtitle))
    return {"kind": "grid", "key": "zoom_seed_" + summary["task"], "columns": 4,
            "title": "%s: zoom di burst per-seme (10 slot fissi + riferimento)"
                     % summary["task"],
            "xlabel": "Tempo dal picco (s)", "ylabel": "Rate (unita native)",
            "xlim": [-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S],
            "cells": cells,
            "notes": ["Picco scelto per altezza mediana, mai per somiglianza col "
                      "riferimento; i burst spontanei non sono allineati in fase."]}


def gallery_spec(slot_records, reference, summary):
    """Galleria dei profili normalizzati con 10 slot fissi + riferimento."""
    reference_plot = reference.get("plot") or {}
    grid = reference_plot.get("profile_grid") or []
    reference_median = reference_plot.get("median_norm")
    cells = [{"title": "riferimento",
              "subtitle": "riferimento (mediana ricalcolata, banda q25-q75)",
              "has_data": reference_median is not None, "x": list(grid),
              "series": ([{"label": None, "y": list(reference_median),
                           "color": REFERENCE_COLOR, "lw": 1.0}]
                         if reference_median is not None else [])}]
    available = 0
    for record in slot_records:
        plot = record.get("plot") or {}
        series = []
        if reference_median is not None:
            series.append({"label": None, "y": list(reference_median),
                           "color": REFERENCE_COLOR, "lw": 0.9})
        if plot.get("median_norm") is not None:
            available += 1
            series.append({"label": None, "y": list(plot["median_norm"]),
                           "color": _color(record), "lw": 1.2})
        subtitle = ("seme %s | distanza %s" % (report.fmt(record.get("seed_index")),
                                               report.fmt(record.get("shape_distance")))
                    if plot.get("median_norm") is not None
                    else "PROFILO NON DISPONIBILE: " + str(
                        record.get("state") or record.get("trace_error")))
        cells.append({"title": record.get("task"), "subtitle": subtitle,
                      "has_data": plot.get("median_norm") is not None,
                      "x": list(grid), "series": series})
    return {"kind": "grid", "key": "galleria_seed_" + summary["task"],
            "columns": 4,
            "title": "%s: profili normalizzati per-seme (10 slot fissi; %d con "
                     "profilo)" % (summary["task"], available),
            "xlabel": "Tempo dal picco (s)", "ylabel": "normalizzato",
            "xlim": [-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S],
            "cells": cells,
            "notes": ["Nero = riferimento; colore = configurazione; profili "
                      "RICALCOLATI (non salvati).",
                      "Nessun pannello 'solo il migliore': la galleria mostra tutti "
                      "e 10 gli slot."]}


def _metric_value(record, metric):
    if metric == "event_rmse":
        return ((record.get("event") or {}).get("aggregate") or {}).get(
            "event_rmse_vs_reference", {}).get("median")
    if metric == "median_reverb":
        return (((record.get("event") or {}).get("aggregate") or {}).get(
            "median_profile_reverb") or {}).get("count")
    if metric == "duty_fraction":
        return (record.get("background") or {}).get("duty_fraction")
    if metric == "gap_median_over_peak":
        return (record.get("background") or {}).get("gap_median_over_peak")
    return record.get(metric)


def distributions_spec(config_slots, config_summaries, reference):
    cells = []
    reference_values = {"event_rmse": None,
                        "median_reverb": ((reference.get("event") or {}).get(
                            "aggregate") or {}).get("median_profile_reverb", {}).get(
                                "count"),
                        "duty_fraction": (reference.get("background") or {}).get(
                            "duty_fraction"),
                        "gap_median_over_peak": (reference.get("background") or {}).get(
                            "gap_median_over_peak")}
    for metric, title in METRIC_CELLS:
        series = []
        for summary in config_summaries:
            slots_for_config = config_slots.get(summary["task"]) or []
            series.append({"label": summary["task"],
                           "color": CONFIG_COLORS.get(summary["task"], CANDIDATE_COLOR),
                           "y": [report.number_or_none(_metric_value(record, metric))
                                 for record in slots_for_config]})
        reference_value = reference_values.get(metric)
        if reference_value is not None:
            series.append({"label": "riferimento", "color": REFERENCE_COLOR,
                           "y": [reference_value] + [None] * (N_SEEDS - 1)})
        series = [item for item in series
                  if any(value is not None for value in item["y"])]
        cells.append({"title": title, "subtitle": "riferimento: %s"
                      % report.fmt(reference_value), "has_data": bool(series),
                      "x": list(range(1, N_SEEDS + 1)), "series": series})
    return {"kind": "grid", "key": "distribuzioni_metriche", "columns": 3,
            "title": "Distribuzioni fra i 10 semi, per configurazione "
                     "(riferimento descrittivo)",
            "xlabel": "indice del seme", "ylabel": "valore", "cells": cells,
            "notes": ["Con 10 semi NON si dichiara significativita' statistica: si "
                      "leggono mediana e dispersione.",
                      "Il riferimento e' descrittivo, NON una decima realizzazione "
                      "indipendente."]}


def reverb_series(slots_for_config):
    counts = []
    for record in slots_for_config:
        value = (((record.get("event") or {}).get("aggregate") or {}).get(
            "median_profile_reverb") or {}).get("count")
        counts.append(report.number_or_none(value))
    return counts


def reverb_spec(config_slots, config_summaries, reference):
    cells = []
    for summary in config_summaries:
        counts = reverb_series(config_slots.get(summary["task"]) or [])
        series = ([{"label": "conteggio mediana",
                    "color": CONFIG_COLORS.get(summary["task"], CANDIDATE_COLOR),
                    "y": counts}] if any(value is not None for value in counts)
                  else [])
        cells.append({"title": summary["task"],
                      "subtitle": report.reverb_subtitle(summary),
                      "has_data": bool(series), "x": list(range(1, N_SEEDS + 1)),
                      "series": series})
    reference_count = ((reference.get("event") or {}).get("aggregate") or {}).get(
        "median_profile_reverb", {}).get("count")
    return {"kind": "grid", "key": "riverberazioni", "columns": 3,
            "title": "Riverberazioni sulla MEDIANA delle epoche accettate (per seme)",
            "xlabel": "indice del seme", "ylabel": "conteggio", "cells": cells,
            "notes": ["Un conteggio 0 e' un valore valido (dato calcolato), NON un "
                      "mancante: resta '0', non 'n/d'.",
                      "Riferimento (mediana ricalcolata): %s. Misura esplorativa, "
                      "non prova biologica." % report.fmt(reference_count)]}


def denominators_spec(config_summaries):
    cells = []
    keys = ("planned", "prepared", "attempted", "analyzed", "early_stopped",
            "failed", "timeout", "missing", "qc_comparable")
    for summary in config_summaries:
        denominators = summary.get("denominators") or {}
        values = [report.number_or_none(denominators.get(key)) for key in keys]
        cells.append({"title": summary["task"],
                      "subtitle": " | ".join("%s=%s" % (key, report.fmt(
                          denominators.get(key))) for key in keys),
                      "has_data": True, "x": list(range(1, len(keys) + 1)),
                      "series": [{"label": "task", "color": CONFIG_COLORS.get(
                          summary["task"], CANDIDATE_COLOR), "y": values}]})
    return {"kind": "grid", "key": "denominatori", "columns": 3,
            "title": "Denominatori per configurazione (10 semi nuovi ciascuna)",
            "xlabel": "categoria (ordine nel sottotitolo)", "ylabel": "numero di task",
            "cells": cells,
            "notes": ["Nessuna esclusione favorevole: planned/prepared/attempted/"
                      "completed/early/failed/timeout/missing sono contati a parte."]}


def make_all(out, records, config_summaries, reference, configs, tasks=None):
    out = Path(out)
    figures_dir = out / "figure"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reasons = {}
    for record in records:
        if not record.get("trace_available"):
            reasons.setdefault(record.get("config_task"),
                               str(record.get("trace_error") or record.get("state")))
    config_slots = {}
    for summary in config_summaries:
        config_slots[summary["task"]] = slots(records, summary["task"], reasons)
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

    for summary in config_summaries:
        task = summary["task"]
        slots_for_config = config_slots[task]
        median_seed = _median_seed(slots_for_config)
        spec = example_spec(median_seed, reference, summary)
        render_into(spec, figures_dir / ("esempio_%s.png" % task),
                    figures_dir / ("esempio_%s.pdf" % task),
                    {"kind": "candidate", "task": median_seed.get("task"),
                     "figure_id": "esempio_" + task})
        for spec, name in ((gallery_spec(slots_for_config, reference, summary),
                            "galleria_seed_"),
                           (trace_gallery_spec(slots_for_config, reference, summary),
                            "tracce_seed_"),
                           (zoom_gallery_spec(slots_for_config, reference, summary),
                            "zoom_seed_")):
            render_into(spec, figures_dir / (name + task + ".png"),
                        figures_dir / (name + task + ".pdf"),
                        {"kind": "grid", "key": spec["key"],
                         "figure_id": name + task})
    render_into(distributions_spec(config_slots, config_summaries, reference),
                figures_dir / "distribuzioni_metriche.png",
                figures_dir / "distribuzioni_metriche.pdf",
                {"kind": "grid", "key": "distribuzioni_metriche",
                 "figure_id": "distribuzioni_metriche"})
    render_into(reverb_spec(config_slots, config_summaries, reference),
                figures_dir / "riverberazioni.png",
                figures_dir / "riverberazioni.pdf",
                {"kind": "grid", "key": "riverberazioni", "figure_id": "riverberazioni"})
    render_into(denominators_spec(config_summaries),
                figures_dir / "denominatori.png",
                figures_dir / "denominatori.pdf",
                {"kind": "grid", "key": "denominatori", "figure_id": "denominatori"})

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


def _median_seed(slot_records):
    """Seme con distanza di forma MEDIANA fra gli slot con dati (non il migliore)."""
    usable = [record for record in slot_records
              if (record.get("plot") or {}).get("trace_t") is not None
              or (record.get("plot") or {}).get("median_norm") is not None]
    if not usable:
        return slot_records[0]
    usable.sort(key=lambda item: (report.number_or_none(item.get("shape_distance"))
                                  if item.get("shape_distance") is not None
                                  else float("inf"), str(item.get("task"))))
    return usable[len(usable) // 2]
