#!/usr/bin/env python3
"""Figure del round locale OAT con le regole corrette.

- `dose_risposta`: una cella per famiglia di dosi, con gli assi mediani (T, S, D,
  L) contro la dose; x = 0 e' il centro;
- `zoom_fase_a_<config>`: zoom dei burst per ogni configurazione sui 7 semi;
- `tradeoff_selezione`: i cinque assi di selezione per configurazione, con il
  fronte di Pareto evidenziato; etichettata come ESPLORATIVA;
- `distribuzioni_screening`: i cinque assi per configurazione (mediana sui 3
  semi) con il centro come confronto;
- `validazione_paired`: differenze appaiate per-seme dei candidati contro il
  centro sui 7 semi di validazione (solo se la fase B e' girata);
- gallerie a SLOT FISSI (7 per la validazione, 3 per lo screening virtuale) con
  pannelli mancanti espliciti.

Il rendering usa `plot_figures.render` (matplotlib sull'HPC, Pillow per la QA
locale) e registra backend e pannelli in `figures_index.json`.
"""
import traceback
from pathlib import Path

import numpy as np

import json_safe
import locale_protocol as lp
import oat_selection as sel
import plot_figures
import report_locale as report
import trace_utils

REFERENCE_COLOR = "#111111"
CENTER_COLOR = "#e45756"
CANDIDATE_COLOR = "#1f6feb"
SELECTED_COLOR = "#2e7d32"

SCREEN_SEEDS = int(lp.SCREEN_DESIGN["n_pairs"])
VALID_SEEDS = int(lp.VALIDATION_DESIGN["n_pairs"])
AXES = tuple(lp.SELECTION["axes"])
AXIS_LABELS = {"T": "errore temporale massimo", "S": "distanza di forma",
               "L": "late_area_fraction (scarto/0.1)",
               "G": "gap mediano/picco (scarto/0.05)",
               "D": "duty fraction (scarto/0.05)"}

STAGE1_FIGURES = ("dose_risposta", "tradeoff_selezione",
                  "distribuzioni_screening", "riverberazioni", "denominatori")


def color_for(config_id, selected):
    if config_id == "center_0018":
        return CENTER_COLOR
    if config_id in (selected or []):
        return SELECTED_COLOR
    return CANDIDATE_COLOR


def mandatory_figures(selected, validation_ran, config_ids=()):
    figures = list(STAGE1_FIGURES)
    figures.extend("zoom_fase_a_" + config_id for config_id in config_ids)
    if validation_ran:
        figures.append("validazione_paired")
        for config_id in ["center_0018"] + list(selected or []):
            figures.append("galleria_validazione_" + config_id)
            figures.append("zoom_validazione_" + config_id)
    return tuple(figures)


def _line_panel(identifier, title, x, series, note, xlabel="", ylabel="",
                xlim=None, hlines_light=None):
    return {"type": "lines", "id": identifier, "title": title, "xlabel": xlabel,
            "ylabel": ylabel, "x": list(x), "series": series, "bands": [],
            "xlim": xlim, "note": note, "hlines_light": hlines_light or []}


def _median(values):
    finite = [float(value) for value in values
              if value is not None and np.isfinite(float(value))]
    if len(finite) != len(values) or not finite:
        return None
    return float(np.median(finite))


def _has_finite(values):
    return any(value is not None and np.isfinite(float(value))
               for value in (values or []))


def _finite_series(series):
    """Tiene solo le serie con almeno un valore finito.

    Un pannello senza serie disegnabili resta dichiarato (pannello grigio con il
    motivo) invece di far fallire il renderer: le figure mancanti sarebbero un
    buco silenzioso, non un'informazione.
    """
    return [item for item in (series or []) if _has_finite(item.get("y"))]


def sensitivity_rows(records, configs):
    """Delta mediano variante-centro per dimensione e direzione (3 semi appaiati)."""
    center_rows = [record for record in records
                   if record["config_id"] == "center_0018"]
    center_axes = {axis: _median([(record.get("components") or {}).get(axis)
                                  for record in center_rows]) for axis in AXES}
    rows = []
    for config in configs:
        if config["kind"] != "variant":
            continue
        subset = [record for record in records
                  if record["config_id"] == config["config_id"]]
        axes = {axis: _median([(record.get("components") or {}).get(axis)
                               for record in subset]) for axis in AXES}
        rows.append({"config_id": config["config_id"],
                     "dimension_index": config["dimension_index"],
                     "dimension_name": config["dimension_name"],
                     "direction": config["direction"],
                     "requested_delta": config["requested_delta"],
                     "actual_delta": config["actual_delta"],
                     "clamped": config["clamped"],
                     "axes": axes,
                     "delta_vs_center": {
                         axis: (None if axes[axis] is None
                                or center_axes[axis] is None
                                else axes[axis] - center_axes[axis])
                         for axis in AXES}})
    return center_axes, rows


DOSE_AXES = (("T", "#c0392b"), ("S", "#1f6feb"), ("D", "#2e7d32"), ("L", "#8e44ad"))


def dose_spec(records, configs):
    """Curve dose-risposta per famiglia: asse mediano (7 semi) contro la dose.

    La dose e' la frazione della larghezza del prior del PRIMO passo della
    configurazione (per le combinazioni b+tau_w e' la dose di b); x = 0 e' il
    centro. Valori piu' bassi sono migliori su tutti gli assi.
    """
    def median_axes(config_id):
        subset = [record for record in records if record["config_id"] == config_id]
        return {axis: _median([(record.get("components") or {}).get(axis)
                               for record in subset]) for axis, _ in DOSE_AXES}

    center = median_axes("center_0018")
    families = []
    for config in configs:
        if config["kind"] == "variant" and config.get("family") not in families:
            families.append(config.get("family"))
    cells = []
    for family in families:
        members = sorted([config for config in configs
                          if config["kind"] == "variant"
                          and config.get("family") == family],
                         key=lambda item: item["steps"][0]["fraction_of_prior_width"])
        x = [0.0] + [item["steps"][0]["fraction_of_prior_width"] for item in members]
        values = [center] + [median_axes(item["config_id"]) for item in members]
        series = _finite_series([
            {"label": axis, "color": color, "y": [row[axis] for row in values]}
            for axis, color in DOSE_AXES])
        outside = [item["config_id"] for item in members if item.get("outside_prior")]
        cells.append({
            "title": str(family),
            "subtitle": ("rosso T, blu S, verde D, viola L" +
                         (" | OLTRE IL PRIOR: " + ", ".join(outside) if outside
                          else "")),
            "has_data": bool(series), "x": x if series else [], "series": series})
    return {"kind": "grid", "key": "dose_risposta", "columns": 3,
            "title": ("Dose-risposta: assi mediani sui %d semi appaiati (x = 0 e' il "
                      "centro 0018)" % SCREEN_SEEDS),
            "xlabel": "passo come frazione della larghezza del prior",
            "ylabel": "valore dell'asse (piu' basso = meglio)",
            "cells": cells,
            "notes": ["T e S sono le metriche congelate del Job 1 (soglia descrittiva "
                      "1); D e L sono gli scarti scalati di duty e area tardiva.",
                      "Per b+tau_w la x e' la dose di b. Un asse non calcolabile resta "
                      "assente, mai zero."]}


def _config_axis_series(records, configs, axis, selected, center_only=False):
    series = []
    identifiers = [config["config_id"] for config in configs]
    values = []
    for config_id in identifiers:
        subset = [record for record in records if record["config_id"] == config_id]
        values.append(_median([(record.get("components") or {}).get(axis)
                               for record in subset]))
    x = list(range(len(identifiers)))
    drawn = [{"label": "configurazioni", "x": x, "y": values,
              "color": CANDIDATE_COLOR, "lw": 0.8}]
    if selected:
        positions = [identifiers.index(config_id) for config_id in selected
                     if config_id in identifiers]
        highlighted = [None] * len(identifiers)
        for position in positions:
            highlighted[position] = values[position]
        drawn.append({"label": "selezionati (fronte)", "x": x, "y": highlighted,
                      "color": SELECTED_COLOR, "lw": 2.0})
    if "center_0018" in identifiers:
        position = identifiers.index("center_0018")
        highlighted = [None] * len(identifiers)
        highlighted[position] = values[position]
        drawn.append({"label": "centro 0018", "x": x, "y": highlighted,
                      "color": CENTER_COLOR, "lw": 2.0})
    return _finite_series(drawn)


def tradeoff_spec(records, configs, selection):
    selected = list(selection.get("selected") or [])
    panels = []
    for axis in AXES:
        panels.append(_line_panel(
            "asse_" + axis, "Asse %s: %s" % (axis, AXIS_LABELS[axis]),
            list(range(len(configs))),
            _config_axis_series(records, configs, axis, selected),
            "ordine = piano OAT (centro, poi d01-, d01+, d02-, ...)",
            xlabel="indice della configurazione", ylabel=AXIS_LABELS[axis],
            hlines_light=[1.0] if axis in ("T", "S") else None))
    return {"kind": "candidate", "key": "tradeoff_selezione", "grid": [2, 3],
            "title": "Trade-off di selezione (ESPLORATIVO): frontiera di Pareto sui "
                     "5 assi",
            "subtitle": "T e S sono congelati del Job 1; L, G e D sono scale "
                        "esplorative dichiarate prima del run.",
            "panels": panels,
            "notes": ["Etichetta ESPLORATIVA: la selezione non e' un criterio "
                      "biologico e non prova il supporto congiunto.",
                      "Selezionati: " + (", ".join(selected) if selected
                                         else "nessuno (selezione vuota)") + "."]}


def distributions_spec(records, configs):
    cells = []
    for axis in AXES:
        series = _config_axis_series(records, configs, axis, [])
        has_data = bool(series)
        cells.append({"title": AXIS_LABELS[axis],
                      "subtitle": "mediana sui %d semi di screening" % SCREEN_SEEDS,
                      "has_data": has_data,
                      "x": list(range(len(configs))) if has_data else [],
                      "series": series})
    return {"kind": "grid", "key": "distribuzioni_screening", "columns": 3,
            "title": "Assi di screening per configurazione (mediana sui 3 semi)",
            "xlabel": "indice della configurazione", "ylabel": "valore dell'asse",
            "cells": cells,
            "notes": ["Nessuna soglia di successo nuova: T e S restano flag "
                      "descrittivi; L, G e D sono scale esplorative di selezione.",
                      "Un asse non calcolabile resta assente dal grafico e 'n/d' "
                      "nella tabella."]}


def _reverb_value(record):
    return (((record.get("event") or {}).get("aggregate") or {}).get(
        "median_profile_reverb") or {}).get("count")


def reverb_spec(records, configs, selection):
    identifiers = ["center_0018"] + list(selection.get("selected") or [])
    cells = []
    for config_id in identifiers:
        subset = sorted([record for record in records
                         if record["config_id"] == config_id],
                        key=lambda row: int(row.get("seed_index") or 0))
        values = [report.number_or_none(_reverb_value(record)) for record in subset]
        series = ([{"label": "conteggio mediana", "color": color_for(
            config_id, selection.get("selected")), "y": values}]
                  if any(value is not None for value in values) else [])
        cells.append({"title": config_id,
                      "subtitle": "%d slot di screening" % SCREEN_SEEDS,
                      "has_data": bool(series),
                      "x": list(range(1, len(subset) + 1)), "series": series})
    return {"kind": "grid", "key": "riverberazioni", "columns": 3,
            "title": "Riverberazioni sulla MEDIANA delle epoche accettate",
            "xlabel": "indice del seme di screening", "ylabel": "conteggio",
            "cells": cells,
            "notes": ["Un conteggio 0 e' un valore valido (dato calcolato), NON un "
                      "mancante.",
                      "Misura esplorativa, non prova biologica."]}


def denominators_spec(screening_summaries, validation_summaries):
    cells = []
    groups = [("screening", screening_summaries),
              ("validazione", validation_summaries)]
    keys = ("planned", "prepared", "attempted", "analyzed", "insufficient_bursts",
            "early_stopped", "failed", "timeout", "missing")
    for label, summaries in groups:
        for summary in summaries:
            denominators = summary.get("denominators") or {}
            values = [report.number_or_none(denominators.get(key)) for key in keys]
            cells.append({"title": "%s / %s" % (label, summary.get("config_id")),
                          "subtitle": " | ".join("%s=%s" % (key, report.fmt(
                              denominators.get(key))) for key in keys),
                          "has_data": True, "x": list(range(1, len(keys) + 1)),
                          "series": [{"label": "task", "color": CANDIDATE_COLOR,
                                      "y": values}]})
    return {"kind": "grid", "key": "denominatori", "columns": 3,
            "title": "Denominatori per stadio e configurazione",
            "xlabel": "categoria (ordine nel sottotitolo)", "ylabel": "numero di task",
            "cells": cells,
            "notes": ["Nessuna esclusione favorevole: planned/prepared/attempted/"
                      "analyzed/insufficient/early/failed/timeout/missing a parte."]}


def _per_seed(records, config_id, label="valid"):
    subset = [record for record in records if record.get("label") == label
              and record["config_id"] == config_id]
    return sorted(subset, key=lambda row: int(row.get("seed_index") or 0))


def _empty_slot(config_id, seed_index, reason, label):
    return {"task": "%s__%s%02d" % (config_id, "v" if label == "valid" else "s",
                                    seed_index),
            "config_id": config_id, "label": label, "seed_index": seed_index,
            "state": "missing", "plot": {}, "flags": {}, "official": {},
            "screening_error": {}, "background": {}, "event": {},
            "trace_available": False, "trace_error": reason, "flat": {},
            "components": {}}


def slots(records, config_id, label, n_seeds, reasons=None):
    reasons = reasons or {}
    by_index = {int(record.get("seed_index") or 0): record
                for record in records
                if record["config_id"] == config_id
                and record.get("label") == label}
    ordered = []
    for index in range(1, n_seeds + 1):
        record = by_index.get(index)
        if record is None:
            record = _empty_slot(config_id, index,
                                 reasons.get(config_id, "task non presente fra le "
                                             "metriche"), label)
        ordered.append(record)
    return ordered


def _cell(record, x, series, subtitle):
    return {"title": record.get("task") or record.get("config_id"),
            "subtitle": subtitle, "has_data": bool(series), "x": x,
            "series": series}


def trace_gallery_spec(slot_records, reference, config_id, selected):
    reference_plot = reference.get("plot") or {}
    ref_x = reference_plot.get("trace_t") or []
    ref_y = reference_plot.get("trace_rate") or []
    cells = [_cell({"task": "riferimento", "config_id": "riferimento"},
                   list(ref_x),
                   ([{"label": None, "y": list(ref_y), "color": REFERENCE_COLOR,
                      "lw": 0.7}] if ref_x else []),
                   "riferimento (traccia completa)")]
    for record in slot_records:
        plot = record.get("plot") or {}
        x, y = plot.get("trace_t"), plot.get("trace_rate")
        series = ([{"label": None, "y": list(y),
                    "color": color_for(record["config_id"], selected), "lw": 0.7}]
                  if x and y else [])
        subtitle = ("seme %s | stato %s" % (report.fmt(record.get("seed_index")),
                                            record.get("state"))
                    if series else "SLOT MANCANTE: " + str(
                        record.get("trace_error") or record.get("state")))
        cells.append(_cell(record, list(x or []), series, subtitle))
    return {"kind": "grid", "key": "galleria_validazione_" + config_id, "columns": 4,
            "title": ("%s: tracce complete di validazione (%d slot fissi + "
                      "riferimento)" % (config_id, len(slot_records))),
            "xlabel": "Tempo (s)", "ylabel": "Rate (unita native)",
            "xlim": [0.0, trace_utils.T_END], "cells": cells,
            "notes": ["Ampiezze native non calibrate; i pannelli grigi sono slot "
                      "senza traccia con il motivo dichiarato."]}


def zoom_gallery_spec(slot_records, reference, config_id, selected):
    reference_plot = reference.get("plot") or {}
    ref_x = reference_plot.get("zoom_rel") or []
    ref_y = reference_plot.get("zoom_rate") or []
    cells = [_cell({"task": "riferimento", "config_id": "riferimento"},
                   list(ref_x),
                   ([{"label": None, "y": list(ref_y), "color": REFERENCE_COLOR,
                      "lw": 1.0}] if ref_x else []),
                   "riferimento (zoom di burst)")]
    for record in slot_records:
        plot = record.get("plot") or {}
        x, y = plot.get("zoom_rel"), plot.get("zoom_rate")
        series = ([{"label": None, "y": list(y),
                    "color": color_for(record["config_id"], selected), "lw": 1.0}]
                  if x and y else [])
        subtitle = ("seme %s | picco t=%s s" % (
            report.fmt(record.get("seed_index")),
            report.fmt(plot.get("peak_time_s"))) if series
            else "SLOT MANCANTE: " + str(record.get("trace_error")
                                         or record.get("state")))
        cells.append(_cell(record, list(x or []), series, subtitle))
    return {"kind": "grid", "key": "zoom_validazione_" + config_id, "columns": 4,
            "title": ("%s: zoom di burst di validazione (%d slot fissi + "
                      "riferimento)" % (config_id, len(slot_records))),
            "xlabel": "Tempo dal picco (s)", "ylabel": "Rate (unita native)",
            "xlim": [-trace_utils.EPOCH_PRE_S, trace_utils.EPOCH_POST_S],
            "cells": cells,
            "notes": ["Picco scelto per altezza mediana, mai per somiglianza col "
                      "riferimento."]}


def _median_iqr_cells(deltas):
    """Celle `mediana [q25, q75]` e `n` sui soli delta finiti; vuoto = 'n/d'."""
    if not deltas:
        return ["n/d", "0"]
    q25, q50, q75 = np.percentile(np.asarray(deltas, dtype=float), [25, 50, 75])
    return ["%.3g [%.3g, %.3g]" % (q50, q25, q75), str(len(deltas))]


def paired_validation_spec(records, selection):
    identifiers = ["center_0018"] + list(selection.get("selected") or [])
    by_config = {config_id: _per_seed(records, config_id) for config_id in identifiers}
    center = {int(record.get("seed_index") or 0): record
              for record in by_config.get("center_0018", [])}
    panels = []
    table_rows = []
    for axis in AXES:
        series = []
        for config_id in identifiers:
            if config_id == "center_0018":
                continue
            deltas, xs = [], []
            for record in by_config.get(config_id, []):
                index = int(record.get("seed_index") or 0)
                other = center.get(index)
                if other is None:
                    continue
                a = (other.get("components") or {}).get(axis)
                b = (record.get("components") or {}).get(axis)
                if a is None or b is None:
                    continue
                delta = float(b) - float(a)
                if not np.isfinite(delta):
                    continue
                xs.append(index)
                deltas.append(delta)
            table_rows.append([axis, config_id] + _median_iqr_cells(deltas))
            if xs:
                series.append({"label": config_id + " - centro",
                               "color": color_for(config_id,
                                                  selection.get("selected")),
                               "x": xs, "y": deltas})
        panels.append(_line_panel(
            "paired_" + axis, "Delta per-seme: %s" % AXIS_LABELS[axis],
            list(range(1, VALID_SEEDS + 1)), series,
            "delta = candidato - centro sugli stessi 7 semi",
            xlabel="indice del seme di validazione", ylabel="delta",
            xlim=[0.5, VALID_SEEDS + 0.5]))
    if not table_rows:
        # Selezione vuota: una riga esplicita, mai una tabella senza righe
        # (matplotlib.table fallisce su cellText vuoto e la figura sparirebbe).
        table_rows.append(["-", "nessun candidato selezionato", "n/d", "0"])
    panels.append({"type": "table", "id": "tabella_paired",
                   "title": "Mediane/IQR delle differenze appaiate",
                   "rows": [["asse", "candidato", "mediana [IQR]", "n"]]
                   + table_rows,
                   "rows2": [], "lines": ["differenze appaiate: nessuna "
                                          "significativita' con 7 semi"],
                   "note": ""})
    return {"kind": "candidate", "key": "validazione_paired", "grid": [3, 3],
            "title": "Validazione: differenze appaiate candidato-centro sui 7 semi",
            "subtitle": "Il confronto primario e' SOLO sui 7 semi di validazione; lo "
                        "screening resta separato.",
            "panels": panels,
            "notes": ["Con 7 coppie appaiate NON si dichiara significativita' "
                      "statistica: si leggono mediana, IQR e n.",
                      "Un delta mancante resta assente dal grafico e 'n/d' nella "
                      "tabella."]}


def make_all(out, records, screening_summaries, validation_summaries, reference,
             configs, selection, validation_ran, selected=None):
    out = Path(out)
    figures_dir = out / "figure"
    figures_dir.mkdir(parents=True, exist_ok=True)
    selected = list(selection.get("selected") or []) if selected is None else selected
    mandatory = mandatory_figures(selected, validation_ran,
                                  [config["config_id"] for config in configs])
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

    screening_records = [record for record in records
                         if record.get("label") == "screen"]
    render_into(dose_spec(screening_records, configs),
                figures_dir / "dose_risposta.png",
                figures_dir / "dose_risposta.pdf",
                {"kind": "grid", "key": "dose_risposta",
                 "figure_id": "dose_risposta"})
    screen_reasons = {}
    for record in screening_records:
        if not record.get("trace_available"):
            screen_reasons.setdefault(record["config_id"],
                                      str(record.get("trace_error")
                                          or record.get("state")))
    for config in configs:
        config_id = config["config_id"]
        slot_records = slots(screening_records, config_id, "screen", SCREEN_SEEDS,
                             screen_reasons)
        spec = zoom_gallery_spec(slot_records, reference, config_id, selected)
        spec["key"] = "zoom_fase_a_" + config_id
        spec["title"] = ("%s (%s): zoom di burst della fase A (%d slot fissi + "
                         "riferimento)" % (config_id, config.get("label") or "",
                                           len(slot_records)))
        render_into(spec, figures_dir / ("zoom_fase_a_%s.png" % config_id),
                    figures_dir / ("zoom_fase_a_%s.pdf" % config_id),
                    {"kind": "grid", "key": "zoom_fase_a_" + config_id,
                     "figure_id": "zoom_fase_a_" + config_id})
    render_into(tradeoff_spec(screening_records, configs, selection),
                figures_dir / "tradeoff_selezione.png",
                figures_dir / "tradeoff_selezione.pdf",
                {"kind": "candidate", "key": "tradeoff_selezione",
                 "figure_id": "tradeoff_selezione"})
    render_into(distributions_spec(screening_records, configs),
                figures_dir / "distribuzioni_screening.png",
                figures_dir / "distribuzioni_screening.pdf",
                {"kind": "grid", "key": "distribuzioni_screening",
                 "figure_id": "distribuzioni_screening"})
    render_into(reverb_spec(screening_records, configs, selection),
                figures_dir / "riverberazioni.png",
                figures_dir / "riverberazioni.pdf",
                {"kind": "grid", "key": "riverberazioni", "figure_id": "riverberazioni"})
    render_into(denominators_spec(screening_summaries, validation_summaries),
                figures_dir / "denominatori.png",
                figures_dir / "denominatori.pdf",
                {"kind": "grid", "key": "denominatori", "figure_id": "denominatori"})

    if validation_ran:
        validation_records = [record for record in records
                              if record.get("label") == "valid"]
        render_into(paired_validation_spec(validation_records, selection),
                    figures_dir / "validazione_paired.png",
                    figures_dir / "validazione_paired.pdf",
                    {"kind": "candidate", "key": "validazione_paired",
                     "figure_id": "validazione_paired"})
        reasons = {}
        for record in validation_records:
            if not record.get("trace_available"):
                reasons.setdefault(record["config_id"],
                                   str(record.get("trace_error") or record.get("state")))
        for config_id in ["center_0018"] + selected:
            slot_records = slots(validation_records, config_id, "valid", VALID_SEEDS,
                                 reasons)
            render_into(trace_gallery_spec(slot_records, reference, config_id, selected),
                        figures_dir / ("galleria_validazione_%s.png" % config_id),
                        figures_dir / ("galleria_validazione_%s.pdf" % config_id),
                        {"kind": "grid", "key": "galleria_validazione_" + config_id,
                         "figure_id": "galleria_validazione_" + config_id})
            render_into(zoom_gallery_spec(slot_records, reference, config_id, selected),
                        figures_dir / ("zoom_validazione_%s.png" % config_id),
                        figures_dir / ("zoom_validazione_%s.pdf" % config_id),
                        {"kind": "grid", "key": "zoom_validazione_" + config_id,
                         "figure_id": "zoom_validazione_" + config_id})

    rendered_ids = {item["figure_id"] for item in index["figures"]}
    missing_mandatory = [key for key in mandatory if key not in rendered_ids]
    problems = sum(len(item.get("spec_problems") or []) for item in index["figures"])
    index["missing_mandatory"] = missing_mandatory
    index["spec_problem_count"] = problems
    index["mandatory"] = list(mandatory)
    json_safe.write_json(out / "figures_index.json", index)
    return {"index": str(out / "figures_index.json"), "rendered": len(index["figures"]),
            "skipped": len(index["skipped"]), "spec_problems": problems,
            "backend": index["renderer_available"],
            "figures": [item.get("png") for item in index["figures"]],
            "requested": index["requested"], "mandatory": list(mandatory),
            "missing_mandatory": missing_mandatory,
            "skipped_details": [{key: item.get(key) for key in
                                 ("figure_id", "kind", "task", "reason", "traceback")}
                                for item in index["skipped"]],
            "problem_details": index["problems"]}
