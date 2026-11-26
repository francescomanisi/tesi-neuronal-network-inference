#!/usr/bin/env python3
"""Figure del round mirato: specifiche di dati + rendering dichiarato.

Le specifiche seguono lo stesso schema di `figure_spec`/`plot_figures` (usati
per il PPC e per l'esplorazione): il backend matplotlib disegna su HPC, il
rasterizzatore minimo Pillow copre SOLO la QA locale delle figure a pannelli di
linee (candidati e gallerie). Quale backend e' stato usato per ogni figura e'
registrato in `figures_index.json`: nessuna figura di ripiego viene presentata
come resa matplotlib.

Le figure dei top 20 usano `figure_spec.gallery_spec` e
`figure_spec.candidate_spec`: sono le stesse del PPC, con i nomi dei nuovi rami,
e verificano la griglia dei profili (-1..+3 s, 4001 campioni) che in v1 rendeva i
pannelli vuoti.
"""
import traceback
from pathlib import Path

import numpy as np

import figure_spec
import json_safe
import plot_figures
import round_protocol as rp
import shape_features as sf

GROUP_COLORS = {
    "training_with_subpeaks": "#1f6feb",
    "training_without_subpeaks": "#7f7f7f",
    "perturbazione_sigma_005": "#e45756",
    "perturbazione_sigma_010": "#f2a541",
}

REFERENCE_COLOR = "#111111"

# Figure che il protocollo richiede SEMPRE: se mancano (o hanno problemi di
# specifica) il run e' parziale, non un successo pulito.
MANDATORY_FIGURES = ("distribuzioni_nuove_feature", "riverberazioni", "galleria_top20")


def groups_of(records):
    """[(chiave, etichetta, [record])] nell'ordine congelato del protocollo."""
    buckets = {}
    for record in records:
        buckets.setdefault(rp.group_label(record), []).append(record)
    ordered = [(key, rp.GROUP_LABELS.get(key, key), buckets[key])
               for key in rp.GROUPS if key in buckets]
    for key, items in sorted(buckets.items()):
        if key not in rp.GROUPS:
            ordered.append((key, key, items))
    return ordered


def _jitter(count, width=0.5):
    if count <= 1:
        return [0.0]
    return [(index - (count - 1) / 2.0) * (width / max(1, count)) for index in range(count)]


def distribution_panels(records, reference_flat, keys):
    groups = groups_of(records)
    panels = []
    for key in keys:
        series = []
        for index, (group_key, label, items) in enumerate(groups):
            values, xs = [], []
            jitters = _jitter(len(items))
            for position, record in enumerate(items):
                value = record["flat"].get(key)
                if value is None or not np.isfinite(value):
                    continue
                values.append(float(value))
                xs.append(index + jitters[position])
            series.append({"label": "%s (%d)" % (label, len(values)),
                           "color": GROUP_COLORS.get(group_key, "#4c78a8"),
                           "x": xs, "y": values})
        reference = reference_flat.get(key) if reference_flat else None
        panels.append({"type": "points", "id": key, "title": key,
                       "xlabel": "gruppo", "ylabel": "valore", "series": series,
                       "xticks": list(range(len(groups))),
                       "xticklabels": [label for _key, label, _items in groups],
                       "xlim": [-0.7, len(groups) - 0.3],
                       "hlines": [{"y": float(reference), "label": "riferimento"}]
                       if reference is not None and np.isfinite(reference) else []})
    return panels


def distribution_spec(records, reference_flat):
    keys = list(rp.NEW_FEATURE_KEYS)
    columns = 4
    rows = int(np.ceil(len(keys) / columns))
    return {"kind": "panels", "key": "distribuzioni_nuove_feature",
            "panels": distribution_panels(records, reference_flat, keys),
            "grid": [rows, columns],
            "title": "Feature nuove: distribuzione per gruppo con il riferimento "
                     "sovrapposto (%d feature)" % len(keys),
            "notes": ["Ogni punto e' un task; la linea nera e' il valore del "
                      "riferimento sulla stessa funzione di calcolo. I task senza "
                      "valore finito non sono disegnati e restano contati nella "
                      "tabella di finitezza (mai zeri inventati).",
                      "Le percentuali empiriche e i range non provano il supporto "
                      "congiunto: sono descrizioni del campione."]}


def reverb_spec(records, reference_flat):
    groups = groups_of(records)
    labels, total_values, evaluable_values, with_reverb = [], [], [], []
    summaries = []
    for group_key, label, items in groups:
        labels.append(label)
        total_values.append(len(items))
        evaluable = [record for record in items
                     if record["flat"].get("reverb_count") is not None]
        evaluable_values.append(len(evaluable))
        with_reverb.append(sum(1 for record in evaluable
                               if float(record["flat"]["reverb_count"]) >= 1))
        summaries.append(sf.finite_summary(
            [record["flat"].get("reverb_count") for record in items]))
    panels = [
        {"type": "bars_grouped", "id": "conteggi",
         "title": "Task con riverberazioni (regola congelata)",
         "ylabel": "numero di task", "categories": labels,
         "series": [
             {"label": "task totali", "color": "#cccccc", "values": total_values},
             {"label": "valutabili", "color": "#4c78a8", "values": evaluable_values},
             {"label": "con riverberazione", "color": "#e45756", "values": with_reverb}]},
        {"type": "dots_iqr", "id": "conteggio",
         "title": "Numero di riverberazioni per task",
         "ylabel": "conteggio", "categories": labels,
         "category_labels": labels,
         "series": [{"label": "task", "color": "#4c78a8",
                     "offset": 0.0,
                     # Quartili VERI 25-75: il protocollo dichiara q25-q75 e
                     # l'etichetta deve corrispondere ai numeri disegnati.
                     "median": [summary["median"] for summary in summaries],
                     "q25": [summary["q25"] for summary in summaries],
                     "q75": [summary["q75"] for summary in summaries],
                     "n": [summary["n_finite"] for summary in summaries]}]},
    ]
    reference = reference_flat.get("reverb_count") if reference_flat else None
    note = ["Conteggio fra TUTTI i task e fra i soli valutabili; nessuna esclusione "
            "silenziosa."]
    if reference is not None:
        note.append("Riferimento: %g riverberazioni con la stessa regola." % reference)
    return {"kind": "panels", "key": "riverberazioni", "panels": panels, "grid": [1, 2],
            "title": "Riverberazioni: quanti task le hanno e quante", "notes": note}


def importance_spec(classification):
    importance = [item for item in classification.get("importance", [])
                  if item.get("importance_mean") is not None]
    importance = importance[:15]
    labels = [item["feature"].replace("params_", "") for item in importance]
    values = [item["importance_mean"] for item in importance]
    panel = {"type": "bars", "id": "importanza", "title": "Importanza per "
             "permutazione sull'holdout (calo di accuratezza bilanciata)",
             "xlabel": "parametro", "ylabel": "calo di accuratezza",
             "labels": labels, "values": values, "color": "#4c78a8"}
    return {"kind": "panels", "key": "importanza_parametri", "panels": [panel],
            "grid": [1, 1], "title": "Quali dei 28 parametri separano le etichette "
                                    "di forma",
            "notes": ["Descrittivo, non causale: le etichette usano soglie "
                      "esplorative e il piano dei campioni (proposal) confonde i "
                      "confronti. Con classi rade la classificazione non viene "
                      "eseguita e questa figura resta vuota."]}


def _candidate_records(records, tasks_dir, top_tasks, reference):
    by_task = {record["task"]: record for record in records}
    out = []
    for rank, task in enumerate(top_tasks, start=1):
        record = by_task.get(task)
        if record is None:
            continue
        candidate = figure_spec.candidate_artifacts(Path(tasks_dir) / task)
        out.append({"task": task, "arm": rp.group_label(record),
                    "circuit": int(record.get("circuit") or rank),
                    "replicate": int(record.get("replicate") or 0),
                    "seed": int(record.get("random_seed") or 0),
                    "state": record["state"],
                    "worst_screening_error": record.get("worst_screening_error"),
                    "rank": rank, "candidate": candidate})
    return out


def make_all(out, records, reference, reference_flat, target_dir, top_tasks,
             ranked=None):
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

    spec = distribution_spec(records, reference_flat)
    render_into(spec, figures_dir / "distribuzioni_nuove_feature.png",
                figures_dir / "distribuzioni_nuove_feature.pdf",
                {"kind": spec["kind"], "key": spec["key"],
                 "figure_id": spec["key"]})
    spec = reverb_spec(records, reference_flat)
    render_into(spec, figures_dir / "riverberazioni.png",
                figures_dir / "riverberazioni.pdf",
                {"kind": spec["kind"], "key": spec["key"],
                 "figure_id": spec["key"]})

    reference_artifacts = figure_spec.reference_artifacts(target_dir)
    candidates = _candidate_records(records, out / "tasks", top_tasks,
                                    reference_artifacts)
    for item in candidates:
        spec = figure_spec.candidate_spec(item, reference_artifacts, item["candidate"])
        spec["title"] = ("%s | posizione %d su %d | %s" % (
            rp.GROUP_LABELS.get(item["arm"], item["arm"]), item["rank"],
            len(top_tasks), item["task"]))
        render_into(spec, figures_dir / "top20" / (item["task"] + ".png"),
                    figures_dir / "top20" / (item["task"] + ".pdf"),
                    {"kind": "candidate", "task": item["task"], "arm": item["arm"],
                     "state": item["state"], "rank": item["rank"],
                     "figure_id": "candidate:" + item["task"],
                     "sources": item["candidate"]["sources"]})
    if candidates:
        spec = figure_spec.gallery_spec(candidates, reference_artifacts, "top20")
        spec["title"] = ("Galleria dei %d task piu' vicini sulla forma (distanza a "
                         "pesi uguali): profilo normalizzato contro il riferimento"
                         % len(candidates))
        render_into(spec, figures_dir / "galleria_top20.png",
                    figures_dir / "galleria_top20.pdf",
                    {"kind": "gallery", "key": "galleria_top20",
                     "figure_id": "galleria_top20"})

    classification = read_classification(out)
    if classification:
        spec = importance_spec(classification)
        render_into(spec, figures_dir / "importanza_parametri.png",
                    figures_dir / "importanza_parametri.pdf",
                    {"kind": spec["kind"], "key": spec["key"],
                     "figure_id": spec["key"]})

    if not candidates:
        index["skipped"].append({"figure_id": "galleria_top20",
                                 "reason": "nessun task con tutte le feature di forma",
                                 "traceback": ""})
    rendered_ids = {item["figure_id"] for item in index["figures"]}
    missing_mandatory = [key for key in MANDATORY_FIGURES if key not in rendered_ids]
    problems = sum(len(item.get("spec_problems") or []) for item in index["figures"])
    index["missing_mandatory"] = missing_mandatory
    index["spec_problem_count"] = problems
    json_safe.write_json(out / "figures_index.json", index)
    return {"index": str(out / "figures_index.json"),
            "rendered": len(index["figures"]), "skipped": len(index["skipped"]),
            "spec_problems": problems, "backend": index["renderer_available"],
            "figures": [item.get("png") for item in index["figures"]],
            "requested": index["requested"],
            "mandatory": list(MANDATORY_FIGURES),
            "missing_mandatory": missing_mandatory,
            "skipped_details": [{key: item.get(key) for key in
                                 ("figure_id", "kind", "task", "arm", "reason",
                                  "traceback")} for item in index["skipped"]],
            "problem_details": index["problems"]}


def read_classification(out):
    import json
    path = Path(out) / "round_mirato_summary.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload.get("classification")
