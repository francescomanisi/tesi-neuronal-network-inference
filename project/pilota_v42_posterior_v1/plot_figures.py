#!/usr/bin/env python3
"""Figure del PPC: nessuna galleria "solo sopravvissuti", nessuna immagine finta.

Per OGNI task pianificato:

* se la traccia esiste, una figura con la traccia del bersaglio reale e quella
  della simulazione su pannelli SEPARATI (scale native dichiarate), lo zoom su un
  burst scelto per RANGO (altezza mediana) e il richiamo dei quattro valori di
  feature;
* se la traccia manca (fallimento tecnico, esclusione, task non avviato) viene
  scritta una SEGNAPAGINA con stato e motivo: la galleria resta completa e
  l'assenza non viene mascherata;
* un errore di rendering non viene mai inghiottito: finisce in `errors` e produce
  una segnaposto con l'eccezione, e il riepilogo dichiara che la figura non e
  quella richiesta.

`generate_all` restituisce conteggi verificabili (`rendered`, `placeholders`,
`errors`, `complete`) e la lista per task: chi legge sa esattamente quali figure
sono state prodotte e quali no.
"""
import json
from pathlib import Path

import numpy as np

import trace_utils

T_END = 200.1


def _read_trace(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with np.load(path) as archive:
            return {"t": archive["t"], "rate": archive["rate"],
                    "burst_times": archive["burst_times"],
                    "burst_heights": archive["burst_heights"]}
    except Exception:
        return None


def _matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def target_trace(real_dir, label):
    """Traccia del bersaglio primario (blocco 4) di una condizione."""
    return _read_trace(Path(real_dir) / label / "block04_rate_trace.npz")


def candidate_figure(out_dir, label, task, target, simulation, record):
    """Figura di un singolo circuito: tracce separate, zoom, stato."""
    plt = _matplotlib()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 1, figsize=(11, 10))
    axes[0].plot(target["t"], target["rate"], color="#1a4971", lw=0.8)
    axes[0].set_title("Bersaglio reale " + label + " - blocco 4 [800.4, 1000.5) s")
    axes[0].set_xlabel("tempo (s)")
    axes[0].set_ylabel("rate (Hz, scala nativa)")
    axes[1].plot(simulation["t"], simulation["rate"], color="#a3341f", lw=0.8)
    axes[1].set_title("Simulazione " + task + " - 200.1 s")
    axes[1].set_xlabel("tempo (s)")
    axes[1].set_ylabel("rate (Hz, scala nativa)")
    center = trace_utils.rank_peak(simulation["burst_times"], simulation["burst_heights"],
                                   rank="median")
    if center is None:
        axes[2].axis("off")
        axes[2].set_title("Nessun burst ancorato nella simulazione")
    else:
        relative, zoom = trace_utils.window_around(simulation["t"], simulation["rate"],
                                                   center)
        if relative is None:
            axes[2].axis("off")
            axes[2].set_title("Zoom non disponibile (burst troppo vicino al bordo)")
        else:
            axes[2].plot(relative, zoom, color="#a3341f", lw=1.0)
            axes[2].set_title("Zoom sul burst a %.2f s (scelto per rango)" % center)
            axes[2].set_xlabel("tempo relativo al picco (s)")
            axes[2].set_ylabel("rate (Hz)")
    figure.suptitle("PPC " + task + " - stato " + str(record.get("state")))
    figure.tight_layout()
    path = out_dir / (task + ".png")
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path.name


def placeholder_figure(out_dir, task, title, lines):
    """Segnaposto esplicita: la galleria mostra anche cio che non si e potuto fare."""
    plt = _matplotlib()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.axis("off")
    axis.set_title(title, fontsize=11)
    axis.text(0.02, 0.95, "\n".join(str(line)[:160] for line in lines[:14]),
              va="top", ha="left", fontsize=8, family="monospace", wrap=True)
    figure.tight_layout()
    path = out_dir / (task + "_segnaposto.png")
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path.name


def group_figure(out_dir, records):
    """Esiti di tutti i task pianificati, fallimenti compresi."""
    plt = _matplotlib()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for record in records:
        key = str(record.get("state"))
        counts[key] = counts.get(key, 0) + 1
    figure, axis = plt.subplots(figsize=(9, 4.5))
    names = sorted(counts)
    axis.bar(range(len(names)), [counts[name] for name in names], color="#4a5568")
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axis.set_ylabel("task pianificati")
    axis.set_title("Esiti di TUTTI i task PPC pianificati (" + str(len(records)) + ")")
    figure.tight_layout()
    path = out_dir / "stati.png"
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path.name


def feature_comparison(out_dir, records, real_dir):
    """Distribuzione delle quattro feature: simulazioni contro bersaglio."""
    plt = _matplotlib()
    from feature_contract import FEATURES_4
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(FEATURES_4), figsize=(18, 4.6))
    for axis, name in zip(np.atleast_1d(axes), FEATURES_4):
        values = [record["feature." + name] for record in records
                  if record.get("feature." + name) is not None]
        if values:
            axis.hist(values, bins=15, color="#a3341f", alpha=0.7, label="simulazioni")
        for label in sorted({record.get("target") for record in records
                             if record.get("target")}):
            payload = json.loads((Path(real_dir) / label / "recording.json").read_text(
                encoding="utf-8"))
            feature = (payload.get("primary_target") or {}).get("features") or {}
            if feature.get(name) is not None:
                axis.axvline(float(feature[name]), color="#1a4971", ls="--", lw=1.0,
                             label="bersaglio " + label)
        axis.set_title(name, fontsize=9)
        axis.set_ylabel("task")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    if handles:
        np.atleast_1d(axes)[0].legend(fontsize=6, loc="best")
    figure.suptitle("Quattro feature: simulazioni PPC contro i bersagli reali")
    figure.tight_layout()
    path = out_dir / "confronto_feature.png"
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path.name


def generate_all(ppc_dir, plan, records, real_dir):
    """Genera le figure per OGNI task pianificato e riporta cosa manca."""
    ppc_dir = Path(ppc_dir)
    out_dir = ppc_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        _matplotlib()
    except Exception as exc:
        return {"rendered": 0, "placeholders": 0, "skipped": len(plan), "errors": {},
                "complete": False, "backend": None, "candidate_figures": [],
                "reason": type(exc).__name__ + ": " + str(exc),
                "note": "matplotlib assente: nessuna figura, nessun esito inventato"}
    by_task = {record.get("task"): record for record in records}
    rendered, placeholders, errors, files = 0, 0, {}, []
    cache = {}
    for item in plan:
        task = item["task"]
        record = by_task.get(task, {"task": task, "state": "not_planned_in_records"})
        label = item["target"]
        simulation = _read_trace(ppc_dir / "candidates" / task / "rate_trace.npz")
        if label not in cache:
            cache[label] = target_trace(real_dir, label)
        target = cache[label]
        if simulation is None or target is None:
            try:
                name = placeholder_figure(
                    out_dir, task, "PPC " + task + " - nessuna traccia",
                    ["stato: " + str(record.get("state")),
                     "motivo: " + str(record.get("reason")),
                     "traccia simulazione: " + ("presente" if simulation else "assente"),
                     "traccia bersaglio: " + ("presente" if target else "assente")])
                placeholders += 1
                files.append({"task": task, "kind": "placeholder", "file": name,
                              "reason": "traccia assente"})
            except Exception as exc:
                errors[task] = type(exc).__name__ + ": " + str(exc)
            continue
        try:
            name = candidate_figure(out_dir, label, task, target, simulation, record)
            rendered += 1
            files.append({"task": task, "kind": "candidate", "file": name})
        except Exception as exc:
            errors[task] = type(exc).__name__ + ": " + str(exc)
            try:
                name = placeholder_figure(out_dir, task, "PPC " + task + " - errore",
                                          [type(exc).__name__ + ": " + str(exc)])
                placeholders += 1
                files.append({"task": task, "kind": "placeholder", "file": name,
                              "reason": "errore di rendering"})
            except Exception as inner:
                errors[task] += " | segnaposto fallita: " + str(inner)
    summary = {"rendered": rendered, "placeholders": placeholders,
               "skipped": len(plan) - rendered - placeholders, "errors": errors,
               "planned": len(plan), "files": files,
               "complete": bool(rendered == len(plan) and not errors),
               "backend": "matplotlib"}
    try:
        summary["states_figure"] = group_figure(out_dir, records)
    except Exception as exc:
        summary["errors"]["stati.png"] = type(exc).__name__ + ": " + str(exc)
        summary["complete"] = False
    try:
        summary["feature_figure"] = feature_comparison(out_dir, records, real_dir)
    except Exception as exc:
        summary["errors"]["confronto_feature.png"] = type(exc).__name__ + ": " + str(exc)
        summary["complete"] = False
    summary["candidate_figures"] = rendered
    return summary
