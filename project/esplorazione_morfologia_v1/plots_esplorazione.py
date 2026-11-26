#!/usr/bin/env python3
"""Figure dell'esplorazione della morfologia."""
from pathlib import Path

import numpy as np

import fc_names
import feature_contract as fc
import misura_mea as mm

REF = "#111111"
VARIANT_COLORS = {"completa": "#7f7f7f", "neuroni64": "#4c78a8", "canali64": "#e45756"}
VARIANT_LABELS = {"completa": "tutti i neuroni", "neuroni64": "64 neuroni",
                  "canali64": "64 canali (k calibrato)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def measurement_figure(path, rows, reference, source, title):
    plt = _plt()
    metrics = fc_names.KEY_FEATURES + ["dynamic_range", "shape.rise_10_90_s",
                                       "shape.decay_90_10_s", "shape.occupancy80_first_second",
                                       "shape.width_50_s"]
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.6))
    for ax, metric in zip(axes.reshape(-1), metrics):
        data, labels, colors = [], [], []
        for variant in mm.VARIANTS:
            per_task = {}
            for row in rows:
                if row.get("source") == source and row.get("variant") == variant and \
                        not row.get("error") and row.get(metric) is not None:
                    per_task.setdefault(row["task"], []).append(row[metric])
            values = [float(np.median(v)) for v in per_task.values()]
            data.append(values)
            labels.append("%s\n(n=%d)" % (VARIANT_LABELS[variant], len(values)))
            colors.append(VARIANT_COLORS[variant])
        parts = ax.boxplot([d if d else [np.nan] for d in data], patch_artist=True,
                           widths=0.6, showfliers=True)
        for patch, color in zip(parts["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ref = reference.get(metric)
        if ref is not None:
            ax.axhline(ref, color=REF, lw=1.8, label="riferimento")
            ax.legend(fontsize=7, loc="best")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(metric.replace("shape.", "forma: "), fontsize=9, loc="left")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(title, fontsize=12, weight="bold")
    fig.tight_layout()
    return _save(fig, path)


def reproducibility_figure(path, repro):
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, name in zip(axes.reshape(-1), fc.FEATURES_6):
        x = [r.get("csv." + name) for r in repro]
        y = [r.get("resim." + name) for r in repro]
        pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
        missing = len(repro) - len(pairs)
        if pairs:
            a, b = np.asarray(pairs).T
            ax.scatter(a, b, s=18, color="#4c78a8")
            lo = float(min(a.min(), b.min()))
            hi = float(max(a.max(), b.max()))
            ax.plot([lo, hi], [lo, hi], color=REF, lw=0.8)
        ax.set_title("%s\n%d coppie, %d senza feature risimulate" % (name, len(pairs), missing),
                     fontsize=8, loc="left")
        ax.set_xlabel("CSV del training", fontsize=8)
        ax.set_ylabel("risimulazione", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Riproducibilita: feature del CSV contro le stesse righe risimulate con "
                 "i loro semi (linea = identita)", fontsize=11, weight="bold")
    fig.tight_layout()
    return _save(fig, path)


def neighbour_figures(out, chosen, repro, run, sims_dir):
    import figure_spec
    import plot_figures
    reference = figure_spec.reference_artifacts(Path(run) / "target")
    states = {r["task"]: r for r in repro}
    records, paths = [], []
    for item in chosen:
        info = states.get(item["task"], {})
        record = {"task": item["task"], "arm": item["group"], "circuit": item["rank"],
                  "replicate": 0, "seed": int(item["random_seed"]),
                  "state": info.get("state", "missing"), "worst_screening_error": None}
        candidate = figure_spec.candidate_artifacts(Path(sims_dir) / item["task"])
        records.append({**record, "candidate": candidate})
        spec = figure_spec.candidate_spec(record, reference, candidate)
        spec["title"] = "%s | rango %d | riga di training %d" % (item["group"], item["rank"],
                                                                 item["row_id"])
        target = Path(out) / "figure" / "vicini" / (item["task"] + ".png")
        info_render = plot_figures.render(spec, target, target.with_suffix(".pdf"))
        paths.append(info_render["png"])
    for group in sorted({item["group"] for item in chosen}):
        spec = figure_spec.gallery_spec([r for r in records if r["arm"] == group], reference,
                                        group)
        spec["title"] = group + ": profilo normalizzato delle righe risimulate"
        target = Path(out) / "figure" / ("galleria_" + group + ".png")
        plot_figures.render(spec, target, target.with_suffix(".pdf"))
        paths.append(str(target))
    return paths


def make_all(out, rows, reference, repro, chosen, run, sims_dir):
    out = Path(out)
    figures = {}
    jobs = [("misura_ppc", lambda: measurement_figure(
                out / "figure" / "misura_ppc.png", rows, reference, "ppc",
                "Parte 1: le simulazioni del PPC osservate come la registrazione MEA")),
            ("misura_vicini", lambda: measurement_figure(
                out / "figure" / "misura_vicini.png", rows, reference, "vicini",
                "Parte 2: i vicini del training risimulati, osservati come MEA")),
            ("riproducibilita", lambda: reproducibility_figure(
                out / "figure" / "riproducibilita.png", repro)),
            ("vicini", lambda: neighbour_figures(out, chosen, repro, run, sims_dir))]
    for name, job in jobs:
        try:
            figures[name] = job()
        except Exception as exc:
            figures[name] = "ERRORE: " + type(exc).__name__ + ": " + str(exc)
    return figures
