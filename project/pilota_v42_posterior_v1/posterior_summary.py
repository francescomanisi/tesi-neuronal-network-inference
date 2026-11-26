#!/usr/bin/env python3
"""Sintesi descrittive del posterior: quantili marginali e Spearman 28x28.

Cosa produce, per ogni combinazione (fit, condizione) con campioni:

* `marginals.csv`: quantili marginali dei 28 parametri fisici, in ordine di
  contratto, con conteggio dei campioni su cui sono calcolati;
* `spearman.csv`: matrice 28x28 di correlazioni di Spearman fra i parametri
  (ranghi con gestione dei pareggi), calcolata con NumPy: nessuna dipendenza da
  scipy in questo modulo;
* `marginals.png` e `spearman.png` se matplotlib e disponibile.

Le correlazioni fra parametri sono DESCRITTIVE e separate per fit e condizione:
non sono effetti causali e non dicono quali parametri siano identificati.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

import feature_contract as fc

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


class SummaryError(ValueError):
    pass


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def average_ranks(column):
    """Ranghi 1..n con media sui pareggi (come base per lo Spearman)."""
    values = np.asarray(column, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start
        while stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def spearman_matrix(samples):
    """Matrice di Spearman fra colonne; NaN dove una colonna e costante."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != fc.THETA_DIM:
        raise SummaryError("Matrice dei campioni con dimensione inattesa")
    if len(samples) < 3:
        raise SummaryError("Servono almeno tre campioni per lo Spearman")
    if not np.isfinite(samples).all():
        raise SummaryError("Campioni non finiti")
    ranked = np.column_stack([average_ranks(samples[:, index])
                              for index in range(samples.shape[1])])
    centered = ranked - ranked.mean(axis=0)
    norms = np.sqrt((centered ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = (centered.T @ centered) / np.outer(norms, norms)
    matrix[norms <= 0, :] = np.nan
    matrix[:, norms <= 0] = np.nan
    np.fill_diagonal(matrix, np.where(norms <= 0, np.nan, 1.0))
    return matrix


def summarize(samples_path, out_dir, label):
    """Quantili marginali e Spearman per un singolo (fit, condizione)."""
    import pandas as pd
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(samples_path)
    missing = [name for name in fc.THETA_NAMES if name not in frame.columns]
    if missing:
        raise SummaryError("CSV senza i 28 parametri: " + ", ".join(missing[:4]))
    samples = frame[fc.THETA_NAMES].to_numpy(dtype=float)
    if not np.isfinite(samples).all():
        raise SummaryError("CSV con campioni non finiti: nessuna sintesi inventata")

    rows = []
    for index, name in enumerate(fc.THETA_NAMES):
        column = samples[:, index]
        row = {"parameter": name, "n": int(len(column)), "mean": float(column.mean()),
               "std": float(column.std(ddof=0)), "min": float(column.min()),
               "max": float(column.max())}
        for quantile in QUANTILES:
            row["q%02d" % int(round(quantile * 100))] = float(
                np.quantile(column, quantile))
        rows.append(row)
    marginals_path = out_dir / "marginals.csv"
    with marginals_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    matrix = spearman_matrix(samples)
    spearman_path = out_dir / "spearman.csv"
    with spearman_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter"] + fc.THETA_NAMES)
        for index, name in enumerate(fc.THETA_NAMES):
            writer.writerow([name] + ["" if not np.isfinite(value) else repr(float(value))
                                      for value in matrix[index]])
    figures = plot_summary(out_dir, label, rows, matrix, samples)
    report = {
        "label": label, "samples": int(len(samples)), "features": fc.FEATURES_4,
        "quantiles": list(QUANTILES), "spearman_pairs": int(
            len(fc.THETA_NAMES) * (len(fc.THETA_NAMES) - 1) / 2),
        "spearman_nan_pairs": int(np.isnan(matrix).sum()),
        "files": {"marginals_csv": marginals_path.name,
                  "spearman_csv": spearman_path.name, **figures},
        "interpretation": ("correlazioni descrittive fra parametri del posterior, "
                           "separate per fit e condizione: non sono effetti causali"),
        "degeneracy_warning": ("parametri poco identificati possono apparire correlati "
                               "solo per la geometria del posterior"),
    }
    _json(out_dir / "summary.json", report)
    return report


def plot_summary(out_dir, label, rows, matrix, samples):
    """Figure dei marginali e della matrice di Spearman (se matplotlib c'e)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"marginals_png": None, "spearman_png": None,
                "plot_skipped": type(exc).__name__ + ": " + str(exc)}
    out_dir = Path(out_dir)
    short = [name.replace("params_", "").replace("_pop.", ".") for name in fc.THETA_NAMES]
    fig, axes = plt.subplots(4, 7, figsize=(21, 11))
    for index, axis in enumerate(axes.ravel()):
        if index < len(fc.THETA_NAMES):
            axis.hist(samples[:, index], bins=30, color="#2b6cb0")
            axis.set_title(short[index], fontsize=8)
        else:
            axis.axis("off")
    fig.suptitle("Marginali del posterior - " + label)
    fig.tight_layout()
    marginals_png = out_dir / "marginals.png"
    fig.savefig(marginals_png, dpi=120)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(short)))
    axis.set_xticklabels(short, rotation=90, fontsize=6)
    axis.set_yticks(range(len(short)))
    axis.set_yticklabels(short, fontsize=6)
    axis.set_title("Spearman fra parametri (descrittivo) - " + label)
    fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    spearman_png = out_dir / "spearman.png"
    fig.savefig(spearman_png, dpi=120)
    plt.close(fig)
    return {"marginals_png": marginals_png.name, "spearman_png": spearman_png.name}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Sintesi del posterior (marginali/Spearman).")
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    report = summarize(args.samples, args.out, args.label)
    print(json.dumps({"label": report["label"], "samples": report["samples"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
