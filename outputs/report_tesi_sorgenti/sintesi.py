"""Figure di sintesi ricostruite dai dati grezzi dei run (nessuna nuova simulazione)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
BASE = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\outputs")
COLORS = {"tr_row0887497": "#2a9d8f", "pert_c06_s010_0018": "#e45756",
          "pert_c05_s005_0013": "#4c78a8"}
NAMES = {"tr_row0887497": "controllo temporale 887497",
         "pert_c06_s010_0018": "candidato 0018",
         "pert_c05_s005_0013": "candidato 0013"}
REF_DUTY = 0.06798836332291779


def fnum(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out


def multiseed():
    rows = list(csv.DictReader(open(BASE / "multiseed_review_20261004" /
                                    "per_task_multiseed.csv", encoding="utf-8")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for index, (task, color) in enumerate(COLORS.items()):
        new = [r for r in rows if r["config_task"] == task and r["label"] == "new"]
        replay = [r for r in rows if r["config_task"] == task and r["label"] != "new"]
        t = np.array([fnum(r["temporal_max"]) for r in new])
        s = np.array([fnum(r["shape_distance"]) for r in new])
        d = np.array([fnum(r["duty_fraction"]) for r in new])
        ax1.scatter(s, t, s=28, color=color, alpha=0.75,
                    label="%s (10 semi nuovi)" % NAMES[task])
        ax1.scatter(np.nanmedian(s), np.nanmedian(t), s=160, marker="*",
                    color=color, edgecolor="black", zorder=5)
        for r in replay:
            ax1.scatter(fnum(r["shape_distance"]), fnum(r["temporal_max"]), s=70,
                        marker="D", facecolor="none", edgecolor=color, lw=1.6)
        jitter = np.random.default_rng(index).uniform(-0.12, 0.12, len(d))
        ax2.scatter(np.full(len(d), index) + jitter, d, s=26, color=color, alpha=0.8)
        ax2.plot([index - 0.25, index + 0.25], [np.nanmedian(d)] * 2, color="black", lw=2)
    ax1.axvline(1, color="#555555", ls="--", lw=1)
    ax1.axhline(1, color="#555555", ls="--", lw=1)
    ax1.fill_between([0, 1], 0, 1, color="#2a9d8f", alpha=0.08)
    ax1.text(0.5, 0.5, "regione\ncongiunta\n(vuota)", ha="center", va="center",
             fontsize=8, color="#2a6f66")
    ax1.scatter([], [], marker="*", s=120, color="grey", edgecolor="black",
                label="mediana dei 10 semi")
    ax1.scatter([], [], marker="D", s=50, facecolor="none", edgecolor="grey",
                label="seme originale (replay)")
    ax1.set_xlim(0, 5)
    ax1.set_ylim(0, 6)
    ax1.set_xlabel("distanza di forma S (più basso = più simile)")
    ax1.set_ylabel("errore temporale massimo T")
    ax1.set_title("Compromesso tempi / forma, a parametri fissi", fontsize=11)
    ax1.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax2.axhline(REF_DUTY, color="black", ls="--", lw=1.2)
    ax2.text(2.45, REF_DUTY + 0.02, "riferimento 0,068", ha="right", fontsize=8)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["887497", "0018", "0013"])
    ax2.set_ylabel("duty fraction (attività fuori burst)")
    ax2.set_title("Attività fuori dai burst", fontsize=11)
    ax2.set_ylim(0, 0.8)
    fig.tight_layout()
    fig.savefig(OUT / "R1_multiseed_tradeoff.png", dpi=200)
    plt.close(fig)


def background():
    data = json.load(open(BASE / "audit1b_review_20261003" / "background_summary.json",
                          encoding="utf-8"))
    groups = [("training_without_subpeaks", "training\nsenza sottopicchi", "#9e9e9e"),
              ("training_with_subpeaks", "training\ncon sottopicchi", "#4c78a8"),
              ("perturbazione_sigma_005", "perturbazioni\nσ = 0,05", "#e45756"),
              ("perturbazione_sigma_010", "perturbazioni\nσ = 0,10", "#f28e2b")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    values = [data["by_group"][key]["duty_fraction_median"] for key, _, _ in groups]
    ns = [data["by_group"][key]["n"] for key, _, _ in groups]
    bars = ax.bar(range(len(groups)), values, color=[c for _, _, c in groups])
    for bar, value, n in zip(bars, values, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, max(value, 0.068) + 0.015,
                ("%.3f\n(n=%d)" % (value, n)).replace(".", ","), ha="center",
                fontsize=8, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.axhline(data["reference_duty_fraction"], color="black", ls="--", lw=1.2,
               label="riferimento sperimentale (0,068)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for _, label, _ in groups], fontsize=8.5)
    ax.set_ylabel("duty fraction mediana")
    ax.set_ylim(0, 0.7)
    ax.set_title("Round mirato: le righe con sottopicchi sono in gran parte attività persistente",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "R2_background_gruppi.png", dpi=200)
    plt.close(fig)


def pareto():
    data = json.load(open(BASE / "audit1b_review_20261003" / "joint_summary.json",
                          encoding="utf-8"))
    rows = list(csv.DictReader(open(
        r"C:\Users\franc\AppData\Local\Temp\claude\round_out\20261002T154651Z_round_mirato1"
        r"\shape_ranking.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    shape = np.array([fnum(r["shape_distance"]) for r in rows])
    shape = shape[np.isfinite(shape)]
    ax.hist(shape, bins=np.arange(0, 12.25, 0.25), color="#bbbbbb", edgecolor="white")
    ax.axvline(1, color="#555555", ls="--", lw=1)
    ax.text(1.05, ax.get_ylim()[1] * 0.92, "soglia S = 1", fontsize=8)
    for point in data["frontier"]:
        ax.axvline(point["shape_distance"], color="#e45756", lw=0.8, alpha=0.6)
    ax.set_xlabel("distanza di forma S dal riferimento")
    ax.set_ylabel("numero di task")
    ax.set_title(("Round mirato: distanza di forma dei %d task valutabili (minimo %.2f)"
                  % (len(shape), shape.min())).replace("1.30", "1,30"), fontsize=10)
    ax.set_xlim(0, 12)
    inset = ax.inset_axes([0.55, 0.35, 0.42, 0.55])
    s = [p["shape_distance"] for p in data["frontier"]]
    t = [p["temporal_max"] for p in data["frontier"]]
    inset.plot(s, t, "-o", color="#e45756", ms=4)
    for p in data["frontier"]:
        inset.annotate(p["task"].replace("tr_row", "").replace("pert_", ""),
                       (p["shape_distance"], p["temporal_max"]), fontsize=6,
                       xytext=(3, 3), textcoords="offset points")
    inset.axvline(1, color="#555555", ls="--", lw=0.8)
    inset.axhline(1, color="#555555", ls="--", lw=0.8)
    inset.set_xlim(0, 5)
    inset.set_ylim(0, 5)
    inset.set_xlabel("S", fontsize=7)
    inset.set_ylabel("T", fontsize=7)
    inset.tick_params(labelsize=6)
    inset.set_title("fronte di Pareto (5 punti)", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "R3_round_mirato_forma.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    multiseed()
    background()
    pareto()
    print("ok")
