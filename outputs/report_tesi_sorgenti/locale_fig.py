"""Figure di sintesi del round locale 0018 (job 144293), dai CSV del run."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN = Path(r"C:\Users\franc\AppData\Local\Temp\claude\loc0018_out\20261004T180436Z_locale0018")
OUT = Path(__file__).parent / "fig"
SELECTED = ["oat_d26_minus", "oat_d24_minus", "oat_d18_minus"]
LABELS = {"center_0018": "centro 0018", "oat_d26_minus": "Ipop.Q_ge −",
          "oat_d24_minus": "Epop.tau_gi −", "oat_d18_minus": "Epop.b −"}
COLORS = {"center_0018": "#555555", "oat_d26_minus": "#4c78a8",
          "oat_d24_minus": "#f28e2b", "oat_d18_minus": "#e45756"}


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def rows(name):
    return list(csv.DictReader(open(RUN / name, encoding="utf-8")))


def med(values):
    values = np.array(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.median(values) if len(values) else np.nan


screen = rows("per_task_screening.csv")
valid = rows("per_task_validation.csv")


def sensitivity():
    by_config = {}
    for r in screen:
        by_config.setdefault(r["config_id"], []).append(r)
    center = by_config["center_0018"]
    c_s = {r["seed_index"]: num(r["shape_distance"]) for r in center}
    c_t = {r["seed_index"]: num(r["temporal_max"]) for r in center}
    names = {}
    data = {}
    for cid, rs in by_config.items():
        if cid == "center_0018":
            continue
        dim = int(rs[0]["dimension_index"])
        names[dim] = rs[0]["dimension_name"].replace("params_", "")
        ds = med([num(r["shape_distance"]) - c_s.get(r["seed_index"], np.nan) for r in rs])
        dt = med([num(r["temporal_max"]) - c_t.get(r["seed_index"], np.nan) for r in rs])
        data[(dim, rs[0]["direction"])] = (ds, dt, cid)
    # dispersione fra semi del centro in validazione (7 semi)
    vc = [r for r in valid if r["config_id"] == "center_0018"]
    s_iqr = np.subtract(*np.nanpercentile([num(r["shape_distance"]) for r in vc], [75, 25]))
    t_vals = [num(r["temporal_max"]) for r in vc]
    t_iqr = np.subtract(*np.nanpercentile([v for v in t_vals if np.isfinite(v)], [75, 25]))
    dims = sorted(names)
    fig, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
    for ax, idx, iqr, title in [(axes[0], 0, s_iqr, "Δ distanza di forma S"),
                                (axes[1], 1, t_iqr, "Δ errore temporale T")]:
        ax.axvspan(-iqr / 2, iqr / 2, color="#dddddd", zorder=0,
                   label="±½ IQR fra semi del centro (7 semi)")
        ax.axvline(0, color="#888888", lw=0.8)
        for y, dim in enumerate(dims):
            for direction, marker, color in [("minus", "<", "#4c78a8"), ("plus", ">", "#e45756")]:
                item = data.get((dim, direction))
                if item is None:
                    continue
                value = item[idx]
                if not np.isfinite(value):
                    ax.text(0, y, "n/d", fontsize=6, color=color, va="center",
                            ha="left" if direction == "plus" else "right")
                    continue
                selected = item[2] in SELECTED
                ax.scatter(value, y, marker=marker, s=60 if selected else 30, color=color,
                           edgecolor="black" if selected else "none", zorder=3)
        ax.set_title(title + "\n(variante − centro, mediana sui 3 semi di screening)",
                     fontsize=10)
        ax.set_xlabel("negativo = migliora" if idx == 0 else "negativo = migliora")
        ax.grid(axis="y", color="#f0f0f0")
    axes[0].set_yticks(range(len(dims)))
    axes[0].set_yticklabels(["d%02d %s" % (d, names[d]) for d in dims], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].scatter([], [], marker="<", color="#4c78a8", label="passo −2,5%")
    axes[0].scatter([], [], marker=">", color="#e45756", label="passo +2,5%")
    axes[0].scatter([], [], marker="o", facecolor="white", edgecolor="black",
                    label="selezionato per la validazione")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Round locale 0018: sensibilità one-at-a-time (159 simulazioni di screening)",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "L1_sensibilita_oat.png", dpi=200)
    plt.close(fig)
    return s_iqr, t_iqr


def validation():
    configs = ["center_0018"] + SELECTED
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    metrics = [("shape_distance", "distanza di forma S", 1.0),
               ("temporal_max", "errore temporale T", 1.0),
               ("duty_fraction", "duty fraction", 0.068)]
    for ax, (col, label, ref) in zip(axes, metrics):
        for i, cid in enumerate(configs):
            vals = np.array([num(r[col]) for r in valid if r["config_id"] == cid])
            fin = vals[np.isfinite(vals)]
            jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(fin))
            ax.scatter(np.full(len(fin), i) + jitter, fin, s=24, color=COLORS[cid], alpha=0.85)
            ax.plot([i - 0.25, i + 0.25], [np.median(fin)] * 2, color="black", lw=2)
            sc = [num(r[col]) for r in screen if r["config_id"] == cid]
            if col != "duty_fraction":
                ax.scatter(i + 0.32, med(sc), marker="D", s=40, facecolor="white",
                           edgecolor=COLORS[cid], lw=1.5, zorder=4)
        ax.axhline(ref, color="black", ls="--", lw=1)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([LABELS[c] for c in configs], fontsize=8, rotation=15)
        ax.set_title(label, fontsize=10)
    axes[0].scatter([], [], marker="D", facecolor="white", edgecolor="black",
                    label="mediana in screening (3 semi)")
    axes[0].plot([], [], color="black", lw=2, label="mediana in validazione (7 semi)")
    axes[0].plot([], [], color="black", ls="--", lw=1, label="soglia / riferimento")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0, None)
    axes[2].set_ylim(0, 0.2)
    fig.suptitle("Round locale 0018: validazione su 7 semi nuovi (cerchi = singoli semi)",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "L2_validazione_locale.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    print("IQR centro S, T:", sensitivity())
    validation()
    for cid in ["center_0018"] + SELECTED:
        sc = [num(r["shape_distance"]) for r in screen if r["config_id"] == cid]
        st = [num(r["temporal_max"]) for r in screen if r["config_id"] == cid]
        print(cid, "screening S", round(med(sc), 3), "T", round(med(st), 3))
