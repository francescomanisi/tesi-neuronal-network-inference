"""Tensione tempi/forma su tutte le simulazioni salvate + dose-risposta (figure di sintesi)."""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PKG = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\project\verifica_adattamento_v1")
sys.path.insert(0, str(PKG))
import feature_contract as fc  # noqa: E402

T = Path(r"C:\Users\franc\AppData\Local\Temp\claude")
O = Path(r"C:\Users\franc\Documents\Codex\2026-09-18\ti\outputs")
OUT = Path(__file__).parent / "fig"
LOC = T / "loc0018_out" / "20261004T180436Z_locale0018"
ADA = T / "ada_out" / "20261006T140039Z_adattamento"
RM = T / "round_out" / "20261002T154651Z_round_mirato1"
MS = O / "multiseed_review_20261004"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


reference = json.loads((LOC / "reference_bundle.json").read_text(encoding="utf-8"))["official"]
target = [float(reference[name]) for name in fc.FEATURES_4]


def temporal_max(values):
    vals = np.asarray([values], dtype=float)
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        return np.nan
    return float(fc.screening_error(vals, list(fc.FEATURES_4), np.asarray(target)).max())


# verifica della formula sul multi-seme (T gia' salvato)
check = []
for r in rows(LOC / "per_task_screening.csv") + rows(ADA / "per_task_screening.csv"):
    saved = num(r["temporal_max"])
    vals = [num(r.get("official_" + name)) for name in fc.FEATURES_4]
    if np.isfinite(saved) and all(np.isfinite(vals)):
        check.append(abs(temporal_max(vals) - saved))
print("verifica formula T su round locale + adattamento: n=%d, max diff=%.2e" % (len(check), max(check) if check else -1))

points = []  # (sorgente, T, S)
shape = {r["task"]: num(r["shape_distance"]) for r in rows(RM / "shape_ranking.csv")}
for r in rows(RM / "per_task_new_features.csv"):
    vals = [num(r.get("official_" + name)) for name in fc.FEATURES_4]
    points.append(("round mirato", temporal_max(vals), shape.get(r["task"], np.nan)))
for r in rows(MS / "per_task_multiseed.csv"):
    if r["label"] == "new":
        points.append(("multi-seme", num(r["temporal_max"]), num(r["shape_distance"])))
for name in ("per_task_screening.csv", "per_task_validation.csv"):
    for r in rows(LOC / name):
        points.append(("round locale", num(r["temporal_max"]), num(r["shape_distance"])))
    for r in rows(ADA / name):
        if name == "per_task_screening.csv" and r["config_id"] == "center_0018":
            continue  # replay identico al round locale: non contato due volte
        points.append(("adattamento", num(r["temporal_max"]), num(r["shape_distance"])))

Tv = np.array([p[1] for p in points])
Sv = np.array([p[2] for p in points])
both = np.isfinite(Tv) & np.isfinite(Sv)
Tb, Sb = Tv[both], Sv[both]
print("simulazioni totali %d, valutabili su entrambi %d" % (len(points), both.sum()))
for src in ("round mirato", "multi-seme", "round locale", "adattamento"):
    mask = np.array([p[0] == src for p in points]) & both
    print("  %-13s %d" % (src, mask.sum()))
print("min T %.3f  min S %.3f" % (Tb.min(), Sb.min()))
print("T<1: %d  S<1: %d  entrambi: %d" % ((Tb < 1).sum(), (Sb < 1).sum(), ((Tb < 1) & (Sb < 1)).sum()))
for c in (1.0, 1.5, 2.0, 2.5, 3.0):
    print("soglia %.1f: T %.3f  S %.3f  entrambi %.4f  indip. %.4f" % (
        c, (Tb < c).mean(), (Sb < c).mean(), ((Tb < c) & (Sb < c)).mean(),
        (Tb < c).mean() * (Sb < c).mean()))
rho = np.corrcoef(np.argsort(np.argsort(Tb)), np.argsort(np.argsort(Sb)))[0, 1]
print("Spearman(T, S) = %.3f" % rho)

c = np.linspace(0.5, 4.0, 141)
fT = [(Tb < x).mean() for x in c]
fS = [(Sb < x).mean() for x in c]
fJ = [((Tb < x) & (Sb < x)).mean() for x in c]
fI = [a * b for a, b in zip(fT, fS)]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
ax1.plot(c, fT, color="#c0392b", lw=2, label="solo tempi (T < soglia)")
ax1.plot(c, fS, color="#1f6feb", lw=2, label="solo forma (S < soglia)")
ax1.plot(c, fJ, color="black", lw=2.2, label="entrambi")
ax1.plot(c, fI, color="black", lw=1, ls="--", label="entrambi se fossero indipendenti")
ax1.axvline(1, color="#888888", ls=":", lw=1)
ax1.set_xlabel("soglia comune su T e S")
ax1.set_ylabel("frazione di simulazioni")
ax1.set_title("Quota che soddisfa tempi, forma, entrambi (n = %d)" % both.sum(), fontsize=10)
ax1.legend(fontsize=8)
colors = {"round mirato": "#bbbbbb", "multi-seme": "#2a9d8f", "round locale": "#4c78a8",
          "adattamento": "#e45756"}
for src, color in colors.items():
    mask = np.array([p[0] == src for p in points]) & both
    ax2.scatter(Sv[mask], Tv[mask], s=8 if src == "round mirato" else 14, color=color,
                alpha=0.55 if src == "round mirato" else 0.8, label="%s (%d)" % (src, mask.sum()))
ax2.axvline(1, color="#555555", ls="--", lw=1)
ax2.axhline(1, color="#555555", ls="--", lw=1)
ax2.fill_between([0, 1], 0, 1, color="#2a9d8f", alpha=0.12)
ax2.text(0.5, 0.5, "regione\ncongiunta\n(vuota)", ha="center", va="center", fontsize=8)
ax2.set_xlim(0, 8)
ax2.set_ylim(0, 10)
ax2.set_xlabel("distanza di forma S")
ax2.set_ylabel("errore temporale T")
ax2.set_title("Tutte le simulazioni salvate (Spearman T-S = %.2f)" % rho, fontsize=10)
ax2.legend(fontsize=7.5, loc="upper right", markerscale=1.5)
fig.tight_layout()
fig.savefig(OUT / "R4_tensione_tempi_forma.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- dose-risposta
ada = rows(ADA / "per_task_screening.csv")
FAM = [("b", ["center_0018", "dose_b_p05", "dose_b_p10", "dose_b_p20", "dose_b_p40", "dose_b_p60"],
        [0, 5, 10, 20, 40, 60], "#e45756"),
       ("tau_w", ["center_0018", "dose_tw_p10", "dose_tw_p25"], [0, 10, 25], "#4c78a8"),
       ("b + tau_w", ["center_0018", "dose_b20_tw10", "dose_b40_tw25"], [0, 20, 40], "#8e44ad"),
       ("a (oltre il prior)", ["center_0018", "dose_a_p12", "dose_a_p25"], [0, 12.5, 25], "#f28e2b"),
       ("v_reset", ["center_0018", "dose_vreset_p10", "dose_vreset_p20"], [0, 10, 20], "#2a9d8f"),
       ("Ipop.Q_gi", ["center_0018", "dose_iqgi_p10", "dose_iqgi_p20"], [0, 10, 20], "#777777")]
METRICS = [("temporal_max", "errore temporale T", 1.0),
           ("shape_distance", "distanza di forma S", 1.0),
           ("duty_fraction", "duty fraction (fondo)", 0.068),
           ("new_decay_90_10_s", "decadimento 90-10 (s)", 0.776)]


def med_iqr(cid, col):
    v = np.array([num(r[col]) for r in ada if r["config_id"] == cid])
    v = v[np.isfinite(v)]
    return (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) if len(v) else (np.nan,) * 3


fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
for ax, (col, label, ref) in zip(axes, METRICS):
    for fam, ids, dose, color in FAM:
        stats = np.array([med_iqr(cid, col) for cid in ids])
        ax.plot(dose, stats[:, 0], "-o", color=color, ms=4, lw=1.6, label=fam)
        ax.fill_between(dose, stats[:, 1], stats[:, 2], color=color, alpha=0.10)
    ax.axhline(ref, color="black", ls="--", lw=1)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("passo (% della larghezza del prior)")
axes[0].set_ylabel("mediana sui 7 semi (banda = IQR)")
axes[2].text(60, 0.068, "riferimento", fontsize=7, ha="right", va="bottom")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Verifica dell'adattamento attorno a 0018: dose-risposta (linea tratteggiata = "
             "soglia o valore del riferimento)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "R5_dose_risposta.png", dpi=200)
plt.close(fig)
print("ok")
