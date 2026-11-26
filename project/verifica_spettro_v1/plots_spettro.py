#!/usr/bin/env python3
"""Figure della verifica dello spettro (matplotlib, backend Agg)."""
from pathlib import Path

import numpy as np

import spectral_check as sc

REF = "#111111"
TRAIN = "#7f7f7f"
ARMS = {"controllo_ufficiale": ("#1f6feb", "Controllo ufficiale (5065886)"),
        "nsf6_ricostruito": ("#c0392b", "NSF6 ricostruito")}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return str(path)


def spectrum_figure(out, result, reference, f_axis):
    plt = _plt()
    q = result["_train_log_psd_quantiles"]["raw"]
    sel = f_axis > 0
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ref_log = sc.safe_log10(reference["psd"])
    # Pannello 1: log10 PSD grezzo (dipende dall'ampiezza non calibrata)
    ax = axes[0]
    ax.fill_between(f_axis[sel], q[0][sel], q[4][sel], color=TRAIN, alpha=0.18,
                    label="training q5-q95")
    ax.fill_between(f_axis[sel], q[1][sel], q[3][sel], color=TRAIN, alpha=0.35,
                    label="training q25-q75")
    ax.plot(f_axis[sel], q[2][sel], color=TRAIN, lw=1.2, label="training mediana")
    ax.plot(f_axis[sel], ref_log[sel], color=REF, lw=1.4, label="riferimento Demo 2")
    ax.set_xscale("log")
    ax.set_xlabel("Frequenza (Hz)")
    ax.set_ylabel("log10 PSD (unita native)")
    ax.set_title("Spettro grezzo: il livello dipende dall'ampiezza non calibrata",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7)
    # Pannello 2: normalizzato come gli autori su 0.5-50 Hz, con i rami del PPC
    ax = axes[1]
    band = tuple(result["_train_norm_quantiles"]["band"])
    mask = (f_axis >= band[0]) & (f_axis <= band[1])
    qn = result["_train_norm_quantiles"]["q"]
    ax.fill_between(f_axis[mask], qn[0], qn[4], color=TRAIN, alpha=0.18,
                    label="training q5-q95")
    ax.fill_between(f_axis[mask], qn[1], qn[3], color=TRAIN, alpha=0.35,
                    label="training q25-q75")
    ax.plot(f_axis[mask], qn[2], color=TRAIN, lw=1.2, label="training mediana")
    ref_n, _ = sc.normalized(reference["psd"].reshape(1, -1), f_axis, band)
    ax.plot(f_axis[mask], ref_n[0] / 0.1, color=REF, lw=1.6, label="riferimento Demo 2")
    ppc = result.get("_ppc")
    if ppc is not None and len(ppc["psd"]):
        arms = np.asarray(ppc["arms"])
        for arm, (color, label) in ARMS.items():
            rows = ppc["psd"][arms == arm]
            if len(rows):
                norm, _ = sc.normalized(rows, f_axis, band)
                ax.plot(f_axis[mask], np.nanmedian(norm, 0) / 0.1, color=color, lw=1.3,
                        label="%s: mediana (%d sim.)" % (label, len(rows)))
    ax.set_xscale("log")
    ax.set_xlabel("Frequenza (Hz)")
    ax.set_ylabel("log10 PSD - media della riga (0.5-50 Hz)")
    ax.set_title("Spettro normalizzato come in AutoMIND (logPSD_scaler, senza il fattore 0.1)",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7)
    fig.suptitle("Spettro del riferimento contro il training accettato dal QC", fontsize=12,
                 weight="bold")
    fig.tight_layout()
    return _save(fig, out / "spettro_riferimento_vs_training.png")


def support_figure(out, result):
    plt = _plt()
    bands = list(result["support"].keys())
    fig, axes = plt.subplots(3, len(bands), figsize=(3.6 * len(bands), 8.4), squeeze=False)
    for col, key in enumerate(bands):
        info = result["support"][key]
        for row, (name, null_key, ref_key, pct_key) in enumerate((
                ("kNN medio (k=10)", "knn", "knn_reference", "knn_percentile"),
                ("Mahalanobis (10 PC)", "maha", "mahalanobis_reference",
                 "mahalanobis_percentile"),
                ("residuo fuori dalle PC", "resid", "residual_reference",
                 "residual_percentile"))):
            ax = axes[row, col]
            null = np.asarray(info["_null"][null_key], dtype=float)
            null = null[np.isfinite(null)]
            ax.hist(null, bins=60, color=TRAIN, alpha=0.7)
            ax.axvline(info[ref_key], color=REF, lw=2)
            pct = info[pct_key]
            ax.set_title("%s\n%s: riferimento al %s percentile" % (
                key, name, "n/d" if pct is None else "%.1f" % pct), fontsize=8)
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel("simulazioni del training", fontsize=8)
        axes[0, col].text(0.98, 0.95, info["verdict"], transform=axes[0, col].transAxes,
                          ha="right", va="top", fontsize=8,
                          color="#1b7f3b" if info["verdict"] == "dentro il supporto"
                          else "#b00020")
    fig.suptitle("Supporto: distanza del riferimento dagli spettri del training "
                 "(linea nera = riferimento)", fontsize=12, weight="bold")
    fig.tight_layout()
    return _save(fig, out / "supporto_spettro.png")


def noise_figure(out, result):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    values = np.asarray(result["noise_floor"]["_train_values"], dtype=float)
    values = values[np.isfinite(values)]
    ax.hist(values, bins=80, color=TRAIN, alpha=0.75, label="training (dopo il filtro)")
    ax.axvline(result["noise_floor"]["reference"], color=REF, lw=2, label="riferimento")
    pct = result["noise_floor"]["train"]["percentile"]
    ax.set_title("Dinamica: max log PSD 0.5-10 Hz meno mediana 200-490 Hz\nriferimento al "
                 "%s percentile del training" % ("n/d" if pct is None else "%.1f" % pct),
                 fontsize=10, loc="left")
    ax.set_xlabel("decadi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out / "rumore_di_fondo.png")


def bands_figure(out, result):
    plt = _plt()
    names = list(result["bands"].keys())
    bp = result["_bp_train"]
    fig, axes = plt.subplots(2, len(names), figsize=(2.9 * len(names), 6.2), squeeze=False)
    for i, name in enumerate(names):
        ax = axes[0, i]
        values = bp[:, i][np.isfinite(bp[:, i])]
        ax.hist(values, bins=60, color=TRAIN, alpha=0.75)
        ref = result["bands"][name]["reference"]
        if ref is not None:
            ax.axvline(ref, color=REF, lw=2)
        pct = result["bands"][name]["train"]["percentile"]
        ax.set_title("%s\nriferimento al %s perc." % (name.replace("rel_logpow_", ""),
                                                       "n/d" if pct is None else "%.0f" % pct),
                     fontsize=8)
        ax.tick_params(labelsize=7)
        ax2 = axes[1, i]
        r2 = result["bands"][name]["r2_from_4_temporal"]
        ax2.bar([0], [r2 if r2 is not None else 0], color="#4c78a8")
        ax2.axhline(sc.CRITERIA["redundancy_r2_high"], color="#b00020", lw=1, ls="--")
        ax2.set_ylim(0, 1)
        ax2.set_xticks([])
        ax2.set_title("R2 dalle 4 temporali: %s" % ("n/d" if r2 is None else "%.2f" % r2),
                      fontsize=8)
    axes[0, 0].set_ylabel("simulazioni del training", fontsize=8)
    axes[1, 0].set_ylabel("R2 (test su meta)", fontsize=8)
    fig.suptitle("Potenze relative di banda: posizione del riferimento e ridondanza con le "
                 "4 temporali (linea rossa = soglia esplorativa)", fontsize=11, weight="bold")
    fig.tight_layout()
    return _save(fig, out / "potenze_di_banda.png")


def shape_figure(out, result):
    shape = result.get("shape") or {}
    table = shape.get("bands_vs_shape")
    if not table:
        return None
    plt = _plt()
    import run_verifica
    bands = sc.band_names()
    metrics = run_verifica.SHAPE_KEYS
    matrix = np.full((len(bands), len(metrics)), np.nan)
    counts = np.zeros_like(matrix)
    for row in table:
        i, j = bands.index(row["band"]), metrics.index(row["metric"])
        matrix[i, j] = np.nan if row["spearman"] is None else row["spearman"]
        counts[i, j] = row["n"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(bands)):
        for j in range(len(metrics)):
            text = "n/d" if np.isnan(matrix[i, j]) else "%.2f" % matrix[i, j]
            ax.text(j, i, text + "\nn=%d" % counts[i, j], ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(bands)))
    ax.set_yticklabels([b.replace("rel_logpow_", "") for b in bands], fontsize=8)
    fig.colorbar(image, ax=ax, label="Spearman")
    ax.set_title("Simulazioni del PPC: potenze di banda contro metriche di forma del profilo "
                 "(%s)" % shape.get("verdict_bands"), fontsize=10, loc="left")
    fig.tight_layout()
    return _save(fig, out / "spettro_vs_forma.png")


def burst_features_figure(out, result, staged_names=("burst_mean_fr_mean",
                                                     "burst_numsubpeaks_mean")):
    plt = _plt()
    rows = [(n, v) for n, v in result["burst_features"].items() if v["train"]["n"]]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.6))
    for k, (name, info) in enumerate(rows):
        t = info["train"]
        if t.get("q05") is None:
            continue
        ax.plot([t["q05"], t["q95"]], [k, k], color=TRAIN, lw=6, alpha=0.5)
        ax.plot([t["q50"]], [k], "|", color=TRAIN, ms=14)
        if info["reference"] is not None:
            ax.plot([info["reference"]], [k], "o", color=REF)
        label = "%s  (rif. al %s perc.; zeri nel training %.0f%%; R2 temp. %s)" % (
            name, "n/d" if t["percentile"] is None else "%.0f" % t["percentile"],
            100 * (t.get("fraction_zero") or 0),
            "-" if info["r2_from_4_temporal"] is None else "%.2f" % info["r2_from_4_temporal"])
        ax.text(1.01, k, label, transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.set_xscale("symlog", linthresh=1e-2)
    ax.set_yticks([])
    ax.set_xlabel("valore (barra = q5-q95 del training accettato, tacca = mediana, "
                  "punto = riferimento)")
    ax.set_title("Feature di burst: dove cade il riferimento nel training", fontsize=10,
                 loc="left")
    fig.tight_layout()
    return _save(fig, out / "feature_di_burst_supporto.png")


def make_all(out, result, reference, f_axis):
    out = Path(out)
    figures = {}
    for name, fn in (("spettro", lambda: spectrum_figure(out, result, reference, f_axis)),
                     ("supporto", lambda: support_figure(out, result)),
                     ("rumore", lambda: noise_figure(out, result)),
                     ("bande", lambda: bands_figure(out, result)),
                     ("forma", lambda: shape_figure(out, result)),
                     ("burst", lambda: burst_features_figure(out, result))):
        try:
            figures[name] = fn()
        except Exception as exc:
            figures[name] = "ERRORE: " + type(exc).__name__ + ": " + str(exc)
    return figures
