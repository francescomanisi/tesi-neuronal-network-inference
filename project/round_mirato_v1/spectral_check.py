#!/usr/bin/env python3
"""Verifica dello spettro di potenza come condizionamento: solo NumPy/pandas.

Domanda: le colonne `psd_*` del training AutoMIND (spettro di Welch del rate
eccitatorio, 0-500 Hz a 0.5 Hz) possono condizionare un posterior sul
riferimento Demo 2, e portano informazione sulla FORMA del burst che le quattro
feature temporali non hanno gia?

Quattro controlli, nessun addestramento:

1. supporto: lo spettro del riferimento (normalizzato come fanno gli autori)
   cade dentro la nuvola degli spettri del training accettato dal QC?
2. rumore di fondo: la dinamica fra bassa e alta frequenza del riferimento
   (64 canali MEA) e confrontabile con quella delle simulazioni (migliaia di
   neuroni)? E il motivo piu plausibile per cui gli autori spengono la PSD sugli
   organoidi (`organoid_utils.run_organoid_analysis`);
3. ridondanza: quanto delle potenze di banda e gia spiegato dalle 4 temporali;
4. forma: sulle simulazioni del PPC (di cui si conoscono le metriche di forma
   del profilo) le potenze di banda sono correlate con salita, decadimento,
   plateau?

`manual_filter_logPSD` e `logPSD_scaler` sono copie FEDELI di
`automind/utils/analysis_utils.py` e `automind/utils/dist_utils.py` (stessi
default); sull'HPC il job confronta la copia con la funzione ufficiale.
"""
import math

import numpy as np

# Bande per le potenze relative (Hz): ottave da 0.5 a 32 Hz.
BANDS = ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0), (16.0, 32.0))
TOTAL_BAND = (0.5, 100.0)
# Bande di frequenza per il controllo di supporto (spettro intero normalizzato).
SUPPORT_BANDS = ((0.5, 10.0), (0.5, 20.0), (0.5, 50.0), (1.0, 100.0), (1.0, 490.0))
HIGH_BAND = (200.0, 490.0)
LOW_BAND = (0.5, 10.0)
N_PCS = 10
KNN_K = 10

# Criteri ESPLORATIVI dichiarati prima di vedere i dati: servono solo a decidere
# se vale la pena addestrare un posterior condizionato sullo spettro.
CRITERIA = {
    "support_percentile_ok": 95.0,
    "support_percentile_borderline": 99.0,
    "shape_abs_spearman_informative": 0.5,
    "shape_min_n": 20,
    "redundancy_r2_high": 0.8,
}


def f_axis_from_columns(columns):
    """Asse delle frequenze dai nomi `psd_<f>` (ordine delle colonne)."""
    values = []
    for name in columns:
        if not str(name).startswith("psd_"):
            raise ValueError("Colonna PSD inattesa: " + str(name))
        values.append(float(str(name)[4:]))
    axis = np.asarray(values, dtype=float)
    if len(axis) > 1 and not (np.diff(axis) > 0).all():
        raise ValueError("Asse delle frequenze non crescente")
    return axis


# --------------------------------------------------------------------------- #
# Copie fedeli delle funzioni AutoMIND
# --------------------------------------------------------------------------- #
def manual_filter_logPSD(log_psd, f_axis, f_bounds=(1, 490),
                         bounds_hyperactive=(6.5, 13), bounds_silent=(7e-4, 0.14)):
    """Copia di analysis_utils.manual_filter_logPSD: indici delle righe buone."""
    f_idx = np.logical_and(f_axis >= f_bounds[0], f_axis <= f_bounds[1])
    log_psd = log_psd[:, f_idx]
    logpsd_range = log_psd.max(1) - log_psd.min(1)
    bad_hyper = (log_psd.var(1) > bounds_hyperactive[0]) & (logpsd_range > bounds_hyperactive[1])
    bad_silent = (log_psd.var(1) < bounds_silent[0]) & (logpsd_range < bounds_silent[1])
    bad_nan = np.isinf(log_psd).any(axis=1) | np.isnan(log_psd).any(axis=1)
    return ~(bad_nan | bad_silent | bad_hyper)


def logPSD_scaler(log_psd, demean=True, scaler=0.1):
    """Copia di dist_utils.logPSD_scaler (NumPy): sottrae la media log per riga."""
    log_psd = np.asarray(log_psd, dtype=float)
    if demean:
        log_psd = log_psd - log_psd.mean(1, keepdims=True)
    return log_psd * scaler


def safe_log10(psd):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(np.asarray(psd, dtype=float))


def normalized(psd, f_axis, band):
    """Pipeline degli autori su una banda: log10, selezione, sottrazione della media."""
    sel = (f_axis >= band[0]) & (f_axis <= band[1])
    with np.errstate(invalid="ignore"):
        return logPSD_scaler(safe_log10(psd)[:, sel]), f_axis[sel]


# --------------------------------------------------------------------------- #
# Feature di banda e dinamica
# --------------------------------------------------------------------------- #
def band_powers(psd, f_axis, bands=BANDS, total=TOTAL_BAND):
    """log10(potenza nella banda / potenza totale 0.5-100 Hz): invariante all'ampiezza."""
    psd = np.asarray(psd, dtype=float)
    tot_sel = (f_axis >= total[0]) & (f_axis <= total[1])
    total_power = psd[:, tot_sel].sum(1)
    out = np.full((psd.shape[0], len(bands)), np.nan)
    for index, (lo, hi) in enumerate(bands):
        sel = (f_axis >= lo) & (f_axis < hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, index] = np.log10(psd[:, sel].sum(1) / total_power)
    out[~np.isfinite(out)] = np.nan
    return out


def band_names(bands=BANDS):
    return ["rel_logpow_%g_%gHz" % band for band in bands]


def dynamic_range(psd, f_axis, low=LOW_BAND, high=HIGH_BAND):
    """max log10 PSD in bassa frequenza meno mediana log10 PSD in alta frequenza.

    Misura quanto lo spettro delle dinamiche lente emerge sopra il fondo ad alta
    frequenza (dominato dal rumore di conteggio degli spike, che dipende dal
    numero di unita sommate).
    """
    log_psd = safe_log10(psd)
    lo = (f_axis >= low[0]) & (f_axis <= low[1])
    hi = (f_axis >= high[0]) & (f_axis <= high[1])
    value = np.nanmax(log_psd[:, lo], axis=1) - np.nanmedian(log_psd[:, hi], axis=1)
    value[~np.isfinite(value)] = np.nan
    return value


# --------------------------------------------------------------------------- #
# Supporto
# --------------------------------------------------------------------------- #
class Whitener:
    """PCA sbiancata stimata SOLO sul train."""

    def __init__(self, data, n_pcs=N_PCS):
        data = np.asarray(data, dtype=float)
        self.mean = data.mean(0)
        centered = data - self.mean
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = int(min(n_pcs, vt.shape[0]))
        self.components = vt[:k]
        self.scale = s[:k] / math.sqrt(max(1, len(data) - 1))
        self.scale[self.scale <= 0] = 1.0
        variance = s ** 2
        self.explained = float(variance[:k].sum() / variance.sum()) if variance.sum() else 0.0

    def transform(self, data):
        return ((np.asarray(data, dtype=float) - self.mean) @ self.components.T) / self.scale


def knn_mean_distance(queries, pool, k=KNN_K, exclude_self=False, block=512):
    """Distanza media dai k vicini nel pool (forza bruta a blocchi)."""
    queries = np.asarray(queries, dtype=float)
    pool = np.asarray(pool, dtype=float)
    pool_sq = (pool ** 2).sum(1)
    out = np.empty(len(queries))
    kk = k + 1 if exclude_self else k
    for start in range(0, len(queries), block):
        q = queries[start:start + block]
        d2 = (q ** 2).sum(1)[:, None] + pool_sq[None, :] - 2.0 * q @ pool.T
        np.maximum(d2, 0.0, out=d2)
        part = np.partition(d2, kk - 1, axis=1)[:, :kk]
        part.sort(axis=1)
        if exclude_self:
            part = part[:, 1:]
        out[start:start + block] = np.sqrt(part).mean(1)
    return out


def percentile_of(value, distribution):
    distribution = np.asarray(distribution, dtype=float)
    distribution = distribution[np.isfinite(distribution)]
    if not len(distribution) or value is None or not np.isfinite(value):
        return None
    return float(100.0 * np.mean(distribution < value))


def support_check(train_norm, reference_norm, rng, n_pcs=N_PCS, k=KNN_K,
                  n_fit=20000, n_null=2000):
    """Percentili di Mahalanobis (PCA) e kNN del riferimento rispetto al train."""
    train_norm = np.asarray(train_norm, dtype=float)
    fit_idx = rng.choice(len(train_norm), size=min(n_fit, len(train_norm)), replace=False)
    whitener = Whitener(train_norm[fit_idx], n_pcs)
    z_train = whitener.transform(train_norm)
    z_ref = whitener.transform(np.asarray(reference_norm, dtype=float).reshape(1, -1))
    maha_train = np.sqrt((z_train ** 2).sum(1))
    maha_ref = float(np.sqrt((z_ref ** 2).sum()))
    null_idx = rng.choice(len(z_train), size=min(n_null, len(z_train)), replace=False)
    knn_null = knn_mean_distance(z_train[null_idx], z_train, k=k, exclude_self=True)
    knn_ref = float(knn_mean_distance(z_ref, z_train, k=k)[0])
    # Residuo fuori dalle prime PC: lo spettro del riferimento puo avere una forma
    # che le PC del training non descrivono affatto.
    recon = lambda data, z: whitener.mean + (z * whitener.scale) @ whitener.components
    resid_train = np.sqrt(((train_norm[null_idx] - recon(train_norm, z_train[null_idx])) ** 2)
                          .sum(1))
    resid_ref = float(np.sqrt(((np.asarray(reference_norm).reshape(1, -1) -
                                recon(None, z_ref)) ** 2).sum()))
    return {"n_train": int(len(train_norm)), "n_pcs": int(len(whitener.components)),
            "explained_variance": whitener.explained,
            "mahalanobis_reference": maha_ref,
            "mahalanobis_percentile": percentile_of(maha_ref, maha_train),
            "knn_reference": knn_ref, "knn_percentile": percentile_of(knn_ref, knn_null),
            "residual_reference": resid_ref,
            "residual_percentile": percentile_of(resid_ref, resid_train),
            "knn_null": knn_null, "mahalanobis_train": maha_train,
            "residual_null": resid_train}


def support_verdict(percentiles):
    values = [p for p in percentiles if p is not None]
    if not values:
        return "non valutabile"
    worst = max(values)
    if worst < CRITERIA["support_percentile_ok"]:
        return "dentro il supporto"
    if worst < CRITERIA["support_percentile_borderline"]:
        return "al margine del supporto"
    return "fuori dal supporto"


# --------------------------------------------------------------------------- #
# Ridondanza e forma
# --------------------------------------------------------------------------- #
def r2_from_predictors(y, x):
    """R^2 di una regressione lineare con termini quadratici (stima su meta, test su meta)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    y, x = y[ok], x[ok]
    if len(y) < 50:
        return None
    design = np.column_stack([np.ones(len(x)), x, x ** 2] +
                             [x[:, i] * x[:, j] for i in range(x.shape[1])
                              for j in range(i + 1, x.shape[1])])
    half = len(y) // 2
    coef, *_ = np.linalg.lstsq(design[:half], y[:half], rcond=None)
    pred = design[half:] @ coef
    ss_res = float(((y[half:] - pred) ** 2).sum())
    ss_tot = float(((y[half:] - y[half:].mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else None


def spearman(a, b):
    import pandas as pd
    a = pd.Series(np.asarray(a, dtype=float))
    b = pd.Series(np.asarray(b, dtype=float))
    ok = a.notna() & b.notna()
    n = int(ok.sum())
    if n < 3:
        return None, n
    ra, rb = a[ok].rank(), b[ok].rank()
    if ra.std() == 0 or rb.std() == 0:
        return None, n
    return float(np.corrcoef(ra, rb)[0, 1]), n


def correlation_table(x, x_names, y, y_names):
    rows = []
    for i, xn in enumerate(x_names):
        for j, yn in enumerate(y_names):
            rho, n = spearman(x[:, i], y[:, j])
            rows.append({"band": xn, "metric": yn, "spearman": rho, "n": n})
    return rows


def shape_verdict(rows):
    good = [r for r in rows if r["spearman"] is not None and r["n"] >= CRITERIA["shape_min_n"]]
    if not good:
        return "non valutabile", None
    best = max(good, key=lambda r: abs(r["spearman"]))
    if abs(best["spearman"]) >= CRITERIA["shape_abs_spearman_informative"]:
        return "informativo sulla forma", best
    return "poco informativo sulla forma", best


def quantile_position(value, distribution):
    """Percentile del valore e quota del training esattamente uguale (es. zeri)."""
    distribution = np.asarray(distribution, dtype=float)
    distribution = distribution[np.isfinite(distribution)]
    if not len(distribution) or value is None or not np.isfinite(value):
        return {"percentile": None, "fraction_equal": None, "n": int(len(distribution))}
    return {"percentile": float(100.0 * np.mean(distribution < value)),
            "fraction_equal": float(np.mean(distribution == value)),
            "fraction_zero": float(np.mean(distribution == 0)),
            "q05": float(np.percentile(distribution, 5)),
            "q50": float(np.percentile(distribution, 50)),
            "q95": float(np.percentile(distribution, 95)),
            "n": int(len(distribution))}
