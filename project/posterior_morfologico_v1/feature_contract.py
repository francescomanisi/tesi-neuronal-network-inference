"""Contratto congelato per il posterior temporale + morfologico (4 vs 6 feature).

Contiene, senza dipendenze da AutoMIND/torch/sbi:
- i 28 nomi dei parametri fisici (ordine del prior fornito);
- l'ordine esatto delle 6 feature e le 4 temporali del riferimento;
- le trasformazioni per feature, coerenti con il dominio fisico;
- la regola deterministica di split per gruppo (hash di theta);
- il gate QC stretto riusato dal pacchetto controllo_training_originale.

Fonti verificate (copie congelate nel repository, non riscritte qui):
- automind/utils/dist_utils.py -> preproc_dataframe, x_bounds_and_transforms
- automind/analysis/spikes_summary.py -> compute_burst_summaries
"""
import hashlib
import math

import numpy as np

# Ordine/nomi congelati dal prior fornito (PRIOR_CONTRACT.json del progetto originale).
THETA_NAMES = [
    "params_net.exc_prop",
    "params_net.p_e2e",
    "params_net.p_e2i",
    "params_net.p_i2e",
    "params_net.p_i2i",
    "params_net.R_pe2e",
    "params_net.R_Qe2e",
    "params_Epop.p_igniters",
    "params_net.n_clusters",
    "params_Epop.C",
    "params_Epop.g_L",
    "params_Epop.v_rest",
    "params_Epop.v_thresh",
    "params_Epop.v_reset",
    "params_Epop.t_refrac",
    "params_Epop.delta_T",
    "params_Epop.a",
    "params_Epop.b",
    "params_Epop.tau_w",
    "params_Epop.E_gi",
    "params_Epop.Q_ge",
    "params_Epop.Q_gi",
    "params_Epop.tau_ge",
    "params_Epop.tau_gi",
    "params_Epop.poisson_rate",
    "params_Ipop.Q_ge",
    "params_Ipop.Q_gi",
    "params_Ipop.poisson_rate",
]
THETA_DIM = len(THETA_NAMES)

# Le quattro feature temporali: stesso ordine del notebook Demo 2 verificato.
FEATURES_4 = [
    "burst_interval_mean",
    "burst_interval_cv",
    "burst_width_mean",
    "burst_offset_time_mean",
]
# Due feature morfologiche di questo esperimento (esperimento grezzo, non raw waveforms).
FEATURES_MORPH = ["burst_mean_fr_mean", "burst_numsubpeaks_mean"]
FEATURES_6 = FEATURES_4 + FEATURES_MORPH

# Trasformazioni esplicite, con dominio biologico dichiarato.
# kind "log10": richiede valore > 0. kind "identity": richiede valore >= lower.
# lower/upper sono i limiti di dominio usati dal QC e dalla trasformazione.
TRANSFORMS = {
    # Coerenti con x_bounds_and_transforms ufficiale ({[low,None], True} = log10).
    "burst_interval_mean": {"kind": "log10", "lower": 0.01, "upper": None},
    "burst_interval_cv": {"kind": "log10", "lower": 1e-4, "upper": None},
    "burst_width_mean": {"kind": "log10", "lower": 1e-4, "upper": None},
    "burst_offset_time_mean": {"kind": "log10", "lower": 1e-4, "upper": None},
    # Scelta dichiarata di questo esperimento, non ufficiale:
    # burst_mean_fr_mean e media del rapporto rate medio / altezza del picco nel
    # codice sorgente verificato: rapporto adimensionale in (0, 1]. Il limite
    # superiore 1 e implicato dalla sorgente (media di un kernel <= suo massimo);
    # la tolleranza 1e-6 assorbe solo errore numerico in virgola mobile.
    "burst_mean_fr_mean": {"kind": "log10", "lower": 1e-6, "upper": 1.0 + 1e-6},
    # Conteggio medio di sottopicchi (escluso il picco principale): >= 0, illimitato
    # sopra. Identity: lo zero e un valore legittimo e non si inventa una positivita.
    "burst_numsubpeaks_mean": {"kind": "identity", "lower": 0.0, "upper": None},
}

# Colonne di contesto/metadati necessarie per QC, split e riproducibilita.
REQUIRED_COLUMNS = THETA_NAMES + FEATURES_6 + [
    "params_settings.batch_seed",
    "params_settings.random_seed",
    "params_settings.sim_time",
    "params_analysis.early_stopped",
    "burst_num",
]

# Gate QC stretto: riprende la logica di joint_screen/check_original senza indebolirla.
DURATION_S = 200.1
DURATION_ATOL = 1e-6
MIN_BURSTS = 3

SPLIT_TRAIN_LIMIT = 0.70
SPLIT_VALIDATION_LIMIT = 0.85

FEATURE_SCALE = {
    # Scale delle tolleranze esplorative congelate (non z score, non probabilita).
    "burst_interval_mean": "ratio_log_1.25",
    "burst_interval_cv": "abs_0.1",
    "burst_width_mean": "ratio_log_1.25",
    "burst_offset_time_mean": "ratio_log_1.25",
    "burst_mean_fr_mean": "abs_0.1",
    "burst_numsubpeaks_mean": "abs_1.0",
}


class ContractError(ValueError):
    """Violazione di dominio o di schema del contratto congelato."""


def feature_specs(names):
    names = list(names)
    missing = [n for n in names if n not in TRANSFORMS]
    if missing:
        raise ContractError("Feature fuori contratto: " + ", ".join(missing))
    return [TRANSFORMS[n] for n in names]


def valid_mask(values, names):
    """Maschera booleana di dominio (finita, entro i limiti di dominio)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ContractError("Matrice feature di forma inattesa")
    ok = np.isfinite(values).all(axis=1)
    for index, spec in enumerate(feature_specs(names)):
        column = values[:, index]
        if spec["kind"] == "log10":
            ok &= column > 0
        if spec["lower"] is not None:
            ok &= column >= spec["lower"]
        if spec["upper"] is not None:
            ok &= column <= spec["upper"]
    return ok


def transform(values, names):
    """Applica la trasformazione per feature; errore esplicito fuori dominio."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ContractError("Matrice feature di forma inattesa")
    out = np.empty_like(values)
    for index, (name, spec) in enumerate(zip(names, feature_specs(names))):
        column = values[:, index]
        bad = ~np.isfinite(column)
        if spec["kind"] == "log10":
            bad |= column <= 0
        if spec["lower"] is not None:
            bad |= column < spec["lower"]
        if spec["upper"] is not None:
            bad |= column > spec["upper"]
        if bad.any():
            raise ContractError(
                "Valori fuori dominio per " + name + ": " + str(int(bad.sum())) + " righe"
            )
        out[:, index] = np.log10(column) if spec["kind"] == "log10" else column
    return out


def inverse(z, names):
    """Inversa esatta di transform (verificata dai test)."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != len(names):
        raise ContractError("Matrice trasformata di forma inattesa")
    out = np.empty_like(z)
    for index, spec in enumerate(feature_specs(names)):
        column = z[:, index]
        if not np.isfinite(column).all():
            raise ContractError("Valori trasformati non finiti")
        out[:, index] = np.power(10.0, column) if spec["kind"] == "log10" else column
    return out


def fit_standardizer(transformed):
    """Statistiche di standardizzazione calcolate SOLO sul train."""
    transformed = np.asarray(transformed, dtype=float)
    if transformed.ndim != 2 or len(transformed) == 0:
        raise ContractError("Train non utilizzabile per la standardizzazione")
    mean = transformed.mean(axis=0)
    std = transformed.std(axis=0, ddof=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ContractError("Media/deviazione non finiti")
    constant = std <= 0
    if constant.any():
        raise ContractError(
            "Dimensioni costanti nel train: " + str(np.flatnonzero(constant).tolist())
        )
    return mean, std


def standardize(transformed, mean, std):
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    if mean.shape != std.shape or (std <= 0).any():
        raise ContractError("Standardizzatore non valido")
    return (np.asarray(transformed, dtype=float) - mean) / std


def destandardize(scaled, mean, std):
    return np.asarray(scaled, dtype=float) * np.asarray(std, dtype=float) + np.asarray(
        mean, dtype=float
    )


def group_key(theta_row):
    """Chiave di gruppo stabile: bit esatti di theta in float64."""
    row = np.ascontiguousarray(np.asarray(theta_row, dtype=np.float64))
    if row.ndim != 1 or row.shape[0] != THETA_DIM:
        raise ContractError("theta di forma inattesa per la chiave di gruppo")
    if not np.isfinite(row).all():
        raise ContractError("theta non finito nella chiave di gruppo")
    return hashlib.sha256(row.tobytes()).digest()


def split_of(theta_row):
    """Split per hash di theta: lo stesso circuito non cambia mai split."""
    digest = group_key(theta_row)
    uniform = int.from_bytes(digest[:8], "big") / float(2 ** 64)
    if uniform < SPLIT_TRAIN_LIMIT:
        return "train"
    if uniform < SPLIT_VALIDATION_LIMIT:
        return "validation"
    return "test"


def screening_error(values, names, target):
    """Errore normalizzato descrittivo sulle 6 scale congelate (non probabilita)."""
    values = np.asarray(values, dtype=float)
    target = np.asarray(target, dtype=float)
    if values.shape[1] != len(names) or target.shape != (len(names),):
        raise ContractError("Forma inattesa nel confronto con il target")
    if not np.isfinite(target).all():
        raise ContractError("Target non finito")
    terms = []
    for index, name in enumerate(names):
        scale = FEATURE_SCALE[name]
        if scale == "ratio_log_1.25":
            if values[:, index].min() <= 0 or target[index] <= 0:
                raise ContractError("Rapporto logaritmico con valore non positivo")
            terms.append(np.abs(np.log(values[:, index] / target[index])) / math.log(1.25))
        elif scale.startswith("abs_"):
            width = float(scale.split("_", 1)[1])
            terms.append(np.abs(values[:, index] - target[index]) / width)
        else:
            raise ContractError("Scala di tolleranza non riconosciuta: " + scale)
    return np.vstack(terms).T
