#!/usr/bin/env python3
"""Braccio di controllo: posterior ufficiale 5065886 caricato e mai riaddestrato.

Regole del contratto scientifico applicate qui:

- il pickle ufficiale viene usato SOLO dopo la verifica SHA256 (obbligatoria);
- il controllo usa il PROPRIO `x_bounds_and_transforms` e il PROPRIO
  `x_standardizing_func` salvati nel pickle: nessuno standardizzatore nuovo
  viene applicato al controllo;
- la mappa unit-cube <-> parametri fisici usa i limiti del prior ORIGINALE
  (`prior_original`, altrimenti i marginali della posterior stessa), esattamente
  come `automind.utils.dist_utils.standardize_theta(..., destandardize=True)`;
- il campionamento NON ordina e NON seleziona i campioni: `oversample_factor`
  resta 1, quindi la densita posteriore non viene usata per scegliere.

Nessuna funzione di questo modulo costruisce un SNPE, un ottimizzatore o un
addestramento: il controllo e immutabile per costruzione, e il test
`test_official_control.py` lo verifica sul sorgente.
"""
from pathlib import Path

import numpy as np

import feature_contract as fc

OFFICIAL_POSTERIOR_SHA256 = "021f355a23ffec7631f782ba30f4642d273dd66c6af0f19749526e696902277d"
OFFICIAL_POSTERIOR_PATH = "/scratch1/fmanisi/automind_sara_test/demo2_data/5065886_posterior.pickle"


class OfficialControlError(RuntimeError):
    pass


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official(path, expected_sha256, pickle_module=None):
    """Carica il pickle ufficiale SOLO dopo la verifica dell'hash."""
    import pickle as _pickle
    pickle_module = pickle_module or _pickle
    path = Path(path)
    if not path.is_file():
        raise OfficialControlError("Posterior ufficiale non trovato: " + str(path))
    if not expected_sha256:
        raise OfficialControlError(
            "Hash SHA256 del posterior ufficiale obbligatorio: nessun pickle fidato "
            "viene caricato senza hash noto.")
    observed = sha256(path)
    if observed != expected_sha256:
        raise OfficialControlError(
            "SHA256 del posterior ufficiale diverso dall'atteso: " + observed)
    try:
        posterior = pickle_module.loads(path.read_bytes())
    except ModuleNotFoundError as exc:
        raise OfficialControlError(
            "Posterior ufficiale non caricabile in questo ambiente (modulo mancante: " +
            str(exc) + "). Serve l'ambiente HPC: nessun ripiego sintetico.") from exc
    except Exception as exc:
        raise OfficialControlError("Posterior ufficiale non caricabile: " +
                                   type(exc).__name__ + ": " + str(exc)) from exc
    return posterior, observed


def official_feature_order(posterior):
    transforms = getattr(posterior, "x_bounds_and_transforms", None)
    if not isinstance(transforms, dict) or not transforms:
        raise OfficialControlError(
            "Il posterior ufficiale non espone x_bounds_and_transforms: contratto violato")
    return list(transforms.keys())


def validate_official(posterior, expected_features=None):
    """Verifica le proprieta su cui si basa il controllo, senza addestrare nulla."""
    expected_features = list(expected_features or fc.FEATURES_4)
    order = official_feature_order(posterior)
    names = list(getattr(posterior, "names", []))
    standardizer = getattr(posterior, "x_standardizing_func", None)
    checks = {
        "feature_order": order,
        "feature_order_matches_contract": order == expected_features,
        "theta_names_match_contract": names == fc.THETA_NAMES,
        "n_parameters": len(names),
        "has_x_standardizing_func": standardizer is not None,
        "x_standardizing_func_type": type(standardizer).__name__ if standardizer is not None
        else None,
        "has_sample": callable(getattr(posterior, "sample", None)),
    }
    if not checks["feature_order_matches_contract"]:
        raise OfficialControlError(
            "Ordine delle feature del controllo diverso dal contratto: " + repr(order))
    if not checks["theta_names_match_contract"]:
        raise OfficialControlError("Nomi dei 28 parametri diversi dal contratto")
    if not checks["has_x_standardizing_func"]:
        raise OfficialControlError(
            "Il posterior ufficiale non espone x_standardizing_func: il controllo "
            "richiede il PROPRIO standardizzatore salvato, non uno nuovo")
    if not checks["has_sample"]:
        raise OfficialControlError("Il posterior ufficiale non espone sample()")
    return checks


def apply_official_transform(raw_row, x_bounds_and_transforms, feature_order):
    """Trasformazione ufficiale fedele a `dist_utils.preproc_dataframe`.

    `proc_one_column` porta a NaN i valori fuori dai limiti dichiarati e poi applica
    il log10 quando il flag e True. Un limite superiore `None` NON esclude nulla:
    `serie > None` e False in pandas, come nella funzione ufficiale.
    """
    raw = np.asarray(raw_row, dtype=float).reshape(-1)
    if raw.shape[0] != len(feature_order):
        raise OfficialControlError("Riga di feature con lunghezza inattesa")
    out = np.empty(raw.shape[0], dtype=float)
    for index, name in enumerate(feature_order):
        try:
            bound, log_feature = x_bounds_and_transforms[name]
            low, high = bound[0], bound[1]
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise OfficialControlError(
                "x_bounds_and_transforms non interpretabile per " + str(name)) from exc
        value = raw[index]
        if low is not None and value < low:
            value = np.nan
        if high is not None and value > high:
            value = np.nan
        if log_feature:
            value = np.log10(value) if np.isfinite(value) and value > 0 else np.nan
        out[index] = value
    return out


def theta_minmax(prior_like):
    """Limiti fisici dei 28 marginali (None -> errore esplicito)."""
    names = list(getattr(prior_like, "names", []))
    marginals = list(getattr(prior_like, "marginals", []))
    if len(marginals) != len(names) or not names:
        raise OfficialControlError("Oggetto prior senza marginali coerenti")
    bounds = []
    for marginal in marginals:
        low = getattr(marginal, "low", None)
        high = getattr(marginal, "high", None)
        if low is None or high is None:
            raise OfficialControlError(
                "Marginale senza low/high finiti: mappa unit-cube non definita")
        bounds.append((float(low), float(high)))
    return np.asarray(bounds, dtype=float)


def physical_to_unit(theta, minmax):
    """theta fisico -> [0,1]^28 con i limiti del prior originale."""
    theta = np.asarray(theta, dtype=float)
    minmax = np.asarray(minmax, dtype=float)
    if theta.shape[-1] != minmax.shape[0]:
        raise OfficialControlError("Dimensione di theta diversa dai limiti del prior")
    if not np.isfinite(minmax).all() or not (minmax[:, 1] > minmax[:, 0]).all():
        raise OfficialControlError("Limiti del prior non crescenti")
    return (theta - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])


def unit_to_physical(unit_theta, minmax):
    """[0,1]^28 -> theta fisico (inversa esatta di physical_to_unit)."""
    unit_theta = np.asarray(unit_theta, dtype=float)
    minmax = np.asarray(minmax, dtype=float)
    if unit_theta.shape[-1] != minmax.shape[0]:
        raise OfficialControlError("Dimensione di theta diversa dai limiti del prior")
    return unit_theta * (minmax[:, 1] - minmax[:, 0]) + minmax[:, 0]


def physical_prior(posterior):
    """Prior ORIGINALE del controllo (limiti fisici), mai un ripiego inventato."""
    candidate = getattr(posterior, "prior_original", None)
    if candidate is not None and list(getattr(candidate, "names", [])) == fc.THETA_NAMES:
        return candidate
    if list(getattr(posterior, "names", [])) == fc.THETA_NAMES:
        return posterior
    raise OfficialControlError(
        "Il controllo non espone il prior originale con i 28 nomi: non si "
        "costruisce una mappa unit-cube arbitraria")


def condition_official(posterior, target_row):
    """x_o del controllo: trasformazione + standardizzatore PROPRI del pickle."""
    import torch
    order = official_feature_order(posterior)
    raw = np.asarray([float(target_row[name]) for name in order], dtype=float)
    transformed = apply_official_transform(raw, posterior.x_bounds_and_transforms, order)
    if not np.isfinite(transformed).all():
        bad = [order[i] for i in np.flatnonzero(~np.isfinite(transformed))]
        raise OfficialControlError(
            "Il riferimento e fuori dal dominio delle trasformazioni ufficiali per: " +
            ", ".join(bad) + ". Il controllo non viene condizionato: nessun clipping "
            "silenzioso, nessuna riga sostitutiva.")
    with torch.no_grad():
        tensor = posterior.x_standardizing_func(
            torch.as_tensor(transformed[None, :], dtype=torch.float32))
    standard = tensor.detach().cpu().numpy().copy()
    if standard.shape != (1, len(order)) or not np.isfinite(standard).all():
        raise OfficialControlError("Standardizzazione ufficiale non valida")
    return {"feature_order": order, "raw": raw, "transformed": transformed,
            "standardized": standard[0], "tensor": tensor}


def sample_official(posterior, x_o, n_samples, seed, expected_theta_dim=fc.THETA_DIM):
    """20 circuiti nell'ordine di estrazione, senza ranking di densita o di fit."""
    import inspect
    import torch
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    signature = inspect.signature(posterior.sample)
    kwargs = {}
    if "x" in signature.parameters:
        kwargs["x"] = x_o
    if "show_progress_bars" in signature.parameters:
        kwargs["show_progress_bars"] = False
    if "sample_shape" in signature.parameters:
        samples = posterior.sample(**dict(kwargs, sample_shape=(int(n_samples),)))
    else:
        samples = posterior.sample((int(n_samples),), **kwargs)
    unit = np.asarray(samples.detach().cpu().numpy(), dtype=float)
    if unit.ndim != 2 or unit.shape[0] != int(n_samples) or unit.shape[1] != int(
            expected_theta_dim):
        raise OfficialControlError(
            "Forma dei campioni ufficiali inattesa: " + str(unit.shape))
    if not np.isfinite(unit).all():
        raise OfficialControlError("Campioni ufficiali non finiti")
    minmax = theta_minmax(physical_prior(posterior))
    physical = unit_to_physical(unit, minmax)
    inside = ((physical >= minmax[:, 0] - 1e-9) &
              (physical <= minmax[:, 1] + 1e-9)).all(axis=1)
    if not inside.all():
        raise OfficialControlError(
            "Campioni ufficiali fuori dai limiti del prior originale: " +
            str(int((~inside).sum())) + ". Nessun campione sostitutivo.")
    return physical, {"sample_signature": str(signature), "kwargs_keys": sorted(kwargs),
                      "oversample_factor": 1,
                      "ordering": "ordine di estrazione della posterior (nessun ranking)",
                      "unit_cube_transformed_to_physical": True,
                      "theta_dim": int(expected_theta_dim)}
