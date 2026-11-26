#!/usr/bin/env python3
"""Verifica del prior fornito: hash, tipo, ordine dei parametri, dominio.

Regole:
- l'hash SHA256 del file e OBBLIGATORIO e viene verificato PRIMA di unpicklare un
  pickle fidato (nel pipeline reale non esiste un percorso senza hash);
- i limiti del prior non vengono MAI dedotti dai campioni del dataset;
- un prior con marginali non supportate (supporto illimitato, tipo ignoto) e un
  errore esplicito, non un ripiego silenzioso;
- la corrispondenza con il contratto documentato (PRIOR_CONTRACT.json) e
  registrata, mai data per scontata.
"""
import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

import feature_contract as fc

CONTRACT_LINE = re.compile(
    r"^(?P<name>\S+)\s+\((?P<unit>[^)]*)\)\s+~\s+(?P<dist>\w+)\(low:\s*(?P<low>[-+0-9.eE]+),\s*high:\s*(?P<high>[-+0-9.eE]+)\)\s*$"
)


class PriorError(ValueError):
    pass


class UnsupportedPriorError(PriorError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_contract(contract):
    """Legge nomi/limiti dal contratto documentato; nessun valore inventato."""
    names, bounds = [], {}
    for line in contract["distribution"].splitlines():
        match = CONTRACT_LINE.match(line.strip())
        if not match:
            raise PriorError("Riga di contratto prior non interpretabile: " + line.strip())
        names.append(match.group("name"))
        bounds[match.group("name")] = (float(match.group("low")), float(match.group("high")))
    return names, bounds


def load_prior(path, expected_sha256=None, require_match=True):
    """Carica il prior solo dopo la verifica dell'hash.

    Con `require_match=True` (percorso reale del pipeline) l'hash atteso e
    obbligatorio: un prior senza hash noto non viene mai usato come fidato.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise PriorError("Prior non trovato: " + str(path))
    if require_match and not expected_sha256:
        raise PriorError(
            "Hash SHA256 del prior obbligatorio nel percorso reale: nessun pickle "
            "fidato viene caricato senza hash noto.")
    observed = sha256(path)
    matched = bool(expected_sha256) and observed == expected_sha256
    if expected_sha256 and not matched and require_match:
        raise PriorError("SHA256 del prior diverso dall'atteso: " + observed)
    try:
        # L'hash e gia stato verificato: solo ora si unpickla un file fidato.
        return pickle.loads(path.read_bytes()), observed, matched
    except ModuleNotFoundError as exc:
        raise PriorError(
            "Prior non caricabile in questo ambiente (modulo mancante: " + str(exc) + "). "
            "Il prior AutoMIND richiede l'ambiente HPC: nessun ripiego sintetico.") from exc
    except Exception as exc:
        raise PriorError("Prior non caricabile: " + type(exc).__name__ + ": " + str(exc)) from exc


def describe_prior(prior):
    """Descrizione serializzabile senza dipendere da torch."""
    names = list(getattr(prior, "names", []))
    units = list(getattr(prior, "b2_units", []))
    marginals = list(getattr(prior, "marginals", []))
    rows = []
    for index, name in enumerate(names):
        marginal = marginals[index]
        rows.append({
            "name": name,
            "unit": str(units[index]) if index < len(units) else None,
            "type": type(marginal).__name__,
            "repr": str(marginal),
            "low": _as_float(getattr(marginal, "low", None)),
            "high": _as_float(getattr(marginal, "high", None)),
        })
    return {"n_names": len(names), "names": names, "marginals": rows}


def _as_float(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def validate_prior(prior, theta_names=fc.THETA_NAMES):
    """Verifica ordine, supporto limitato e coerenza dei marginali."""
    names = list(getattr(prior, "names", []))
    if not names:
        raise UnsupportedPriorError("Oggetto prior senza attributo 'names'")
    if names != list(theta_names):
        raise UnsupportedPriorError(
            "Ordine/nomi dei parametri del prior diversi dal contratto congelato")
    marginals = list(getattr(prior, "marginals", []))
    if len(marginals) != len(names):
        raise UnsupportedPriorError("Numero di marginali diverso dal numero di nomi")
    bounds = []
    unsupported = []
    for name, marginal in zip(names, marginals):
        low, high = _as_float(getattr(marginal, "low", None)), _as_float(
            getattr(marginal, "high", None))
        if low is None or high is None:
            unsupported.append({"name": name, "type": type(marginal).__name__,
                                "reason": "marginale senza 'low'/'high' finiti (supporto non limitato o tipo non riconosciuto)"})
            continue
        if not high > low:
            unsupported.append({"name": name, "type": type(marginal).__name__,
                                "reason": "limiti non crescenti"})
            continue
        bounds.append((low, high))
    if unsupported:
        raise UnsupportedPriorError(
            "Prior non supportato per il campionamento/standardizzazione: " + json.dumps(unsupported))
    return {"names": names, "bounds": bounds, "minmax": np.asarray(bounds, dtype=float),
            "n_supported": len(bounds)}


def compare_with_contract(prior, contract):
    """Confronto stretto con il contratto documentato; mismatch registrato."""
    contract_names, contract_bounds = parse_contract(contract)
    names = list(getattr(prior, "names", []))
    differences = []
    for name, (low, high) in contract_bounds.items():
        index = names.index(name) if name in names else None
        if index is None:
            differences.append({"name": name, "issue": "assente nel prior caricato"})
            continue
        marginal = list(getattr(prior, "marginals", []))[index]
        obs_low, obs_high = _as_float(getattr(marginal, "low", None)), _as_float(
            getattr(marginal, "high", None))
        if obs_low is None or obs_high is None or not np.isclose(obs_low, low, rtol=1e-9,
                                                                 atol=1e-12) or not np.isclose(
                obs_high, high, rtol=1e-9, atol=1e-12):
            differences.append({"name": name, "contract": [low, high],
                                "observed": [obs_low, obs_high]})
    return {"names_match": names == contract_names,
            "marginal_types": sorted({type(m).__name__ for m in getattr(prior, "marginals", [])}),
            "n_differences": len(differences), "differences": differences,
            "matches_contract": names == contract_names and not differences}


def check_support(prior, theta, tolerance=0.0):
    """Verifica che TUTTE le righe staged stiano nel supporto del prior fornito.

    Non costruisce nessun ripiego: usa i limiti dei marginali del prior.
    """
    theta = np.asarray(theta, dtype=float)
    marginals = list(getattr(prior, "marginals", []))
    if theta.ndim != 2 or len(marginals) != theta.shape[1]:
        raise PriorError("Supporto non verificabile: forma di theta incoerente col prior")
    if not np.isfinite(theta).all():
        bad = np.flatnonzero(~np.isfinite(theta).all(axis=1))
        return {"n_rows": int(theta.shape[0]), "n_outside": int(bad.size),
                "outside_rows": bad[:20].tolist(), "all_inside": False,
                "reason": "theta contiene valori non finiti"}
    inside = np.ones(theta.shape[0], dtype=bool)
    per_parameter = {}
    for index, marginal in enumerate(marginals):
        low = _as_float(getattr(marginal, "low", None))
        high = _as_float(getattr(marginal, "high", None))
        if low is None or high is None:
            raise UnsupportedPriorError(
                "Marginale senza limiti finiti: supporto non verificabile")
        column_inside = ((theta[:, index] >= low - tolerance) &
                         (theta[:, index] <= high + tolerance))
        per_parameter[list(getattr(prior, "names", []))[index]] = int((~column_inside).sum())
        inside &= column_inside
    outside = np.flatnonzero(~inside)
    return {"n_rows": int(theta.shape[0]), "n_outside": int(outside.size),
            "outside_rows": outside[:20].tolist(), "all_inside": bool(outside.size == 0),
            "per_parameter_outside": per_parameter, "tolerance": float(tolerance)}


def prior_log_prob(prior, theta):
    """log p(theta) dal prior fornito.

    Il prior fornito (`CustomIndependentJoint`, sottoclasse di
    `sbi.utils.MultipleIndependent`) espone `log_prob`: la sua assenza e un errore
    esplicito, non un ripiego uniforme.
    """
    log_prob = getattr(prior, "log_prob", None)
    if not callable(log_prob):
        raise PriorError(
            "Il prior fornito non espone log_prob: richiesto dal contratto. "
            "Nessun ripiego uniforme applicato.")
    theta = np.asarray(theta, dtype=float)
    try:
        import torch
        with torch.no_grad():
            value = log_prob(torch.as_tensor(theta, dtype=torch.float32))
        return np.asarray(value.detach().cpu().numpy(), dtype=float).reshape(-1)
    except ImportError as exc:
        raise PriorError(
            "log_prob del prior richiede torch, non disponibile: " + str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verifica del prior fornito.")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True,
                        help="obbligatorio: nessun pickle fidato senza hash noto")
    parser.add_argument("--contract", type=Path, default=Path(__file__).parent / "PRIOR_CONTRACT.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    prior, observed, matched = load_prior(args.prior, args.prior_sha256, require_match=True)
    report = {"path": str(args.prior.resolve()), "sha256": observed,
              "sha256_matched_expected": matched,
              "prior": describe_prior(prior),
              "validation": {k: v for k, v in validate_prior(prior).items() if k != "minmax"}}
    contract_path = Path(args.contract)
    if contract_path.is_file():
        report["contract"] = compare_with_contract(prior, json.loads(contract_path.read_text()))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    print(json.dumps({"sha256": observed, "matched": matched,
                      "contract_matches": report.get("contract", {}).get("matches_contract")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
