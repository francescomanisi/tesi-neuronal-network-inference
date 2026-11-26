#!/usr/bin/env python3
"""Campionamento NSF4 per un bersaglio: reiezione esplicita dentro la scatola.

Regole:

* i campioni vengono dalla PROPOSAL del flusso (nessuna troncatura automatica
  della libreria) e sono **rifiutati** se cadono fuori dal cubo unitario [0,1]^28,
  che e il prior di addestramento; nessun campione viene tagliato o riportato
  dentro la scatola;
* il tetto di proposte e ASSOLUTO (`max_proposals`): l'ultimo lotto e il RESIDUO
  (`min(batch, tetto - proposte)`), quindi il ciclo non supera mai il tetto e con
  zero accettazione termina sempre;
* se i campioni accettati non bastano il campionamento FALLISCE e non scrive il
  CSV: nessun campione mancante, nessun ripiego silenzioso;
* l'ordine e quello di estrazione: nessuna graduatoria, nessuna selezione dei
  campioni migliori;
* il bersaglio viene trasformato e standardizzato con il contratto PROPRIO del
  modello (mai lo standardizzatore di un altro fit), e i campioni sono riportati
  al theta fisico con i limiti del prior originale;
* tutto il campionamento avviene sotto `torch.no_grad()`.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

import direct_training
import feature_contract as fc
import nsf_training
import prior_guard
import sbi_env

MAX_PROPOSALS = 1000000
DEFAULT_SAMPLES = 1000
DEFAULT_BATCH = 2000


class ExportError(RuntimeError):
    pass


class SamplingStopped(ExportError):
    """Stop richiesto durante il campionamento: nessun CSV, fase incompleta."""


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def condition(meta, target_row):
    """x_o con la trasformazione e lo standardizzatore PROPRI del modello."""
    names = list(meta["features"])
    if names != fc.FEATURES_4:
        raise ExportError("Il modello non usa le quattro feature temporali: " +
                          ", ".join(names))
    missing = [name for name in names if name not in target_row]
    if missing:
        raise ExportError("Feature del bersaglio assenti: " + ", ".join(missing))
    raw = np.asarray([float(target_row[name]) for name in names], dtype=float)[None, :]
    transformed = fc.transform(raw, names)
    mean = np.asarray(meta["standardizer"]["mean"], dtype=float)
    std = np.asarray(meta["standardizer"]["std"], dtype=float)
    return raw, transformed, fc.standardize(transformed, mean, std)


def proposal_batch(estimator, context, n_samples, torch):
    """Un lotto di proposte grezze del flusso, sotto `no_grad`."""
    with torch.no_grad():
        array = direct_training.sample_proposal(estimator, context, n_samples, torch)
    if not np.isfinite(array).all():
        raise ExportError("Proposte non finite")
    return array


def draw_box_rejected(estimator, x_o, n_samples, seed, torch,
                      max_proposals=MAX_PROPOSALS, batch=DEFAULT_BATCH, should_stop=None):
    """Reiezione esplicita con tetto ASSOLUTO di proposte (ultimo lotto = residuo)."""
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ExportError("Numero di campioni non positivo")
    max_proposals = int(max_proposals)
    if max_proposals < n_samples:
        raise ExportError("Tetto di proposte minore dei campioni richiesti")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    accepted, counts, proposals = [], [], 0
    accepted_total = 0
    while accepted_total < n_samples and proposals < max_proposals:
        if should_stop is not None and should_stop():
            raise SamplingStopped(
                "Stop richiesto durante il campionamento dopo " + str(proposals) +
                " proposte e " + str(accepted_total) + " campioni accettati: nessun "
                "CSV scritto, la fase resta incompleta e riprende dall'inizio del "
                "campionamento di questo bersaglio.")
        take = int(min(int(batch), max_proposals - proposals))
        if take <= 0:
            break
        array = proposal_batch(estimator, x_o, take, torch)
        proposals += take
        counts.append(take)
        inside = ((array >= 0.0) & (array <= 1.0)).all(axis=1)
        if inside.any():
            block = array[inside][:n_samples - accepted_total]
            accepted.append(block)
            accepted_total += len(block)
    unit = np.vstack(accepted) if accepted else np.zeros((0, fc.THETA_DIM))
    if unit.shape[0] < n_samples:
        raise ExportError(
            "Reiezione insufficiente: " + str(unit.shape[0]) + " campioni su " +
            str(n_samples) + " con " + str(proposals) + " proposte (tetto assoluto " +
            str(max_proposals) + "). Nessun CSV scritto: il campionamento fallisce "
            "invece di consegnare campioni mancanti o tagliati.")
    unit = unit[:n_samples]
    if not np.isfinite(unit).all():
        raise ExportError("Campioni accettati non finiti")
    inside = ((unit >= 0.0) & (unit <= 1.0)).all(axis=1)
    if not inside.all():
        raise ExportError("Campioni fuori dal cubo unitario dopo la reiezione")
    return unit, {"proposals": int(proposals), "batches": counts,
                  "batch_count": len(counts),
                  "acceptance_fraction": float(n_samples) / float(proposals),
                  "max_proposals": int(max_proposals), "batch_size": int(batch),
                  "last_batch_size": counts[-1] if counts else 0,
                  "cap_respected_exactly": bool(proposals <= max_proposals),
                  "rejection_sampling": True, "clipping_applied": False,
                  "grad_disabled": True}


def export(model_dir, target_row, out, n_samples=DEFAULT_SAMPLES, seed=202610172,
           max_proposals=MAX_PROPOSALS, should_stop=None):
    """Campiona `n_samples` circuiti fisici per un bersaglio eleggibile."""
    model_dir, out = Path(model_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _posterior, prior_physical, meta = nsf_training.load_model(model_dir)
    if list(meta["theta_order"]) != fc.THETA_NAMES:
        raise ExportError("Ordine dei 28 parametri diverso dal contratto congelato")
    if prior_physical is None:
        raise ExportError("Il modello salvato non contiene il prior fisico originale")
    minmax = prior_guard.validate_prior(prior_physical)["minmax"]
    raw, transformed, scaled = condition(meta, target_row)
    if not np.isfinite(scaled).all():
        raise ExportError("Condizionamento non finito: nessun CSV")
    estimator = nsf_training.load_estimator(model_dir)
    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    x_o = torch.as_tensor(scaled.astype(np.float32), dtype=torch.float32)
    started = time.monotonic()
    unit, sampling = draw_box_rejected(estimator, x_o, n_samples, seed, torch,
                                      max_proposals, should_stop=should_stop)
    seconds = time.monotonic() - started
    # mappa inversa esatta di physical -> unit usata nell'addestramento
    physical = unit * (minmax[:, 1] - minmax[:, 0]) + minmax[:, 0]
    outside = ((physical < minmax[:, 0] - 1e-9) |
               (physical > minmax[:, 1] + 1e-9)).any(axis=1)
    if outside.any():
        raise ExportError("Campioni fuori dal supporto del prior: " +
                          str(int(outside.sum())))
    scores = nsf_training.conditional_log_prob(
        estimator, unit, np.repeat(scaled, int(n_samples), axis=0), 4096, torch)
    frame = pd.DataFrame(physical, columns=fc.THETA_NAMES)
    frame.insert(0, "sample_index", np.arange(int(n_samples)))
    frame.insert(0, "inference.type", "nsf4_pilota_box_rejected_samples")
    frame.insert(0, "model_seed", int(meta["seed"]))
    csv_path = out / "samples_physical.csv"
    frame.to_csv(csv_path, index=False)
    report = {
        "n_samples": int(n_samples), "seed": int(seed), "csv": csv_path.name,
        "model": str(model_dir), "model_seed": int(meta["seed"]),
        "features": list(meta["features"]), "sampling_seconds": seconds,
        "sampling": sampling,
        "conditioning": {"raw": raw[0].tolist(),
                         "transformed": transformed[0].tolist(),
                         "standardized": scaled[0].tolist(),
                         "source": ("trasformazione e standardizzazione PROPRIE del "
                                    "modello")},
        "log_q_diagnostic": {
            "finite_fraction": float(np.isfinite(scores).mean()),
            "mean": float(np.nanmean(scores)), "median": float(np.nanmedian(scores)),
            "kind": ("log q del conditional density estimator: diagnostico, non la "
                     "densita posteriore normalizzata; non usato per ordinare o "
                     "selezionare i campioni"),
            "per_sample_values_written_to_csv": False},
        "ordering": "ordine di estrazione (nessuna graduatoria, nessuna potatura)",
        "samples_inside_prior_bounds_fraction": 1.0,
    }
    _json(out / "sampling_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Campionamento NSF4 del pilota.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path,
                        help="JSON con la chiave `features` (le quattro temporali)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=202610172)
    parser.add_argument("--max-proposals", type=int, default=MAX_PROPOSALS)
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.target).read_text(encoding="utf-8"))
    target = payload.get("features") or payload.get("target")
    if not isinstance(target, dict):
        raise SystemExit("Il file del bersaglio non contiene `features`")
    report = export(args.model, target, args.out, args.n_samples, args.seed,
                    args.max_proposals)
    print(json.dumps({"n_samples": report["n_samples"],
                      "proposals": report["sampling"]["proposals"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
