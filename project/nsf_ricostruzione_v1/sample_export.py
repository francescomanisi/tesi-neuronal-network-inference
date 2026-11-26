#!/usr/bin/env python3
"""Campionamento NSF6 e export dei 28 parametri FISICI.

Regole:

- il modello e quello salvato da `nsf_training.py` (fresco, mai il checkpoint
  ufficiale): il controllo ufficiale ha il suo modulo `control_export.py`;
- il target viene trasformato e standardizzato con il contratto PROPRIO di questo
  modello (mai lo standardizzatore ufficiale a 4 dimensioni);
- il campionamento avviene in unit-cube e viene riportato al fisico con i limiti
  del prior originale, la stessa mappa usata prima dell'addestramento;
- nessun ranking: si prendono i primi `n` campioni nell'ordine di estrazione;
- finitezza e supporto verificati PRIMA di scrivere il CSV: in caso di fallimento
  il file non viene prodotto;
- `infer.log_prob` e log q(theta|x) del CONDITIONAL DENSITY ESTIMATOR, non la
  densita posteriore normalizzata: il campo e dichiarato nel report.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import feature_contract as fc
import nsf_training
import official_control
import sbi_env


class ExportError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def progress(out, substage, **extra):
    """Progresso durabile: se il processo viene ucciso, resta l'ultimo sotto-passo."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "_progress.json"
    previous = {}
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    payload = {"substage": substage, "utc_started": previous.get("utc_started", _utc()),
               "utc": _utc(), "pid": os.getpid(),
               "history": (previous.get("history", []) + [substage])[-40:]}
    payload.update(extra)
    _json(path, payload)
    return payload


def condition(meta, target_row):
    """x_o con la trasformazione e lo standardizzatore PROPRI del modello."""
    names = list(meta["features"])
    missing = [name for name in names if name not in target_row]
    if missing:
        raise ExportError("Feature del target assenti: " + ", ".join(missing))
    raw = np.asarray([float(target_row[name]) for name in names], dtype=float)[None, :]
    transformed = fc.transform(raw, names)
    mean = np.asarray(meta["standardizer"]["mean"], dtype=float)
    std = np.asarray(meta["standardizer"]["std"], dtype=float)
    return raw, transformed, fc.standardize(transformed, mean, std)


def sampling_plan(posterior):
    import inspect
    return inspect.signature(posterior.sample)


def draw(posterior, x_o, n_samples, seed, minmax):
    """n campioni nell'ordine di estrazione, riportati al fisico."""
    import torch
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    signature = sampling_plan(posterior)
    kwargs = {"x": x_o} if "x" in signature.parameters else {}
    if "show_progress_bars" in signature.parameters:
        kwargs["show_progress_bars"] = False
    if "sample_shape" in signature.parameters:
        samples = posterior.sample(**dict(kwargs, sample_shape=(int(n_samples),)))
    else:
        samples = posterior.sample((int(n_samples),), **kwargs)
    unit = np.asarray(samples.detach().cpu().numpy(), dtype=float)
    if unit.shape != (int(n_samples), fc.THETA_DIM):
        raise ExportError("Forma dei campioni inattesa: " + str(unit.shape))
    if not np.isfinite(unit).all():
        raise ExportError("Campioni non finiti: CSV non scritto")
    physical = official_control.unit_to_physical(unit, minmax)
    inside = ((physical >= minmax[:, 0] - 1e-9) &
              (physical <= minmax[:, 1] + 1e-9)).all(axis=1)
    if not inside.all():
        raise ExportError("Campioni fuori dal supporto del prior: " +
                          str(int((~inside).sum())) + ". CSV non scritto.")
    return physical, unit, {"sample_signature": str(signature), "kwargs_keys": sorted(kwargs),
                            "oversample_factor": 1,
                            "ordering": "ordine di estrazione (nessun ranking, nessuna poda)"}


def export(model_dir, target_row, out, n_samples=20, seed=2026093002):
    model_dir, out = Path(model_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    progress(out, "start", model=str(model_dir), n_samples=int(n_samples), seed=int(seed))
    posterior, prior_physical, meta = nsf_training.load_model(model_dir)
    names = list(meta["features"])
    if list(meta["theta_order"]) != fc.THETA_NAMES:
        raise ExportError("Ordine dei 28 parametri diverso dal contratto congelato")
    if names != fc.FEATURES_6:
        raise ExportError("Feature del modello diverse dal contratto a 6 ingressi")
    if prior_physical is None:
        raise ExportError("Il modello salvato non contiene il prior fisico originale")
    minmax = official_control.theta_minmax(prior_physical)
    progress(out, "model_loaded", model=meta["name"])

    raw, transformed, scaled = condition(meta, target_row)
    if not np.isfinite(scaled).all():
        raise ExportError("Condizionamento non finito: CSV non scritto")
    progress(out, "conditioned", model=meta["name"])

    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    x_o = torch.as_tensor(scaled.astype(np.float32), dtype=torch.float32)
    started = time.monotonic()
    physical, unit, sampling_api = draw(posterior, x_o, n_samples, seed, minmax)
    seconds = time.monotonic() - started
    progress(out, "sampling_finished", model=meta["name"], sampling_seconds=seconds)

    estimator = nsf_training.load_estimator(model_dir)
    scores = nsf_training.conditional_log_prob(
        estimator, unit, np.repeat(scaled, int(n_samples), axis=0), 4096, torch)
    if not np.isfinite(scores).all():
        raise ExportError("log q non finito per alcuni campioni: CSV non scritto")
    progress(out, "scored", model=meta["name"])

    frame = pd.DataFrame(physical, columns=fc.THETA_NAMES)
    frame.insert(0, "infer.log_prob", scores)
    frame.insert(0, "sample_index", np.arange(int(n_samples)))
    frame.insert(0, "inference.type", meta["name"] + "_samples")
    frame.insert(0, "arm", "nsf6_ricostruito")
    frame.insert(0, "x_o", "demo2_reference_200.1s")
    frame = frame[["x_o", "arm", "inference.type", "sample_index", "infer.log_prob"] +
                  fc.THETA_NAMES]
    csv_path = out / (meta["name"] + "_samples_physical.csv")
    frame.to_csv(csv_path, index=False)

    report = {
        "arm": "nsf6_ricostruito", "model": meta["name"], "features": names,
        "n_samples": int(n_samples), "seed": int(seed),
        "sampling_seconds": seconds, "sampling_api": sampling_api,
        "samples_inside_prior_bounds_fraction": 1.0,
        "log_q_unnormalized_finite_fraction": float(np.isfinite(scores).mean()),
        "log_q_note": ("`infer.log_prob` e log q del conditional density estimator, "
                       "non la densita posteriore normalizzata"),
        "conditioning": {"raw": raw[0].tolist(), "transformed": transformed[0].tolist(),
                         "standardized": scaled[0].tolist(),
                         "source": "trasformazione e standardizzazione PROPRIE del modello"},
        "unit_cube_mapping": {"low": minmax[:, 0].tolist(), "high": minmax[:, 1].tolist(),
                              "note": "campioni estratti in unit-cube e riportati al fisico"},
        "no_posterior_density_ranking": True,
        "csv": csv_path.name,
    }
    _json(out / (meta["name"] + "_sampling_report.json"), report)
    progress(out, "csv_written", model=meta["name"], csv=csv_path.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export dei campioni NSF6 in parametri fisici.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026093002)
    args = parser.parse_args(argv)
    target = json.loads(Path(args.target).read_text(encoding="utf-8"))["target"]
    report = export(args.model, target, args.out, args.n_samples, args.seed)
    print(json.dumps({key: value for key, value in report.items()
                      if not isinstance(value, (list, dict))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
