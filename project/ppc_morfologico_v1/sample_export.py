#!/usr/bin/env python3
"""Campionamento dai modelli addestrati ed esportazione in parametri fisici.

- il target viene trasformato con il contratto PROPRIO del modello (mai lo
  standardizzatore 4D originale applicato a 6 dimensioni);
- stesso numero di campioni e stesso seed per entrambe le varianti: nessuna
  selezione a posteriori dei campioni migliori;
- finitezza e supporto verificati PRIMA della scrittura del CSV: un campione non
  finito o fuori supporto interrompe lo stadio, il CSV non viene prodotto;
- due diagnostici distinti: conditional density estimator (non normalizzato) su
  tutte le righe di test, e densita posteriore propria su un sottoinsieme limitato;
- la posizione del target rispetto al supporto del train e misurata SOLO dal train.

Limiti di tempo (v2): questo stadio campiona con la posterior corretta, quindi il
rejection di `DirectPosterior` puo' essere lento. Il campionamento NON viene
sostituito con una proposal grezza: il launcher lo esegue in un processo figlio con
un limite duro (`run_pipeline --export-walltime`) e lo stato parziale resta
durabile in `_progress.json`. Un limite scaduto e' un fallimento esplicito, non un
risultato parziale spacciato per completo.

Il diagnostico costoso della densita posteriore propria (una chiamata per
osservazione) e' DISATTIVATO per default (`proper_subset=0`): il report lo dichiara
come "not_computed" invece di lasciare un campo ambiguo. Se richiesto, e' limitato
nel tempo.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import feature_contract as fc
import prior_guard
import sbi_adapter
import timeout_guard

PROPER_SUBSET_DEFAULT = sbi_adapter.PROPER_SUBSET_DEFAULT


class ExportError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _progress(out, substage, **extra):
    """Progresso durabile dello stadio: sovrascritto a ogni sotto-passo.

    Se il processo viene ucciso (limite di tempo o segnale) l'ultimo sotto-passo
    raggiunto resta leggibile: e' la prova di dove si e' fermato.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    previous = {}
    path = out / "_progress.json"
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    payload = {"substage": substage, "utc_started": previous.get("utc_started",
                                                                 _utc()),
               "utc": _utc(),
               "history": (previous.get("history", []) + [substage])[-40:],
               "pid": os.getpid()}
    payload.update(extra)
    _json(path, payload)
    return payload


def _utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def model_condition(meta, target_row):
    """Trasforma e standardizza x_o con il contratto proprio del modello."""
    names = list(meta["features"])
    missing = [name for name in names if name not in target_row]
    if missing:
        raise ExportError("Feature del target assenti: " + ", ".join(missing))
    raw = np.asarray([float(target_row[name]) for name in names], dtype=float)[None, :]
    transformed = fc.transform(raw, names)
    mean = np.asarray(meta["standardizer"]["mean"], dtype=float)
    std = np.asarray(meta["standardizer"]["std"], dtype=float)
    scaled = fc.standardize(transformed, mean, std)
    return raw, transformed, scaled


def target_support_diagnostic(train_features, target_scaled, names, meta):
    """Distanza del target dal supporto del TRAIN, in spazio standardizzato."""
    index = [fc.FEATURES_6.index(name) for name in names]
    scaled = fc.standardize(fc.transform(train_features[:, index], names),
                            np.asarray(meta["standardizer"]["mean"], dtype=float),
                            np.asarray(meta["standardizer"]["std"], dtype=float))
    lower, upper = scaled.min(axis=0), scaled.max(axis=0)
    reference_index = sbi_adapter.subset_indices(len(scaled), 8000, 2026092505)
    reference = scaled[reference_index]
    distances = np.linalg.norm(reference - target_scaled[0][None, :], axis=1)
    inside = bool(((target_scaled[0] >= lower) & (target_scaled[0] <= upper)).all())
    return {"source": "train split only",
            "target_within_joint_train_range": inside,
            "target_standardized": dict(zip(names, target_scaled[0].tolist())),
            "train_standardized_lower": dict(zip(names, lower.tolist())),
            "train_standardized_upper": dict(zip(names, upper.tolist())),
            "nearest_train_distance": float(distances.min()),
            "reference_rows": int(len(reference)),
            "note": ("Diagnostica descrittiva dal train: non e una soglia di "
                     "affidabilita e non promette inferenza fuori supporto.")}


def export(model_dir, target_row, staged, out, n_samples, seed,
           proper_subset=PROPER_SUBSET_DEFAULT, score_chunk=4096):
    model_dir = Path(model_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _progress(out, "start", model=str(model_dir), n_samples=int(n_samples), seed=int(seed),
              proper_subset=int(proper_subset or 0))
    posterior, prior, meta = sbi_adapter.load_model(model_dir)
    names = list(meta["features"])
    theta_names = list(meta["theta_order"])
    if theta_names != fc.THETA_NAMES:
        raise ExportError("Ordine dei 28 parametri diverso dal contratto congelato")
    proper_plan = sbi_adapter.proper_subset_plan(proper_subset)
    _progress(out, "model_loaded", model=meta["name"], features=names)

    raw, transformed, scaled = model_condition(meta, target_row)
    _progress(out, "conditioned", model=meta["name"])
    torch = sbi_adapter.require_sbi()["torch"]
    x_o = torch.as_tensor(scaled.astype(np.float32), dtype=torch.float32)
    sampling_started = time.monotonic()
    _progress(out, "sampling_started", model=meta["name"],
              note=("campionamento della posterior corretta: il rejection di "
                    "DirectPosterior puo essere lento, il limite duro e applicato dal "
                    "processo padre"))
    samples, sampling_api = sbi_adapter.sample_posterior(
        posterior, x_o, n_samples, seed, fc.THETA_DIM)
    sampling_seconds = time.monotonic() - sampling_started
    if not np.isfinite(samples).all():
        raise ExportError("Campioni non finiti: CSV non scritto")
    _progress(out, "sampling_finished", model=meta["name"],
              sampling_seconds=sampling_seconds, sampling_api=sampling_api)
    # Il valore scritto nel CSV e log q(theta|x) del density estimator sul contesto
    # ripetuto: diagnostico dichiarato, non densita posteriore normalizzata.
    estimator = sbi_adapter.load_estimator(model_dir)
    estimator_values, estimator_api = sbi_adapter.conditional_log_prob_chunked(
        estimator, samples, np.repeat(scaled, n_samples, axis=0), chunk=score_chunk)
    if not np.isfinite(estimator_values).all():
        raise ExportError("log q non finito per alcuni campioni: CSV non scritto")
    _progress(out, "estimator_scored", model=meta["name"],
              log_q_finite_fraction=float(np.isfinite(estimator_values).mean()))

    bounds = prior_guard.validate_prior(prior)["minmax"]
    inside = ((samples >= bounds[:, 0] - 1e-9) & (samples <= bounds[:, 1] + 1e-9)).all(axis=1)
    if not inside.all():
        _json(out / (meta["name"] + "_sampling_failure.json"), {
            "reason": "campioni fuori dal supporto del prior",
            "outside": int((~inside).sum()), "n_samples": int(n_samples),
            "support_check": "fallito prima della scrittura del CSV"})
        _progress(out, "support_check_failed", model=meta["name"],
                  outside=int((~inside).sum()))
        raise ExportError("Campioni fuori dal supporto del prior: " +
                          str(int((~inside).sum())) + ". CSV non scritto.")
    _progress(out, "support_checked", model=meta["name"])

    frame = pd.DataFrame(samples, columns=theta_names)
    frame.insert(0, "infer.log_prob", estimator_values)
    frame.insert(0, "inference.type", meta["name"] + "_samples")
    frame.insert(0, "x_o", "heldout_target_200.1s")
    frame["sample_index"] = np.arange(n_samples)
    frame = frame[["x_o", "inference.type", "sample_index", "infer.log_prob"] + theta_names]
    frame.to_csv(out / (meta["name"] + "_samples_physical.csv"), index=False)
    _progress(out, "csv_written", model=meta["name"],
              csv=meta["name"] + "_samples_physical.csv")

    diagnostics = {
        "model": meta["name"], "features": names, "n_samples": int(n_samples),
        "seed": int(seed), "samples_finite": True,
        "sampling_seconds": sampling_seconds,
        "sampling_note": ("Campionamento della posterior corretta (rejection di "
                          "DirectPosterior): nessun campione sostitutivo o ritagliato in "
                          "caso di lentezza; il limite e quello duro del processo padre."),
        "samples_inside_prior_bounds_fraction": float(inside.mean()),
        "log_q_unnormalized_finite_fraction": float(np.isfinite(estimator_values).mean()),
        "score_separation": ("'infer.log_prob' nel CSV e log q del conditional density "
                             "estimator (non normalizzato rispetto alla troncatura del "
                             "prior); la densita posteriore propria e un diagnostico "
                             "separato, disattivato per default (sottoinsieme 0) e "
                             "dichiarato not_computed quando non viene calcolato."),
        "sampling_api": sampling_api, "estimator_score_api": estimator_api,
        "log_prob_api_note": ("La densita posteriore propria e valutata separatamente "
                              "sul sottoinsieme di test, non per ogni campione esportato."),
        "test_proper_posterior_enabled": bool(proper_plan["enabled"]),
        "test_proper_posterior_status": ("not_computed" if not proper_plan["enabled"]
                                         else "richiesto, vedi blocco test"),
        "test_proper_posterior_walltime_s": proper_plan["walltime_s"],
        "posterior_proper_plan": proper_plan,
        "conditioning_note": ("Il target e trasformato con media/deviazione standard "
                             "fittate sul solo train di questo modello."),
        "outside_support_warning": ("L'inferenza fuori dal supporto osservato non e "
                                    "affidabile e non viene promessa."),
        "sample_budget_shared_with_other_variant": True,
    }

    if staged:
        staged = Path(staged)
        train_path, test_path = staged / "train.npz", staged / "test.npz"
        if train_path.is_file():
            with np.load(train_path) as data:
                train_features = data["features"]
            diagnostics["target_support"] = target_support_diagnostic(
                train_features, scaled, names, meta)
        if test_path.is_file():
            with np.load(test_path) as data:
                theta_test = data["theta"]
                test_features = data["features"][:, [fc.FEATURES_6.index(n) for n in names]]
            mean = np.asarray(meta["standardizer"]["mean"], dtype=float)
            std = np.asarray(meta["standardizer"]["std"], dtype=float)
            scaled_test = fc.standardize(fc.transform(test_features, names), mean, std)
            estimator_test, _ = sbi_adapter.conditional_log_prob_chunked(
                estimator, theta_test, scaled_test, chunk=score_chunk)
            diagnostics.update({
                "test_rows": int(theta_test.shape[0]),
                "test_mean_log_q_unnormalized": float(np.nanmean(estimator_test)),
                "test_median_log_q_unnormalized": float(np.nanmedian(estimator_test)),
                "test_log_q_finite_fraction": float(np.isfinite(estimator_test).mean()),
                "test_score_type": "conditional density estimator, non normalizzato",
            })
            plan = proper_plan
            if plan["enabled"]:
                _progress(out, "proper_posterior_started", model=meta["name"], plan=plan)
                try:
                    proper_values, proper_api = sbi_adapter.proper_posterior_log_prob_subset(
                        posterior, theta_test, scaled_test, proper_subset, seed + 11,
                        walltime_s=plan["walltime_s"])
                except timeout_guard.TimeoutExceeded as exc:
                    _json(out / (meta["name"] + "_proper_posterior_timeout.json"),
                          {"reason": "densita posteriore propria oltre il limite di tempo",
                           "plan": plan, "error": str(exc),
                           "fallback_applied": False})
                    _progress(out, "proper_posterior_timeout", model=meta["name"], plan=plan)
                    raise ExportError(
                        "Diagnostico normalizzato oltre il limite di tempo: " + str(exc))
            else:
                proper_values, proper_api = np.zeros(0, dtype=float), {
                    "subset_size": 0, "computed": False, "plan": plan,
                    "note": "diagnostico disattivato per default (subset 0)"}
            diagnostics.update({
                "test_proper_posterior_enabled": bool(plan["enabled"]),
                "test_proper_posterior_status": ("computed" if plan["enabled"]
                                                 else "not_computed"),
                "test_proper_posterior_walltime_s": plan["walltime_s"],
                "test_proper_posterior_subset_size": int(proper_api.get("subset_size", 0)),
                "test_proper_posterior_subset_median": (
                    float(np.nanmedian(proper_values)) if len(proper_values) else None),
                "test_proper_posterior_subset_finite_fraction": (
                    float(np.isfinite(proper_values).mean()) if len(proper_values) else None),
                "test_proper_posterior_api": proper_api,
            })
    _json(out / (meta["name"] + "_sampling_report.json"), diagnostics)
    _progress(out, "diagnostics_ready", model=meta["name"])
    return diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Campionamento ed export dei parametri fisici.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--staged", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026092502)
    parser.add_argument("--proper-subset", type=int, default=PROPER_SUBSET_DEFAULT,
                        help=("righe per la densita posteriore propria; 0 (default) = "
                              "diagnostico non calcolato, nessun campo ambiguo"))
    parser.add_argument("--score-chunk", type=int, default=4096)
    args = parser.parse_args(argv)
    target = json.loads(Path(args.target).read_text(encoding="utf-8"))["target"]
    diagnostics = export(args.model, target, args.staged, args.out, args.n_samples,
                         args.seed, args.proper_subset, args.score_chunk)
    print(json.dumps({k: v for k, v in diagnostics.items() if not isinstance(v, (list, dict))},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
