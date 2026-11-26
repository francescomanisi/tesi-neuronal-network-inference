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
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_contract as fc
import prior_guard
import sbi_adapter


class ExportError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def export(model_dir, target_row, staged, out, n_samples, seed, proper_subset=128,
           score_chunk=4096):
    model_dir = Path(model_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    posterior, prior, meta = sbi_adapter.load_model(model_dir)
    names = list(meta["features"])
    theta_names = list(meta["theta_order"])
    if theta_names != fc.THETA_NAMES:
        raise ExportError("Ordine dei 28 parametri diverso dal contratto congelato")

    raw, transformed, scaled = model_condition(meta, target_row)
    torch = sbi_adapter.require_sbi()["torch"]
    x_o = torch.as_tensor(scaled.astype(np.float32), dtype=torch.float32)
    samples, sampling_api = sbi_adapter.sample_posterior(
        posterior, x_o, n_samples, seed, fc.THETA_DIM)
    if not np.isfinite(samples).all():
        raise ExportError("Campioni non finiti: CSV non scritto")
    # Il valore scritto nel CSV e log q(theta|x) del density estimator sul contesto
    # ripetuto: diagnostico dichiarato, non densita posteriore normalizzata.
    estimator = sbi_adapter.load_estimator(model_dir)
    estimator_values, estimator_api = sbi_adapter.conditional_log_prob_chunked(
        estimator, samples, np.repeat(scaled, n_samples, axis=0), chunk=score_chunk)
    if not np.isfinite(estimator_values).all():
        raise ExportError("log q non finito per alcuni campioni: CSV non scritto")

    bounds = prior_guard.validate_prior(prior)["minmax"]
    inside = ((samples >= bounds[:, 0] - 1e-9) & (samples <= bounds[:, 1] + 1e-9)).all(axis=1)
    if not inside.all():
        _json(out / (meta["name"] + "_sampling_failure.json"), {
            "reason": "campioni fuori dal supporto del prior",
            "outside": int((~inside).sum()), "n_samples": int(n_samples),
            "support_check": "fallito prima della scrittura del CSV"})
        raise ExportError("Campioni fuori dal supporto del prior: " +
                          str(int((~inside).sum())) + ". CSV non scritto.")

    frame = pd.DataFrame(samples, columns=theta_names)
    frame.insert(0, "infer.log_prob", estimator_values)
    frame.insert(0, "inference.type", meta["name"] + "_samples")
    frame.insert(0, "x_o", "heldout_target_200.1s")
    frame["sample_index"] = np.arange(n_samples)
    frame = frame[["x_o", "inference.type", "sample_index", "infer.log_prob"] + theta_names]
    frame.to_csv(out / (meta["name"] + "_samples_physical.csv"), index=False)

    diagnostics = {
        "model": meta["name"], "features": names, "n_samples": int(n_samples),
        "seed": int(seed), "samples_finite": True,
        "samples_inside_prior_bounds_fraction": float(inside.mean()),
        "log_q_unnormalized_finite_fraction": float(np.isfinite(estimator_values).mean()),
        "score_separation": ("'infer.log_prob' nel CSV e log q del conditional density "
                             "estimator (non normalizzato rispetto alla troncatura del "
                             "prior); la densita posteriore propria e riportata separatamente "
                             "su un sottoinsieme limitato."),
        "sampling_api": sampling_api, "estimator_score_api": estimator_api,
        "log_prob_api_note": ("La densita posteriore propria e valutata separatamente "
                              "sul sottoinsieme di test, non per ogni campione esportato."),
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
            proper_values, proper_api = sbi_adapter.proper_posterior_log_prob_subset(
                posterior, theta_test, scaled_test, proper_subset, seed + 11)
            diagnostics.update({
                "test_proper_posterior_subset_size": int(proper_api["subset_size"]),
                "test_proper_posterior_subset_median": (
                    float(np.nanmedian(proper_values)) if len(proper_values) else None),
                "test_proper_posterior_subset_finite_fraction": (
                    float(np.isfinite(proper_values).mean()) if len(proper_values) else None),
                "test_proper_posterior_api": proper_api,
            })
    _json(out / (meta["name"] + "_sampling_report.json"), diagnostics)
    return diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Campionamento ed export dei parametri fisici.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--staged", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026092502)
    parser.add_argument("--proper-subset", type=int, default=128)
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
