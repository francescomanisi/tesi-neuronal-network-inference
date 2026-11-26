#!/usr/bin/env python3
"""Smoke test reale di sbi: addestramento minuscolo, campionamento, salvataggio, export.

Gira dentro il job di calcolo PRIMA dello staging completo. Verifica sul campo
che l'installazione sbi/torch esegua davvero: costruzione di SNPE, addestramento di
2 epoche su dati sintetici, campionamento di 8 theta fisici, log_prob del density
estimator su coppie (theta, x), salvataggio/ricarica del modello e export CSV
attraverso la stessa funzione usata dal run reale.

Non produce alcun risultato scientifico: i dati sono sintetici e la split non e
quella vera. Se sbi/torch mancano, il test fallisce in modo esplicito e il job si
ferma prima di consumare lo staging.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import feature_contract as fc
import prior_guard
import sample_export
import sbi_adapter

SELFTEST_ROWS = 512


class SelfTestError(RuntimeError):
    pass


def synthetic_features(theta, seed=2026092511):
    """Feature sintetiche nel dominio fisico, funzione deterministica di theta."""
    theta = np.asarray(theta, dtype=float)
    rng = np.random.default_rng(seed)
    z = (theta - theta.mean(axis=0)) / np.where(theta.std(axis=0) > 0,
                                                theta.std(axis=0), 1.0)
    sigmoid = lambda value: 1.0 / (1.0 + np.exp(-value))  # noqa: E731
    raw = np.empty((theta.shape[0], len(fc.FEATURES_6)))
    raw[:, 0] = 20.0 + 30.0 * sigmoid(z[:, 0])
    raw[:, 1] = 0.05 + 0.50 * sigmoid(z[:, 1])
    raw[:, 2] = 0.20 + 2.00 * sigmoid(z[:, 2])
    raw[:, 3] = 0.10 + 1.00 * sigmoid(z[:, 3])
    raw[:, 4] = 0.02 + 0.90 * sigmoid(z[:, 4])
    raw[:, 5] = np.abs(z[:, 5])
    raw += rng.normal(0.0, 1e-3, raw.shape) * np.array(
        [1.0, 1e-3, 1e-3, 1e-3, 1e-4, 1e-3])
    lower = np.array([fc.TRANSFORMS[name]["lower"] or 0.0 for name in fc.FEATURES_6])
    upper = np.array([fc.TRANSFORMS[name]["upper"] or np.inf for name in fc.FEATURES_6])
    raw = np.clip(raw, lower * 1.001 + 1e-9, upper * 0.999)
    if not fc.valid_mask(raw, fc.FEATURES_6).all():
        raise SelfTestError("Feature sintetiche fuori dominio")
    return raw


def _staged_dir(directory, theta, features, names):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    slices = {"train": slice(0, 400), "validation": slice(400, 456), "test": slice(456, 512)}
    for name, chunk in slices.items():
        start, stop = chunk.start or 0, chunk.stop or 0
        rows = stop - start
        np.savez_compressed(directory / (name + ".npz"),
                            theta=theta[chunk], features=features[chunk],
                            row_id=np.arange(start, stop), batch_seed=np.zeros(rows),
                            random_seed=np.zeros(rows),
                            group_id=np.zeros(rows, dtype=np.uint64))
    return directory


def run_selftest(out_dir, prior_path, prior_sha256, seed=2026092511, tmp_subset=64):
    """Esegue lo smoke test reale; solleva SbiUnavailable se l'ambiente manca."""
    modules = sbi_adapter.require_sbi()  # fallisce subito se sbi/torch mancano
    torch = modules["torch"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior, observed, matched = prior_guard.load_prior(prior_path, prior_sha256,
                                                     require_match=True)
    prior_guard.validate_prior(prior)
    torch.manual_seed(seed)
    drawn = prior.sample((SELFTEST_ROWS,))
    if hasattr(drawn, "detach"):
        drawn = drawn.detach().cpu().numpy()
    theta = np.asarray(drawn, dtype=float)
    if theta.shape != (SELFTEST_ROWS, fc.THETA_DIM):
        raise SelfTestError("Campionamento del prior con forma inattesa: " + str(theta.shape))
    features = synthetic_features(theta, seed)
    names = {"4": fc.FEATURES_4, "6": fc.FEATURES_6}

    report = {"synthetic_smoke_only": True, "rows": SELFTEST_ROWS,
              "prior_sha256": observed, "prior_sha256_matched": matched,
              "sbi_version": modules["sbi_version"], "variants": {}}
    staged = _staged_dir(out_dir / "staged", theta, features, fc.FEATURES_6)
    target_row = {name: float(np.median(features[:, fc.FEATURES_6.index(name)]))
                  for name in fc.FEATURES_6}
    (out_dir / "target.json").write_text(
        json.dumps({"target": target_row}, indent=2) + "\n", encoding="utf-8")

    for label, subset in names.items():
        index = [fc.FEATURES_6.index(name) for name in subset]
        x_all = features[:, index]
        mean, std = fc.fit_standardizer(fc.transform(x_all[:400], subset))
        x_train = fc.standardize(fc.transform(x_all[:400], subset), mean, std)
        x_validation = fc.standardize(fc.transform(x_all[400:456], subset), mean, std)
        result = sbi_adapter.train_snpe_external(
            theta[:400], x_train, theta[400:456], x_validation, prior,
            {"seed": seed, "threads": 1, "device": "cpu", "density_estimator": "maf",
             "batch_size": 64, "chunk_epochs": 2, "max_rounds": 1,
             "early_stopping_patience": 1, "validation_fraction": 0.2,
             "score_chunk": 128, "learning_rate": 5e-4})
        model_dir = out_dir / ("model_" + label + "feat")
        sbi_adapter.save_model(model_dir, {
            "posterior": result["posterior"], "density_estimator": result["density_estimator"],
            "prior": prior, "name": "selftest_" + label + "feat", "label": "smoke",
            "features": subset, "n_features": len(subset), "theta_order": fc.THETA_NAMES,
            "rows": {"train": 400, "validation": 56, "test": 56},
            "standardizer": {"mean": mean.tolist(), "std": std.tolist(), "fit_rows": 400,
                             "fit_source": "selftest"},
            "seed": seed, "sbi": {"version": result["sbi_version"], "api": result["api"]},
            "curves": result["curves"], "exploratory": True,
            "provenance_verified": False, "official_posterior_overwritten": False})
        posterior, loaded_prior, meta = sbi_adapter.load_model(model_dir)
        if list(meta["features"]) != subset:
            raise SelfTestError("Schema del modello incoerente dopo il reload")
        scores, score_api = sbi_adapter.conditional_log_prob_chunked(
            sbi_adapter.load_estimator(model_dir), theta[456:512], fc.standardize(fc.transform(features[456:512, index], subset), mean, std),
            chunk=64)
        smoke = sample_export.export(model_dir, target_row, staged, out_dir / ("export_" + label),
                                     n_samples=8, seed=seed, proper_subset=8, score_chunk=64)
        csv_path = out_dir / ("export_" + label) / (meta["name"] + "_samples_physical.csv")
        if not csv_path.is_file():
            raise SelfTestError("Export CSV del selftest non prodotto")
        report["variants"][label] = {
            "features": subset, "model_schema_features": list(meta["features"]),
            "estimator_score_signature": score_api["estimator_log_prob_signature"],
            "estimator_score_finite_fraction": float(np.isfinite(scores).mean()),
            "sampled_rows": smoke["n_samples"],
            "csv": str(csv_path.relative_to(out_dir)),
            "curves_best_value": result["curves"]["best_value"],
            "api": result["api"],
        }
    (out_dir / "selftest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Smoke test reale di sbi.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--seed", type=int, default=2026092511)
    args = parser.parse_args(argv)
    report = run_selftest(args.out, args.prior, args.prior_sha256, args.seed)
    print(json.dumps({key: report[key] for key in ("synthetic_smoke_only", "sbi_version")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
