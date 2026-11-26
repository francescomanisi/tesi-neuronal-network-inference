#!/usr/bin/env python3
"""Addestramento reale SNPE (sbi) delle due varianti 4-feature e 6-feature.

Vincoli applicati:
- stesse righe/split per entrambe le varianti: si isola l'effetto delle due sole
  feature morfologiche aggiunte;
- trasformazioni e standardizzazione fittate SOLO sul train, mai su target o heldout;
- supporto del prior verificato su TUTTE le righe staged prima di addestrare: una
  riga fuori supporto interrompe il run, non viene scartata in silenzio;
- early stopping esterno guidato dalla split di validazione DICHIARATA; la split di
  test non entra mai in `append_simulations` ne nella selezione;
- diagnosi di supporto reali calcolate SOLO dal train (intervalli per feature e
  distanza nearest-neighbour congiunta in spazio standardizzato);
- due diagnostici distinti e mai fusi: conditional density estimator (non
  normalizzato) su tutte le righe, e densita posteriore propria su un sottoinsieme
  limitato e dichiarato;
- il posterior ufficiale non viene mai sovrascritto.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import feature_contract as fc
import prior_guard
import sbi_adapter

DEFAULT_REFERENCE_ROWS = 8000
DEFAULT_OTHER_ROWS = 5000


class TrainingError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_split(staged, name):
    path = Path(staged) / (name + ".npz")
    if not path.is_file():
        raise TrainingError("Split assente: " + str(path))
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def fit_transforms(train_features, names):
    transformed = fc.transform(train_features, names)
    mean, std = fc.fit_standardizer(transformed)
    return {"feature_order": list(names),
            "kinds": {name: fc.TRANSFORMS[name]["kind"] for name in names},
            "domain": {name: {"lower": fc.TRANSFORMS[name]["lower"],
                              "upper": fc.TRANSFORMS[name]["upper"]} for name in names},
            "mean": mean.tolist(), "std": std.tolist(),
            "fit_rows": int(train_features.shape[0]),
            "fit_source": "train split only; target and heldout never used"}


def support_diagnostics(train_scaled, other_scaled, names, reference_rows=DEFAULT_REFERENCE_ROWS,
                        other_rows=DEFAULT_OTHER_ROWS, seed=2026092504):
    """Diagnosi di supporto calcolate SOLO dal train.

    - intervalli per feature (spazio standardizzato) e frazione di righe esterne
      interamente dentro l'intervallo congiunto;
    - distanza nearest-neighbour congiunta (euclidea, spazio standardizzato) di un
      sottoinsieme deterministico di righe esterne rispetto a un riferimento di
      train; la stessa statistica calcolata dentro il train serve da scala.
    """
    train_scaled = np.asarray(train_scaled, dtype=float)
    other_scaled = np.asarray(other_scaled, dtype=float)
    reference_index = sbi_adapter.subset_indices(len(train_scaled), reference_rows, seed)
    reference = train_scaled[reference_index]
    other_index = sbi_adapter.subset_indices(len(other_scaled), other_rows, seed + 1)
    queries = other_scaled[other_index]

    def nearest(reference_block, query_block, exclude_self=False):
        best = np.full(len(query_block), np.inf)
        for start in range(0, len(reference_block), 2048):
            block = reference_block[start:start + 2048]
            for offset in range(0, len(query_block), 512):
                chunk = query_block[offset:offset + 512]
                distance = np.linalg.norm(chunk[:, None, :] - block[None, :, :], axis=-1)
                if exclude_self:
                    lo, hi = max(start, offset), min(start+len(block), offset+len(chunk))
                    if hi > lo:
                        idx = np.arange(lo, hi)
                        distance[idx-offset, idx-start] = np.inf
                best[offset:offset + len(chunk)] = np.minimum(best[offset:offset + len(chunk)],
                                                              distance.min(axis=1))
        return best

    outside = nearest(reference, queries) if len(queries) else np.zeros(0)
    inside = nearest(reference, reference, exclude_self=True) if len(reference)>1 else np.zeros(0)
    lower = train_scaled.min(axis=0)
    upper = train_scaled.max(axis=0)
    within = ((other_scaled >= lower) & (other_scaled <= upper)).all(axis=1) if len(other_scaled) \
        else np.zeros(0, dtype=bool)
    return {
        "source": "train split only",
        "standardized_lower": dict(zip(names, lower.tolist())),
        "standardized_upper": dict(zip(names, upper.tolist())),
        "reference_rows": int(len(reference)),
        "outside_rows_evaluated": int(len(queries)),
        "outside_within_joint_train_range_fraction": float(within.mean()) if len(within) else None,
        "outside_nearest_neighbour": _quantiles(outside),
        "train_self_nearest_neighbour": _quantiles(inside),
        "note": ("Diagnostica descrittiva: la distanza nearest-neighbour non e una soglia "
                 "di affidabilita ne una probabilita. L'inferenza fuori dal supporto "
                 "osservato resta non affidabile."),
    }


def _quantiles(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {"n": int(len(values)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max())}


def train_variant(variant, splits, prior, config):
    progress = config.get("progress")
    if progress is not None:
        progress("variant_started", variant["name"])
    names = variant["features"]
    index = [fc.FEATURES_6.index(name) for name in names]
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    x_train_raw = train["features"][:, index]
    transformed = fc.transform(x_train_raw, names)
    mean, std = fc.fit_standardizer(transformed)
    x_train = fc.standardize(transformed, mean, std)
    x_validation = fc.standardize(fc.transform(validation["features"][:, index], names),
                                  mean, std)
    x_test = fc.standardize(fc.transform(test["features"][:, index], names), mean, std)

    result = sbi_adapter.train_snpe_external(
        train["theta"], x_train, validation["theta"], x_validation, prior,
        {**config, "seed": config["seed"] + variant["seed_offset"]})
    posterior = result["posterior"]
    estimator = result["density_estimator"]
    if progress is not None:
        progress("variant_trained", variant["name"])

    # Il modello viene salvato SUBITO dopo l'addestramento: i diagnostici che
    # seguono (costosi o opzionali) non possono far perdere i pesi appresi.
    variant_dir = Path(config["out"]) / variant["name"]
    meta_base = {
        "name": variant["name"], "label": variant["label"], "features": names,
        "n_features": len(names), "theta_order": fc.THETA_NAMES,
        "rows": {"train": int(train["theta"].shape[0]),
                 "validation": int(validation["theta"].shape[0]),
                 "test": int(test["theta"].shape[0])},
        "transform": {name: fc.TRANSFORMS[name] for name in names},
        "kinds": {name: fc.TRANSFORMS[name]["kind"] for name in names},
        "standardizer": {"mean": mean.tolist(), "std": std.tolist(),
                         "fit_rows": int(train["theta"].shape[0]),
                         "fit_source": "train split only"},
        "seed": config["seed"] + variant["seed_offset"],
        "sbi": {"version": result["sbi_version"], "api": result["api"],
                "attempt": result["attempt"]},
        "curves": result["curves"],
        "metrics": {"status": "deferred_before_diagnostics"},
        "diagnostics": {"status": "deferred_before_diagnostics",
                        "model_saved_before_diagnostics": True},
        "sampling": {"status": "deferred_to_bounded_export",
                     "note": ("Nessun campionamento qui: il campionamento della posterior "
                              "e demandato all'export, che gira in un processo figlio con "
                              "limite duro. In v1 questo smoke campionava 2000 theta "
                              "senza limiti e poi li scartava.")},
        "api": result["api"],
        "exploratory": True,
        "provenance_verified": False,
        "official_posterior_overwritten": False,
        "schema_version": "posterior_morfologico_1",
    }
    sbi_adapter.save_model(variant_dir, {
        "posterior": posterior, "density_estimator": estimator, "prior": prior, **meta_base})
    if progress is not None:
        progress("variant_model_saved", variant["name"])

    # ------------------------------------------------------------- diagnostici
    train_score, score_api = sbi_adapter.conditional_log_prob_chunked(
        estimator, train["theta"], x_train, chunk=config["score_chunk"])
    validation_score, _ = sbi_adapter.conditional_log_prob_chunked(
        estimator, validation["theta"], x_validation, chunk=config["score_chunk"])
    test_score, _ = sbi_adapter.conditional_log_prob_chunked(
        estimator, test["theta"], x_test, chunk=config["score_chunk"])
    proper_plan = sbi_adapter.proper_subset_plan(config["proper_subset"])
    if proper_plan["enabled"]:
        proper_values, proper_api = sbi_adapter.proper_posterior_log_prob_subset(
            posterior, validation["theta"], x_validation, config["proper_subset"],
            config["seed"] + variant["seed_offset"] + 7,
            walltime_s=proper_plan["walltime_s"])
    else:
        proper_values, proper_api = np.zeros(0, dtype=float), {
            "subset_size": 0, "computed": False, "plan": proper_plan,
            "note": "diagnostico disattivato per default (subset 0): nessun valore calcolato"}
    prior_train = prior_guard.prior_log_prob(prior, train["theta"])

    support = {
        "validation_vs_train": support_diagnostics(
            x_train, x_validation, names,
            seed=config["seed"] + variant["seed_offset"]),
        "test_vs_train": support_diagnostics(
            x_train, x_test, names, seed=config["seed"] + variant["seed_offset"] + 1),
    }

    metrics = {
        "declared_validation_mean_log_q_unnormalized": float(np.nanmean(validation_score)),
        "declared_validation_median_log_q_unnormalized": float(np.nanmedian(validation_score)),
        "train_mean_log_q_unnormalized": float(np.nanmean(train_score)),
        "test_mean_log_q_unnormalized": float(np.nanmean(test_score)),
        "test_median_log_q_unnormalized": float(np.nanmedian(test_score)),
        "finite_fraction_train_validation_test": [float(np.isfinite(train_score).mean()),
                                                  float(np.isfinite(validation_score).mean()),
                                                  float(np.isfinite(test_score).mean())],
        "proper_posterior_enabled": bool(proper_plan["enabled"]),
        "proper_posterior_status": ("computed" if proper_plan["enabled"] else "not_computed"),
        "proper_posterior_walltime_s": proper_plan["walltime_s"],
        "proper_posterior_subset_size": int(proper_api.get("subset_size", 0)),
        "proper_posterior_subset_median": (float(np.nanmedian(proper_values))
                                           if len(proper_values) else None),
        "proper_posterior_subset_finite_fraction": (float(np.isfinite(proper_values).mean())
                                                    if len(proper_values) else None),
        "proper_posterior_api": proper_api,
        "prior_log_prob_mean_train": float(np.nanmean(prior_train)),
        "sampling_smoke": ("not_computed: nessun campionamento nel training; l'export "
                           "(processo figlio con limite duro) e lo stadio che campiona"),
        "sample_count_requested_for_export": int(config["sample_count"]),
        "model_saved_before_diagnostics": True,
        "score_separation_note": (
            "Due diagnostici distinti: 'log_q_unnormalized' e il conditional density "
            "estimator senza correzione di troncatura del prior; "
            "'proper_posterior_subset' e la densita posteriore propria su un "
            "sottoinsieme dichiarato. Non vengono fusi in un unico numero."),
        "calibration_claimed": False,
    }
    diagnostics = {
        "support": support,
        "estimator_score_api": score_api,
        "proper_posterior_api": proper_api,
        "model_saved_before_diagnostics": True,
        "sampling_smoke": "not_computed",
    }
    meta = sbi_adapter.update_meta(variant_dir, metrics=metrics, diagnostics=diagnostics)
    _json(variant_dir / "metrics.json", metrics)
    if progress is not None:
        progress("variant_diagnostics_done", variant["name"])
    return meta


def execute(args, progress=None):
    staged = Path(args.staged).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "execution.lock").open("x", encoding="utf-8") as handle:
        handle.write("pid=" + str(os.getpid()) + "\n")

    splits = {name: load_split(staged, name) for name in ("train", "validation", "test")}
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    for name, block in splits.items():
        if block["theta"].shape[1] != fc.THETA_DIM or block["features"].shape[1] != len(fc.FEATURES_6):
            raise TrainingError("Forma del dataset incompatibile con il contratto (" + name + ")")
    if train["theta"].shape[0] < args.min_train_rows:
        raise TrainingError("Train troppo piccolo: " + str(train["theta"].shape[0]))
    if validation["theta"].shape[0] == 0 or test["theta"].shape[0] == 0:
        raise TrainingError("Split di validazione/test vuoto: gating automatico interrotto")

    try:
        prior, observed_sha, matched = prior_guard.load_prior(
            args.prior, args.prior_sha256, require_match=True)
    except prior_guard.PriorError as exc:
        raise TrainingError("Prior non utilizzabile: " + str(exc)) from exc
    validation_report = prior_guard.validate_prior(prior)
    contract = json.loads((Path(__file__).parent / "PRIOR_CONTRACT.json").read_text())
    contract_report = prior_guard.compare_with_contract(prior, contract)

    staged_theta = np.vstack([block["theta"] for block in splits.values()])
    support = prior_guard.check_support(prior, staged_theta)
    _json(out / "prior_report.json", {
        "path": str(Path(args.prior).resolve()), "sha256": observed_sha,
        "sha256_matched_expected": matched,
        "prior": prior_guard.describe_prior(prior),
        "validation": {k: v for k, v in validation_report.items() if k != "minmax"},
        "contract": contract_report,
        "bounds_never_inferred_from_samples": True,
        "staged_support_check": {k: v for k, v in support.items()
                                 if k != "per_parameter_outside"},
        "log_prob_required": True,
    })
    if not support["all_inside"]:
        raise TrainingError(
            "Righe staged fuori dal supporto del prior: " + str(support["n_outside"]) +
            " su " + str(support["n_rows"]) + ". Addestramento interrotto.")
    if not matched:
        raise TrainingError("Hash del prior non corrispondente: nessun addestramento")

    _json(out / "environment.json", sbi_adapter.environment_report())
    sbi_adapter.write_environment(out)
    transform_block = fit_transforms(train["features"], fc.FEATURES_6)
    _json(out / "transform.json", transform_block)

    config = {"out": out, "seed": args.seed, "threads": args.threads, "device": args.device,
              "batch_size": args.batch_size, "chunk_epochs": args.chunk_epochs,
              "max_rounds": args.max_rounds,
              "early_stopping_patience": args.early_stopping_patience,
              "validation_fraction": args.validation_fraction,
              "sample_count": args.sample_count, "score_chunk": args.score_chunk,
              "proper_subset": args.proper_subset, "density_estimator": args.density_estimator,
              "progress": progress}
    variants = [
        {"name": "posterior_temporal_4feat", "label": "4 feature temporali (riferimento)",
         "features": fc.FEATURES_4, "seed_offset": 0},
        {"name": "posterior_temporale_morfologico_6feat",
         "label": "4 temporali + 2 morfologiche (esperimento)",
         "features": fc.FEATURES_6, "seed_offset": 1000},
    ]
    reports = [train_variant(variant, splits, prior, config) for variant in variants]
    comparison = {
        "same_rows_and_splits": True,
        "declared_validation_delta_mean_log_q_unnormalized": (
            reports[1]["metrics"]["declared_validation_mean_log_q_unnormalized"] -
            reports[0]["metrics"]["declared_validation_mean_log_q_unnormalized"]),
        "test_delta_mean_log_q_unnormalized": (
            reports[1]["metrics"]["test_mean_log_q_unnormalized"] -
            reports[0]["metrics"]["test_mean_log_q_unnormalized"]),
        "same_theta_space": True,
        "caveats": [
            "Le due varianti condividono lo spazio fisico dei 28 parametri, quindi il "
            "punteggio medio di densita e confrontabile come punteggio predittivo.",
            "Gli spazi di condizionamento hanno dimensione diversa (4 vs 6): e una "
            "differenza del modello, non un ostacolo al confronto.",
            "Le righe sono selezionate dal gate QC: il punteggio non e una probabilita "
            "calibrata ne una validazione esterna.",
            "Un valore migliore non dimostra la riproduzione del plateau o della coda: "
            "serve lo stadio di ricontrollo predittivo.",
        ],
        "not_a_calibration_claim": True,
    }
    _json(out / "predictive_score_comparison.json", comparison)
    _json(out / "training_report.json", {
        "staged": str(staged), "variants": reports, "comparison": comparison,
        "same_rows_all_variants": True,
        "target_used_for_training": False, "heldout_used_for_training": False,
        "estimand": ("Posterior condizionata al sottoinsieme di simulazioni che supera il "
                     "QC stretto: e una posterior condizionata alla validita del simulatore, "
                     "non alla distribuzione completa delle configurazioni."),
        "exploratory_label_required": ("Addestramento esplorativo esplicitamente etichettato; "
                                       "la provenienza di tutti i batch del training non e "
                                       "certificata."),
    })
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Addestramento SNPE 4 vs 6 feature.")
    parser.add_argument("--staged", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True,
                        help="obbligatorio: nessun pickle fidato senza hash noto")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--chunk-epochs", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-count", type=int, default=2000)
    parser.add_argument("--score-chunk", type=int, default=4096)
    parser.add_argument("--proper-subset", type=int, default=sbi_adapter.PROPER_SUBSET_DEFAULT,
                        help=("righe per la densita posteriore propria (diagnostico costoso); "
                              "0 (default) = non calcolato"))
    parser.add_argument("--seed", type=int, default=2026092501)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--density-estimator", default="maf")
    parser.add_argument("--min-train-rows", type=int, default=200)
    args = parser.parse_args(argv)
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
