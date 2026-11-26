#!/usr/bin/env python3
"""Smoke test reale di sbi 0.22, limitato nel tempo e SENZA rejection sampling.

Perche e' cambiato rispetto al v1: il selftest v1 si chiudeva con
`sample_export.export`, che campiona con il rejection di `DirectPosterior`. Su un
MAF addestrato 2 epoche in 28 dimensioni il tasso di accettazione e' risultato
0.000% e il job Slurm 143342 e' stato cancellato dal limite di tempo con
`run_status=started`/`stage=selftest` e `job_exit.json` a 0. Un prerequisito del
training scientifico non puo' dipendere dall'efficienza di quel rejection.

Questo smoke test verifica davvero, ma con limiti espliciti:
- import reali di sbi/torch e versione 0.22.0;
- prior fisico: hash obbligatorio, ordine/nomi/limiti validati contro
  PRIOR_CONTRACT.json e supporto verificato (i campioni sintetici del prior non
  diventano mai campioni scientifici);
- addestramento SNPE a singola chiamata su dati sintetici 28D (2 epoche);
- salvataggio e RICARICAMENTO del modello e del density estimator;
- campionamento GREZZO del density estimator (proposal) con controllo di forma
  (n, 28) e finitezza: nessun ciclo accettazione/rifiuto, costo limitato;
- log q(theta|x) del conditional density estimator su coppie allineate;
- limite di tempo in-process dove disponibile, oltre al limite duro sul processo
  figlio applicato da run_pipeline.

Cosa NON viene testato qui, ed e' dichiarato in `selftest_report.json`:
- il rejection sampling di `DirectPosterior.sample`: ne viene letta solo la
  firma, nessuna chiamata (`rejection_sampling_invoked: false`);
- la densita' posteriore normalizzata (`posterior.log_prob`);
- staging del dataset reale, addestramento scientifico e stadio predittivo.
"""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_contract as fc
import prior_guard
import sbi_adapter
import timeout_guard

SELFTEST_ROWS = 512
SELFTEST_PROPOSALS = 32
SELFTEST_WALLTIME_DEFAULT = 300.0

TESTED = [
    "import reale di sbi/torch e versione dichiarata",
    "prior fisico: hash obbligatorio, ordine, limiti e supporto",
    "SNPE 0.22 addestramento a singola chiamata su dati sintetici 28D (2 epoche)",
    "salvataggio e ricaricamento di posterior e density estimator",
    "campionamento grezzo (proposal) del density estimator, forma (n, 28) e finitezza",
    "log q(theta|x) del conditional density estimator su coppie allineate",
]

NOT_TESTED = [
    "rejection sampling di DirectPosterior.sample (nessuna chiamata: solo introspezione della firma)",
    "densita posteriore normalizzata (posterior.log_prob)",
    "staging del dataset reale e addestramento scientifico",
    "stadio predittivo (PPC)",
]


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


def _as_numpy(drawn):
    if hasattr(drawn, "detach"):
        drawn = drawn.detach().cpu().numpy()
    return np.asarray(drawn, dtype=float)


def _write_synthetic_proposals(path, label, theta_names, proposals, scores):
    """CSV del selftest: nome e contenuto dichiarano che NON e' un campione scientifico."""
    frame = pd.DataFrame(proposals, columns=theta_names)
    frame.insert(0, "infer.log_prob", scores)
    frame.insert(0, "inference.type", "SELFTEST_SYNTHETIC_RAW_PROPOSAL_NOT_SCIENTIFIC")
    frame.insert(0, "x_o", "synthetic_selftest_condition")
    frame.insert(0, "sample_index", np.arange(len(proposals)))
    frame["selftest_label"] = label
    columns = ["x_o", "inference.type", "selftest_label", "sample_index",
               "infer.log_prob"] + list(theta_names)
    frame[columns].to_csv(path, index=False)
    return path


def run_selftest(out_dir, prior_path, prior_sha256, seed=2026092511,
                 walltime_s=SELFTEST_WALLTIME_DEFAULT, proposal_rows=SELFTEST_PROPOSALS):
    """Esegue lo smoke test reale; solleva SbiUnavailable se l'ambiente manca."""
    modules = sbi_adapter.require_sbi()  # fallisce subito se sbi/torch mancano
    torch = modules["torch"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior, observed, matched = prior_guard.load_prior(prior_path, prior_sha256,
                                                     require_match=True)
    prior_validation = prior_guard.validate_prior(prior)
    contract = json.loads((Path(__file__).parent / "PRIOR_CONTRACT.json").read_text(
        encoding="utf-8"))
    contract_report = prior_guard.compare_with_contract(prior, contract)
    prior_limits = prior_guard.validate_prior(prior)["minmax"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    theta = _as_numpy(prior.sample((SELFTEST_ROWS,)))
    if theta.shape != (SELFTEST_ROWS, fc.THETA_DIM):
        raise SelfTestError("Campionamento del prior con forma inattesa: " + str(theta.shape))
    support = prior_guard.check_support(prior, theta)
    if not support["all_inside"]:
        raise SelfTestError("Campioni sintetici del prior fuori supporto: " +
                            str(support["n_outside"]))
    features = synthetic_features(theta, seed)
    names = {"4": fc.FEATURES_4, "6": fc.FEATURES_6}

    report = {
        "synthetic_smoke_only": True,
        "scientific_samples_produced": False,
        "rejection_sampling_invoked": False,
        "normalized_posterior_computed": False,
        "raw_proposal_type": "SELFTEST_SYNTHETIC_RAW_PROPOSAL_NOT_SCIENTIFIC",
        "rows": SELFTEST_ROWS, "proposal_rows": int(proposal_rows),
        "prior_sha256": observed, "prior_sha256_matched": bool(matched),
        "prior_contract_matches": bool(contract_report["matches_contract"]),
        "prior_validation_n_supported": int(prior_validation["n_supported"]),
        "prior_support_all_inside": bool(support["all_inside"]),
        "sbi_version": modules["sbi_version"],
        "walltime_s": float(walltime_s) if walltime_s else None,
        "proper_subset_plan": sbi_adapter.proper_subset_plan(0),
        "tested": list(TESTED), "not_tested": list(NOT_TESTED),
        "variants": {},
    }

    with timeout_guard.stopwatch(walltime_s, name="selftest_sbi") as armed:
        for label, subset in names.items():
            index = [fc.FEATURES_6.index(name) for name in subset]
            x_all = features[:, index]
            mean, std = fc.fit_standardizer(fc.transform(x_all[:400], subset))
            x_train = fc.standardize(fc.transform(x_all[:400], subset), mean, std)
            x_validation = fc.standardize(fc.transform(x_all[400:456], subset), mean, std)
            x_test = fc.standardize(fc.transform(x_all[456:512], subset), mean, std)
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
            estimator = sbi_adapter.load_estimator(model_dir)
            x_o = torch.as_tensor(np.asarray(x_test[:1], dtype=np.float32), dtype=torch.float32)
            proposals, proposal_sample_api = sbi_adapter.raw_proposal_sample(
                estimator, x_o, proposal_rows, seed, fc.THETA_DIM)
            if not np.isfinite(proposals).all():
                raise SelfTestError("Proposal grezza non finita")
            inside = ((proposals >= prior_limits[:, 0] - 1e-9) &
                      (proposals <= prior_limits[:, 1] + 1e-9)).all(axis=1)
            proposal_scores, proposal_log_q_api = sbi_adapter.conditional_log_prob_chunked(
                estimator, proposals, np.repeat(x_test[:1], proposal_rows, axis=0),
                chunk=proposal_rows)
            if not np.isfinite(proposal_scores).all():
                raise SelfTestError("log q delle proposal non finito")
            scores, score_api = sbi_adapter.conditional_log_prob_chunked(
                estimator, theta[456:512], x_test, chunk=64)
            csv_path = _write_synthetic_proposals(
                out_dir / ("SELFTEST_SYNTHETIC_proposals_" + label + "feat.csv"),
                label, fc.THETA_NAMES, proposals, proposal_scores)
            loaded_prior_validation = prior_guard.validate_prior(loaded_prior)
            report["variants"][label] = {
                "features": subset, "model_schema_features": list(meta["features"]),
                "raw_proposal_rows": int(proposals.shape[0]),
                "raw_proposal_theta_dim": int(proposals.shape[1]),
                "raw_proposal_theta_dim_expected": int(fc.THETA_DIM),
                "raw_proposal_finite_fraction": float(np.isfinite(proposals).all()),
                "raw_proposal_inside_prior_bounds_fraction": float(inside.mean()),
                "raw_proposal_sample_api": proposal_sample_api,
                "raw_proposal_log_q_finite_fraction": float(np.isfinite(proposal_scores).mean()),
                "raw_proposal_log_q_api": proposal_log_q_api,
                "posterior_sample_signature_introspected_only": str(
                    inspect.signature(posterior.sample)),
                "estimator_score_signature": score_api["estimator_log_prob_signature"],
                "estimator_score_finite_fraction": float(np.isfinite(scores).mean()),
                "csv": str(csv_path.relative_to(out_dir)),
                "curves_best_value": result["curves"]["best_value"],
                "prior_reloaded_n_supported": int(loaded_prior_validation["n_supported"]),
                "prior_reloaded_names_match": list(getattr(loaded_prior, "names", [])) ==
                                              fc.THETA_NAMES,
                "api": result["api"],
            }
    report["walltime_armed_in_process"] = bool(armed)
    (out_dir / "selftest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Smoke test reale di sbi, limitato nel tempo.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--seed", type=int, default=2026092511)
    parser.add_argument("--walltime", type=float, default=SELFTEST_WALLTIME_DEFAULT,
                        help="limite in-process dove disponibile (0 = nessuno)")
    args = parser.parse_args(argv)
    report = run_selftest(args.out, args.prior, args.prior_sha256, args.seed, args.walltime)
    print(json.dumps({key: report[key] for key in
                      ("synthetic_smoke_only", "sbi_version", "rejection_sampling_invoked")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
