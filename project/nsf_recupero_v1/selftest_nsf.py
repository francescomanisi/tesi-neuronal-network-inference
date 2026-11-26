#!/usr/bin/env python3
"""Smoke test reale di sbi 0.22 per NSF6, prima dello staging e del training lungo.

Cosa verifica DAVVERO:

- import reali di sbi/torch e versione dichiarata;
- prior fisico: hash obbligatorio, ordine/nomi e supporto dei campioni sintetici;
- costruzione reale della rete NSF6 e verifica STRUTTURALE contro il piano
  derivato dal checkpoint (5 coupling, 5 LULinear, hidden 50, uscita del coupling
  406, embedding 6 -> 100 -> 25 con ReLU);
- UNA sola chiamata reale a `sbi.train()` su dati sintetici 28D (2 epoche), con
  snapshot dei SOLI pesi: `max_num_epochs` e un tetto assoluto su `self.epoch`
  cumulativo, quindi spezzare il training in chiamate ripetute non lo allunga;
- salvataggio e ricaricamento di modello e density estimator;
- campione GREZZO (proposal) del density estimator, forma (n, 28) e finitezza:
  nessun ciclo accettazione/rifiuto;
- log q(theta|x) su coppie allineate.

Cosa NON verifica, e lo dichiara: il rejection sampling di `DirectPosterior.sample`
(solo introspezione della firma), la densita posteriore normalizzata, lo staging del
dataset reale e lo stadio predittivo. I campioni sintetici non diventano MAI
campioni scientifici.
"""
import argparse
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import feature_contract as fc
import nsf_builder
import nsf_training
import prior_guard
import sbi_env
import timeout_guard

SELFTEST_ROWS = 512
SELFTEST_PROPOSALS = 16
SELFTEST_WALLTIME_DEFAULT = 900.0
TRAIN_ROWS, VALIDATION_ROWS = 400, 56

TESTED = [
    "import reale di sbi/torch e versione dichiarata",
    "prior fisico: hash obbligatorio, ordine, limiti e supporto",
    "costruzione reale della rete NSF6 e verifica strutturale dell'architettura",
    "addestramento con UNA chiamata reale a sbi.train() e snapshot dei soli pesi",
    "salvataggio e ricaricamento di posterior e density estimator",
    "campionamento grezzo (proposal) del density estimator, forma (n, 28) e finitezza",
    "log q(theta|x) del conditional density estimator su coppie allineate",
]

NOT_TESTED = [
    "rejection sampling di DirectPosterior.sample (solo introspezione della firma)",
    "densita posteriore normalizzata (posterior.log_prob)",
    "staging del dataset reale e addestramento scientifico completo",
    "stadio predittivo (PPC) e simulatore Brian2",
]


class SelfTestError(RuntimeError):
    pass


def synthetic_features(theta, seed=2026093001):
    """Feature sintetiche nel dominio fisico, funzione deterministica di theta."""
    theta = np.asarray(theta, dtype=float)
    rng = np.random.default_rng(seed)
    std = theta.std(axis=0)
    z = (theta - theta.mean(axis=0)) / np.where(std > 0, std, 1.0)
    sigmoid = lambda value: 1.0 / (1.0 + np.exp(-value))  # noqa: E731
    raw = np.empty((theta.shape[0], len(fc.FEATURES_6)))
    raw[:, 0] = 20.0 + 30.0 * sigmoid(z[:, 0])
    raw[:, 1] = 0.05 + 0.50 * sigmoid(z[:, 1])
    raw[:, 2] = 0.20 + 2.00 * sigmoid(z[:, 2])
    raw[:, 3] = 0.10 + 1.00 * sigmoid(z[:, 3])
    raw[:, 4] = 0.02 + 0.90 * sigmoid(z[:, 4])
    raw[:, 5] = np.abs(z[:, 5])
    raw += rng.normal(0.0, 1e-3, raw.shape) * np.array([1.0, 1e-3, 1e-3, 1e-3, 1e-4, 1e-3])
    lower = np.array([fc.TRANSFORMS[name]["lower"] for name in fc.FEATURES_6])
    upper = np.array([fc.TRANSFORMS[name]["upper"] or np.inf for name in fc.FEATURES_6])
    raw = np.clip(raw, lower * 1.001, upper * 0.999)
    if not fc.valid_mask(raw, fc.FEATURES_6).all():
        raise SelfTestError("Feature sintetiche fuori dominio")
    return raw


# --------------------------------------------------------------------------- #
# Proposal grezza: piano di chiamata dalla firma installata (nessun flatten
# arbitrario, sola dimensione singleton documentata di pyknos.nflows).
# --------------------------------------------------------------------------- #
PROPOSAL_MODE_NFLOWS = "nflows_num_samples_context"
PROPOSAL_MODE_SAMPLE_SHAPE = "sample_shape_condition"


def resolve_context_kwarg(parameters):
    for name in ("condition", "context", "x"):
        if name in parameters:
            return name
    return None


def proposal_call_plan(parameters, n_samples, context_rows):
    parameters = list(parameters)
    n, rows = int(n_samples), int(context_rows)
    if n < 1:
        raise SelfTestError("num_samples deve essere >= 1")
    if rows != 1:
        raise SelfTestError("Il contesto della proposal deve essere UNA osservazione")
    kwarg = resolve_context_kwarg(parameters)
    if kwarg is None:
        raise SelfTestError("sample() senza contesto: flow incondizionato non ammesso")
    if "num_samples" in parameters:
        return {"mode": PROPOSAL_MODE_NFLOWS, "num_samples": n, "context_kwarg": kwarg,
                "sample_shape_kwarg": None, "expected_raw_shape": [1, n, "theta_dim"],
                "squeeze_leading_singleton": True}
    if "sample_shape" in parameters:
        return {"mode": PROPOSAL_MODE_SAMPLE_SHAPE, "num_samples": n,
                "context_kwarg": kwarg, "sample_shape_kwarg": "sample_shape",
                "expected_raw_shape": [n, "theta_dim"],
                "squeeze_leading_singleton": False}
    raise SelfTestError("Firma di sample non riconosciuta: " + str(parameters))


def normalize_proposal_array(array, n_samples, expected_theta_dim, plan=None):
    array = np.asarray(array, dtype=float)
    n, dim = int(n_samples), int(expected_theta_dim)
    if array.ndim == 2:
        if array.shape != (n, dim):
            raise SelfTestError("Forma inattesa: " + str(array.shape))
        return array, {"raw_shape": list(array.shape), "leading_singleton_squeezed": False}
    if array.ndim == 3:
        if array.shape[0] != 1 or array.shape[1:] != (n, dim):
            raise SelfTestError("Forma 3D non ammessa: " + str(array.shape))
        if plan is not None and not plan.get("squeeze_leading_singleton", False):
            raise SelfTestError("Forma 3D non dichiarata dalla firma")
        return array[0], {"raw_shape": list(array.shape),
                          "leading_singleton_squeezed": True}
    raise SelfTestError("Forma non ammessa: " + str(array.shape))


def raw_proposal(estimator, x_o, n_samples, seed, expected_theta_dim, torch_module):
    context = x_o.detach().cpu().numpy() if hasattr(x_o, "detach") else np.asarray(x_o)
    context = np.asarray(context, dtype=np.float32)
    if context.ndim == 1:
        context = context[None, :]
    if context.ndim != 2 or context.shape[0] != 1:
        raise SelfTestError("Contesto della proposal non e una singola osservazione")
    signature = inspect.signature(estimator.sample)
    plan = proposal_call_plan(signature.parameters, n_samples, context.shape[0])
    torch_module.manual_seed(int(seed))
    np.random.seed(int(seed))
    kwargs = {plan["context_kwarg"]: torch_module.as_tensor(context,
                                                            dtype=torch_module.float32)}
    if plan["mode"] == PROPOSAL_MODE_NFLOWS:
        kwargs["num_samples"] = int(n_samples)
    else:
        kwargs[plan["sample_shape_kwarg"]] = (int(n_samples),)
    raw = estimator.sample(**kwargs)
    array, shape_info = normalize_proposal_array(
        np.asarray(raw.detach().cpu().numpy(), dtype=float), n_samples,
        expected_theta_dim, plan)
    if array.shape != (int(n_samples), int(expected_theta_dim)):
        raise SelfTestError("Proposal con forma inattesa: " + str(array.shape))
    if not np.isfinite(array).all():
        raise SelfTestError("Proposal non finita")
    return array, {"sample_signature": str(signature), "plan": plan,
                   "raw_shape": shape_info["raw_shape"],
                   "leading_singleton_squeezed": shape_info["leading_singleton_squeezed"],
                   "rejection_sampling": False, "prior_truncation_applied": False}


def write_synthetic_proposals(path, proposals, scores):
    frame = pd.DataFrame(proposals, columns=fc.THETA_NAMES)
    frame.insert(0, "infer.log_prob", scores)
    frame.insert(0, "inference.type", "SELFTEST_SYNTHETIC_RAW_PROPOSAL_NOT_SCIENTIFIC")
    frame.insert(0, "x_o", "synthetic_selftest_condition")
    frame.insert(0, "sample_index", np.arange(len(proposals)))
    frame.to_csv(path, index=False)
    return path


def run_selftest(out_dir, prior_path, prior_sha256, seed=2026093001,
                 walltime_s=SELFTEST_WALLTIME_DEFAULT, epochs=2, patience=2):
    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior, observed, matched = prior_guard.load_prior(prior_path, prior_sha256,
                                                      require_match=True)
    validation = prior_guard.validate_prior(prior)
    minmax = validation["minmax"]
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    theta = np.asarray(prior.sample((SELFTEST_ROWS,)).detach().cpu().numpy(), dtype=float)
    if theta.shape != (SELFTEST_ROWS, fc.THETA_DIM):
        raise SelfTestError("Campionamento del prior con forma inattesa")
    support = prior_guard.check_support(prior, theta)
    if not support["all_inside"]:
        raise SelfTestError("Campioni sintetici del prior fuori supporto")
    features = synthetic_features(theta, seed)
    prepared = nsf_training.prepare_data({
        "train": {"features": features[:TRAIN_ROWS]},
        "validation": {"features": features[TRAIN_ROWS:TRAIN_ROWS + VALIDATION_ROWS]},
        "test": {"features": features[TRAIN_ROWS + VALIDATION_ROWS:]}})
    theta_unit = (theta - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])

    report = {
        "synthetic_smoke_only": True, "scientific_samples_produced": False,
        "rejection_sampling_invoked": False, "normalized_posterior_computed": False,
        "raw_proposal_type": "SELFTEST_SYNTHETIC_RAW_PROPOSAL_NOT_SCIENTIFIC",
        "rows": SELFTEST_ROWS, "proposal_rows": SELFTEST_PROPOSALS,
        "prior_sha256": observed, "prior_sha256_matched": bool(matched),
        "prior_n_supported": int(validation["n_supported"]),
        "prior_support_all_inside": bool(support["all_inside"]),
        "sbi_version": modules["sbi_version"],
        "walltime_s": float(walltime_s) if walltime_s else None,
        "tested": list(TESTED), "not_tested": list(NOT_TESTED),
    }
    plan = nsf_builder.architecture_plan()
    with timeout_guard.stopwatch(walltime_s, name="selftest_nsf") as armed:
        prior_unit = nsf_training.unit_prior(torch)
        builder, builder_record = nsf_builder.build_posterior_nn(plan, torch_module=torch)
        probe, probe_record = nsf_builder.build_probe_net(builder, len(fc.FEATURES_6),
                                                          torch)
        summary = nsf_builder.summarize_flow(probe)
        expected = nsf_builder.assert_flow_contract(summary, len(fc.FEATURES_6), plan)
        report["architecture"] = {
            "builder": builder_record, "probe_call": probe_record,
            "summary": {key: value for key, value in summary.items()
                        if key != "repr_excerpt"},
            "expected": expected, "verified": True}

        inference, build_record = nsf_training.build_inference(
            prior_unit, len(fc.FEATURES_6), torch)
        theta_t = torch.as_tensor(theta_unit[:TRAIN_ROWS + VALIDATION_ROWS],
                                  dtype=torch.float32)
        x_t = torch.as_tensor(np.vstack([prepared["x"]["train"],
                                         prepared["x"]["validation"]]),
                              dtype=torch.float32)
        if not torch.isfinite(theta_t).all() or not torch.isfinite(x_t).all():
            raise SelfTestError("Dati sintetici non finiti")
        inference.append_simulations(theta_t, x_t)
        loader_record = nsf_training.declared_loaders(inference, TRAIN_ROWS,
                                                      VALIDATION_ROWS, 64, torch)
        estimator, train_record = nsf_training.train_once(
            inference, {"max_epochs": int(epochs),
                        "patience": int(patience),
                        "batch_size": 64, "learning_rate": 5e-4,
                        "validation_fraction": VALIDATION_ROWS /
                        float(TRAIN_ROWS + VALIDATION_ROWS)},
            out_dir / "checkpoints", torch, snapshot_every=1)
        snapshots = sorted((out_dir / "checkpoints").glob("*.pt"))
        if not snapshots:
            raise SelfTestError("Nessuno snapshot dei pesi scritto durante il training "
                                "sintetico")
        if train_record.get("n_train_calls") != 1:
            raise SelfTestError("Il ciclo di vita del training non e a chiamata singola")
        if not train_record.get("epochs_run_reported_by_sbi"):
            raise SelfTestError("sbi non ha riportato alcuna epoca eseguita")
        if train_record.get("callback_declared_by_signature") and \
                not train_record.get("periodic_snapshots_written"):
            report.setdefault("warnings", []).append(
                "La firma di train() dichiara `callback` ma nessuno snapshot periodico "
                "e stato scritto: il callback potrebbe non essere invocato per epoca in "
                "questa revisione. Dichiarato, non mascherato.")
        report["training"] = {
            "build": build_record, "loader": loader_record, "attempt": train_record,
            "single_train_call": True,
            "snapshots": [path.name for path in snapshots],
            "snapshot_semantics": train_record.get("snapshot_semantics"),
            "model_saved_before_diagnostics": True,
            "note": ("Una sola chiamata reale a sbi.train(): `max_num_epochs` e un tetto "
                     "assoluto su `self.epoch` cumulativo, quindi spezzare il training in "
                     "chiamate ripetute non lo allunga. Gli snapshot sono di SOLI pesi e "
                     "NON sono una ripartenza: senza stato dell'ottimizzatore non si "
                     "riprende un addestramento."),
        }

        model_dir = out_dir / "model_synthetic"
        posterior = inference.build_posterior(estimator)
        nsf_training.save_model(model_dir, {
            "posterior": posterior, "density_estimator": estimator, "prior_physical": prior,
            "prior_unit": prior_unit, "name": "selftest_nsf6", "label": "smoke",
            "features": fc.FEATURES_6, "n_features": len(fc.FEATURES_6),
            "theta_order": fc.THETA_NAMES,
            "rows": {"train": TRAIN_ROWS, "validation": VALIDATION_ROWS,
                     "test": SELFTEST_ROWS - TRAIN_ROWS - VALIDATION_ROWS},
            "standardizer": prepared["standardizer"], "seed": int(seed),
            "sbi": {"version": modules["sbi_version"]}, "exploratory": True,
            "provenance_verified": False, "official_posterior_overwritten": False},
            torch)
        loaded_posterior, loaded_prior, meta = nsf_training.load_model(model_dir, torch)
        if list(meta["features"]) != fc.FEATURES_6:
            raise SelfTestError("Schema del modello incoerente dopo il ricaricamento")
        loaded_estimator = nsf_training.load_estimator(model_dir)
        x_test = prepared["x"]["test"]
        x_o = torch.as_tensor(np.asarray(x_test[:1], dtype=np.float32), dtype=torch.float32)
        proposals, proposal_api = raw_proposal(loaded_estimator, x_o, SELFTEST_PROPOSALS,
                                               seed, fc.THETA_DIM, torch)
        inside = ((proposals >= 0.0) & (proposals <= 1.0)).all(axis=1)
        proposal_scores = nsf_training.conditional_log_prob(
            loaded_estimator, proposals, np.repeat(x_test[:1], SELFTEST_PROPOSALS, axis=0),
            SELFTEST_PROPOSALS, torch)
        test_unit = theta_unit[TRAIN_ROWS + VALIDATION_ROWS:]
        if test_unit.shape[0] != np.asarray(x_test).shape[0]:
            raise SelfTestError("Righe di test incoerenti nel selftest")
        scores = nsf_training.conditional_log_prob(loaded_estimator, test_unit, x_test,
                                                   64, torch)
        csv_path = write_synthetic_proposals(
            out_dir / "SELFTEST_SYNTHETIC_proposals_nsf6.csv", proposals, proposal_scores)
        report.update({
            "raw_proposal_rows": int(proposals.shape[0]),
            "raw_proposal_theta_dim": int(proposals.shape[1]),
            "raw_proposal_inside_unit_cube_fraction": float(inside.mean()),
            "raw_proposal_sample_api": proposal_api,
            "raw_proposal_log_q_finite_fraction": float(np.isfinite(proposal_scores).mean()),
            "estimator_score_finite_fraction": float(np.isfinite(scores).mean()),
            "posterior_sample_signature_introspected_only": str(
                inspect.signature(loaded_posterior.sample)),
            "prior_reloaded_names_match": list(getattr(loaded_prior, "names", [])) ==
            fc.THETA_NAMES,
            "csv": csv_path.name,
        })
    report["walltime_armed_in_process"] = bool(armed)
    (out_dir / "selftest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Smoke test reale di sbi per NSF6.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--seed", type=int, default=2026093001)
    parser.add_argument("--walltime", type=float, default=SELFTEST_WALLTIME_DEFAULT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args(argv)
    report = run_selftest(args.out, args.prior, args.prior_sha256, args.seed,
                          args.walltime, args.epochs, args.patience)
    print(json.dumps({key: report[key] for key in
                      ("synthetic_smoke_only", "sbi_version", "rejection_sampling_invoked")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
