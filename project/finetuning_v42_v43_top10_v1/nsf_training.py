#!/usr/bin/env python3
"""Addestramento NSF6 ricostruito, in unit-cube, con checkpoint e ripartenza.

Contratto applicato:

- NSF6 addestrata da zero (nessun fine-tuning dei pesi ufficiali);
- theta fisico -> [0,1]^28 con i limiti del PRIOR ORIGINALE, e prior di
  addestramento BoxUniform unitario; il ritorno al fisico avviene solo al
  campionamento (vedi `sample_export.py`);
- feature a 6 ingressi: le 4 ufficiali (log10 con i limiti ufficiali) piu
  log10 del rapporto medio/picco e il conteggio sottopicchi in identita;
- standardizzazione delle feature fittata SOLO sul train; validazione e test
  esclusi da medie/deviazioni standard;
- split esterna dichiarata via `get_dataloaders`, senza split interna casuale;
- architettura verificata STRUTTURALMENTE sulla rete costruita;
- il modello viene salvato SUBITO dopo l'addestramento e PRIMA di qualunque
  diagnostico o campionamento;
- UNA sola chiamata reale a `sbi.train()`: `max_num_epochs` e un tetto assoluto su
  `self.epoch` cumulativo, quindi spezzare il training in chiamate ripetute non lo
  allunga (la seconda chiamata si fermerebbe subito) e un conteggio di epoche
  incrementato a mano sarebbe inventato;
- snapshot periodici dei SOLI pesi quando la firma installata dichiara un
  `callback`: non sono una ripartenza (manca lo stato dell'ottimizzatore) e il file
  lo dichiara con `resumable_full_training: false`.

`z_score_theta` e `z_score_x` restano 'none' dentro il flow: la
standardizzazione esterna e quella del contratto, e non viene aggiunto uno
z-score interno non osservabile dal checkpoint ufficiale.
"""
import argparse
import json
import os
from pathlib import Path
import traceback

import numpy as np

import feature_contract as fc
import nsf_builder
import prior_guard
import sbi_env

TRAIN_DEFAULTS = {
    "seed": 2026093001,
    "batch_size": 256,
    "learning_rate": 5e-4,
    "max_epochs": 200,
    "patience": 30,
    "snapshot_every": 5,
    "threads": 8,
    "device": "cpu",
    "score_chunk": 4096,
}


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


def unit_prior(torch_module):
    from sbi.utils import BoxUniform
    return BoxUniform(torch_module.zeros(fc.THETA_DIM), torch_module.ones(fc.THETA_DIM))


def prepare_data(splits, names=fc.FEATURES_6):
    """Trasformazione + standardizzazione train-only dei 6 ingressi."""
    index = [fc.FEATURES_6.index(name) for name in names]
    train = splits["train"]
    transformed = fc.transform(train["features"][:, index], names)
    mean, std = fc.fit_standardizer(transformed)
    out = {"standardizer": {"mean": mean.tolist(), "std": std.tolist(),
                            "fit_rows": int(train["features"].shape[0]),
                            "fit_source": "train split only"},
           "x": {}, "theta_unit": {}}
    for name, block in splits.items():
        out["x"][name] = fc.standardize(
            fc.transform(block["features"][:, index], names), mean, std)
    return out


def _summary_to_json(summary):
    if not isinstance(summary, dict):
        return {}
    out = {}
    for key, value in summary.items():
        if isinstance(value, (list, tuple)):
            out[key] = [float(v) for v in value]
        elif isinstance(value, (int, float)):
            out[key] = float(value)
        else:
            out[key] = str(value)
    return out


def _filter_kwargs(signature, desired):
    parameters = set(signature.parameters)
    accepted = {key: value for key, value in desired.items() if key in parameters}
    dropped = sorted(key for key in desired if key not in parameters)
    return accepted, dropped


def build_inference(prior_unit, n_features, torch_module, device="cpu"):
    """SNPE con density_estimator = builder NSF6 (stesso schema del trainer ufficiale)."""
    from sbi.inference import SNPE
    plan = nsf_builder.architecture_plan(n_features)
    builder, builder_record = nsf_builder.build_posterior_nn(
        plan, torch_module=torch_module)
    desired = {"prior": prior_unit, "density_estimator": builder, "show_progress_bars": False,
               "device": device}
    accepted, dropped = _filter_kwargs(__import__("inspect").signature(SNPE.__init__), desired)
    if "prior" not in accepted or "density_estimator" not in accepted:
        raise TrainingError("Firma di SNPE inattesa: prior/density_estimator non dichiarati")
    inference = SNPE(**accepted)
    return inference, {"init_kwargs": sorted(accepted), "init_kwargs_dropped": dropped,
                       "builder": builder_record, "plan": plan}


def declared_loaders(inference, train_rows, validation_rows, training_batch_size,
                     torch_module):
    """Split esterna dichiarata: `get_dataloaders` usa SOLO questi indici.

    Il modulo tensoriale e passato ESPLICITAMENTE: la funzione annidata non puo
    contare su un binding di `torch` visibile solo nella funzione esterna (era un
    `NameError` latente, non coperto da alcun test).
    """
    from types import MethodType
    torch = torch_module
    train_idx = np.arange(int(train_rows))
    val_idx = np.arange(int(train_rows), int(train_rows) + int(validation_rows))

    def loaders(self, starting_round=0, training_batch_size=training_batch_size,
                validation_fraction=0.15, resume_training=False, dataloader_kwargs=None):
        from torch.utils.data import TensorDataset, DataLoader, SubsetRandomSampler
        theta, x, masks = self.get_simulations(starting_round)
        if len(theta) != int(train_rows) + int(validation_rows):
            raise RuntimeError("sbi ha cambiato le righe dichiarate")
        if dataloader_kwargs:
            raise RuntimeError("Override del dataloader non previsto")
        self.train_indices = torch.as_tensor(train_idx, dtype=torch.long)
        self.val_indices = torch.as_tensor(val_idx, dtype=torch.long)
        dataset = TensorDataset(theta, x, masks)
        return (DataLoader(dataset, batch_size=min(training_batch_size, int(train_rows)),
                           sampler=SubsetRandomSampler(train_idx.tolist()), drop_last=False),
                DataLoader(dataset, batch_size=min(training_batch_size, int(validation_rows)),
                           sampler=val_idx.tolist(), drop_last=False))

    inference.get_dataloaders = MethodType(loaders, inference)
    return {"train_rows": int(train_rows), "validation_rows": int(validation_rows),
            "indices_overlap": bool(set(train_idx.tolist()) & set(val_idx.tolist())),
            "internal_random_split": False,
            "torch_module_passed_explicitly": True,
            "hook": "sbi.inference.base.NeuralInference.get_dataloaders (adattamento dichiarato)"}


def _utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def save_weights_snapshot(directory, name, estimator, torch_module, epochs_run, note):
    """Snapshot dei SOLI pesi: NON e uno stato di addestramento ripartibile.

    Il file dichiara esplicitamente `resumable_full_training: false`: senza stato
    dell'ottimizzatore, dello scheduler e del contatore di epoche di sbi non si
    riprende un addestramento, e il report non lo lascia credere.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".pt")
    torch_module.save({"kind": "weights_only_snapshot",
                       "resumable_full_training": False,
                       "epochs_run": int(epochs_run),
                       "state_dict": estimator.state_dict()}, path)
    record = {"file": path.name, "kind": "weights_only_snapshot",
              "resumable_full_training": False, "epochs_run": int(epochs_run),
              "utc": _utc(), "note": note}
    _json(directory / (name + ".json"), record)
    return record


def train_once(inference, config, checkpoint_dir, torch_module, snapshot_every=5,
               progress=None):
    """UNA sola chiamata reale a `sbi.train()`, con la patience dichiarata.

    Perche una sola chiamata: in sbi `max_num_epochs` e un tetto ASSOLUTO
    confrontato con `self.epoch`, che e cumulativo sull'oggetto `inference`.
    Ripetere la chiamata con `max_num_epochs=chunk` non allunga il training (la
    seconda chiamata si ferma subito perche `self.epoch` ha gia raggiunto il
    tetto) e un conteggio delle epoche incrementato a mano sarebbe inventato.
    L'early stopping resta quello di sbi, valutato sulla validazione dichiarata,
    con ripristino dei pesi migliori.

    Snapshot periodici: solo se la firma installata dichiara un parametro
    `callback`, e in ogni caso come SOLI pesi (nessuna promessa di ripartenza).
    """
    import inspect
    signature = inspect.signature(inference.train)
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    parameters = set(signature.parameters)
    callback_supported = "callback" in parameters
    desired = {
        "training_batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "validation_fraction": float(config["validation_fraction"]),
        "stop_after_epochs": int(config["patience"]),
        "max_num_epochs": int(config["max_epochs"]),
        "show_train_summary": False,
    }
    accepted, dropped = _filter_kwargs(signature, desired)
    if dropped:
        raise TrainingError("Argomenti di train() non dichiarati: " + ", ".join(dropped))
    snapshots = []
    if callback_supported:
        def on_epoch(*args, **kwargs):
            network = getattr(inference, "_neural_net", None)
            epoch = getattr(inference, "epoch", None)
            if network is None or epoch is None:
                return
            epoch = int(epoch)
            if epoch <= 0 or epoch % int(snapshot_every):
                return
            if any(item["epochs_run"] == epoch for item in snapshots):
                return
            try:
                snapshots.append(save_weights_snapshot(
                    checkpoint_dir, "weights_epoch_%05d" % epoch, network, torch_module,
                    epoch, "snapshot periodico per callback: soli pesi, non ripartibile"))
            except Exception:
                # Lo snapshot non deve mai interrompere l'addestramento.
                pass

        accepted["callback"] = on_epoch
    _json(Path(checkpoint_dir) / "training_plan.json", {
        "single_train_call": True, "max_num_epochs": int(config["max_epochs"]),
        "stop_after_epochs": int(config["patience"]),
        "callback_declared_by_signature": bool(callback_supported),
        "snapshot_every_epochs": int(snapshot_every),
        "snapshot_semantics": "soli pesi: non ripartibile, nessuno stato dell'ottimizzatore",
        "utc": _utc()})
    if progress is not None:
        progress("single_train_call_started")
    estimator = inference.train(**accepted)
    epoch_reported = getattr(inference, "epoch", None)
    epoch_reported = int(epoch_reported) if epoch_reported is not None else None
    summary = _summary_to_json(inference.summary)
    values = [v for v in summary.get("validation_log_probs", []) if np.isfinite(v)]
    epochs_from_curve = len(values)
    internal = getattr(inference, "_best_model_state_dict", None)
    restored = False
    if internal is not None:
        estimator.load_state_dict(internal)
        restored = True
    estimator.eval()
    post = save_weights_snapshot(
        checkpoint_dir, "post_training_weights", estimator, torch_module,
        epoch_reported if epoch_reported is not None else epochs_from_curve,
        "pesi finali/migliori di validazione: soli pesi, non ripartibile")
    attempt = {
        "single_train_call": True,
        "n_train_calls": 1,
        "signature": str(signature),
        "kwargs_passed": sorted(accepted),
        "resume_training_supported": "resume_training" in parameters,
        "resume_training_used": False,
        "callback_declared_by_signature": bool(callback_supported),
        "callback_passed": bool(callback_supported),
        "periodic_snapshots_written": len(snapshots),
        "periodic_snapshots": [item["file"] for item in snapshots],
        "post_training_snapshot": post["file"],
        "snapshot_semantics": "soli pesi: non ripartibile (nessuno stato dell'ottimizzatore)",
        "epochs_run_reported_by_sbi": epoch_reported,
        "validation_curve_points": epochs_from_curve,
        "max_num_epochs_requested": int(config["max_epochs"]),
        "stop_after_epochs_requested": int(config["patience"]),
        "best_validation_log_prob": (max(values) if values else None),
        "best_validation_weights_restored": restored,
        "note": ("Una sola chiamata a sbi.train(): `max_num_epochs` e un tetto assoluto "
                 "su `self.epoch` cumulativo, quindi il training non viene spezzato in "
                 "chiamate ripetute. Le epoche riportate sono quelle di sbi, non un "
                 "conteggio incrementato a mano."),
    }
    if epoch_reported is None and epochs_from_curve:
        attempt["epochs_run_source"] = ("self.epoch assente: usata la lunghezza della "
                                        "curva di validazione di sbi")
    else:
        attempt["epochs_run_source"] = "sbi inference.epoch"
    return estimator, attempt


def save_model(directory, payload, torch_module):
    """Salva il modello fresco; chiamato SUBITO dopo il training."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {key: value for key, value in payload.items()
            if key not in ("posterior", "density_estimator", "prior_physical", "prior_unit")}
    meta.setdefault("schema_version", "nsf_ricostruzione_1")
    with (directory / "posterior.pickle").open("wb") as handle:
        import pickle
        pickle.dump({"posterior": payload["posterior"],
                     "prior_physical": payload.get("prior_physical"),
                     "prior_unit": payload.get("prior_unit"),
                     "schema_version": meta["schema_version"]}, handle,
                    protocol=pickle.HIGHEST_PROTOCOL)
    if payload.get("density_estimator") is not None:
        torch_module.save(payload["density_estimator"].state_dict(),
                          directory / "density_estimator_state.pt")
        with (directory / "density_estimator.pickle").open("wb") as handle:
            import pickle
            pickle.dump(payload["density_estimator"], handle, protocol=pickle.HIGHEST_PROTOCOL)
    _json(directory / "model.json", meta)
    return meta


def load_model(directory, torch_module=None):
    import pickle
    directory = Path(directory)
    with (directory / "posterior.pickle").open("rb") as handle:
        payload = pickle.load(handle)
    meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    return payload["posterior"], payload.get("prior_physical"), meta


def load_estimator(directory):
    import pickle
    path = Path(directory) / "density_estimator.pickle"
    if not path.is_file():
        raise FileNotFoundError("Density estimator assente: " + str(path))
    with path.open("rb") as handle:
        return pickle.load(handle)


def train(staged, out, prior_path, prior_sha256, config=None, progress=None):
    """Addestra NSF6 da zero e salva il modello prima di ogni diagnostico."""
    config = {**TRAIN_DEFAULTS, **(config or {})}
    staged, out = Path(staged).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    splits = {name: load_split(staged, name) for name in ("train", "validation", "test")}
    for name, block in splits.items():
        if block["theta"].shape[1] != fc.THETA_DIM:
            raise TrainingError("Dimensione theta inattesa nello split " + name)
        if block["features"].shape[1] != len(fc.FEATURES_6):
            raise TrainingError("Dimensione feature inattesa nello split " + name)
    if splits["train"]["theta"].shape[0] < 200:
        raise TrainingError("Train troppo piccolo: " + str(splits["train"]["theta"].shape[0]))
    if splits["validation"]["theta"].shape[0] == 0 or splits["test"]["theta"].shape[0] == 0:
        raise TrainingError("Split di validazione/test vuoto: gating automatico interrotto")

    prior_physical, observed_sha, matched = prior_guard.load_prior(
        prior_path, prior_sha256, require_match=True)
    validation_report = prior_guard.validate_prior(prior_physical)
    support = prior_guard.check_support(
        prior_physical, np.vstack([block["theta"] for block in splits.values()]))
    _json(out / "prior_report.json", {
        "path": str(Path(prior_path).resolve()), "sha256": observed_sha,
        "sha256_matched_expected": bool(matched),
        "validation": {key: value for key, value in validation_report.items()
                       if key != "minmax"},
        "staged_support_check": {key: value for key, value in support.items()
                                 if key != "per_parameter_outside"},
        "log_prob_required": True, "bounds_never_inferred_from_samples": True,
    })
    if not support["all_inside"]:
        raise TrainingError("Righe staged fuori dal supporto del prior: " +
                            str(support["n_outside"]))
    if not matched:
        raise TrainingError("Hash del prior non corrispondente: nessun addestramento")

    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    if modules["sbi_version"] != "0.22.0":
        raise TrainingError("Adattatore verificato per sbi 0.22.0; trovata " +
                            str(modules["sbi_version"]))
    torch.set_num_threads(int(config["threads"]))
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))

    minmax = prior_guard.validate_prior(prior_physical)["minmax"]
    prepared = prepare_data(splits)
    theta_unit = {name: (block["theta"] - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])
                  for name, block in splits.items()}
    if not all(np.isfinite(block).all() for block in theta_unit.values()):
        raise TrainingError("theta in unit-cube non finito")
    _json(out / "transform.json", {
        "feature_order": fc.FEATURES_6,
        "kinds": {name: fc.TRANSFORMS[name]["kind"] for name in fc.FEATURES_6},
        "domain": {name: {"lower": fc.TRANSFORMS[name]["lower"],
                          "upper": fc.TRANSFORMS[name]["upper"]} for name in fc.FEATURES_6},
        **prepared["standardizer"],
        "theta_unit_cube": {"mapping": "(theta - low)/(high - low) con i limiti del prior originale",
                            "low": minmax[:, 0].tolist(), "high": minmax[:, 1].tolist()},
    })

    prior_unit = unit_prior(torch)
    inference, build_record = build_inference(prior_unit, len(fc.FEATURES_6), torch)
    n_train = splits["train"]["theta"].shape[0]
    n_val = splits["validation"]["theta"].shape[0]
    theta_t = torch.as_tensor(np.concatenate([theta_unit["train"], theta_unit["validation"]]),
                              dtype=torch.float32)
    x_t = torch.as_tensor(np.concatenate([prepared["x"]["train"], prepared["x"]["validation"]]),
                          dtype=torch.float32)
    if not torch.isfinite(theta_t).all() or not torch.isfinite(x_t).all():
        raise TrainingError("Dati di addestramento non finiti")
    inference.append_simulations(theta_t, x_t)
    loader_record = declared_loaders(inference, n_train, n_val, config["batch_size"], torch)
    if progress is not None:
        progress("training_started")

    estimator, train_record = train_once(
        inference,
        {**config, "validation_fraction": n_val / float(n_train + n_val)},
        out / "checkpoints", torch, snapshot_every=config.get("snapshot_every", 5),
        progress=progress)
    summary = nsf_builder.summarize_flow(estimator)
    architecture = nsf_builder.assert_flow_contract(summary, len(fc.FEATURES_6))
    posterior = inference.build_posterior(estimator)
    if progress is not None:
        progress("training_finished")

    meta = {
        "name": "nsf6_ricostruito",
        "label": "NSF6 ricostruito da zero (4+2 feature), controllo = posterior ufficiale",
        "features": fc.FEATURES_6,
        "n_features": len(fc.FEATURES_6),
        "theta_order": fc.THETA_NAMES,
        "rows": {"train": int(n_train), "validation": int(n_val),
                 "test": int(splits["test"]["theta"].shape[0])},
        "seed": int(config["seed"]),
        "sbi": {"version": modules["sbi_version"], "build": build_record,
                "train": train_record, "loader": loader_record},
        "standardizer": prepared["standardizer"],
        "architecture": {"summary": {key: value for key, value in summary.items()
                                     if key != "repr"},
                         "expected": architecture,
                         "observed_from_checkpoint": nsf_builder.OBSERVED_FROM_CHECKPOINT,
                         "inferred_from_checkpoint": nsf_builder.INFERRED_FROM_CHECKPOINT,
                         "chosen_for_this_experiment": nsf_builder.CHOSEN_FOR_THIS_EXPERIMENT},
        "metrics": {"status": "deferred_before_diagnostics"},
        "exploratory": True,
        "provenance_verified": False,
        "official_posterior_overwritten": False,
        "fresh_training_not_fine_tuning": True,
        "schema_version": "nsf_ricostruzione_1",
    }
    save_model(out, {"posterior": posterior, "density_estimator": estimator,
                     "prior_physical": prior_physical, "prior_unit": prior_unit, **meta},
               torch)
    if progress is not None:
        progress("model_saved")

    metrics = diagnostics(posterior, estimator, splits, prepared, theta_unit, prior_physical,
                          config, torch)
    meta = json.loads((out / "model.json").read_text(encoding="utf-8"))
    meta["metrics"] = metrics
    _json(out / "model.json", meta)
    _json(out / "metrics.json", metrics)
    _json(out / "training_report.json", {"model": meta, "metrics": metrics})
    if progress is not None:
        progress("diagnostics_done")
    return meta


def diagnostics(posterior, estimator, splits, prepared, theta_unit, prior_physical, config,
                torch):
    """Diagnostici del conditional density estimator, non del posteriore proprio."""
    scores = {}
    for name in ("train", "validation", "test"):
        values = conditional_log_prob(estimator, theta_unit[name], prepared["x"][name],
                                      config["score_chunk"], torch)
        scores[name] = {"mean": float(np.nanmean(values)),
                        "median": float(np.nanmedian(values)),
                        "finite_fraction": float(np.isfinite(values).mean()),
                        "rows": int(len(values))}
    prior_train = prior_guard.prior_log_prob(prior_physical, splits["train"]["theta"])
    return {
        "log_q_unnormalized": scores,
        "prior_log_prob_mean_train": float(np.nanmean(prior_train)),
        "score_type": ("log q(theta|x) del CONDITIONAL DENSITY ESTIMATOR, senza correzione "
                       "di troncatura del prior: diagnostico, non densita posteriore"),
        "proper_posterior": {"status": "not_computed",
                             "reason": ("una chiamata per osservazione: disattivata per "
                                        "default in questo esperimento")},
        "calibration_claimed": False,
        "sampling_deferred_to": "sample_export.py (processo figlio con limite duro)",
    }


def conditional_log_prob(estimator, theta, x, chunk, torch):
    import inspect
    theta = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=float)
    if theta.shape[0] != x.shape[0]:
        raise TrainingError("Coppie (theta, x) non allineate")
    signature = inspect.signature(estimator.log_prob)
    kwarg = ("condition" if "condition" in signature.parameters else
             "context" if "context" in signature.parameters else
             "x" if "x" in signature.parameters else None)
    values = np.empty(len(theta), dtype=float)
    for start in range(0, len(theta), max(1, int(chunk))):
        stop = min(start + max(1, int(chunk)), len(theta))
        theta_t = torch.as_tensor(theta[start:stop], dtype=torch.float32)
        x_t = torch.as_tensor(x[start:stop], dtype=torch.float32)
        with torch.no_grad():
            raw = (estimator.log_prob(theta_t, **{kwarg: x_t}) if kwarg
                   else estimator.log_prob(theta_t, x_t))
        values[start:stop] = np.asarray(raw.detach().cpu().numpy(),
                                        dtype=float).reshape(-1)
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description="Addestramento NSF6 ricostruito.")
    parser.add_argument("--staged", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    parser.add_argument("--batch-size", type=int, default=TRAIN_DEFAULTS["batch_size"])
    parser.add_argument("--learning-rate", type=float,
                        default=TRAIN_DEFAULTS["learning_rate"])
    parser.add_argument("--max-epochs", type=int, default=TRAIN_DEFAULTS["max_epochs"])
    parser.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    parser.add_argument("--snapshot-every", type=int,
                        default=TRAIN_DEFAULTS["snapshot_every"],
                        help=("ogni quante epoche tentare uno snapshot dei SOLI pesi "
                              "(solo se la firma di train() dichiara un callback)"))
    parser.add_argument("--threads", type=int, default=TRAIN_DEFAULTS["threads"])
    parser.add_argument("--score-chunk", type=int, default=TRAIN_DEFAULTS["score_chunk"])
    args = parser.parse_args(argv)
    try:
        meta = train(args.staged, args.out, args.prior, args.prior_sha256, {
            "seed": args.seed, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "max_epochs": args.max_epochs,
            "patience": args.patience, "snapshot_every": args.snapshot_every,
            "threads": args.threads, "score_chunk": args.score_chunk})
    except Exception:
        (Path(args.out) / "training_error.txt").write_text(traceback.format_exc(),
                                                           encoding="utf-8")
        raise
    print(json.dumps({"model": meta["name"], "rows": meta["rows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
