#!/usr/bin/env python3
"""Addestramento NSF4 trasparente: massima verosimiglianza condizionata sul pool QC.

Perche non `sbi.train`: la revisione ha mostrato che affidarsi alle sue strutture
private (`self.epoch`, ottimizzatore interno, callback per epoca, proprieta
`summary`) rende la ripartenza fragile e dipendente dalla revisione installata.
Qui il ciclo di addestramento e ESPLICITO e riproducibile, nello stesso spirito di
`project/posterior_4plus3_v1/train.py` (da cui la struttura e ripresa, con pesi
uniformi perche questa coorte e campionata uniformemente dal pool QC):

1. la densita condizionata e la rete NSF4 costruita con `nsf_builder` verificato
   strutturalmente;
2. obiettivo = log-verosimiglianza condizionata media sul train (pesi uniformi),
   Adam esplicito, split train/validation FISSI e dichiarati;
3. ogni epoca scrive in modo ATOMICO un checkpoint con: pesi correnti, stato
   dell'ottimizzatore, pesi MIGLIORI di validazione, epoca, conteggio delle epoche
   senza miglioramento, storia della curva, stato dei generatori torch/numpy/Python
   e l'IDENTITA completa (righe, trasformazioni, standardizzatore, configurazione,
   versione del pacchetto);
4. il checkpoint di identita viene scritto PRIMA del primo passo di ottimizzazione,
   cosi un'interruzione precoce lascia comunque uno stato coerente e riprendibile;
5. nessun warm start silenzioso: se l'identita del checkpoint non coincide con
   quella richiesta l'addestramento si RIFIUTA di partire;
6. stop e scadenza sono controllati fra un batch e l'altro e fra un'epoca e
   l'altra: al momento dello stop il checkpoint viene salvato e la fase resta
   incompleta (la ripresa prosegue dall'epoca salvata).

Il modello salvato resta compatibile con i loader esistenti
(`nsf_training.load_model` / `load_estimator`): il density estimator e l'export
primario, e il `DirectPosterior` viene costruito con `SNPE.build_posterior` senza
mai chiamare `sbi.train`.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np

import feature_contract as fc
import nsf_builder
import nsf_training
import prior_guard
import sbi_env

DEFAULTS = {
    "seed": 202610171, "batch_size": 128, "learning_rate": 5e-4, "max_epochs": 300,
    "patience": 30, "eval_chunk": 512, "grad_clip": 5.0, "threads": 8,
}
CHECKPOINT = "checkpoint.pt"
CHECKPOINT_META = "checkpoint.json"
MIN_ROWS = {"train": 300, "validation": 50, "test": 50}
SCHEMA = "pilota_v42_direct_nsf4_1"


class TrainingError(RuntimeError):
    pass


class StopTraining(TrainingError):
    """Stop richiesto o scadenza: il checkpoint e salvato, la fase resta incompleta."""


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save(torch, path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def sha256_array(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def training_identity(splits, standardizer, prior_sha256, config, features=None,
                      theta_order=None):
    """Identita completa del fit: righe, trasformazioni, configurazione, versioni."""
    features = list(features or fc.FEATURES_4)
    identity = {
        "schema": SCHEMA,
        "features": features,
        "theta_order": list(theta_order or fc.THETA_NAMES),
        "splits": {name: {"rows": int(block["theta"].shape[0]),
                          "row_id_sha256": sha256_array(np.asarray(block["row_id"])),
                          "theta_sha256": sha256_array(block["theta"]),
                          "features_sha256": sha256_array(block["features"])}
                   for name, block in splits.items()},
        "standardizer": {"mean": np.asarray(standardizer["mean"]).tolist(),
                         "std": np.asarray(standardizer["std"]).tolist()},
        "prior_sha256": str(prior_sha256),
        "config": {key: config[key] for key in sorted(config)
                   if key in ("seed", "batch_size", "learning_rate", "max_epochs",
                              "patience")},
        "versions": {"numpy": np.__version__, "python": os.sys.version.split()[0]},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")
                            ).hexdigest()
    identity["digest"] = digest
    return identity


def load_splits(staged):
    splits = {}
    for name in ("train", "validation", "test"):
        path = Path(staged) / (name + ".npz")
        if not path.is_file():
            raise TrainingError("Split di staging assente: " + str(path))
        with np.load(path) as archive:
            splits[name] = {key: np.asarray(archive[key]) for key in archive.files}
        block = splits[name]
        if block["theta"].shape[1] != fc.THETA_DIM:
            raise TrainingError("Dimensione theta inattesa nello split " + name)
        if block["features"].shape[1] != len(fc.FEATURES_4):
            raise TrainingError("Lo staging deve avere " + str(len(fc.FEATURES_4)) +
                                " feature temporali, trovate " +
                                str(block["features"].shape[1]))
        if block["theta"].shape[0] < MIN_ROWS[name]:
            raise TrainingError("Split " + name + " con " + str(block["theta"].shape[0]) +
                                " righe: minimo dichiarato " + str(MIN_ROWS[name]) +
                                " (nessun ripiego)")
    return splits


def build_net(torch, n_features, theta, x):
    """Rete NSF4 reale + controlli di forma su log_prob e sample."""
    plan = nsf_builder.architecture_plan(n_features)
    builder, builder_record = nsf_builder.build_posterior_nn(plan, torch_module=torch)
    net = builder(theta[:min(128, len(theta))], x[:min(128, len(x))])
    log_prob = net.log_prob(theta[:2], context=x[:2])
    if tuple(log_prob.shape) != (2,) or not bool(torch.isfinite(log_prob).all()):
        raise TrainingError("Contratto log_prob della rete violato")
    with torch.no_grad():
        probe = net.sample(2, context=x[:1])
    shape = tuple(probe.shape)
    if shape not in ((1, 2, fc.THETA_DIM), (2, fc.THETA_DIM)):
        raise TrainingError("Contratto sample della rete violato: " + str(shape))
    summary = nsf_builder.summarize_flow(net)
    expected = nsf_builder.assert_flow_contract(summary, n_features, plan)
    del expected
    return net, {"builder": builder_record, "plan": plan,
                 "net": {key: value for key, value in summary.items()
                         if key != "repr_excerpt"},
                 "sample_probe_shape": list(shape)}


def sample_proposal(net, context, n_samples, torch):
    """Proposte grezze dal flusso, normalizzate a (n, 28)."""
    with torch.no_grad():
        raw = net.sample(int(n_samples), context=context)
    array = np.asarray(raw.detach().cpu().numpy(), dtype=float)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.shape != (int(n_samples), fc.THETA_DIM):
        raise TrainingError("Proposte con forma inattesa: " + str(array.shape))
    return array


def mean_nll(net, theta, x, index, torch, chunk):
    """NLL media (pesi uniformi) su un insieme di righe, a blocchi."""
    net.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(index), max(1, int(chunk))):
            rows = index[start:start + max(1, int(chunk))]
            values = net.log_prob(theta[rows], context=x[rows])
            if not bool(torch.isfinite(values).all()):
                raise TrainingError("Log-verosimiglianza non finita sulle righe di "
                                    "valutazione")
            total += float(values.sum())
            count += len(rows)
    return -total / max(1, count)


def rng_state(torch):
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
            "python": random.getstate()}


def restore_rng(state, torch):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def plot_curves(out, history, label):
    """Curva di apprendimento del ciclo esplicito (saltata se manca matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return {"learning_curve_png": None,
                "plot_skipped": type(exc).__name__ + ": " + str(exc)}
    if not history:
        return {"learning_curve_png": None, "plot_skipped": "nessuna epoca registrata"}
    figure, axis = plt.subplots(figsize=(8, 4.5))
    epochs = [row["epoch"] for row in history]
    axis.plot(epochs, [row["train_nll"] for row in history], label="train NLL")
    axis.plot(epochs, [row["validation_nll"] for row in history], label="validation NLL")
    axis.set_xlabel("epoca")
    axis.set_ylabel("NLL media (pesi uniformi)")
    axis.set_title("Curva di apprendimento - " + label)
    axis.legend()
    figure.tight_layout()
    path = Path(out) / "learning_curve.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return {"learning_curve_png": path.name}


def train_fit(staged, out, prior_path, prior_sha256, config=None, should_stop=None,
              deadline=None, progress=None, stop_after_epoch=None):
    """Addestra una NSF4 con ciclo esplicito, checkpoint atomico e ripresa sicura."""
    config = {**DEFAULTS, **(config or {})}
    staged, out = Path(staged).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(staged)
    prior_physical, observed_sha, matched = prior_guard.load_prior(
        prior_path, prior_sha256, require_match=True)
    if not matched:
        raise TrainingError("Hash del prior non corrispondente: nessun addestramento")
    minmax = prior_guard.validate_prior(prior_physical)["minmax"]
    support = prior_guard.check_support(
        prior_physical, np.vstack([block["theta"] for block in splits.values()]))
    _json(out / "prior_report.json", {
        "path": str(Path(prior_path).resolve()), "sha256": observed_sha,
        "staged_support_all_inside": bool(support["all_inside"]),
        "bounds_never_inferred_from_samples": True})
    if not support["all_inside"]:
        raise TrainingError("Righe staged fuori dal supporto del prior: " +
                            str(support["n_outside"]))

    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    if modules["sbi_version"] != "0.22.0":
        raise TrainingError("Adattatore verificato per sbi 0.22.0; trovata " +
                            str(modules["sbi_version"]))
    torch.set_num_threads(int(config["threads"]))
    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    random.seed(int(config["seed"]))

    prepared = nsf_training.prepare_data(splits, names=fc.FEATURES_4)
    standardizer = prepared["standardizer"]
    theta_unit = {name: (block["theta"] - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])
                  for name, block in splits.items()}
    identity = training_identity(splits, standardizer, observed_sha, config)
    _json(out / "transform.json", {
        "feature_order": fc.FEATURES_4,
        "kinds": {name: fc.TRANSFORMS[name]["kind"] for name in fc.FEATURES_4},
        "domain": {name: {"lower": fc.TRANSFORMS[name]["lower"],
                          "upper": fc.TRANSFORMS[name]["upper"]}
                   for name in fc.FEATURES_4},
        **standardizer,
        "theta_unit_cube": {
            "mapping": "(theta - low)/(high - low) con i limiti del prior originale",
            "low": minmax[:, 0].tolist(), "high": minmax[:, 1].tolist()},
        "identity_digest": identity["digest"],
        "objective": "log-verosimiglianza condizionata media, pesi uniformi"})

    theta_t = {name: torch.as_tensor(theta_unit[name], dtype=torch.float32)
               for name in splits}
    x_t = {name: torch.as_tensor(prepared["x"][name], dtype=torch.float32)
           for name in splits}
    for name in splits:
        if not torch.isfinite(theta_t[name]).all() or not torch.isfinite(x_t[name]).all():
            raise TrainingError("Dati non finiti nello split " + name)

    net, net_record = build_net(torch, len(fc.FEATURES_4), theta_t["train"], x_t["train"])
    optimizer = torch.optim.Adam(net.parameters(), lr=float(config["learning_rate"]))
    index = {name: np.arange(len(theta_t[name])) for name in splits}
    checkpoint = out / CHECKPOINT
    history, best_state, best_value = [], None, None
    bad_epochs, start_epoch, resumed = 0, 0, False
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("identity", {}).get("digest") != identity["digest"]:
            raise TrainingError(
                "Il checkpoint esistente appartiene a un'altra identita di fit "
                "(dati, configurazione o prior diversi): nessun warm start, il run "
                "non riprende su questo stato.")
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        best_state = state.get("best_state")
        best_value = state.get("best_value")
        bad_epochs = int(state.get("bad_epochs", 0))
        history = list(state.get("history", []))
        start_epoch = int(state.get("epoch", -1)) + 1
        if state.get("rng"):
            restore_rng(state["rng"], torch)
        resumed = True
        if progress is not None:
            progress("resumed_from_epoch_%05d" % int(state.get("epoch", -1)))
    else:
        # Il checkpoint di identita esiste PRIMA del primo passo di ottimizzazione.
        _atomic_save(torch, checkpoint, {
            "identity": identity, "schema": SCHEMA, "epoch": -1,
            "net": net.state_dict(), "optimizer": optimizer.state_dict(),
            "best_state": None, "best_value": None, "bad_epochs": 0,
            "history": [], "rng": rng_state(torch),
            "objective": "conditional log likelihood, pesi uniformi",
            "created_utc": _utc()})
    _json(out / CHECKPOINT_META, {
        "identity": identity, "resumed": resumed, "start_epoch": start_epoch,
        "best_value": best_value, "bad_epochs": bad_epochs,
        "history_points": len(history), "utc": _utc()})

    def stop_now():
        if should_stop is not None and should_stop():
            return True
        return deadline is not None and time.time() >= float(deadline)

    stopped = False
    for epoch in range(start_epoch, int(config["max_epochs"])):
        if stop_now():
            stopped = True
            break
        if best_value is not None and bad_epochs >= int(config["patience"]):
            break
        net.train()
        order = torch.randperm(len(index["train"])).numpy()
        total, seen = 0.0, 0
        for offset in range(0, len(order), int(config["batch_size"])):
            if stop_now():
                stopped = True
                break
            rows = index["train"][order[offset:offset + int(config["batch_size"])]]
            optimizer.zero_grad()
            values = net.log_prob(theta_t["train"][rows], context=x_t["train"][rows])
            loss = -values.mean()
            if not bool(torch.isfinite(loss)):
                raise TrainingError("Perdita non finita all'epoca " + str(epoch))
            loss.backward()
            if config["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(net.parameters(),
                                              float(config["grad_clip"]))
            optimizer.step()
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
        if stopped:
            # Roll back the incomplete epoch by retaining the last committed
            # checkpoint, including its optimizer and RNG. Resume replays it.
            pass
            break
        validation = mean_nll(net, theta_t["validation"], x_t["validation"],
                              index["validation"], torch, config["eval_chunk"])
        history.append({"epoch": int(epoch), "train_nll": total / max(1, seen),
                        "validation_nll": float(validation)})
        if best_value is None or validation < best_value:
            best_value = float(validation)
            best_state = copy.deepcopy(net.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        _save_checkpoint(torch, checkpoint, identity, net, optimizer, best_state,
                         best_value, bad_epochs, history, epoch, "epoch")
        _json(out / "progress.json", {"epoch": int(epoch),
                                      "best_validation_nll": best_value,
                                      "bad_epochs": bad_epochs,
                                      "epochs_done": len(history),
                                      "identity_digest": identity["digest"]})
        if stop_after_epoch is not None and epoch + 1 >= int(stop_after_epoch):
            stopped = True
            break
        if progress is not None and epoch % 10 == 0:
            progress("epoch_%05d_best_%.4f" % (epoch, best_value))

    if stopped:
        # Lo stop lascia la fase INCOMPLETA: lo stato salvato e coerente (pesi
        # correnti, ottimizzatore, migliori pesi, epoca, generatori) e la ripresa
        # prosegue dall'epoca registrata invece di ricominciare.
        raise StopTraining(
            "Stop richiesto o scadenza durante l'addestramento: checkpoint salvato in " +
            str(checkpoint) + " all'epoca " + str(history[-1]["epoch"] if history
                                                  else "iniziale") +
            "; la fase resta incompleta e riprende dallo stesso stato.")
    if best_state is None:
        raise TrainingError("Nessuna epoca completata: nessun modello salvato")

    net.load_state_dict(best_state)
    net.eval()
    test_nll = mean_nll(net, theta_t["test"], x_t["test"], index["test"], torch,
                        config["eval_chunk"])
    curves = plot_curves(out, history, "fit seed " + str(config["seed"]))
    meta = {
        "name": "nsf4_pilota", "schema_version": SCHEMA,
        "label": ("NSF4 a verosimiglianza condizionata sul pool QC (pesi uniformi)"),
        "features": list(fc.FEATURES_4), "n_features": len(fc.FEATURES_4),
        "theta_order": list(fc.THETA_NAMES),
        "rows": {name: int(block["theta"].shape[0]) for name, block in splits.items()},
        "seed": int(config["seed"]), "standardizer": standardizer,
        "identity": identity, "objective": "conditional log likelihood, pesi uniformi",
        "training": {"optimizer": "Adam",
                     "learning_rate": float(config["learning_rate"]),
                     "batch_size": int(config["batch_size"]),
                     "max_epochs": int(config["max_epochs"]),
                     "patience": int(config["patience"]),
                     "resumed": bool(resumed), "start_epoch": int(start_epoch),
                     "epochs_completed": len(history),
                     "stopped_by": ("stop_requested" if stopped else
                                    "patience" if bad_epochs >= int(config["patience"])
                                    else "max_epochs"),
                     "checkpoint": CHECKPOINT,
                     "checkpoint_contents": ["net", "optimizer", "best_state",
                                             "best_value", "bad_epochs", "history",
                                             "epoch", "rng(torch/numpy/python)",
                                             "identity"],
                     "warm_start_used": False,
                     "sbi_train_called": False},
        "metrics": {"best_validation_nll": best_value,
                    "diagnostic_test_nll": float(test_nll),
                    "training_curve": history,
                    "curve_note": ("NLL media a pesi uniformi: obiettivo diagnostico, "
                                   "non una densita posteriore normalizzata"),
                    **curves},
        "architecture": net_record,
        "exploratory": True, "provenance_verified": False,
    }
    save_model(out, net, prior_physical, modules, meta, torch, minmax)
    _json(out / "training_report.json", meta)
    if progress is not None:
        progress("model_saved")
    return meta


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _save_checkpoint(torch, path, identity, net, optimizer, best_state, best_value,
                     bad_epochs, history, epoch, note):
    _atomic_save(torch, path, {
        "identity": identity, "schema": SCHEMA, "epoch": int(epoch),
        "net": net.state_dict(), "optimizer": optimizer.state_dict(),
        "best_state": best_state, "best_value": best_value,
        "bad_epochs": int(bad_epochs), "history": list(history),
        "rng": rng_state(torch), "note": note, "utc": _utc(),
        "objective": "conditional log likelihood, pesi uniformi"})


def save_model(out, net, prior_physical, modules, meta, torch, minmax):
    """Salva density estimator (export primario) e DirectPosterior (se costruibile)."""
    torch_module = torch
    posterior, posterior_note = None, "non costruito"
    try:
        from sbi.inference import SNPE
        inference = SNPE(prior=nsf_training.unit_prior(torch_module),
                         density_estimator="nsf", show_progress_bars=False)
        posterior = inference.build_posterior(density_estimator=net)
        posterior_note = "costruito con SNPE.build_posterior senza chiamare sbi.train"
    except Exception as exc:
        posterior_note = ("non costruibile in questa revisione: " +
                          type(exc).__name__ + ": " + str(exc) +
                          ". L'export primario resta il density estimator.")
    payload = {
        "posterior": posterior, "density_estimator": net,
        "prior_physical": prior_physical, "prior_unit": nsf_training.unit_prior(
            torch_module),
        **{key: value for key, value in meta.items() if key != "posterior"},
        "posterior_build": posterior_note,
        "unit_cube": {"low": minmax[:, 0].tolist(), "high": minmax[:, 1].tolist()},
    }
    saved = nsf_training.save_model(out, payload, torch_module)
    _json(Path(out) / "model.json", {**saved, "posterior_build": posterior_note})
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Addestramento NSF4 a verosimiglianza condizionata (ciclo esplicito).")
    parser.add_argument("--staged", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    parser.add_argument("--threads", type=int, default=DEFAULTS["threads"])
    parser.add_argument("--eval-chunk", type=int, default=DEFAULTS["eval_chunk"])
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="Selftest interruption at a committed epoch")
    args = parser.parse_args(argv)
    try:
        meta = train_fit(args.staged, args.out, args.prior, args.prior_sha256, {
            "seed": args.seed, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "max_epochs": args.max_epochs,
            "patience": args.patience, "threads": args.threads,
            "eval_chunk": args.eval_chunk}, stop_after_epoch=args.stop_after_epoch)
    except StopTraining as exc:
        (Path(args.out) / "training_stopped.txt").write_text(str(exc) + "\n",
                                                            encoding="utf-8")
        print("stop: " + str(exc))
        return 8
    except Exception:
        (Path(args.out) / "training_error.txt").write_text(traceback.format_exc(),
                                                          encoding="utf-8")
        raise
    print(json.dumps({"model": meta["name"], "rows": meta["rows"],
                      "best_validation_nll": meta["metrics"]["best_validation_nll"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
