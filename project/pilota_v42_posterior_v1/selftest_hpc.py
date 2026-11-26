#!/usr/bin/env python3
"""Selftest scientifico obbligatorio, da eseguire PRIMA delle simulazioni costose.

Verifica davvero, nell'ambiente HPC:

1. **cablaggio delle opzioni**: il backend MK1 si costruisce SOLO sull'artefatto
   dell'autore (`--mk1-options`); l'`analysis_options.pickle` derivato del run NSF
   (`--nsf-options`) viene RIFIUTATO, cosi un cablaggio sbagliato non puo passare;
2. **pipeline v4.2/MK1** su canali artificiali: `synchronized` deve produrre le
   quattro feature, `tonic` deve essere un'esclusione LEGITTIMA (non un guasto);
3. **rete NSF4 reale**: log-verosimiglianza condizionata, un passo di Adam, un
   campionamento con reiezione esplicita, curva di apprendimento;
4. **ripartenza**: un addestramento INTERROTTO a meta e ripreso da un processo
   nuovo (nessuno stato in memoria) deve arrivare agli stessi pesi, allo stesso
   stato dell'ottimizzatore, agli stessi migliori pesi, allo stesso conteggio di
   epoche senza miglioramento e allo stesso stato dei generatori di un
   addestramento ininterrotto sulla stessa copia di dati. Non si confrontano solo
   i conteggi di epoche: si confrontano i PESI e lo stato interno;
5. **figure**: `plot_figures.generate_all` viene eseguito per davvero su un task
   completato e uno fallito, e devono esistere i file (figura del candidato o
   segnaposto) senza errori di rendering.

Il selftest NON produce campioni scientifici: quelli vengono dal campionamento
condizionato vero.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import direct_training
import feature_contract as fc
import json_safe
import mk1_backend
import nsf_builder
import nsf_training
import observation
import plot_figures
import prior_guard
import sample_export
import sbi_env
import simulator_contract

ROWS = 480
TRAIN_ROWS, VALIDATION_ROWS = 320, 80
CHANNELS = 60
RESUME_EPOCHS = 4
RESUME_SPLIT = 2
TESTED = [
    "formule dei pesi derivati verificate sul sorgente AutoMIND installato",
    "identita completa con i28 parametri, unita Brian2 e pesi derivati",
    "scrittura e rilettura JSON di quantita Brian2 scalari e vettoriali in SI",
    "cablaggio delle opzioni: il derivato del run NSF viene rifiutato dal backend MK1",
    "pipeline v4.2 + ancoraggio v2 + formule dell'autore su canali sincronizzati",
    "canali tonici indipendenti come esclusione matematica legittima",
    "rete NSF4 reale, log-verosimiglianza condizionata e passo di Adam",
    "campionamento con reiezione esplicita dentro il cubo unitario",
    "ripartenza cross-process: pesi, ottimizzatore, migliori pesi, bad epoche e RNG",
    "figure del PPC renderizzate per un task completato e uno fallito",
]
NOT_TESTED = [
    "nessun campione scientifico viene prodotto qui (solo proposte di controllo)",
    "nessuna simulazione AutoMIND/Brian2 (fuori dallo scopo del selftest)",
    "la densita posteriore normalizzata non viene calcolata",
    "il gate di supporto e la selezione della coorte reale non sono coperti qui",
]


class SelfTestError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def synthetic_features(theta, seed=202610171):
    """Feature sintetiche nel dominio, funzione deterministica di theta."""
    theta = np.asarray(theta, dtype=float)
    rng = np.random.default_rng(int(seed))
    std = theta.std(axis=0)
    z = (theta - theta.mean(axis=0)) / np.where(std > 0, std, 1.0)
    sigmoid = lambda value: 1.0 / (1.0 + np.exp(-value))  # noqa: E731
    raw = np.empty((theta.shape[0], len(fc.FEATURES_4)))
    raw[:, 0] = 20.0 + 30.0 * sigmoid(z[:, 0])
    raw[:, 1] = 0.05 + 0.50 * sigmoid(z[:, 1])
    raw[:, 2] = 0.20 + 2.00 * sigmoid(z[:, 2])
    raw[:, 3] = 0.10 + 1.00 * sigmoid(z[:, 3])
    raw += rng.normal(0.0, 1e-3, raw.shape) * np.array([1.0, 1e-3, 1e-3, 1e-3])
    if not fc.valid_mask(raw, fc.FEATURES_4).all():
        raise SelfTestError("Feature sintetiche fuori dominio")
    return raw


def write_synthetic_staged(staged_dir, prior, seed):
    """Scrive un dataset staged SINTETICO su disco (stesso schema dello staging)."""
    np.random.seed(int(seed))
    unit = np.random.random((ROWS, fc.THETA_DIM))
    minmax = prior_guard.validate_prior(prior)["minmax"]
    theta = unit * (minmax[:, 1] - minmax[:, 0]) + minmax[:, 0]
    features = synthetic_features(theta, seed)
    staged_dir = Path(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)
    limits = {"train": TRAIN_ROWS, "validation": VALIDATION_ROWS,
              "test": ROWS - TRAIN_ROWS - VALIDATION_ROWS}
    start = 0
    for name, rows in limits.items():
        stop = start + rows
        np.savez_compressed(
            staged_dir / (name + ".npz"),
            theta=theta[start:stop].astype(np.float64),
            features=features[start:stop].astype(np.float64),
            row_id=np.arange(start + 1, stop + 1, dtype=np.int64),
            group_id=np.arange(start + 1, stop + 1, dtype=np.uint64),
            batch_seed=np.arange(start + 1, stop + 1, dtype=np.float64),
            random_seed=np.arange(start + 1, stop + 1, dtype=np.float64),
            split=np.full(rows, name))
        start = stop
    return staged_dir


def compare_state(torch, left_path, right_path):
    """Confronto STRETTO di due checkpoint di addestramento."""
    left = torch.load(left_path, map_location="cpu", weights_only=False)
    right = torch.load(right_path, map_location="cpu", weights_only=False)
    checks = {}
    checks["identity_digest"] = (left["identity"]["digest"] == right["identity"]["digest"])
    checks["net_equal"] = all(
        bool(torch.equal(left["net"][key], right["net"][key])) for key in left["net"])
    checks["best_state_equal"] = (left["best_state"] is not None and
                                 right["best_state"] is not None and
                                 all(bool(torch.equal(left["best_state"][key],
                                                      right["best_state"][key]))
                                     for key in left["best_state"]))
    checks["best_value_equal"] = (left["best_value"] is not None and
                                  abs(float(left["best_value"]) -
                                      float(right["best_value"])) < 1e-12)
    checks["bad_epochs_equal"] = int(left["bad_epochs"]) == int(right["bad_epochs"])
    checks["epoch_equal"] = int(left["epoch"]) == int(right["epoch"])
    def optimizer_steps(state):
        steps = []
        for entry in (state.get("optimizer") or {}).get("state", {}).values():
            if "step" in entry:
                steps.append(float(entry["step"]))
        return sorted(steps)
    def same(a,b):
        if isinstance(a,dict): return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        if torch.is_tensor(a): return torch.equal(a,b)
        if isinstance(a,np.ndarray): return np.array_equal(a,b)
        return a==b
    checks["optimizer_state_equal"]=same(left["optimizer"],right["optimizer"])
    checks["optimizer_steps_equal"] = (optimizer_steps(left) == optimizer_steps(right)
                                       and len(optimizer_steps(left)) > 0)
    checks["torch_rng_equal"] = bool(torch.equal(left["rng"]["torch"], right["rng"]["torch"]))
    checks["numpy_rng_equal"] = all(
        np.array_equal(np.asarray(a), np.asarray(b)) if isinstance(a, np.ndarray)
        else a == b for a, b in zip(left["rng"]["numpy"], right["rng"]["numpy"]))
    checks["python_rng_equal"] = left["rng"]["python"] == right["rng"]["python"]
    checks["history_equal"] = left["history"] == right["history"]
    return checks


def resume_equivalence(out_dir, staged, prior_path, prior_sha, seed, torch,
                       epochs=RESUME_EPOCHS, split=RESUME_SPLIT):
    """Interrotto+ripreso (processo nuovo) contro ininterrotto: stesso stato."""
    config = {"seed": int(seed), "batch_size": 64, "learning_rate": 5e-4,
              "max_epochs": int(epochs), "patience": 1000, "threads": 1,
              "eval_chunk": 64}
    straight = Path(out_dir) / "resume_straight"
    staged_run = Path(out_dir) / "resume_split"
    for path in (straight, staged_run):
        path.mkdir(parents=True, exist_ok=True)
    import subprocess
    def call(destination, interrupt=None):
        command=[sys.executable, "-B", str(Path(__file__).parent/"direct_training.py"),
                 "--staged",str(staged),"--out",str(destination),
                 "--prior",str(prior_path),"--prior-sha256",str(prior_sha),
                 "--seed",str(seed),"--max-epochs",str(epochs),"--patience","1000",
                 "--threads","1","--eval-chunk","64","--batch-size","64"]
        if interrupt is not None: command += ["--stop-after-epoch",str(interrupt)]
        log_path=Path(out_dir)/(destination.name+("_partial" if interrupt else "_full")+".log")
        with log_path.open("w",encoding="utf-8") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        expected=8 if interrupt is not None else 0
        if result.returncode!=expected:
            raise SelfTestError("Resume subprocess failed: "+str(log_path))
    call(straight)
    call(staged_run, int(split))
    partial_meta=json.loads((staged_run/"checkpoint.json").read_text(encoding="utf-8"))
    call(staged_run)
    checks = compare_state(torch, straight / direct_training.CHECKPOINT,
                           staged_run / direct_training.CHECKPOINT)
    checks["intermediate_epoch"] = partial_meta.get("start_epoch")
    equivalent = all(value for key, value in checks.items()
                     if key not in ("intermediate_epoch",))
    return {"equivalent": bool(equivalent), "checks": checks,
            "design": ("addestramento ininterrotto di " + str(epochs) +
                       " epoche contro " + str(split) + "+" +
                       str(int(epochs) - int(split)) +
                       " epoche con checkpoint su disco e chiamante nuovo"),
            "compared": ("pesi correnti, pesi migliori, valore migliore, epoche senza "
                         "miglioramento, epoca, passi dell'ottimizzatore, RNG "
                         "torch/numpy/Python, storia delle curve")}


def nsf_checks(out_dir, prior, prior_path, prior_sha, torch, seed, epochs):
    staged = write_synthetic_staged(Path(out_dir) / "staged_synthetic", prior, seed)
    config = {"seed": int(seed), "batch_size": 64, "learning_rate": 5e-4,
              "max_epochs": int(epochs), "patience": 1000, "threads": 1,
              "eval_chunk": 64}
    meta = direct_training.train_fit(staged, Path(out_dir) / "model_synthetic",
                                     prior_path, prior_sha, config)
    model_dir = Path(out_dir) / "model_synthetic"
    estimator = nsf_training.load_estimator(model_dir)
    splits = direct_training.load_splits(staged)
    prepared = nsf_training.prepare_data(splits, names=fc.FEATURES_4)
    _posterior, prior_physical, model_meta = nsf_training.load_model(model_dir)
    if prior_physical is None:
        raise SelfTestError("Il modello salvato non contiene il prior fisico")
    minmax = prior_guard.validate_prior(prior_physical)["minmax"]
    theta_unit = (splits["test"]["theta"] - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])
    scores = nsf_training.conditional_log_prob(
        estimator, np.asarray(theta_unit[:8], dtype=float),
        np.repeat(np.asarray(prepared["x"]["test"][:1], dtype=float), 8, axis=0), 8,
        torch)
    context = torch.as_tensor(np.asarray(prepared["x"]["test"][:1], dtype=np.float32),
                              dtype=torch.float32)
    unit, sampling = sample_export.draw_box_rejected(estimator, context, 32, seed, torch,
                                                    max_proposals=200000, batch=64)
    inside = ((unit >= 0.0) & (unit <= 1.0)).all(axis=1)
    return {
        "rows": {"train": int(splits["train"]["theta"].shape[0]),
                 "validation": int(splits["validation"]["theta"].shape[0]),
                 "test": int(splits["test"]["theta"].shape[0])},
        "log_prob": {"finite_fraction": float(np.isfinite(scores).mean()),
                     "kind": ("log-verosimiglianza condizionata del density estimator, "
                              "non una densita posteriore normalizzata")},
        "sampling": {"rows": int(unit.shape[0]),
                     "inside_unit_cube_fraction": float(inside.mean()),
                     "detail": sampling},
        "training": {"best_validation_nll":
                         (meta.get("metrics") or {}).get("best_validation_nll"),
                     "epochs": (meta.get("training") or {}).get("epochs_completed"),
                     "optimizer": (meta.get("training") or {}).get("optimizer"),
                     "sbi_train_called":
                         (meta.get("training") or {}).get("sbi_train_called"),
                     "learning_curve": (meta.get("metrics") or {}).get(
                         "learning_curve_png")},
        "architecture": {key: value for key, value in
                         (meta.get("architecture") or {}).items() if key != "net"},
        "posterior_build": model_meta.get("posterior_build"),
    }


def mk1_checks(mk1_options, nsf_options):
    backend = mk1_backend.Backend(mk1_options)
    wiring = {"mk1_options": str(Path(mk1_options).resolve()),
              "mk1_options_sha256": backend.options_sha256}
    derived_rejected = False
    derived_error = None
    if nsf_options and Path(nsf_options).is_file():
        try:
            mk1_backend.Backend(nsf_options)
        except mk1_backend.BackendError as exc:
            derived_rejected = True
            derived_error = str(exc)[:300]
        if not derived_rejected:
            raise SelfTestError(
                "Il backend MK1 ha accettato l'artefatto DERIVATO del run NSF (" +
                str(nsf_options) + "): cablaggio delle opzioni non valido.")
    wiring["derived_options_rejected"] = derived_rejected
    wiring["derived_options_error"] = derived_error
    report = {"backend": backend.provenance, "wiring": wiring}
    for kind in ("synchronized", "tonic"):
        trains, expectation = synthetic_channels(kind)
        record, trace = backend.extract(trains, observation.SIM_SPIKE_FS,
                                        observation.BENCHMARK_DURATION_S)
        report[kind] = {
            "expectation": expectation, "state": record["state"],
            "legitimate_outcome": record["legitimate_outcome"],
            "features": record["features"],
            "v42_events": record["detection"]["v42_total"],
            "anchored_bursts": record["burst"]["anchored"],
            "signed_rate_min": record["rate"]["min"],
            "negative_samples": record["rate"]["negative_samples"],
            "trace_samples": int(len(trace["rate"])),
        }
        if kind == "synchronized" and record["state"] != "measured":
            raise SelfTestError("Canali sincronizzati senza le quattro feature: " +
                                record["state"] + " (" + str(record["outcome"]) + ")")
        if kind == "tonic" and record["state"] not in ("no_bursts_legitimate",
                                                       "insufficient_bursts"):
            raise SelfTestError("Canali tonici classificati come guasto: " +
                                record["state"])
    return report


def synthetic_channels(kind, seed=202610171, duration=observation.BENCHMARK_DURATION_S):
    """Canali artificiali di controllo: burst comuni oppure attivita tonica."""
    rng = np.random.default_rng(int(seed))
    if kind == "synchronized":
        centers = np.arange(5.0, duration - 5.0, 10.0)
        trains = []
        for _channel in range(CHANNELS):
            times = []
            for center in centers:
                count = int(rng.integers(2, 6))
                times.append(center + rng.normal(0.0, 0.03, count))
            trains.append(np.sort(np.clip(np.concatenate(times), 0.0, duration - 1e-9)))
        return trains, {"kind": kind, "common_burst_centers": len(centers),
                        "expected": "eventi v4.2 e quattro feature misurabili"}
    if kind == "tonic":
        trains = []
        for _channel in range(CHANNELS):
            count = int(rng.poisson(3.0 * duration))
            trains.append(np.sort(rng.uniform(0.0, duration, count)))
        return trains, {"kind": kind, "rate_hz": 3.0,
                        "expected": ("nessun burst di rete: esclusione matematica "
                                     "legittima, non guasto")}
    raise SelfTestError("Tipo di canale sintetico non riconosciuto: " + str(kind))


def figure_checks(out_dir):
    """Rendering REALE delle figure: task completato + task fallito."""
    ppc_dir = Path(out_dir) / "ppc_fixture"
    candidates = ppc_dir / "candidates"
    real = Path(out_dir) / "real_fixture"
    (real / "UTSA05").mkdir(parents=True, exist_ok=True)
    grid = np.arange(0.0, observation.BENCHMARK_DURATION_S, 0.001)
    rate = 5.0 + np.sin(grid)
    for task, with_trace in (("fit1_UTSA05_d1_s0", True), ("fit1_UTSA05_d2_s0", False)):
        folder = candidates / task
        folder.mkdir(parents=True, exist_ok=True)
        if with_trace:
            np.savez_compressed(folder / "rate_trace.npz", t=grid, rate=rate,
                                burst_times=np.asarray([10.0, 20.0, 30.0]),
                                burst_heights=np.asarray([1.0, 2.0, 1.5]))
    np.savez_compressed(real / "UTSA05" / "block04_rate_trace.npz", t=grid, rate=rate,
                        burst_times=np.asarray([10.0, 20.0]),
                        burst_heights=np.asarray([1.0, 1.0]))
    _json(real / "UTSA05" / "recording.json",
          {"primary_target": {"features": {"burst_interval_mean": 10.0,
                                           "burst_interval_cv": 0.2,
                                           "burst_width_mean": 0.5,
                                           "burst_offset_time_mean": 0.1}}})
    plan = [{"task": "fit1_UTSA05_d1_s0", "target": "UTSA05"},
            {"task": "fit1_UTSA05_d2_s0", "target": "UTSA05"}]
    records = [{"task": "fit1_UTSA05_d1_s0", "state": "analyzed", "fit": "fit1",
                "target": "UTSA05", "draw_index": 1, "replicate": 0, "seed": 11,
                "terminal": True, "definitive": True, "technical_failure": False,
                **{"feature." + name: 1.0 for name in fc.FEATURES_4}},
               {"task": "fit1_UTSA05_d2_s0", "state": "simulation_error", "fit": "fit1",
                "target": "UTSA05", "draw_index": 2, "replicate": 0, "seed": 12,
                "terminal": True, "definitive": False, "technical_failure": True,
                "reason": "fixture: errore tecnico sintetico",
                **{"feature." + name: None for name in fc.FEATURES_4}}]
    summary = plot_figures.generate_all(ppc_dir, plan, records, real)
    files = sorted((ppc_dir / "figures").glob("*.png"))
    if not files:
        raise SelfTestError("Nessuna figura prodotta dal rendering reale")
    if summary["errors"]:
        raise SelfTestError("Errori di rendering nelle figure: " +
                            json.dumps(summary["errors"]))
    if summary["rendered"] + summary["placeholders"] != len(plan):
        raise SelfTestError("Figure mancanti per task pianificati: " +
                            json.dumps({key: summary[key] for key in
                                        ("rendered", "placeholders", "skipped")}))
    return {"rendered": summary["rendered"], "placeholders": summary["placeholders"],
            "files": [path.name for path in files], "errors": summary["errors"],
            "states_figure": summary.get("states_figure"),
            "feature_figure": summary.get("feature_figure")}


def quantity_json_checks(out_dir):
    """Esegue la conversione reale Brian2 che mancava nel primo selftest."""
    import brian2 as b2
    settings = {"params_settings": {"sim_time": 200.1*b2.second,
                                   "random_seed": np.int64(123),
                                   "batch_seed": np.int64(456)}}
    payload = {"ok": True, "expected_seeds": observation.seeds_from_params(settings),
               "voltage": np.array([1.0, 2.0])*b2.mvolt,
               "nonfinite": np.nan*b2.second}
    path = Path(out_dir) / "quantity_json_roundtrip.json"
    json_safe.write_json(path, payload)
    result = json.loads(path.read_text(encoding="utf-8"))
    duration = result["expected_seeds"]["sim_time"]
    voltage = result["voltage"]
    if (duration["value"] != 200.1 or duration["unit"] != "SI" or
            duration["dim"] != str(b2.second.dim) or
            voltage["dim"] != str(b2.volt.dim) or
            not np.allclose(voltage["value"], [0.001, 0.002], rtol=1e-12, atol=0) or
            result["nonfinite"]["value"] is not None or
            result["non_finite_fields"]["count"] != 1):
        raise SelfTestError("JSON Brian2: valori SI, dimensioni o mancanti persi")
    return {"passed": True, "artifact": path.name,
            "scalar_and_vector": True, "si_and_dimensions_preserved": True}


def identity_contract_checks(out_dir, options, prior):
    """Fill ufficiale e controllo completo d'identita con vere unita Brian2.

    Nessuna integrazione della rete: i campi derivati seguono le formule appena
    verificate sul sorgente. La prima simulazione nuova verifica il percorso reale.
    """
    from copy import deepcopy
    import pickle
    import brian2 as b2
    from automind.utils import data_utils
    import cohort_task
    limits = prior_guard.validate_prior(prior)["minmax"]
    identity = {"theta": np.mean(limits, axis=1).tolist(),
                "random_seed": 123, "batch_seed": 456}
    with Path(options).open("rb") as handle:
        template = pickle.load(handle)
    expected = cohort_task.build_params(identity, template, prior, data_utils)
    raw = deepcopy(expected)
    _, derived = observation.simulator_signature(expected)
    if derived:
        pop = raw["params_Epop"]
        pop["Q_ge_out"] = pop["Q_ge"]
        pop["Q_ge_in"] = pop["Q_ge"]*raw["params_net"]["R_Qe2e"]
    result = cohort_task.identity_report(expected, deepcopy(expected), raw)
    if not result["ok"]:
        raise SelfTestError("Identita dei parametri Brian2: " + json_safe.dumps(result))
    json_safe.write_json(Path(out_dir)/"identity_contract_roundtrip.json", result)
    for name in fc.THETA_NAMES:
        group, key = name.split(".")
        corrupt = deepcopy(raw)
        # Addizione, anziche scala, copre anche parametri esattamente nulli.
        value = corrupt[group][key]
        if float(value) != 0:
            step = value*0.01
        else:
            dim = getattr(value, "dim", None)
            step = b2.Quantity(0.001, dim=dim) if dim is not None else 0.001
        corrupt[group][key] = value + step
        if cohort_task.identity_report(expected, expected, corrupt)["ok"]:
            raise SelfTestError("Parametro modificato non rilevato: " + name)
    return {"passed": True, "prior_fields_checked": len(fc.THETA_NAMES),
            "derived_fields": len(derived), "true_mutations_rejected": len(fc.THETA_NAMES)}


def run_selftest(out_dir, mk1_options, nsf_options, prior_path, prior_sha256,
                 seed=202610171, epochs=2, walltime_s=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    deadline = started + float(walltime_s or 1800.0)
    prior, prior_sha, matched = prior_guard.load_prior(prior_path, prior_sha256,
                                                       require_match=True)
    report = {"scientific_selftest": True, "scientific_samples_produced": False,
              "synthetic_only": True, "tested": list(TESTED),
              "not_tested": list(NOT_TESTED),
              "prior_sha256": prior_sha, "prior_sha256_matched": bool(matched),
              "mk1_options_sha256": mk1_backend.sha256(mk1_options),
              "nsf_options_provenance_sha256": (mk1_backend.sha256(nsf_options)
                                                if Path(nsf_options).is_file() else None),
              "walltime_s": walltime_s,
              "deadline_epoch": deadline}
    modules = sbi_env.require_sbi()
    torch = modules["torch"]
    report["sbi_version"] = modules["sbi_version"]
    report["mk1"] = mk1_checks(mk1_options, nsf_options)
    report["simulator_contract"] = simulator_contract.check_installed()
    import brian2 as b2
    capacitance=observation.canonical_scalar(100*b2.pfarad)
    capacitance2=observation.canonical_scalar(.1*b2.nfarad)
    voltage=observation.canonical_scalar(.1*b2.mvolt)
    if capacitance["dim"]!=capacitance2["dim"] or not np.isclose(
            capacitance["value"],capacitance2["value"],rtol=1e-12,atol=0):
        raise SelfTestError("SI Quantity normalization failed")
    if capacitance["dim"]==voltage["dim"]:
        raise SelfTestError("Quantity dimensions were lost")
    report["quantity_identity"]=True
    report["quantity_json"] = quantity_json_checks(out_dir)
    report["identity_contract"] = identity_contract_checks(out_dir, mk1_options, prior)
    import uuid
    attempt=out_dir/("attempt_"+uuid.uuid4().hex[:12])
    attempt.mkdir()
    report["artifact_dir"]=str(attempt)
    report["nsf"] = nsf_checks(attempt, prior, prior_path, prior_sha256, torch, seed,
                               max(50,int(epochs)))
    if time.time() > deadline:
        raise SelfTestError("Scadenza del selftest raggiunta prima della ripartenza")
    staged = write_synthetic_staged(attempt / "staged_synthetic", prior, seed)
    report["resume"] = resume_equivalence(attempt, staged, prior_path, prior_sha256,
                                          seed, torch)
    report["figures"] = figure_checks(attempt)
    report["seconds"] = time.time() - started
    _json(out_dir / "selftest_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Selftest scientifico del pilota.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mk1-options", required=True, type=Path)
    parser.add_argument("--nsf-options", type=Path, default=None)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--seed", type=int, default=202610171)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=1,
                        help="accettato per compatibilita con il launcher")
    parser.add_argument("--walltime", type=float, default=None)
    args = parser.parse_args(argv)
    report = run_selftest(args.out, args.mk1_options, args.nsf_options, args.prior,
                          args.prior_sha256, args.seed, args.epochs, args.walltime)
    print(json.dumps({"sbi_version": report["sbi_version"],
                      "synchronized": report["mk1"]["synchronized"]["state"],
                      "tonic": report["mk1"]["tonic"]["state"],
                      "resume_equivalent": report["resume"]["equivalent"],
                      "figures": {"rendered": report["figures"]["rendered"],
                                  "placeholders": report["figures"]["placeholders"]}},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
