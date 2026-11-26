#!/usr/bin/env python3
"""Un task del cohort: una riga (riuso del raw originale oppure simulazione) + MK1.

Punti fermi:

* il riuso e ammesso SOLO per le 320 righe del run B originale e SOLO se il
  controllo di identita passa: i parametri del `params_input.pickle` ricostruiti
  da `fill_params_dict(theta)` devono coincidere con quelli salvati, e i parametri
  restituiti dal simulatore devono coincidere con quelli di ingresso (a meno dei
  semi, che sono impostati esplicitamente);
* nessuna riga viene esclusa per valore di feature: gli esiti definitivi
  (`no_bursts_legitimate`, `insufficient_bursts`, `early_stopped`) e i guasti
  tecnici (`simulation_error`, ...) hanno codici di uscita diversi, e il
  censimento li conta tutti;
* la traccia di rate viene salvata SUBITO dopo il calcolo, prima di qualunque
  verifica sulle feature: anche una riga senza burst resta visibile;
* l'estrazione e quella del backend MK1 condiviso con i dati reali, applicata
  alla vista a 60 canali multiunita.
"""
import argparse
from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np

import analysis_contract
import feature_contract as fc
import json_safe
import observation
import prior_guard

# Esiti DEFINITIVI: si possono riportare (anche le esclusioni legittime).
DEFINITIVE_OUTCOMES = ("analyzed", "no_bursts_legitimate", "insufficient_bursts",
                       "insufficient_statistic", "excluded_feature_domain",
                       "early_stopped")
# Guasti TECNICI: richiedono una revisione esplicita e bloccano il fitting.
TECHNICAL_FAILURES = ("simulation_error", "simulator_empty_return", "duration_mismatch",
                      "duration_contract_mismatch", "missing_features",
                      "reuse_mismatch", "observation_error",
                      "timeout_review_required", "crash_review_required")
# Stati NON terminali: riprendibili senza revisione.
RESUMABLE_STATES = ("prepared", "starting", "simulating", "extracting",
                    "analysis_pending", "reused")
TERMINAL_STATES = DEFINITIVE_OUTCOMES + TECHNICAL_FAILURES
EXIT_DEFINITIVE = 0
EXIT_TECHNICAL = 3
EXIT_CRASH = 2


def exit_code_for_state(state):
    if state in DEFINITIVE_OUTCOMES:
        return EXIT_DEFINITIVE
    if state in TECHNICAL_FAILURES:
        return EXIT_TECHNICAL
    return EXIT_CRASH


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    json_safe.write_json(path, payload)


def update_status(folder, **fields):
    path = Path(folder) / "status.json"
    payload = {}
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            payload = {}
    payload.update(fields)
    write_json(path, payload)
    return payload


def read_identity(folder):
    path = Path(folder) / "identity.json"
    if not path.is_file():
        raise ValueError("identity.json assente nel task: " + str(folder))
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("row_id", "theta", "random_seed", "mode"):
        if key not in payload:
            raise ValueError("identity.json senza la chiave " + key)
    if len(payload["theta"]) != fc.THETA_DIM:
        raise ValueError("theta non ha 28 valori in identity.json")
    if payload["mode"] not in ("new", "reuse"):
        raise ValueError("modalita di task non riconosciuta: " + str(payload["mode"]))
    return payload


def build_params(identity, params_sim, prior, data_utils):
    """`fill_params_dict` dalla theta fisica, con i semi della riga imposti."""
    import pandas as pd
    frame = pd.DataFrame([dict(zip(fc.THETA_NAMES, identity["theta"]))],
                         columns=fc.THETA_NAMES)
    params_run = data_utils.fill_params_dict(params_sim, frame, prior.as_dict, 1)
    if isinstance(params_run, list):
        if len(params_run) != 1:
            raise ValueError("fill_params_dict ha restituito piu di una riga")
        params_run = params_run[0]
    if not isinstance(params_run, dict) or "params_settings" not in params_run:
        raise ValueError("fill_params_dict non ha restituito un dizionario atteso")
    params_run["params_settings"]["random_seed"] = int(identity["random_seed"])
    if np.isfinite(float(identity.get("batch_seed", np.nan))):
        params_run["params_settings"]["batch_seed"] = int(identity["batch_seed"])
    return params_run


def identity_report(expected_params, saved_params, raw_params):
    """Controllo di identita del riuso: fisica e semi della riga."""
    expected_seeds = observation.seeds_from_params(expected_params)
    saved_seeds = observation.seeds_from_params(saved_params)
    raw_seeds = observation.seeds_from_params(raw_params)
    problems = []
    if saved_seeds != expected_seeds:
        problems.append({"check": "params_input_seeds", "expected": expected_seeds,
                         "observed": saved_seeds})
    expected_raw_seeds = dict(expected_seeds)
    if raw_seeds["early_stopped"]:
        # Transizione documentata in runners.check_early_stop: durata finale
        # uguale a t_early_stop, ma theta e semi devono rimanere gli stessi.
        stop_time = (expected_params.get("params_analysis") or {}).get("t_early_stop")
        if stop_time is None or float(stop_time) <= 0:
            problems.append({"check": "early_stop_contract",
                             "reason": "early stop non configurato nell'ingresso"})
        else:
            expected_raw_seeds.update(sim_time=stop_time, early_stopped=True)
    if raw_seeds != expected_raw_seeds:
        problems.append({"check": "raw_seeds", "expected": expected_raw_seeds,
                         "observed": raw_seeds})
    physics = observation.compare_physics(
        observation.identity_signature(expected_params),
        observation.identity_signature(saved_params))
    if physics:
        problems.append({"check": "params_input_physics",
                         "differences": physics[:10],
                         "n_differences": len(physics)})
    expected_runtime, derived = observation.simulator_signature(saved_params)
    raw_physics = observation.compare_physics(expected_runtime,
                                              observation.identity_signature(raw_params))
    if raw_physics:
        problems.append({"check": "raw_physics", "differences": raw_physics[:10],
                         "n_differences": len(raw_physics)})
    signature = observation.identity_signature(expected_params)
    missing = observation.missing_prior_fields(signature)
    if missing:
        problems.append({"check": "prior_fields_missing", "missing": missing,
                         "note": ("i 28 parametri del prior devono essere tutti "
                                  "rappresentati nella firma fisica")})
    return {"ok": not problems, "problems": problems,
            "expected_seeds": expected_seeds, "saved_seeds": saved_seeds,
            "raw_seeds": raw_seeds,
            "expected_raw_seeds": expected_raw_seeds,
            "derived_runtime_fields": derived,
            "runtime_physics_fields_compared": len(expected_runtime),
            "physics_fields_compared": len(signature),
            "prior_fields_required": fc.THETA_DIM,
            "prior_fields_missing": missing,
            "quantities_normalised_to_si": True}


def store_trace(folder, trace):
    """Salva la traccia di rate appena calcolata, prima di qualunque giudizio."""
    record = {}
    try:
        t = np.asarray(trace["t"], dtype=float)
        y = np.asarray(trace["rate"], dtype=float)
        if t.shape != y.shape or t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() \
                or not np.isfinite(y).all():
            raise ValueError("traccia di rate non valida")
        if not np.allclose(np.diff(t), np.diff(t)[0], rtol=0, atol=1e-12):
            raise ValueError("traccia di rate su griglia non regolare")
        np.savez_compressed(Path(folder) / "rate_trace.npz", t=t, rate=y,
                            burst_times=np.asarray(trace["burst_times"], dtype=float),
                            burst_heights=np.asarray(trace["burst_heights"], dtype=float))
        record["trace_saved"] = True
        record["trace_samples"] = int(len(t))
    except Exception as exc:
        record["trace_saved"] = False
        record["trace_error"] = type(exc).__name__ + ": " + str(exc)
    return record


def run_task(folder, options, params_pickle, prior_pickle, prior_sha256, mode, raw_path,
             cache_dir, keep_raw=True):
    """Corpo del task: preparazione, simulazione o riuso, estrazione MK1."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    identity = read_identity(folder)
    if str(identity["mode"]) != str(mode):
        raise ValueError("Modalita del task diversa da identity.json")
    update_status(folder, state="starting", row_id=int(identity["row_id"]),
                  mode=str(mode), started_utc=utc(), worker_pid=os.getpid())
    with (folder / "worker.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                return _run(folder, identity, options, params_pickle, prior_pickle,
                            prior_sha256, mode, raw_path, cache_dir, keep_raw, started)
            except Exception:
                update_status(folder, state="simulation_error",
                              reason=traceback.format_exc(),
                              wall_seconds=time.monotonic() - started,
                              finished_utc=utc())
                traceback.print_exc()
                return "simulation_error"


def _run(folder, identity, options, params_pickle, prior_pickle, prior_sha256, mode,
         raw_path, cache_dir, keep_raw, started):
    import brian2 as b2
    from automind.sim import b2_interface, runners
    from automind.utils import data_utils

    import mk1_backend

    prior, prior_sha, matched = prior_guard.load_prior(prior_pickle, prior_sha256,
                                                       require_match=True)
    if not matched:
        raise ValueError("Hash del prior non corrispondente")
    with Path(params_pickle).open("rb") as handle:
        params_sim = pickle.load(handle)
    expected = build_params(identity, params_sim, prior, data_utils)
    backend = mk1_backend.Backend(options)

    if mode == "reuse":
        source = Path(raw_path)
        if str(source) != str(identity.get("raw_path")):
            raise ValueError("Il raw indicato non e quello registrato in identity.json")
        saved_params_path = Path(identity["params_path"])
        if not saved_params_path.is_file():
            raise ValueError("params_input.pickle del run B assente: " +
                             str(saved_params_path))
        spikes, duration, raw_params, excluded = observation.parse_simulation_raw(source)
        saved = pickle.loads(saved_params_path.read_bytes())
        report = identity_report(expected, saved, raw_params)
        write_json(folder / "identity_report.json", report)
        if not report["ok"]:
            update_status(folder, state="reuse_mismatch",
                          reason="identita del raw riusato non verificata",
                          identity=report, wall_seconds=time.monotonic() - started)
            return "reuse_mismatch"
        update_status(folder, state="reused", raw_source=str(source),
                      raw_origin="run B originale (identita verificata)")
        if excluded:
            update_status(folder, state=excluded,
                          reason="raw originale escluso dalla stessa regola del QC",
                          wall_seconds=time.monotonic() - started,
                          finished_utc=utc())
            return excluded
    elif (folder / "simulation_raw.pickle").is_file():
        # Ripresa SICURA dopo una simulazione riuscita ma un'analisi interrotta:
        # si riusa il raw salvato, senza risimulare.
        source = folder / "simulation_raw.pickle"
        spikes, duration, raw_params, excluded = observation.parse_simulation_raw(source)
        saved_path = folder / "params_input.pickle"
        if not saved_path.is_file():
            raise ValueError("Raw locale senza params_input.pickle: identita non verificabile")
        saved = pickle.loads(saved_path.read_bytes())
        report = identity_report(expected, saved, raw_params)
        write_json(folder / "identity_report.json", report)
        if not report["ok"]:
            update_status(folder, state="reuse_mismatch", identity=report,
                          reason="identita del raw locale non verificata",
                          wall_seconds=time.monotonic() - started)
            return "reuse_mismatch"
        update_status(folder, state="analysis_pending", raw_source=str(source),
                      raw_origin="raw locale salvato da una simulazione precedente",
                      note=("analisi ripresa dal raw esistente: nessuna "
                            "risimulazione"))
        if excluded:
            update_status(folder, state=excluded,
                          reason="raw locale escluso dalla stessa regola del QC",
                          wall_seconds=time.monotonic() - started, finished_utc=utc())
            return excluded
    else:
        with (folder / "params_input.pickle").open("wb") as handle:
            pickle.dump(expected, handle, protocol=pickle.HIGHEST_PROTOCOL)
        cache = Path(cache_dir) if cache_dir else (folder / "cython_cache")
        cache.mkdir(parents=True, exist_ok=True)
        b2.start_scope()
        b2_interface.set_b2_cache(str(cache), True)
        update_status(folder, state="simulating")
        # Il simulatore modifica il dizionario ricevuto: l'ingresso di riferimento
        # deve rimanere indipendente, altrimenti il confronto e tautologico.
        result = runners.run_simulator(deepcopy(expected))
        if keep_raw:
            with (folder / "simulation_raw.pickle.tmp").open("wb") as handle:
                pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(folder/"simulation_raw.pickle.tmp",folder/"simulation_raw.pickle")
        if not isinstance(result, (tuple, list)) or len(result) != 3:
            raise ValueError("Formato restituito da run_simulator inatteso")
        params_out, spikes, _ = result
        # L'early stopping e un esito biologico/QC e puo accorciare la simulazione:
        # va verificato PRIMA del confronto di durata (una terminazione anticipata
        # non e un guasto tecnico di durata).
        if bool((params_out.get("params_analysis") or {}).get("early_stopped", False)):
            update_status(folder, state="early_stopped",
                          reason=("simulazione terminata presto (QC biologico): "
                                  "controllata prima del confronto di durata"),
                          wall_seconds=time.monotonic() - started, finished_utc=utc())
            return "early_stopped"
        duration = float(params_out["params_settings"]["sim_time"])
        if not np.isclose(duration, observation.BENCHMARK_DURATION_S, rtol=0,
                          atol=observation.DURATION_ATOL):
            update_status(folder, state="duration_mismatch",
                          reason="Durata diversa dai 200.1 s del benchmark",
                          wall_seconds=time.monotonic() - started)
            return "duration_mismatch"
        if not spikes:
            update_status(folder, state="simulator_empty_return",
                          reason=("Nessuna popolazione restituita: consultare worker.log; "
                                  "NON e assenza biologica di burst."),
                          wall_seconds=time.monotonic() - started)
            return "simulator_empty_return"
        report = identity_report(expected, expected, params_out)
        write_json(folder / "identity_report.json", report)
        if not report["ok"]:
            update_status(folder, state="reuse_mismatch",
                          reason="parametri restituiti dal simulatore diversi da quelli di ingresso",
                          identity=report, wall_seconds=time.monotonic() - started)
            return "reuse_mismatch"
        try:
            t_end, t_end_record = analysis_contract.resolve_t_end(
                spikes, duration_s=duration)
        except analysis_contract.AnalysisContractError as exc:
            update_status(folder, state="duration_contract_mismatch", reason=str(exc),
                          wall_seconds=time.monotonic() - started)
            return "duration_contract_mismatch"
        spikes = {key: value for key, value in spikes.items() if key != "t_end"}
        spikes["t_end"] = t_end

    try:
        channels, group_info = observation.group_to_channels(spikes)
    except Exception as exc:
        update_status(folder, state="observation_error",
                      reason=type(exc).__name__ + ": " + str(exc),
                      wall_seconds=time.monotonic() - started)
        return "observation_error"
    update_status(folder, state="extracting", channels=group_info["channels"])
    started_analysis = time.monotonic()
    record, trace = backend.extract(channels, observation.SIM_SPIKE_FS,
                                    observation.BENCHMARK_DURATION_S)
    wall_analysis = time.monotonic() - started_analysis

    trace_record = store_trace(folder, trace)
    state = record["state"]
    if state == "measured":
        state = "analyzed"
    elif state not in DEFINITIVE_OUTCOMES:
        # Uno stato non previsto dall'estrattore e un guasto tecnico: non viene
        # mai mascherato da esclusione legittima.
        state = "missing_features"
    analysis = {
        "row_id": int(identity["row_id"]), "mode": str(mode),
        "state": state, "outcome": record["outcome"],
        "features": record["features"], "feature_order": record["feature_order"],
        "rate": {key: value for key, value in record["rate"].items()},
        "burst": record["burst"], "detection": record["detection"],
        "anchor_rejections": record["anchor_rejections"],
        "observation": group_info, "backend": record["provenance"],
        "trace_saved": bool(trace_record.get("trace_saved")),
        "analysis_wall_seconds": wall_analysis,
        "wall_seconds": time.monotonic() - started, "finished_utc": utc(),
    }
    if mode == "reuse":
        analysis["raw_source"] = str(raw_path)
    write_json(folder / "analysis.json", analysis)
    update_status(folder, state=state, features=record["features"],
                  anchored_bursts=record["burst"]["anchored"],
                  trace_saved=analysis["trace_saved"],
                  analysis_wall_seconds=wall_analysis,
                  wall_seconds=analysis["wall_seconds"], finished_utc=utc())
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description="Un task del cohort pilota.")
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--options", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--mode", required=True, choices=("new", "reuse"))
    parser.add_argument("--raw", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--drop-raw", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "reuse" and not args.raw:
        parser.error("--raw e obbligatorio con --mode reuse")
    state = run_task(args.folder, args.options, args.params, args.prior,
                     args.prior_sha256, args.mode, args.raw, args.cache,
                     keep_raw=not args.drop_raw)
    print("state=" + str(state))
    return exit_code_for_state(state)


if __name__ == "__main__":
    raise SystemExit(main())
