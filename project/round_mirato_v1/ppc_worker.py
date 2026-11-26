#!/usr/bin/env python3
"""Un task del PPC: una simulazione (ramo, circuito, seme) piu la sua analisi.

Punti fermi di questo stadio:

- gli esiti sono divisi in **definitivi** (`analyzed`, `insufficient_bursts`,
  `early_stopped`) e **fallimenti tecnici** (`simulation_error`,
  `simulator_empty_return`, `duration_mismatch`, `duration_contract_mismatch`,
  `missing_features`, `features_out_of_domain`): il codice di uscita del worker e
  diverso, e il PPC non puo dichiarare successo se restano fallimenti tecnici;
- la traccia di rate viene salvata SUBITO dopo l'analisi ufficiale, prima di
  qualunque controllo sulle feature: anche un candidato con troppi pochi burst o
  con feature fuori dominio resta visibile nelle figure, senza gallerie "solo
  sopravvissuti";
- la durata dell'analisi segue il contratto verificato sul sorgente AutoMIND
  (`analysis_contract.resolve_t_end`): la chiave `t_end` non viene scritta a mano
  per una simulazione, ma confrontata con la durata realmente usata dal simulatore;
- `analysis.json` viene scritto per ogni esito in cui l'analisi e stata possibile,
  cosi il report e le metriche contano tutti i candidati.

Modifiche di `nsf_recupero_v1` (documentate in MODIFICHE.md):

- `write_json` passa da `json_safe`: i valori non finiti (es. un attraversamento
  di livello assente in una epoca) diventano `null` con registro esplicito in
  `non_finite_fields`, invece di far fallire la scrittura e trasformare una
  simulazione completa in `simulation_error`;
- la parte successiva alla simulazione e la funzione `analyze_simulation`, usata
  sia da `run` sia dal recupero (`recover_run.py`) sui `simulation_raw.pickle`
  gia conservati: stessa analisi, stesso seme, nessuna nuova simulazione.
"""
import argparse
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
import quality_core
import trace_utils

ANALYSIS_SEED = 2026093003

DEFINITIVE_OUTCOMES = ("analyzed", "insufficient_bursts", "early_stopped")
TECHNICAL_FAILURES = ("simulation_error", "simulator_empty_return", "duration_mismatch",
                      "duration_contract_mismatch", "missing_features",
                      "features_out_of_domain")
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


def target_block(target_dir):
    """Profilo del riferimento per il confronto morfologico."""
    target_dir = Path(target_dir)
    summary = json.loads((target_dir / "quality_summary.json").read_text(encoding="utf-8"))
    with np.load(target_dir / "quality_profiles.npz") as archive:
        profiles = {key: archive[key] for key in archive.files}
    return {"state": summary.get("summary", {}).get("state"),
            "summary": summary.get("summary", {}), "profiles": profiles}


def morphology(computed, label, reference):
    try:
        rates = computed.get("pop_rates")
        bursts = computed.get("summary_burst_stats")
        if not isinstance(rates, dict) or "t_ds" not in rates or not isinstance(bursts, dict):
            return {"state": "missing_rate_or_burst_objects"}
        summary, rows, profiles, epochs, accepted = quality_core.analyze(rates, bursts, label)
    except Exception as exc:
        return {"state": "quality_analysis_failed",
                "error": type(exc).__name__ + ": " + str(exc)}
    block = {"state": summary.get("state"), "summary": summary, "rows": rows,
             "profiles_keys": sorted(profiles)}
    if summary.get("state") != "qc_comparable":
        block["comparison"] = {"state": "candidate_not_qc_comparable"}
    elif not reference or reference.get("state") != "qc_comparable":
        block["comparison"] = {"state": "target_not_qc_comparable"}
    else:
        try:
            candidate = {"state": "qc_comparable", **summary}
            quality_core.compare(candidate, profiles, dict(reference["summary"]),
                                 reference["profiles"])
            block["comparison"] = {
                "state": "compared",
                **{key: candidate.get(key) for key in (
                    "normalized_profile_rmse", "late_area_fraction_difference",
                    "occupancy80_first_second_difference",
                    "time_above50_postpeak_s_difference", "width_50_s_difference")},
                "meaning": ("Differenze descrittive sul profilo normalizzato: non sono "
                            "tolleranze biologiche validate."),
            }
        except Exception as exc:
            block["comparison"] = {"state": "compare_failed",
                                   "error": type(exc).__name__ + ": " + str(exc)}
    return {"state": block["state"], "summary": block["summary"],
            "comparison": block["comparison"], "rows": block["rows"],
            "profiles_keys": block["profiles_keys"],
            "profiles": profiles, "epochs": epochs, "accepted_index": accepted}


def _burst_axes(computed):
    bursts = computed.get("summary_burst_stats") or {}
    peaks = np.asarray(bursts.get("burst_times", []), dtype=float)
    heights = np.asarray(bursts.get("burst_heights", []), dtype=float)
    if heights.shape != peaks.shape:
        heights = np.zeros(0, dtype=float)
    return peaks, heights


def analyze_and_store(folder, computed, target_row, label, t_end_record=None,
                      reference=None, target_dir=None, arm=None):
    """Analizza un risultato gia calcolato, salvando SEMPRE la traccia disponibile.

    Ordine deliberato: prima la traccia di rate (dati disponibili), poi le feature.
    Un candidato con pochi burst o feature fuori dominio conserva quindi la curva e
    resta visibile; l'esito e dichiarato in `analysis.json` e in `status.json`.
    """
    folder = Path(folder)
    record = {"arm": arm or label, "label": label, "state": "analyzed",
              "t_end_contract": t_end_record or {}}
    pop_rates = computed.get("pop_rates")
    peaks, heights = _burst_axes(computed)
    trace_saved = False
    if isinstance(pop_rates, dict) and "t_ds" in pop_rates:
        try:
            rate_t, rate_y = trace_utils.validate_trace(pop_rates["t_ds"],
                                                        pop_rates["avgpop_rate"])
            np.savez_compressed(folder / "rate_trace.npz", t=rate_t, rate=rate_y,
                                burst_times=peaks, burst_heights=heights)
            trace_saved = True
            record["trace_saved"] = True
            record["trace_samples"] = int(len(rate_t))
        except Exception as exc:
            record["trace_saved"] = False
            record["trace_error"] = type(exc).__name__ + ": " + str(exc)
    else:
        record["trace_saved"] = False
        record["trace_error"] = "pop_rates assente nel risultato dell'analisi ufficiale"
    record["burst_count"] = int(len(peaks))

    frame = computed.get("summary_bursts")
    if frame is None or len(frame) != 1:
        record["state"] = "insufficient_bursts"
        record["reason"] = ("nessuna riga di burst: troppi pochi eventi per le 6 "
                            "feature. La traccia di rate resta salvata e visibile.")
        write_json(folder / "analysis.json", record)
        return "insufficient_bursts", record

    row = frame.iloc[0].to_dict()
    missing = [name for name in fc.FEATURES_6 if name not in row]
    if missing:
        record["state"] = "missing_features"
        record["missing"] = missing
        write_json(folder / "analysis.json", record)
        return "missing_features", record
    values = np.asarray([row[name] for name in fc.FEATURES_6], dtype=float)
    record["features"] = {name: float(value) if np.isfinite(value) else None
                          for name, value in zip(fc.FEATURES_6, values)}
    if not np.isfinite(values).all() or not fc.valid_mask(values[None, :],
                                                          fc.FEATURES_6)[0]:
        record["state"] = "features_out_of_domain"
        record["reason"] = "feature non finite o fuori dominio del contratto"
        write_json(folder / "analysis.json", record)
        return "features_out_of_domain", record

    target_values = np.asarray([target_row[name] for name in fc.FEATURES_6], dtype=float)
    errors = fc.screening_error(values[None, :], fc.FEATURES_6, target_values)[0]
    record["screening_error_per_feature"] = dict(zip(fc.FEATURES_6, errors.tolist()))
    record["worst_screening_error"] = float(errors.max())

    if reference is None and target_dir is not None:
        try:
            reference = target_block(target_dir)
        except Exception as exc:
            reference = None
            record["reference_error"] = type(exc).__name__ + ": " + str(exc)
    quality = morphology(computed, label, reference)
    record["quality"] = {key: value for key, value in quality.items()
                         if key not in ("profiles", "epochs", "accepted_index")}
    if quality.get("profiles"):
        np.savez_compressed(folder / "quality_profiles.npz",
                            **{key: value for key, value in quality["profiles"].items()},
                            epochs=quality.get("epochs"),
                            accepted_index=quality.get("accepted_index"))
        record["quality_profiles_saved"] = True
    else:
        record["quality_profiles_saved"] = False
    record["state"] = "analyzed"
    write_json(folder / "analysis.json", record)
    return "analyzed", record


def analyze_simulation(folder, result, target_dir, arm, circuit, replicate, seed,
                       analysis_seed, second_unit, analysis_utils, started=None):
    """Tutto cio che segue `run_simulator`: controlli di durata, analisi, salvataggio.

    Codice identico al worker originale, solo spostato in una funzione: `run` lo
    chiama subito dopo la simulazione, `recover_run.py` lo chiama sul
    `simulation_raw.pickle` gia conservato. `second_unit` e `brian2.second`
    (passato da chi ha gia importato brian2 nell'ordine richiesto da AutoMIND).
    """
    folder = Path(folder)
    started = time.monotonic() if started is None else started
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError("Formato restituito da run_simulator inatteso")
    params_out, spikes, _ = result
    duration = float(params_out["params_settings"]["sim_time"] / second_unit)
    early = bool(params_out["params_analysis"].get("early_stopped", False))
    update_status(folder, actual_sim_time_s=duration, early_stopped=early,
                  spike_populations=[k for k in spikes if k != "t_end"])
    if not spikes:
        update_status(folder, state="simulator_empty_return",
                      reason=("Nessun dizionario di popolazione: consultare "
                              "worker.log; NON e assenza biologica di burst."),
                      wall_seconds=time.monotonic() - started)
        return "simulator_empty_return"
    if early:
        update_status(folder, state="early_stopped",
                      wall_seconds=time.monotonic() - started)
        return "early_stopped"
    if not np.isclose(duration, 200.1, rtol=0, atol=1e-6):
        update_status(folder, state="duration_mismatch",
                      reason="Durata diversa dai 200.1 s del target",
                      wall_seconds=time.monotonic() - started)
        return "duration_mismatch"
    try:
        t_end, t_end_record = analysis_contract.resolve_t_end(
            spikes, duration_s=duration)
    except analysis_contract.AnalysisContractError as exc:
        update_status(folder, state="duration_contract_mismatch",
                      reason=str(exc), wall_seconds=time.monotonic() - started)
        return "duration_contract_mismatch"

    analysis_options = pickle.loads(
        (Path(target_dir) / "analysis_options.pickle").read_bytes())
    if analysis_options["params_analysis"].get("do_pca") is not False:
        raise ValueError("PPC: opzioni di analisi diverse dal target (do_pca)")
    update_status(folder, state="analysing", t_end_source=t_end_record["source"],
                  t_end_s=t_end)
    working = dict(spikes)
    working["t_end"] = t_end
    np.random.seed(int(analysis_seed))
    computed = analysis_utils.compute_summary_features(working, analysis_options)
    state, record = analyze_and_store(
        folder, computed, target_row=_target_row(target_dir),
        label="%s_c%03d_s%d" % (arm, circuit, replicate),
        t_end_record=t_end_record, target_dir=target_dir, arm=arm)
    record.update({"arm": arm, "circuit": int(circuit),
                   "replicate": int(replicate), "random_seed": int(seed),
                   "actual_sim_time_s": duration, "early_stopped": early,
                   "wall_seconds": time.monotonic() - started,
                   "finished_utc": utc()})
    write_json(folder / "analysis.json", record)
    update_status(folder, state=state, t_end_contract=t_end_record,
                  trace_saved=record.get("trace_saved"),
                  worst_screening_error=record.get("worst_screening_error"),
                  wall_seconds=time.monotonic() - started,
                  finished_utc=utc())
    return state


def run(folder, target_dir, params_pickle, seed, arm, circuit, replicate, cache_dir=None,
        analysis_seed=ANALYSIS_SEED, keep_raw=True):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    update_status(folder, state="starting", arm=arm, circuit=int(circuit),
                  replicate=int(replicate), random_seed=int(seed), started_utc=utc(),
                  worker_pid=os.getpid())
    with (folder / "worker.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                os.chdir(folder)
                import brian2 as b2
                from automind.sim import b2_interface, runners
                from automind.utils import analysis_utils
                cache = Path(cache_dir) if cache_dir else (folder / "cython_cache")
                cache.mkdir(parents=True, exist_ok=True)
                b2.start_scope()
                b2_interface.set_b2_cache(str(cache), True)
                params = pickle.loads((folder / "params_input.pickle").read_bytes())
                update_status(folder, state="simulating")
                result = runners.run_simulator(params)
                if keep_raw:
                    with (folder / "simulation_raw.pickle").open("wb") as handle:
                        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                return analyze_simulation(folder, result, target_dir, arm, circuit,
                                          replicate, seed, analysis_seed,
                                          b2.second, analysis_utils, started)
            except Exception:
                update_status(folder, state="simulation_error",
                              reason=traceback.format_exc(),
                              wall_seconds=time.monotonic() - started,
                              finished_utc=utc())
                traceback.print_exc()
                return "simulation_error"


def _target_row(target_dir):
    payload = json.loads((Path(target_dir) / "target.json").read_text(encoding="utf-8"))
    return payload["target"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Un task PPC: simulazione + analisi.")
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--target-dir", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--circuit", required=True, type=int)
    parser.add_argument("--replicate", required=True, type=int)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--analysis-seed", type=int, default=ANALYSIS_SEED)
    parser.add_argument("--drop-raw", action="store_true",
                        help="non conservare simulation_raw.pickle (spazio)")
    args = parser.parse_args(argv)
    state = run(args.folder, args.target_dir, args.params, args.seed, args.arm,
                args.circuit, args.replicate, args.cache, args.analysis_seed,
                keep_raw=not args.drop_raw)
    print("state=" + str(state))
    return exit_code_for_state(state)


if __name__ == "__main__":
    raise SystemExit(main())
