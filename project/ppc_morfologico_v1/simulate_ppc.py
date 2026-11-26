#!/usr/bin/env python3
"""Ricontrollo predittivo (PPC) esplorativo, stadio separato e opzionale.

Correzioni rispetto alla prima stesura:
- il modello si legge dalla sua directory (`--model-dir`), non dalla cartella dei
  campioni: il prior viene dal `posterior.pickle` del modello;
- `data_utils.fill_params_dict` viene chiamato con il ritorno a dizionario singolo
  (niente `return_n_dicts`), con controllo esplicito di forma;
- il seme della simulazione e scritto in `params_settings.random_seed` (la chiave
  reale dello schema AutoMIND), non `seed`;
- durata esplicita: si richiede `params_settings.sim_time == 200.1 s` e si passa
  `t_end = 200.1` all'analisi;
- la configurazione di analisi e quella salvata dal target (`analysis_options.pickle`):
  nessun `analysis_window` sovrascritto a mano;
- diagnosi morfologiche complete con le copie congelate di `quality_core`/
  `legacy_core` contro il profilo del riferimento;
- guardia SLURM, trap di finalizzazione, stato per candidato e riporto di OGNI
  fallimento; modalita `--preflight` che non simula nulla.

Se l'ambiente AutoMIND non e disponibile lo stadio resta PENDING: nessun
risultato scientifico viene inventato.
"""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

import feature_contract as fc

REQUIRED_TARGET_FILES = ("target.json", "analysis_options.pickle", "pop_rates.pickle",
                         "burst_stats.pickle", "quality_profiles.npz", "quality_summary.json")


class PpcUnavailable(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def _json(path, payload):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def require_automind():
    try:
        import brian2 as b2
        from automind.sim import b2_interface, runners
        from automind.utils import analysis_utils, data_utils
    except ImportError as exc:
        raise PpcUnavailable(
            "AutoMIND non importabile: " + str(exc) +
            ". Lo stadio PPC resta PENDING finche non gira nell'ambiente HPC.") from exc
    return {"b2": b2, "b2_interface": b2_interface, "runners": runners,
            "analysis_utils": analysis_utils, "data_utils": data_utils}


def preflight(samples_csv, model_dir, target_dir, params_pickle, require_slurm=True):
    """Verifica TUTTI i prerequisiti senza simulare."""
    checks, missing = {}, []
    samples_csv, model_dir = Path(samples_csv), Path(model_dir)
    target_dir, params_pickle = Path(target_dir), Path(params_pickle)
    checks["samples_csv"] = samples_csv.is_file()
    checks["model_dir"] = model_dir.is_dir()
    checks["model_posterior_pickle"] = (model_dir / "posterior.pickle").is_file()
    checks["model_density_estimator"] = (model_dir / "density_estimator.pickle").is_file()
    checks["params_pickle"] = params_pickle.is_file()
    for name in REQUIRED_TARGET_FILES:
        checks["target_" + name] = (target_dir / name).is_file()
    checks["slurm_job"] = bool(os.environ.get("SLURM_JOB_ID")) or not require_slurm
    for key, value in checks.items():
        if not value:
            missing.append(key)
    if samples_csv.is_file():
        frame = pd.read_csv(samples_csv, nrows=5)
        missing_columns = [name for name in fc.THETA_NAMES if name not in frame.columns]
        checks["samples_csv_columns_ok"] = not missing_columns
        if missing_columns:
            missing.append("samples_csv_columns:" + ",".join(missing_columns))
    if missing:
        raise PpcUnavailable("Prerequisiti PPC mancanti: " + ", ".join(missing))
    try:
        require_automind()
        checks["automind_import"] = True
    except PpcUnavailable as exc:
        checks["automind_import"] = False
        if require_slurm:
            raise
        checks["automind_import_note"] = str(exc)
    return {"checks": checks, "ok": True, "simulated": False}


def simulate_one(task):
    """Worker isolato: un candidato, un seme, esito salvato su disco."""
    candidate_id, folder_text = task
    folder = Path(folder_text).resolve()
    status_path = folder / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(state="running", started_utc=utc(), worker_pid=os.getpid())
    _json(status_path, status)
    started = time.monotonic()
    with (folder / "simulator.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                os.chdir(folder)
                import brian2 as b2
                from automind.sim import b2_interface, runners
                b2_interface.set_b2_cache(str(folder / "cython_cache"), True)
                params = pickle.loads((folder / "params_input.pickle").read_bytes())
                result = runners.run_simulator(params)
                with (folder / "simulation_raw.pickle").open("wb") as handle:
                    pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if not isinstance(result, (tuple, list)) or len(result) != 3:
                    raise ValueError("Formato restituito da run_simulator inatteso")
                out_params, spikes, _ = result
                duration = float(out_params["params_settings"]["sim_time"] / b2.second)
                status["actual_sim_time_s"] = duration
                status["early_stopped"] = bool(
                    out_params["params_analysis"].get("early_stopped", False))
                if not spikes:
                    status["state"] = "simulator_empty_return"
                    status["reason"] = ("Nessun dizionario di popolazione: consultare "
                                        "simulator.log; non e assenza biologica di burst.")
                elif not np.isclose(duration, 200.1, rtol=0, atol=1e-6):
                    status["state"] = "duration_mismatch"
                    status["reason"] = ("Durata " + str(duration) + " s diversa dai 200.1 s "
                                        "del target: analisi non comparabile.")
                else:
                    status["state"] = "simulated"
            except Exception:
                status.update(state="simulation_error", reason=traceback.format_exc())
                traceback.print_exc()
            finally:
                status.update(finished_utc=utc(), wall_seconds=time.monotonic() - started)
                _json(status_path, status)
    return candidate_id, status["state"]


def analyze_candidate(folder, options, target_row, modules, target_block=None):
    """Analizza un candidato con la STESSA configurazione del target e t_end esplicito."""
    raw_path = folder / "simulation_raw.pickle"
    record = {"candidate_id": folder.name}
    if not raw_path.is_file():
        record["state"] = "no_raw_output"
        return record
    result = pickle.loads(raw_path.read_bytes())
    if not isinstance(result, (tuple, list)) or len(result) != 3 or not result[1]:
        record["state"] = "no_population_data"
        return record
    params_out, spikes, _ = result
    duration = float(params_out["params_settings"]["sim_time"] / modules["b2"].second)
    record["actual_sim_time_s"] = duration
    record["early_stopped"] = bool(params_out["params_analysis"].get("early_stopped", False))
    if record["early_stopped"]:
        record["state"] = "early_stopped"
        return record
    if not np.isclose(duration, 200.1, rtol=0, atol=1e-6):
        record["state"] = "duration_mismatch"
        return record
    working = dict(spikes)
    working["t_end"] = 200.1  # durata esplicita, identica al ricalcolo del target
    np.random.seed(20241121)  # same analysis seed as target_recompute
    computed = modules["analysis_utils"].compute_summary_features(working, options)
    rates = computed.get('pop_rates', {})
    if 't_ds' in rates and 'avgpop_rate' in rates:
        np.savez_compressed(folder / 'rate_trace.npz', t=rates['t_ds'], rate=rates['avgpop_rate'])
    frame = computed.get("summary_bursts")
    if frame is None or len(frame) != 1:
        record["state"] = "insufficient_bursts"
        return record
    row = frame.iloc[0].to_dict()
    missing = [name for name in fc.FEATURES_6 if name not in row]
    if missing:
        record["state"] = "missing_features"
        record["missing"] = missing
        return record
    values = np.asarray([row[name] for name in fc.FEATURES_6], dtype=float)
    record["features"] = dict(zip(fc.FEATURES_6, values.tolist()))
    if not np.isfinite(values).all() or not fc.valid_mask(values[None, :], fc.FEATURES_6)[0]:
        record["state"] = "features_out_of_domain"
        return record
    target = np.asarray([target_row[name] for name in fc.FEATURES_6], dtype=float)
    errors = fc.screening_error(values[None, :], fc.FEATURES_6, target)[0]
    record["screening_error_per_feature"] = dict(zip(fc.FEATURES_6, errors.tolist()))
    record["worst_screening_error"] = float(errors.max())
    record["state"] = "analyzed"
    record["quality"] = morphology_diagnostics(computed, folder.name, target_block, folder)
    return record


def morphology_diagnostics(computed, label, target_block=None, folder=None):
    """Diagnosi morfologiche complete con quality_core/legacy_core congelati.

    Il confronto col riferimento avviene qui, dove i profili sono in memoria: nel
    JSON restano solo numeri e chiavi, mai array.
    """
    try:
        import quality_core
    except ImportError as exc:
        return {"state": "quality_core_unavailable", "error": str(exc)}
    rates = computed.get("pop_rates")
    bursts = computed.get("summary_burst_stats")
    if not isinstance(rates, dict) or "t_ds" not in rates or not isinstance(bursts, dict):
        return {"state": "missing_rate_or_burst_objects",
                "has_rates": isinstance(rates, dict),
                "has_bursts": isinstance(bursts, dict)}
    try:
        summary, rows, profiles, _epochs, _accepted = quality_core.analyze(rates, bursts, label)
    except Exception as exc:
        return {"state": "quality_analysis_failed",
                "error": type(exc).__name__ + ": " + str(exc)}
    block = {"state": summary.get("state"), "summary": summary,
             "profiles_keys": sorted(profiles), "rows": rows, "comparison": None}
    if folder is not None and profiles:
        np.savez_compressed(Path(folder) / 'quality_profiles.npz', **profiles)
    if summary.get("state") != "qc_comparable":
        block["comparison"] = {"state": "candidate_not_qc_comparable"}
        return block
    if not target_block or target_block.get("state") != "qc_comparable":
        block["comparison"] = {"state": "target_not_qc_comparable"}
        return block
    try:
        candidate_summary = {"state": "qc_comparable", **summary}
        quality_core.compare(candidate_summary, profiles,
                             dict(target_block["summary"]), target_block["profiles"])
    except Exception as exc:
        block["comparison"] = {"state": "compare_failed",
                               "error": type(exc).__name__ + ": " + str(exc)}
        return block
    keys = ("normalized_profile_rmse", "late_area_fraction_difference",
            "occupancy80_first_second_difference", "time_above50_postpeak_s_difference",
            "width_50_s_difference")
    block["comparison"] = {
        "state": "compared", **{key: candidate_summary.get(key) for key in keys},
        "meaning": ("Differenze descrittive sul profilo normalizzato; non sono tolleranze "
                    "biologiche validate.")}
    return block


def run(samples_csv, model_dir, target_dir, params_pickle, out, n_candidates, seed,
        require_slurm=True):
    report_preflight = preflight(samples_csv, model_dir, target_dir, params_pickle,
                                 require_slurm=require_slurm)
    if require_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise PpcUnavailable("Lo stadio PPC si esegue solo in un job SLURM.")
    modules = require_automind()
    target_dir = Path(target_dir)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "ppc_status.json"
    if status_path.exists():
        raise PpcUnavailable("Stadio PPC gia eseguito in questa directory")
    state = {"state": "started", "started_utc": utc(), "new_simulations": 0,
             "preflight": report_preflight["checks"]}
    _json(status_path, state)
    exit_code = 2
    try:
        frame = pd.read_csv(samples_csv)
        missing = [name for name in fc.THETA_NAMES if name not in frame.columns]
        if missing:
            raise PpcUnavailable("CSV campioni senza i 28 parametri: " + ", ".join(missing))
        if len(frame) < n_candidates:
            raise PpcUnavailable("Campioni insufficienti per il budget richiesto")
        with (Path(model_dir) / "posterior.pickle").open("rb") as handle:
            prior = pickle.load(handle)["prior"]
        params_sim = pickle.loads(Path(params_pickle).read_bytes())
        options = pickle.loads((target_dir / "analysis_options.pickle").read_bytes())
        target_row = json.loads((target_dir / "target.json").read_text())["target"]

        rng = np.random.default_rng(seed)
        seeds = np.sort(rng.choice(2000, size=n_candidates, replace=False)).astype(int).tolist()
        selected = frame.iloc[:n_candidates][fc.THETA_NAMES].astype(float)
        if not np.isfinite(selected.to_numpy()).all():
            raise PpcUnavailable("Campioni non finiti nel CSV")

        tasks = []
        for index, (seed_value, (_, row)) in enumerate(zip(seeds, selected.iterrows()), start=1):
            folder = out / "candidates" / ("%03d" % index)
            folder.mkdir(parents=True, exist_ok=True)
            df_samples = pd.DataFrame([row.to_dict()], columns=fc.THETA_NAMES)
            params_run = modules["data_utils"].fill_params_dict(
                deepcopy(params_sim), df_samples, prior.as_dict, 1)
            if isinstance(params_run, list):  # schema difensivo, documentato
                params_run = params_run[0]
            if not isinstance(params_run, dict) or "params_settings" not in params_run:
                raise PpcUnavailable("fill_params_dict non ha restituito un dizionario atteso")
            params_run["params_settings"]["random_seed"] = int(seed_value)
            params_run["params_settings"]["sim_time"] = 200.1 * modules["b2"].second
            with (folder / "params_input.pickle").open("wb") as handle:
                pickle.dump(params_run, handle, protocol=pickle.HIGHEST_PROTOCOL)
            _json(folder / "status.json", {"candidate_id": index, "state": "prepared",
                                           "seed_random_seed_key": int(seed_value),
                                           "requested_duration_s": 200.1})
            tasks.append((index, str(folder)))

        state.update(state="simulating", candidates=len(tasks), seeds=seeds)
        _json(status_path, state)
        target_quality = json.loads((target_dir / "quality_summary.json").read_text())
        with np.load(target_dir / "quality_profiles.npz") as archive:
            target_block = {"state": target_quality.get("summary", {}).get("state"),
                            "summary": target_quality.get("summary", {}),
                            "profiles": {key: archive[key] for key in archive.files}}

        workers = max(1, min(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")), 8))
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=mp.get_context("spawn")) as pool:
            for _ in pool.map(simulate_one, tasks):
                pass

        records = []
        for index in range(1, n_candidates + 1):
            folder = out / 'candidates' / ('%03d' % index)
            try:
                record = analyze_candidate(folder, deepcopy(options), target_row, modules, target_block)
            except Exception:
                record = {'candidate_id': folder.name, 'state': 'analysis_error',
                          'reason': traceback.format_exc()}
            _json(folder / 'analysis.json', record)
            records.append(record)
        table = pd.DataFrame([{key: value for key, value in record.items()
                               if key in ("candidate_id", "state", "actual_sim_time_s",
                                          "early_stopped", "worst_screening_error")}
                              for record in records])
        table.to_csv(out / "ppc_candidates.csv", index=False)
        (out / "ppc_candidates_full.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        analyzed = [record for record in records if record.get("state") == "analyzed"]
        report = {
            "model_dir": str(Path(model_dir).resolve()),
            "samples_csv": str(Path(samples_csv).resolve()),
            "analysis_options_source": str((target_dir / "analysis_options.pickle").resolve()),
            "analysis_window_overridden": False,
            "explicit_t_end_s": 200.1,
            "n_candidates": n_candidates, "seeds": seeds, "utc": utc(),
            "budget": ("Stesso numero di candidati e stessa regola di semi per entrambe le "
                       "varianti: nessuna selezione dei candidati migliori."),
            "states": {value: sum(1 for record in records if record.get("state") == value)
                       for value in sorted({record.get("state") for record in records})},
            "analyzed": len(analyzed),
            "worst_screening_error_median": (float(np.median(
                [record["worst_screening_error"] for record in analyzed]))
                if analyzed else None),
            "morphology_comparison_states": {
                value: sum(1 for record in records
                           if (record.get("quality", {}).get("comparison") or {}).get("state", "not_compared") == value)
                for value in sorted({(record.get("quality", {}).get("comparison") or {}).get("state", "not_compared")
                                     for record in records})},
            "failures_reported": True,
            "interpretation": ("Controllo predittivo esplorativo su un unico riferimento. "
                               "Diagnostica, non validazione scientifica; un esito negativo "
                               "non dimostra l'impossibilita del modello."),
        }
        _json(out / "ppc_report.json", report)
        state.update(state="completed_for_review", report=report)
        technical_states = {'no_raw_output', 'no_population_data', 'analysis_error', 'missing_features'}
        quality_errors = {'quality_core_unavailable', 'quality_analysis_failed', 'missing_rate_or_burst_objects'}
        has_error = any(r.get('state') in technical_states or r.get('quality', {}).get('state') in quality_errors
                        or (r.get('quality', {}).get('comparison') or {}).get('state') == 'compare_failed'
                        for r in records)
        exit_code = 3 if has_error else 0
        if has_error:
            state['state'] = 'completed_with_technical_errors'
    except Exception as exc:
        state.update(state="failed", exception=str(exc))
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        state.update(finished_utc=utc(), exit_code=exit_code)
        _json(status_path, state)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPC esplorativo (simulazione dei campioni).")
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--target-dir", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026092503)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        # Preflight leggero: eseguibile anche sul nodo di login; l'import di
        # AutoMIND e obbligatorio solo dentro il job di calcolo.
        report = preflight(args.samples, args.model_dir, args.target_dir, args.params,
                           require_slurm=False)
        print(json.dumps(report, indent=2))
        return 0
    return run(args.samples, args.model_dir, args.target_dir, args.params, args.out,
               args.n_candidates, args.seed)


if __name__ == "__main__":
    sys.exit(main())
