#!/usr/bin/env python3
"""Esplorazione della morfologia: test della misura + risimulazione dei vicini.

Domanda: la morfologia del burst del riferimento (picco appuntito, sottopicchi,
variabilita) e irraggiungibile per AutoMIND con questo prior, oppure la
differenza dipende (A) dalla rarita della regione nel training o (B) dalla misura
(64 canali MEA contro migliaia di neuroni)?

Parte 1 (B), nessuna simulazione: le 117 simulazioni del PPC con spike salvati
sono osservate come il riferimento (`misura_mea`) e analizzate con le stesse
opzioni. Si misura quanto ogni feature si sposta verso il riferimento.

Parte 2 (A contro C): le 40 righe di training piu vicine al riferimento sulla
forma (`vicini_training`) sono risimulate con i loro 28 parametri e i loro semi
(`ppc_worker`, stessa catena del PPC). Due controlli:
- riproducibilita: le 6 feature risimulate coincidono con quelle del CSV?
- somiglianza: profilo, sottopicchi, rapporto medio/picco rispetto al riferimento,
  sia con tutti i neuroni sia osservando come MEA.

Scrive solo in `<run>/esplorazione_morfologia_v1`. Exit: 0 ok, 3 parziale, 2 errore.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import time
import traceback

import numpy as np

import fc_names
import feature_contract as fc
import json_safe
import misura_mea as mm

ANALYSIS_SEED = 2026093003
EXIT_OK, EXIT_ERROR, EXIT_PARTIAL = 0, 2, 3
_WORKER = {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print("[%s] %s" % (datetime.now(timezone.utc).strftime("%H:%M:%S"), message), flush=True)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def output_dir(run, name):
    out = Path(run) / name
    if out.exists():
        out = Path(run) / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True)
    return out


def automind():
    """Import nell'ordine richiesto da AutoMIND: brian2, sim, poi utils."""
    import brian2  # noqa: F401
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import analysis_utils, data_utils
    import quality_core
    return {"compute": analysis_utils.compute_summary_features,
            "quality": quality_core.analyze, "data_utils": data_utils}


def load_options(run):
    with (Path(run) / "target" / "analysis_options.pickle").open("rb") as handle:
        options = pickle.load(handle)
    options = deepcopy(options)
    options["params_analysis"]["do_psd"] = True
    options["params_analysis"]["do_pca"] = False
    return options


# --------------------------------------------------------------------------- #
# Parte 1: test della misura sulle simulazioni gia conservate
# --------------------------------------------------------------------------- #
def _measure_worker(payload):
    """Eseguito in un processo figlio: importa AutoMIND una volta per processo."""
    if "mods" not in _WORKER:
        _WORKER["mods"] = automind()
    mods = _WORKER["mods"]
    with open(payload["options"], "rb") as handle:
        options = pickle.load(handle)
    return measure_one(payload, options, mods["compute"], mods["quality"])


def measure_one(payload, options, compute, quality):
    with open(payload["raw"], "rb") as handle:
        result = pickle.load(handle)
    spikes = result[1] if isinstance(result, (tuple, list)) else result
    rows = mm.analyse_variants(spikes, options, compute, quality, payload["ref_rate"],
                               repeats=payload["repeats"], seed=payload["seed"],
                               label=payload["task"])
    for row in rows:
        row.update({"task": payload["task"], "source": payload["source"],
                    "arm": payload["arm"]})
    return rows


def run_measurements(payloads, options, workers, modules):
    rows = []
    if modules is not None or workers <= 1:
        mods = modules or automind()
        for payload in payloads:
            try:
                rows.extend(measure_one(payload, options, mods["compute"], mods["quality"]))
            except Exception as exc:
                rows.append({"task": payload["task"], "source": payload["source"],
                             "arm": payload["arm"], "variant": "tutte",
                             "error": type(exc).__name__ + ": " + str(exc)})
        return rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for payload, future in [(p, pool.submit(_measure_worker, p)) for p in payloads]:
            try:
                rows.extend(future.result())
                log("misura %s: ok" % payload["task"])
            except Exception as exc:
                rows.append({"task": payload["task"], "source": payload["source"],
                             "arm": payload["arm"], "variant": "tutte",
                             "error": type(exc).__name__ + ": " + str(exc)})
                log("misura %s: %s" % (payload["task"], exc))
    return rows


def ppc_payloads(run, options_path, ref_rate, repeats):
    plan = (read_json(Path(run) / "ppc" / "ppc_plan.json", {}) or {}).get("items") or []
    payloads, skipped = [], {}
    for k, item in enumerate(plan):
        folder = Path(run) / "ppc" / "candidates" / item["task"]
        status = read_json(folder / "status.json", {}) or {}
        raw = folder / "simulation_raw.pickle"
        if status.get("early_stopped") or status.get("state") == "early_stopped":
            skipped[item["task"]] = "early_stopped"
            continue
        if not raw.is_file():
            skipped[item["task"]] = "simulation_raw.pickle assente"
            continue
        payloads.append({"task": item["task"], "arm": item["arm"], "source": "ppc",
                         "raw": str(raw), "options": str(options_path),
                         "ref_rate": ref_rate, "repeats": repeats, "seed": 1000 + k})
    return payloads, skipped


# --------------------------------------------------------------------------- #
# Parte 2: risimulazione dei vicini del training
# --------------------------------------------------------------------------- #
def prepare_neighbours(chosen, sims_dir, params_path, prior, data_utils):
    import pandas as pd
    with Path(params_path).open("rb") as handle:
        params_sim = pickle.load(handle)
    tasks = []
    for item in chosen:
        folder = Path(sims_dir) / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame([dict(zip(fc.THETA_NAMES, item["theta"]))], columns=fc.THETA_NAMES)
        params_run = data_utils.fill_params_dict(params_sim, frame, prior.as_dict, 1)
        if isinstance(params_run, list):
            params_run = params_run[0]
        settings = params_run["params_settings"]
        settings["random_seed"] = int(item["random_seed"])
        seeds = {"random_seed": int(item["random_seed"])}
        if np.isfinite(item["batch_seed"]):
            settings["batch_seed"] = int(item["batch_seed"])
            seeds["batch_seed"] = int(item["batch_seed"])
        with (folder / "params_input.pickle").open("wb") as handle:
            pickle.dump(params_run, handle, protocol=pickle.HIGHEST_PROTOCOL)
        json_safe.write_json(folder / "status.json", {
            "state": "prepared", "group": item["group"], "rank": item["rank"],
            "row_id": item["row_id"], "seeds": seeds, "requested_duration_s": 200.1})
        tasks.append((item["task"], item))
    return tasks


def simulate_neighbours(tasks, sims_dir, run, params_path, workers, walltime, code_dir):
    import pool_runner

    def command(task_id, item):
        return [sys.executable, "-u", str(Path(code_dir) / "ppc_worker.py"),
                "--folder", str(Path(sims_dir) / task_id),
                "--target-dir", str(Path(run) / "target"), "--params", str(params_path),
                "--seed", str(int(item["random_seed"])), "--arm", item["group"],
                "--circuit", str(item["rank"]), "--replicate", "0",
                "--cache", str(Path(sims_dir) / "_brian2_cache"),
                "--analysis-seed", str(ANALYSIS_SEED)]

    (Path(sims_dir) / "_brian2_cache").mkdir(parents=True, exist_ok=True)
    return pool_runner.run_pool(tasks, command, Path(sims_dir) / "_logs", workers=workers,
                                per_task_timeout=float(walltime), deadline_epoch=None)


def reproducibility(chosen, sims_dir):
    rows = []
    for item in chosen:
        folder = Path(sims_dir) / item["task"]
        status = read_json(folder / "status.json", {}) or {}
        analysis = read_json(folder / "analysis.json", {}) or {}
        sim = analysis.get("features") or {}
        row = {"task": item["task"], "group": item["group"], "rank": item["rank"],
               "row_id": item["row_id"], "state": status.get("state", "missing")}
        diffs = []
        for name in fc.FEATURES_6:
            csv_value, sim_value = item["features_csv"][name], sim.get(name)
            row["csv." + name] = csv_value
            row["resim." + name] = sim_value
            if sim_value is not None and csv_value is not None:
                scale = max(abs(csv_value), 1e-9)
                diffs.append(abs(sim_value - csv_value) / scale)
        row["max_rel_diff"] = float(max(diffs)) if diffs else None
        row["reproduced"] = bool(diffs) and len(diffs) == 6 and max(diffs) < 1e-6
        row["within_5pct"] = bool(diffs) and len(diffs) == 6 and max(diffs) < 0.05
        quality = (analysis.get("quality") or {})
        comparison = quality.get("comparison") or {}
        row["profile_rmse"] = comparison.get("normalized_profile_rmse")
        row["qc_state"] = quality.get("state")
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Riassunti
# --------------------------------------------------------------------------- #
def _median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def _iqr(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None, None
    return float(np.percentile(values, 25)), float(np.percentile(values, 75))


def summarize_measurement(rows, reference, source):
    keys = fc_names.KEY_FEATURES + ["dynamic_range"] + ["shape." + k for k in
                                                         fc_names.SHAPE_KEYS]
    by_task = {}
    for row in rows:
        if row.get("source") != source or row.get("error"):
            continue
        by_task.setdefault(row["task"], {}).setdefault(row["variant"], []).append(row)
    table = []
    for key in keys:
        ref = reference.get(key)
        entry = {"metric": key, "reference": ref}
        for variant in mm.VARIANTS:
            per_task = [_median([r.get(key) for r in variants.get(variant, [])])
                        for variants in by_task.values()]
            entry[variant] = {"median": _median(per_task), "iqr": _iqr(per_task),
                              "n": sum(v is not None for v in per_task)}
        for variant in ("neuroni64", "canali64"):
            shifts = []
            for variants in by_task.values():
                full = _median([r.get(key) for r in variants.get("completa", [])])
                obs = _median([r.get(key) for r in variants.get(variant, [])])
                shifts.append(mm.toward_reference(full, obs, ref))
            entry["toward_" + variant] = {"median": _median(shifts),
                                          "n": sum(v is not None for v in shifts)}
        table.append(entry)
    k_values = [r.get("k") for r in rows if r.get("source") == source and
                r.get("variant") == "canali64" and r.get("k")]
    return {"source": source, "tasks": len(by_task), "table": table,
            "k_median": _median(k_values)}


def measurement_verdict(summary):
    shifts = [e["toward_canali64"]["median"] for e in summary["table"]
              if e["metric"] in fc_names.KEY_FEATURES]
    shifts = [s for s in shifts if s is not None]
    if not shifts:
        return "non valutabile"
    big = sum(s >= 0.5 for s in shifts)
    if big >= max(1, len(shifts) // 2):
        return ("la misura spiega una parte rilevante della differenza "
                "(>=50%% della distanza recuperata in %d/%d feature chiave)" % (big, len(shifts)))
    if any(s >= 0.25 for s in shifts):
        return "la misura spiega una parte minore della differenza"
    return "la misura non spiega la differenza"


def similarity_verdict(repro_rows, neighbour_measure, reference):
    """Riassunto descrittivo: quanto i vicini somigliano al riferimento."""
    done = [r for r in repro_rows if r["state"] == "analyzed"]
    sub = [r.get("resim.burst_numsubpeaks_mean") for r in done]
    fr = [r.get("resim.burst_mean_fr_mean") for r in done]
    rmse = [r.get("profile_rmse") for r in done]
    return {"simulated": len(repro_rows), "analyzed": len(done),
            "reproduced_exactly": sum(r["reproduced"] for r in repro_rows),
            "reproduced_within_5pct": sum(r["within_5pct"] for r in repro_rows),
            "with_subpeaks_after_resim": sum(1 for v in sub if v is not None and v > 0),
            "mean_fr_below_0.6": sum(1 for v in fr if v is not None and v < 0.6),
            "profile_rmse_median": _median(rmse),
            "profile_rmse_min": min([v for v in rmse if v is not None], default=None),
            "reference": {name: reference.get(name) for name in fc_names.KEY_FEATURES}}


def write_rows(path, rows):
    import csv
    keys = sorted({k for row in rows for k in row})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row.get(k) for k in keys})


# --------------------------------------------------------------------------- #
# Orchestrazione
# --------------------------------------------------------------------------- #
def execute(args, modules=None, simulate=None):
    run = Path(args.run).resolve()
    out = output_dir(run, args.out_name)
    json_safe.write_json(out / "esplorazione_status.json", {"state": "running",
                                                            "started_utc": utc()})
    mods = modules or automind()
    options = load_options(run)
    options_path = out / "analysis_options_psd.pickle"
    with options_path.open("wb") as handle:
        pickle.dump(options, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with (run / "target" / "spikes_seconds_200p1.pickle").open("rb") as handle:
        reference_spikes = pickle.load(handle)
    ref_rate, n_ref = mm.reference_channel_rate(reference_spikes)
    np.random.seed(ANALYSIS_SEED)
    reference = mm.summarize(mods["compute"](deepcopy(reference_spikes), options),
                             mods["quality"], "riferimento")
    target = (read_json(run / "target" / "target.json", {}) or {}).get("target", {})
    log("Riferimento: %d canali, %.3f Hz per canale" % (n_ref, ref_rate))

    # Parte 1
    payloads, skipped = ppc_payloads(run, options_path, ref_rate, args.repeats)
    log("Parte 1: %d simulazioni del PPC (%d saltate)" % (len(payloads), len(skipped)))
    rows = run_measurements(payloads, options, args.workers, modules)
    errors = [r for r in rows if r.get("error")]
    log("Parte 1: %d righe, %d con errore%s" % (
        len(rows), len(errors), (" (primo: %s)" % errors[0]["error"]) if errors else ""))
    # Salvataggio immediato: un guasto della parte 2 non deve far perdere la parte 1.
    summary_ppc = summarize_measurement(rows, reference, "ppc")
    verdict_ppc = measurement_verdict(summary_ppc)
    write_rows(out / "misure_per_variante.csv", rows)
    json_safe.write_json(out / "parte1_misura.json", {
        "reference": reference, "measurement_ppc": summary_ppc,
        "measurement_verdict": verdict_ppc, "ppc_skipped": skipped,
        "rows_with_error": len(errors), "saved_utc": utc()})

    # Parte 2 (protetta: un errore viene registrato e il rapporto esce comunque)
    import vicini_training
    chosen, selection, repro, sim_results, part2_error = [], {}, [], [], None
    sims_dir = out / "simulazioni"
    try:
        staged = vicini_training.load_staged(run)
        chosen, selection = vicini_training.select(staged, target, args.n_all, args.n_morph)
        log("Parte 2: %d vicini del training da risimulare" % len(chosen))
        if args.skip_sims:
            sim_results = []
        elif simulate is not None:
            sim_results = simulate(chosen, sims_dir, run)
        else:
            import prior_guard
            prior, _, matched = prior_guard.load_prior(args.prior, args.prior_sha256,
                                                       require_match=True)
            if not matched:
                raise RuntimeError("Hash del prior non corrispondente")
            tasks = prepare_neighbours(chosen, sims_dir, args.params, prior,
                                       mods["data_utils"])
            sim_results = simulate_neighbours(tasks, sims_dir, run, args.params, args.workers,
                                              args.per_sim_walltime, Path(__file__).parent)
        repro = reproducibility(chosen, sims_dir)
        neighbour_payloads = []
        for k, item in enumerate(chosen):
            raw = sims_dir / item["task"] / "simulation_raw.pickle"
            state = (read_json(sims_dir / item["task"] / "status.json", {}) or {}).get("state")
            if raw.is_file() and state not in ("early_stopped",):
                neighbour_payloads.append({"task": item["task"], "arm": item["group"],
                                           "source": "vicini", "raw": str(raw),
                                           "options": str(options_path),
                                           "ref_rate": ref_rate, "repeats": args.repeats,
                                           "seed": 5000 + k})
        rows += run_measurements(neighbour_payloads, options, args.workers, modules)
    except Exception:
        part2_error = traceback.format_exc()
        log("Parte 2 interrotta da un errore (registrato nel rapporto):\n" + part2_error)

    summary_vicini = summarize_measurement(rows, reference, "vicini")
    similarity = similarity_verdict(repro, summary_vicini, reference)

    import report_esplorazione
    import plots_esplorazione
    figures = plots_esplorazione.make_all(out, rows, reference, repro, chosen, run, sims_dir)
    meta = {"run": str(run), "reference_channels": n_ref,
            "reference_rate_per_channel_hz": ref_rate, "repeats": args.repeats,
            "ppc_skipped": skipped, "selection": selection,
            "pool": [{k: v for k, v in r.items() if k in ("task", "state", "elapsed_s",
                                                           "returncode")}
                     for r in (sim_results or [])],
            "new_training": False, "new_simulations": len(chosen) if not args.skip_sims
            else 0, "part2_error": part2_error, "finished_utc": utc()}
    (out / "ESPLORAZIONE_MORFOLOGIA.md").write_text(
        report_esplorazione.markdown(meta, reference, summary_ppc, verdict_ppc,
                                     summary_vicini, repro, similarity, chosen, figures),
        encoding="utf-8", newline="\n")
    json_safe.write_json(out / "esplorazione.json", {
        "meta": meta, "reference": reference, "measurement_ppc": summary_ppc,
        "measurement_verdict": verdict_ppc, "measurement_neighbours": summary_vicini,
        "reproducibility": repro, "similarity": similarity, "selection": chosen})
    write_rows(out / "misure_per_variante.csv", rows)
    failed = [r for r in repro if r["state"] not in ("analyzed", "insufficient_bursts",
                                                     "early_stopped")]
    code = EXIT_PARTIAL if ((failed and not args.skip_sims) or part2_error) else EXIT_OK
    json_safe.write_json(out / "esplorazione_status.json", {
        "state": "finished", "exit_code": code, "finished_utc": utc(),
        "measurement_verdict": verdict_ppc, "similarity": similarity})
    archive = out / "esplorazione_da_condividere.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            if (path.is_file() and path != archive and path.suffix != ".pickle" and
                    path.name != "rate_trace.npz" and "_brian2_cache" not in path.parts):
                tar.add(path, arcname=str(Path(out.name) / path.relative_to(out)))
    log("Rapporto: " + str(out / "ESPLORAZIONE_MORFOLOGIA.md"))
    log("Archivio da scaricare: " + str(archive))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Esplorazione della morfologia del burst.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--prior-sha256")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--workers", type=int, default=int(os.environ.get(
        "SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--per-sim-walltime", type=float, default=3000.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n-all", type=int, default=30)
    parser.add_argument("--n-morph", type=int, default=10)
    parser.add_argument("--out-name", default="esplorazione_morfologia_v1")
    parser.add_argument("--skip-sims", action="store_true")
    args = parser.parse_args(argv)
    try:
        code = execute(args)
    except Exception:
        traceback.print_exc()
        code = EXIT_ERROR
    print("Exit code esplorazione: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
