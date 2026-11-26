#!/usr/bin/env python3
"""Pipeline del pilota in un solo job Slurm, con checkpoint per fase e ripresa.

Fasi (ognuna con un checkpoint in `phases/`):

  P0 selftest scientifico (processo figlio con limite duro) ->
  P1 selezione della coorte (identita del prefisso contro il run B) ->
  P2 completamento della coorte (riuso delle 320 righe, poi le altre) ->
  P3 staging atomico ->
  P4 due NSF4 a verosimiglianza condizionata (semi 202610171 e 202610172) ->
  P5 analisi dei reali UTSA con lo stesso backend MK1 ->
  P6 gate di supporto e scelta delle condizioni eleggibili ->
  P7 campionamento (1.000 campioni, reiezione esplicita) ->
  P8 sintesi del posterior (marginali e Spearman) ->
  P9 PPC (fino a 48 simulazioni nuove) ->
  P10 report, archivio leggero e HTML.

Correzioni della revisione cablate qui:

* **opzioni MK1**: il backend si costruisce SOLO sull'artefatto
  `demo2_data/5065886_MK1_params_dict_analysis_updated.pickle` (SHA verificato);
  l'`analysis_options.pickle` del run NSF e DERIVATO e viene registrato solo come
  provenienza (`--nsf-options`);
* **identita del run**: impronta di codice e ingressi scritta una volta e
  confrontata a ogni ripresa; codice cambiato o ingressi diversi = rifiuto, nessun
  riavvio silenzioso di un esperimento diverso;
* **lock atomico**: acquisito con O_EXCL e identita completa (host, pid, job Slurm,
  token) prima di qualunque scrittura di stato; un secondo chiamante esce senza
  toccare il run attivo;
* **ciclo di vita**: scadenza SEMPRE definita `min(avvio + 11.5 h, fine Slurm -
  riserva)`, gestori USR1/TERM/INT/HUP, stop cooperativo passato a pool,
  addestramento, analisi reali e campionamento; la richiesta di stop precedente
  viene consumata solo dopo lock e verifica di identita;
* l'addestramento e il ciclo esplicito di `direct_training` (nessuna dipendenza da
  `sbi.train`): uno stop lascia la fase INCOMPLETA con un checkpoint coerente.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cohort
import cohort_pipeline
import cohort_stage
import direct_training
import lifecycle
import mk1_backend
import observation
import ppc_run
import real_analysis
import run_identity
import run_lock
import run_state
import support_gate
import task_pool
import timeout_guard

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_STOP = 8
EXIT_BLOCKED = 9

PHASES = ("selftest", "cohort_selection", "cohort_completion", "cohort_stage",
          "training", "real_analysis", "support_gate", "sampling",
          "posterior_summary", "ppc", "report")

# Minimo di tempo residuo dichiarato per avviare una fase nuova (secondi).
MIN_REMAINING = {
    "selftest": 1800.0, "cohort_selection": 60.0, "cohort_completion": 1800.0,
    "cohort_stage": 60.0, "training": 2400.0, "real_analysis": 1200.0,
    "support_gate": 60.0, "sampling": 900.0, "posterior_summary": 300.0,
    "ppc": 1800.0, "report": 600.0,
}
FITS = (("fit1", 202610171), ("fit2", 202610172))
DRAW_SEED = 202610172
PHASE_STOP_RESERVE = 300.0


class DeadlineStop(RuntimeError):
    pass


class StopRequested(RuntimeError):
    pass


class PhaseFailed(RuntimeError):
    def __init__(self, message, exit_code=EXIT_ERROR):
        super().__init__(message)
        self.exit_code = exit_code


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    run_state.write_json(Path(path), payload)


def read_json(path, default=None):
    return run_state.read_json(Path(path), default)


def phase_done(run, name):
    payload = read_json(Path(run) / "phases" / (name + ".json"), {}) or {}
    return payload.get("state") == "completed"


def mark_phase(run, name, state, **extra):
    payload = {"phase": name, "state": state, "utc": utc()}
    payload.update(extra)
    write_json(Path(run) / "phases" / (name + ".json"), payload)
    return payload


def gate(control, name, minimum=None):
    """Chiusura o avvio: stop richiesto o tempo residuo insufficiente."""
    if control.requested():
        raise StopRequested("stop richiesto prima della fase " + name)
    needed = float(MIN_REMAINING.get(name, 300.0) if minimum is None else minimum)
    remaining = lifecycle.remaining(control.deadline)
    if remaining < needed:
        raise DeadlineStop(
            "tempo residuo " + str(int(round(remaining))) + "s sotto il minimo di " +
            str(int(round(needed))) + "s per la fase " + name +
            ": nessuna fase nuova avviata, si finalizza e si riprende dopo")
    return remaining


def phase_seconds(control):
    """Budget di una fase: la scadenza efficace meno la riserva di finalizzazione."""
    return float(control.deadline) - PHASE_STOP_RESERVE


# --------------------------------------------------------------------------- P0
def phase_selftest(run, args, control):
    budget = min(float(args.selftest_walltime),
                 max(60.0, lifecycle.remaining(phase_seconds(control))))
    command = [timeout_guard.default_interpreter(), "-u",
               str(Path(__file__).resolve().parent / "selftest_hpc.py"),
               "--out", str(Path(run) / "selftest"),
               "--mk1-options", str(args.mk1_options),
               "--nsf-options", str(args.nsf_options),
               "--prior", str(args.prior), "--prior-sha256", args.prior_sha256,
               "--epochs", str(args.selftest_epochs), "--chunk", "1"]
    result = timeout_guard.run_stage(run, "selftest", command, budget,
                                    cwd=str(Path(__file__).resolve().parent))
    report = read_json(Path(run) / "selftest" / "selftest_report.json", {}) or {}
    if not result["ok"]:
        raise PhaseFailed(timeout_guard.stage_failure_message("selftest", result),
                          EXIT_ERROR)
    if not report.get("scientific_selftest"):
        raise PhaseFailed("Selftest senza report scientifico valido", EXIT_ERROR)
    if report["mk1"]["tonic"]["state"] not in ("no_bursts_legitimate",
                                              "insufficient_bursts"):
        raise PhaseFailed("Il canale tonico di controllo non e un'esclusione "
                          "legittima: " + str(report["mk1"]["tonic"]["state"]),
                          EXIT_ERROR)
    resume = report.get("resume") or {}
    if not resume.get("equivalent"):
        raise PhaseFailed("Ripartenza non equivalente nel selftest: " +
                          json.dumps({key: resume.get(key) for key in
                                      ("equivalent", "differences", "checks")}),
                          EXIT_ERROR)
    if not (report.get("figures") or {}).get("rendered"):
        raise PhaseFailed("Selftest senza figure renderizzate: " +
                          json.dumps(report.get("figures", {})), EXIT_ERROR)
    return {"sbi_version": report.get("sbi_version"),
            "mk1_options_sha256": report.get("mk1_options_sha256"),
            "synchronized": report["mk1"]["synchronized"]["state"],
            "tonic": report["mk1"]["tonic"]["state"],
            "resume_equivalent": True, "figures": report.get("figures")}


# --------------------------------------------------------------------------- P1
def phase_cohort_selection(run, args, control):
    staged = cohort.load_staged(args.nsf_run)
    chosen = cohort.choose_rows(staged, args.n_cohort)
    b_run, description = cohort.find_b_run(args.base, args.b_run, args.n_reuse)
    selection_payload = json.loads((b_run / cohort.SELECTION_FILE).read_text(
        encoding="utf-8"))
    verification = cohort.verify_prefix_against_b_selection(
        chosen, selection_payload, args.n_reuse)
    summary = cohort.write_selection(
        Path(run) / "cohort" / "selection.json", chosen, staged, args.n_reuse,
        extra={"b_run": description, "prefix_verification": verification,
               "mk1_options_sha256": mk1_backend.sha256(args.mk1_options)})
    return {"b_run": description, "prefix": verification, "census": summary["census"]}


def chosen_with_theta(selection_path, args):
    """Coorte ricostruita dallo staging (theta e semi) piu l'identita salvata."""
    import numpy as np
    import feature_contract as fc
    staged = cohort.load_staged(args.nsf_run)
    payload = read_json(selection_path, {}) or {}
    recorded = payload.get("chosen") or []
    if not recorded:
        raise PhaseFailed("selection.json senza righe: la selezione non e completa",
                          EXIT_ERROR)
    index = {int(value): position for position, value in
             enumerate(np.asarray(staged["row_id"]))}
    chosen = []
    for entry in recorded:
        position = index.get(int(entry["row_id"]))
        if position is None:
            raise PhaseFailed("Riga " + str(entry["row_id"]) + " assente dallo staging",
                              EXIT_ERROR)
        chosen.append({
            "task": entry["task"], "row_id": int(entry["row_id"]),
            "permutation_position": int(entry.get("permutation_position", -1)),
            "split": str(staged["split"][position]),
            "theta": [float(value) for value in staged["theta"][position]],
            "batch_seed": float(staged["batch_seed"][position]),
            "random_seed": float(staged["random_seed"][position]),
            "group_id": int(staged["group_id"][position]),
            "features_csv": dict(zip(fc.FEATURES_6,
                                     map(float, staged["features"][position])))})
    return chosen


# --------------------------------------------------------------------------- P2
def phase_cohort_completion(run, args, control):
    selection = read_json(Path(run) / "cohort" / "selection.json", {}) or {}
    chosen = chosen_with_theta(Path(run) / "cohort" / "selection.json", args)
    b_run = ((selection.get("band_runs") or {}).get("b_run") or {}).get("run")
    sims = Path(run) / cohort_pipeline.SIM_DIR
    tasks = cohort_pipeline.plan_tasks(chosen, b_run, sims, args.n_reuse)

    def on_event(_task_id, result):
        census = cohort_pipeline.collect(sims, tasks)
        write_json(Path(run) / "run_status.json", {
            **read_json(Path(run) / "run_status.json", {}),
            "phase": "cohort_completion", "cohort_tasks": len(tasks),
            "cohort_terminal": census["definitive"] + census["technical_failures"],
            "cohort_technical_failures": census["technical_failures"],
            "cohort_review_required": census["technical_review_required"],
            "last_event": task_pool.safe_event(result)})

    try:
        results = cohort_pipeline.run_cohort(
            Path(__file__).resolve().parent, tasks, sims, args, workers=int(args.workers),
            deadline=lambda: phase_seconds(control), stop=control.should_stop,
            on_event=on_event)
    finally:
        # Anche un errore nella prima riga deve lasciare conteggi e cause nel
        # report da condividere, prima che l'eccezione risalga al coordinatore.
        census = cohort_pipeline.collect(sims, tasks)
        write_json(Path(run) / "cohort" / "census.json",
                   {key: value for key, value in census.items() if key != "records"})
        import csv as _csv
        with (Path(run) / "cohort" / "candidates.csv").open("w", newline="",
                                                           encoding="utf-8") as handle:
            if census["records"]:
                writer = _csv.DictWriter(handle, fieldnames=list(census["records"][0]))
                writer.writeheader()
                writer.writerows(census["records"])
    if any(result.get("state") == "not_run_deadline" for result in results):
        raise DeadlineStop("Coorte incompleta: tempo globale esaurito prima "
                           "dell'avvio di alcuni task")
    if any(result.get("state") == "not_run_stop" for result in results):
        raise StopRequested("Coorte interrotta prima dell'avvio di alcuni task")
    blockers = cohort_pipeline.fitting_blockers(census)
    if blockers:
        raise PhaseFailed("Coorte non pronta per il fitting: " + "; ".join(blockers) +
                          " (i guasti tecnici richiedono una revisione esplicita)",
                          EXIT_BLOCKED)
    return {"states": census["states"], "modes": census["modes"],
            "reused_verified": census["reused_verified"],
            "measured_features": census["measured_features"],
            "no_bursts": census["no_bursts"],
            "legitimate_exclusions": {key: census[key] for key in
                                      ("no_bursts", "excluded_feature_domain",
                                       "insufficient_statistic")}}


def tasks_from_chosen(chosen, run):
    tasks = []
    for entry in chosen:
        identity = read_json(Path(run) / cohort_pipeline.SIM_DIR / entry["task"] /
                             "identity.json", {}) or {}
        tasks.append({"task": entry["task"], "row_id": entry["row_id"],
                      "split": entry["split"], "group_id": entry["group_id"],
                      "mode": identity.get("mode", "new")})
    return tasks


# --------------------------------------------------------------------------- P3
def phase_cohort_stage(run, args, control):
    chosen = chosen_with_theta(Path(run) / "cohort" / "selection.json", args)
    staged = cohort.load_staged(args.nsf_run)
    report = cohort_stage.stage(Path(run) / cohort_pipeline.SIM_DIR,
                                tasks_from_chosen(chosen, run),
                                Path(run) / "staged", staged)
    return {"counts": report["counts"],
            "splits": {name: block["rows"]
                       for name, block in report["splits"].items()},
            "exclusions": len(report.get("exclusions") or [])}


# --------------------------------------------------------------------------- P4
def phase_training(run, args, control):
    reports = {}
    for fit, seed in FITS:
        out = Path(run) / "models" / fit
        if (out / "model.json").is_file():
            reports[fit] = read_json(out / "model.json", {}) or {}
            continue
        gate(control, "training", args.min_training_seconds)

        def progress(stage, fit=fit):
            write_json(Path(run) / "run_status.json", {
                **read_json(Path(run) / "run_status.json", {}),
                "phase": "training", "fit": fit, "training_substage": stage})

        reports[fit] = direct_training.train_fit(
            Path(run) / "staged", out, args.prior, args.prior_sha256,
            {"seed": int(seed), "batch_size": args.batch_size,
             "learning_rate": args.learning_rate, "max_epochs": args.max_epochs,
             "patience": args.patience, "threads": args.threads,
             "eval_chunk": args.eval_chunk},
            should_stop=control.should_stop, deadline=phase_seconds(control),
            progress=progress)
    return {fit: {"seed": report.get("seed"), "rows": report.get("rows"),
                  "best_validation_nll":
                      (report.get("metrics") or {}).get("best_validation_nll"),
                  "epochs": (report.get("training") or {}).get("epochs_completed"),
                  "stopped_by": (report.get("training") or {}).get("stopped_by")}
            for fit, report in reports.items()}


# --------------------------------------------------------------------------- P5
def phase_real_analysis(run, args, control):
    backend = mk1_backend.Backend(args.mk1_options)

    def progress(label):
        write_json(Path(run) / "run_status.json", {
            **read_json(Path(run) / "run_status.json", {}),
            "phase": "real_analysis", "recording": label})

    summary = real_analysis.analyse_all(backend, Path(run) / "real", progress=progress,
                                       should_stop=control.should_stop)
    if not summary.get("complete"):
        raise StopRequested("Analisi dei reali interrotta: registrazioni mancanti " +
                            json.dumps(summary.get("recordings_skipped_by_stop")))
    return {"recordings": summary["recordings"],
            "all_sixty_channels": summary["all_recordings_have_sixty_channels"],
            "primary_targets": [{key: item[key] for key in
                                 ("label", "state", "eligible", "anchored_bursts",
                                  "reason")}
                                for item in summary["primary_targets"]],
            "calibration_no_transfer_claim": True}


# --------------------------------------------------------------------------- P6
def phase_support_gate(run, args, control):
    import numpy as np
    import feature_contract as fc
    summary = read_json(Path(run) / "real" / "inputs_summary.json", {}) or {}
    results = []
    for fit, _seed in FITS:
        model_dir = Path(run) / "models" / fit
        if not (model_dir / "model.json").is_file():
            raise PhaseFailed("Modello " + fit + " assente: gate di supporto impossibile",
                              EXIT_ERROR)
        meta = read_json(model_dir / "model.json", {}) or {}
        with np.load(Path(run) / "staged" / "train.npz") as archive:
            features = archive["features"]
        mean = np.asarray(meta["standardizer"]["mean"], dtype=float)
        std = np.asarray(meta["standardizer"]["std"], dtype=float)
        train_x = fc.standardize(fc.transform(features, fc.FEATURES_4), mean, std)
        for target in summary.get("primary_targets", []):
            if not target.get("eligible") or not target.get("features"):
                results.append({"label": target["label"], "fit": fit,
                                "state": target.get("state", "missing"),
                                "supported": None, "distance": None,
                                "threshold": None})
                continue
            raw = np.asarray([float(target["features"][name])
                              for name in fc.FEATURES_4], dtype=float)[None, :]
            scaled = fc.standardize(fc.transform(raw, fc.FEATURES_4), mean, std)
            verdict = support_gate.evaluate(scaled, train_x)
            results.append({"label": target["label"], "fit": fit,
                            "condition_provisional": target["condition_provisional"],
                            "state": verdict["state"],
                            "supported": verdict["supported"],
                            "distance": verdict["distance"],
                            "threshold": verdict["threshold"],
                            "detail": verdict["detail"]})
    per_label = {}
    for entry in results:
        current = per_label.setdefault(entry["label"], {
            "label": entry["label"], "verdicts": [], "supported": True,
            "state": "supported"})
        current["verdicts"].append({"fit": entry["fit"], "state": entry["state"],
                                    "supported": entry["supported"],
                                    "distance": entry["distance"],
                                    "threshold": entry["threshold"]})
        if entry["supported"] is not True:
            current["supported"] = False
            current["state"] = entry["state"]
    support_results = [per_label[key] for key in sorted(per_label)]
    eligible = real_analysis.eligible_targets(summary, support_results)
    payload = {"support_percentile": support_gate.SUPPORT_PERCENTILE,
               "per_fit": results, "per_label": support_results,
               "eligible": eligible["eligible"], "skipped": eligible["skipped"],
               "rule": eligible["rule"],
               "note": ("gate operativo: distanza euclidea del bersaglio dal train piu "
                        "vicino confrontata con il 99esimo percentile delle distanze "
                        "leave-one-out del train (righe identiche accorpate). E' "
                        "un'euristica, non una prova di supporto o di calibrazione.")}
    write_json(Path(run) / "real" / "support_gate.json", payload)
    if not payload["eligible"]:
        raise PhaseFailed(
            "Nessuna condizione eleggibile con il gate di supporto: campionamento "
            "condizionato e PPC non partono, nessun bersaglio viene forzato dentro il "
            "posterior", EXIT_BLOCKED)
    return {"eligible": [item["label"] for item in payload["eligible"]],
            "skipped": payload["skipped"]}


# --------------------------------------------------------------------------- P7
def phase_sampling(run, args, control):
    import sample_export
    support = read_json(Path(run) / "real" / "support_gate.json", {}) or {}
    eligible = support.get("eligible") or []
    if not eligible:
        raise PhaseFailed("Nessuna condizione eleggibile: campionamento non eseguito",
                          EXIT_BLOCKED)
    reports = {}
    for fit, _seed in FITS:
        for target in eligible:
            out = Path(run) / "samples" / fit / target["label"]
            if (out / "sampling_report.json").is_file():
                reports["%s/%s" % (fit, target["label"])] = read_json(
                    out / "sampling_report.json", {}) or {}
                continue
            gate(control, "sampling")
            report = sample_export.export(
                Path(run) / "models" / fit,
                target["features"],
                out, n_samples=args.sample_count, seed=DRAW_SEED,
                max_proposals=args.max_proposals, should_stop=control.should_stop)
            reports["%s/%s" % (fit, target["label"])] = {
                key: report[key] for key in ("n_samples", "seed", "sampling",
                                            "model_seed")}
    return reports


# --------------------------------------------------------------------------- P8
def phase_posterior_summary(run, args, control):
    import posterior_summary
    support = read_json(Path(run) / "real" / "support_gate.json", {}) or {}
    reports = {}
    for fit, _seed in FITS:
        for target in support.get("eligible") or []:
            samples = (Path(run) / "samples" / fit / target["label"] /
                       "samples_physical.csv")
            if not samples.is_file():
                raise PhaseFailed("Campioni assenti per " + fit + "/" + target["label"],
                                  EXIT_ERROR)
            report = posterior_summary.summarize(
                samples, samples.parent / "summary", "%s_%s" % (fit, target["label"]))
            reports["%s/%s" % (fit, target["label"])] = {
                key: report[key] for key in ("samples", "spearman_nan_pairs", "files")}
    return reports


# --------------------------------------------------------------------------- P9
def phase_ppc(run, args, control):
    gate(control, "ppc")
    namespace = argparse.Namespace(
        run=Path(run), options=args.mk1_options, params=args.mk1_options,
        prior=args.prior, prior_sha256=args.prior_sha256,
        samples_root=Path(run) / "samples", fits=[fit for fit, _seed in FITS],
        seed_pairs=ppc_run.SIM_SEED_PAIRS, workers=int(args.workers),
        per_sim_walltime=args.per_sim_walltime, report_reserve=args.report_reserve,
        stop_callback=control.should_stop,
        deadline_callback=lambda: phase_seconds(control))
    code = ppc_run.execute(namespace)
    report = read_json(Path(run) / "ppc" / "ppc_report.json", {}) or {}
    if int(code) != 0:
        if control.requested() or int(code) == ppc_run.EXIT_DEADLINE:
            raise StopRequested("PPC interrotto: " + json.dumps(report.get("states", {})))
        raise PhaseFailed("PPC non completo (exit " + str(code) + "): " +
                          json.dumps(report.get("states", {})), int(code))
    return {"tasks": report.get("tasks"), "states": report.get("states"),
            "figure_errors": report.get("figure_errors")}


# -------------------------------------------------------------------------- P10
def phase_report(run, args, control):
    import report_pilota
    result = report_pilota.collect(Path(run))
    return {key: value for key, value in result.items() if key != "report_text"}


PHASE_ACTIONS = {
    "selftest": phase_selftest,
    "cohort_selection": phase_cohort_selection,
    "cohort_completion": phase_cohort_completion,
    "cohort_stage": phase_cohort_stage,
    "training": phase_training,
    "real_analysis": phase_real_analysis,
    "support_gate": phase_support_gate,
    "sampling": phase_sampling,
    "posterior_summary": phase_posterior_summary,
    "ppc": phase_ppc,
    "report": phase_report,
}


def run_phase(run, name, control, args):
    """Esegue una fase nuova; salta quelle gia completate (identita gia verificata)."""
    if phase_done(run, name):
        print("[fase " + name + "] gia completata (identita verificata): salto",
              flush=True)
        return read_json(Path(run) / "phases" / (name + ".json"), {}) or {}
    gate(control, name)
    started = time.monotonic()
    result = PHASE_ACTIONS[name](run, args, control)
    seconds = time.monotonic() - started
    mark_phase(run, name, "completed", seconds=seconds,
               result=result if isinstance(result, dict) else {"value": result})
    print("[fase " + name + "] completata in " + str(round(seconds, 1)) + "s",
          flush=True)
    return result


def input_paths(args, entries):
    """Ingressi leggeri dell'impronta."""
    paths = {
        "staged/train.npz": Path(args.nsf_run) / "staged" / "train.npz",
        "staged/validation.npz": Path(args.nsf_run) / "staged" / "validation.npz",
        "staged/test.npz": Path(args.nsf_run) / "staged" / "test.npz",
        "prior": Path(args.prior),
        "mk1_options": Path(args.mk1_options),
        "nsf_options_provenance": Path(args.nsf_options),
    }
    if args.b_run:
        paths["band_b_selection"] = Path(args.b_run) / cohort.SELECTION_FILE
    for index, entry in enumerate(entries):
        folder = Path(entry["path"])
        paths["utsa/%s/meta.toml" % real_analysis.utsa_label(index)] = folder / "meta.toml"
        for spike in sorted((folder/"SPK").glob("spk_*.txt")):
            paths["utsa/%s/SPK/%s" % (real_analysis.utsa_label(index),spike.name)] = spike
    return paths


def effective_config(args):
    return {
        "n_cohort": int(args.n_cohort), "n_reuse": int(args.n_reuse),
        "sample_count": int(args.sample_count),
        "max_proposals": int(args.max_proposals),
        "batch_size": int(args.batch_size), "learning_rate": float(args.learning_rate),
        "max_epochs": int(args.max_epochs), "patience": int(args.patience),
        "threads": int(args.threads), "eval_chunk": int(args.eval_chunk),
        "draw_seed": DRAW_SEED, "fits": [list(item) for item in FITS],
        "seed_pairs": [list(pair) for pair in ppc_run.SIM_SEED_PAIRS],
        "selftest_epochs": int(args.selftest_epochs),
        "per_sim_walltime": float(args.per_sim_walltime),
        "report_reserve": float(args.report_reserve),
        "min_training_seconds": float(args.min_training_seconds),
        "observation_seed": observation.OBSERVATION_SEED,
        "sim_grid_hz": observation.SIM_SPIKE_FS,
        "detection_seed": mk1_backend.DETECTION_SEED,
        "measure_seed": mk1_backend.MEASURE_SEED,
        "selection_seed": cohort.SELECTION_SEED,
    }


def prepare_run(run, args):
    """Snapshot del codice + impronta degli ingressi: mai un riavvio diverso."""
    code_dir = Path(__file__).resolve().parent
    b_run,_ = cohort.find_b_run(args.base,args.b_run,args.n_reuse)
    args.b_run=str(b_run)
    manifest = run_identity.write_code_manifest(run, code_dir)
    entries, _source = observation.load_utsa_inputs(Path(code_dir) / "UTSA_INPUTS.json")
    stored_path = Path(run) / "provenance" / "input_fingerprint.json"
    stored = run_identity.load(stored_path, {})
    fingerprint = run_identity.build_fingerprint(
        input_paths(args, entries), effective_config(args), b_run=args.b_run,
        reuse_tasks=[entry["task"] for entry in json.loads(
            (Path(args.b_run)/cohort.SELECTION_FILE).read_text(encoding="utf-8"))["chosen"]],
        previous=stored)
    fingerprint["code_digest"] = manifest["digest"]
    if (Path(run)/"provenance"/"recovery.json").is_file():
        import recover_sampling
        recover_sampling.validate_recovery(run, fingerprint, code_dir)
    if stored:
        differences = run_identity.compare_fingerprints(stored, fingerprint)
        if differences:
            run_identity.write(stored_path.with_name("input_fingerprint.mismatch.json"),
                               {"differences": differences, "fresh": fingerprint})
            raise PhaseFailed(
                "Ingressi o configurazione CAMBIATI rispetto al run registrato: " +
                json.dumps(differences[:6]) +
                ". Il run non riprende: serve una cartella nuova (l'impronta attesa e "
                "in input_fingerprint.mismatch.json).", EXIT_BLOCKED)
    run_identity.write(stored_path, fingerprint)
    return fingerprint


def execute(args):
    run = Path(args.output).resolve()
    run.mkdir(parents=True, exist_ok=True)
    (run / "phases").mkdir(exist_ok=True)
    identity = "pilota_v42_posterior|%s|%s" % (run, Path(args.nsf_run).name)
    control = None
    try:
        lock = run_lock.acquire(run, identity,
                                recovery_evidence=args.lock_recovery_evidence)
    except run_lock.LockBusyError as exc:
        print("LOCK OCCUPATO: "+str(exc),file=sys.stderr)
        return run_lock.EXIT_BUSY
    state=read_json(run/"run_status.json",{}) or {}
    exit_code = EXIT_ERROR
    try:
        if not os.environ.get("SLURM_JOB_ID") and not args.allow_interactive:
            raise PhaseFailed("Il pilota gira solo in un job SLURM: usare il launcher.",
                              EXIT_ERROR)
        started = time.time()
        source = lifecycle.deadline_source(args.report_reserve, started=started)
        control = lifecycle.Control(run, source["deadline"])
        control.install()
        # Validate immutable identity before acknowledging an older stop.
        fingerprint = prepare_run(run,args)
        lifecycle.consume_previous_stop_request(run)
        state = {"state": "started", "started_utc": utc(), "base": str(Path(args.base)),
                 "nsf_run": str(Path(args.nsf_run)),
                 "pipeline": "pilota_v42_posterior_v1",
                 "n_cohort": int(args.n_cohort), "n_reuse": int(args.n_reuse),
                 "fits": [fit for fit, _seed in FITS],
                 "training_seeds": [seed for _fit, seed in FITS],
                 "sample_count": int(args.sample_count),
                 "max_proposals": int(args.max_proposals),
                 "mk1_options": str(Path(args.mk1_options)),
                 "mk1_options_sha256": mk1_backend.sha256(args.mk1_options),
                 "nsf_options_provenance": str(Path(args.nsf_options)),
                 "nsf_options_sha256": (run_identity.sha256_file(args.nsf_options)
                                        if Path(args.nsf_options).is_file() else None),
                 "lock": {key: value for key, value in lock.items() if key != "token"},
                 "lifecycle": control.as_dict(),
                 "deadline_source": source["source"],
                 "slurm": {key: value for key, value in os.environ.items()
                           if key.startswith("SLURM_")}}
        write_json(run / "run_status.json", state)
        write_json(run / "run_status.json",
                   {**read_json(run / "run_status.json", {}),
                    "input_fingerprint_digest": fingerprint["digest"],
                    "code_digest": fingerprint["code_digest"],
                    "lifecycle": control.as_dict()})
        lifecycle.dump(run / "provenance" / "lifecycle.json", control)
        for name in PHASES:
            run_phase(run, name, control, args)
            write_json(run / "run_status.json",
                       {**read_json(run / "run_status.json", {}), "phase": name,
                        "lifecycle": control.as_dict()})
            lifecycle.dump(run / "provenance" / "lifecycle.json", control)
        state = {**read_json(run / "run_status.json", {}),
                 "state": "completed_for_review", "exit_code": EXIT_OK}
        exit_code = EXIT_OK
    except StopRequested as exc:
        state = {**read_json(run / "run_status.json", {}),
                 "state": "failed_stop_requested", "exception": str(exc),
                 "exit_code": EXIT_STOP,
                 "signals": (control.signals if control else [])}
        exit_code = EXIT_STOP
    except DeadlineStop as exc:
        state = {**read_json(run / "run_status.json", {}),
                 "state": "failed_deadline", "exception": str(exc),
                 "exit_code": EXIT_STOP}
        exit_code = EXIT_STOP
    except direct_training.StopTraining as exc:
        state = {**read_json(run / "run_status.json", {}),
                 "state": "failed_stop_requested", "exception": str(exc),
                 "exit_code": EXIT_STOP}
        exit_code = EXIT_STOP
    except PhaseFailed as exc:
        state = {**read_json(run / "run_status.json", {}), "state": "failed",
                 "exception": str(exc), "exit_code": exc.exit_code}
        exit_code = exc.exit_code
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except run_lock.LockBusyError as exc:
        # Il run attivo non va toccato: nessuna scrittura di stato, nessun report.
        print("LOCK OCCUPATO: " + str(exc), file=sys.stderr, flush=True)
        return run_lock.EXIT_BUSY
    except Exception as exc:
        state = {**read_json(run / "run_status.json", {}), "state": "failed",
                 "exception": type(exc).__name__ + ": " + str(exc),
                 "exit_code": EXIT_ERROR}
        exit_code = EXIT_ERROR
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        state.update(finished_utc=utc())
        write_json(run / "run_status.json",
                   {**read_json(run / "run_status.json", {}), **state, "phase": "done"})
        reconciled = run_state.reconcile_exit_code(run, exit_code)
        if reconciled != exit_code:
            exit_code = reconciled
            write_json(run / "run_status.json",
                       {**read_json(run / "run_status.json", {}),
                        "exit_code": reconciled, "exit_code_reconciled": True})
        run_state.write_job_exit(run, exit_code,
                                 read_json(run / "run_status.json", {}).get("state"))
        try:
            import report_pilota
            report_pilota.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(),
                                                  encoding="utf-8")
        try:
            run_lock.release(run, lock["token"])
        except Exception as exc:
            print("Rilascio del lock fallito: " + str(exc), file=sys.stderr)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline del pilota v4.2 -> posterior.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--nsf-run", required=True)
    parser.add_argument("--b-run", default=None,
                        help="cartella del run B originale (default: censimento)")
    parser.add_argument("--mk1-options", required=True, type=Path,
                        help=("dizionario MK1 dell'autore: unica fonte per il backend "
                              "e per fill_params_dict"))
    parser.add_argument("--nsf-options", required=True, type=Path,
                        help="analysis_options.pickle del run NSF: SOLO provenienza")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--n-cohort", type=int, default=cohort.N_COHORT)
    parser.add_argument("--n-reuse", type=int, default=cohort.N_REUSE)
    parser.add_argument("--sample-count", type=int, default=1000)
    parser.add_argument("--max-proposals", type=int, default=1000000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--eval-chunk", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--per-sim-walltime", type=float, default=3600.0)
    parser.add_argument("--selftest-walltime", type=float, default=1800.0)
    parser.add_argument("--selftest-epochs", type=int, default=1)
    parser.add_argument("--min-training-seconds", type=float, default=2400.0)
    parser.add_argument("--report-reserve", type=float, default=900.0)
    parser.add_argument("--lock-recovery-evidence", default=None)
    parser.add_argument("--allow-interactive", action="store_true")
    args = parser.parse_args(argv)
    if not args.workers:
        args.workers = task_pool.environment_workers(8)
    timeout_guard.reset_stop()
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
