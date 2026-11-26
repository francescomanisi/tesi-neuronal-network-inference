#!/usr/bin/env python3
"""Completamento della coorte: riuso delle 320 righe B, simulazione delle altre.

Regole operative:

* ogni riga ha un task con la sua cartella e un `identity.json` (theta, semi,
  split, modalita). Le prime `n_reuse` righe provano il RIUSO del raw originale;
  se il raw manca la riga viene simulata, e il passaggio e contato;
* nessuna riga viene rieseguita due volte: un task con esito terminale registrato
  non viene rilanciato, quindi la ripresa dopo un troncamento non ripete il lavoro
  fatto e non riparte da un'identita diversa;
* il completamento della coorte e la condizione per l'addestramento: un guasto
  tecnico blocca il fitting e richiede una revisione esplicita (nessun ritentativo
  silenzioso e infinito).
"""
import json
import sys
from pathlib import Path

import cohort
import cohort_task
import run_state
import task_pool

SIM_DIR = "cohort"
NEW_MODE = "new"
REUSE_MODE = "reuse"


class CohortPipelineError(RuntimeError):
    pass


def write_json(path, payload):
    import json_safe
    json_safe.write_json(path, payload)


def plan_tasks(chosen, b_run, sims_dir, n_reuse=cohort.N_REUSE):
    """Piano dei task: modalita di riuso per le prime righe, quando il raw c'e."""
    tasks = []
    for entry in chosen:
        folder = Path(sims_dir) / entry["task"]
        folder.mkdir(parents=True, exist_ok=True)
        position = int(entry.get("permutation_position", -1))
        identity = {
            "row_id": entry["row_id"], "theta": entry["theta"],
            "batch_seed": entry["batch_seed"], "random_seed": entry["random_seed"],
            "split": entry["split"], "group_id": entry["group_id"],
            "position": position,
            "position_definition": ("posizione nella permutazione con seme 20261015 "
                                    "(prima dell'ordinamento per row_id)"),
        }
        mode = NEW_MODE
        if 0 <= position < int(n_reuse) and b_run is not None:
            source = cohort.raw_path(b_run, entry["task"])
            saved = cohort.params_path(b_run, entry["task"])
            if source.is_file() and saved.is_file():
                mode = REUSE_MODE
                identity["raw_path"] = str(source)
                identity["params_path"] = str(saved)
                identity["b_run"] = str(b_run)
        identity["mode"] = mode
        identity_path = folder / "identity.json"
        if identity_path.is_file():
            existing = json.loads(identity_path.read_text(encoding="utf-8"))
            for key in ("row_id", "mode", "theta"):
                if key in existing and existing[key] != identity[key]:
                    raise CohortPipelineError(
                        "identity.json gia presente e diverso per il task " +
                        str(entry["task"]) + ": identita del run non riproducibile")
        else:
            write_json(identity_path, identity)
        status = run_state.read_json(folder / "status.json", {}) or {}
        current = status.get("state")
        if current not in cohort_task.TERMINAL_STATES:
            state = "analysis_pending" if (folder / "simulation_raw.pickle").is_file() \
                else "prepared"
            write_json(folder / "status.json", {
                "state": state, "row_id": entry["row_id"], "mode": mode,
                "split": entry["split"],
                "note": ("raw locale presente: si riprende solo l'analisi" if
                         state == "analysis_pending" else "pronto per la simulazione")})
        tasks.append({"task": entry["task"], "row_id": entry["row_id"],
                      "split": entry["split"], "mode": mode,
                      "raw": identity.get("raw_path")})
    return tasks


def pending_tasks(tasks, sims_dir):
    """Task senza esito terminale registrato: quelli da eseguire adesso."""
    out = []
    for item in tasks:
        folder = Path(sims_dir) / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        item["state"] = status.get("state", "missing")
        if item["state"] in TECHNICAL_REVIEW_STATES:
            continue
        if item["state"] not in cohort_task.TERMINAL_STATES and \
                (folder / "simulation_raw.pickle").is_file():
            # Raw valido salvato e analisi non conclusa: si riprende SOLO l'analisi.
            item["resume_from_raw"] = True
        if item["state"] not in cohort_task.TERMINAL_STATES:
            out.append(item)
    return out


# Stati che richiedono una revisione esplicita: NON vengono rieseguiti d'ufficio.
TECHNICAL_REVIEW_STATES = ("timeout_review_required", "crash_review_required")


def command_for(code_dir, item, sims_dir, args, cache_dir):
    command = [sys.executable, "-u", str(Path(code_dir) / "cohort_task.py"),
               "--folder", str(Path(sims_dir) / item["task"]),
               "--options", str(args.mk1_options), "--params", str(args.mk1_options),
               "--prior", str(args.prior), "--prior-sha256", args.prior_sha256,
               "--mode", item["mode"], "--cache", str(cache_dir)]
    if item["mode"] == REUSE_MODE:
        command += ["--raw", str(item["raw"])]
    return command


def persist_pool_outcomes(sims_dir, tasks, results):
    """Scrive nello stato del task l'esito del pool, senza sovrascrivere un esito
    definitivo, e distingue guasti da rivedere e riprese sicure dall'analisi."""
    sims_dir = Path(sims_dir)
    by_task = {result["task"]: result for result in results}
    written = []
    for item in tasks:
        result = by_task.get(item["task"])
        if result is None:
            continue
        folder = sims_dir / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        current = status.get("state", "missing")
        if current in cohort_task.TERMINAL_STATES or current in TECHNICAL_REVIEW_STATES:
            continue
        state = result.get("state")
        if state == "timeout":
            has_raw, raw_reason = _valid_raw(folder / "simulation_raw.pickle")
            if has_raw:
                new_state, note = "analysis_pending", (
                    "timeout tecnico DOPO una simulazione valida: il raw salvato viene "
                    "rianalizzato, nessuna risimulazione")
            else:
                new_state, note = "timeout_review_required", (
                    "timeout tecnico senza raw valido (" + raw_reason + "): richiede "
                    "revisione esplicita, nessun ritentativo automatico")
        elif state == "failed":
            has_raw, raw_reason = _valid_raw(folder / "simulation_raw.pickle")
            if has_raw:
                new_state, note = "analysis_pending", (
                    "esito del pool non zero ma raw valido salvato: si riprende "
                    "l'analisi senza risimulare")
            else:
                new_state, note = "crash_review_required", (
                    "esito del pool non zero senza raw valido (" + raw_reason +
                    "): richiede revisione esplicita")
        elif state in ("interrupted", "not_run_stop", "not_run_deadline"):
            new_state, note = "prepared", (
                "interrotto o non avviato: riprendibile senza revisione")
        else:
            continue
        run_state.update_status(folder, state=new_state, pool_outcome=state,
                                pool_returncode=result.get("returncode"),
                                pool_elapsed_s=result.get("elapsed_s"),
                                pool_log=result.get("log"), reason=note,
                                technical_review=new_state in TECHNICAL_REVIEW_STATES)
        written.append({"task": item["task"], "state": new_state,
                        "pool_outcome": state})
    return written


def _valid_raw(path):
    """Il raw locale e leggibile e con la durata attesa?"""
    import observation
    path = Path(path)
    if not path.is_file():
        return False, "nessun raw"
    try:
        spikes, duration, _params, excluded = observation.parse_simulation_raw(path)
    except Exception as exc:
        return False, type(exc).__name__ + ": " + str(exc)
    if excluded:
        return False, excluded
    return bool(spikes), "ok"


def _run_group(code_dir, group, sims_dir, args, workers, deadline, stop, on_event):
    sims_dir = Path(sims_dir)
    cache_dir = sims_dir / "_brian2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not group:
        return []
    pairs = [(item["task"], item) for item in group]
    return task_pool.run_pool(
        pairs, lambda task_id, item: command_for(code_dir, item, sims_dir, args,
                                                cache_dir),
        sims_dir / "_logs", workers=workers,
        per_task_timeout=float(args.per_sim_walltime), deadline=deadline, stop=stop,
        on_event=on_event)


def run_cohort(code_dir, tasks, sims_dir, args, workers, deadline, stop=None,
               on_event=None):
    """Esegue i task non conclusi: PRIMA il riuso delle 320 righe, poi il resto.

    Prima una sola riga riusata verifica l'intero percorso I/O e analisi. Se il
    riuso fallisce tecnicamente il resto non parte. Nessuna selezione su feature:
    anche assenza di burst e statistiche non definite sono esiti legittimi.
    """
    sims_dir = Path(sims_dir)
    pending = pending_tasks(tasks, sims_dir)
    reuse = [item for item in pending if item["mode"] == REUSE_MODE]
    fresh = [item for item in pending if item["mode"] != REUSE_MODE]
    results = []

    def check_reuse():
        records = [record for record in collect(sims_dir, tasks)["records"]
                   if record["mode"] == REUSE_MODE]
        failures = [record["task"] for record in records
                    if record["technical_failure"] or
                    (record["definitive"] and not record["reuse_verified"])]
        if failures:
            raise CohortPipelineError(
                "Riuso non verificato per " + str(len(failures)) + " righe (" +
                ", ".join(sorted(failures)[:5]) +
                "): il resto della coorte NON viene avviato. "
                "Dettagli in cohort/riga_*/status.json e worker.log.")
        return records

    # Controlla anche i guasti terminali gia presenti: pending_tasks li esclude
    # dal pool ma non possono autorizzare nuove simulazioni durante una ripresa.
    check_reuse()
    for label, group in (("reuse_probe", reuse[:1]), ("reuse", reuse[1:]),
                         ("new_probe", fresh[:1]), ("new", fresh[1:])):
        if not group:
            continue
        if stop is not None and stop():
            break
        if label.startswith("new") and any(not record["definitive"] or
                                   not record["reuse_verified"]
                                   for record in check_reuse()):
            break
        group_results = _run_group(code_dir, group, sims_dir, args,
                                   1 if label.endswith("probe") else workers, deadline,
                                   stop, on_event)
        results.extend(group_results)
        persist_pool_outcomes(sims_dir, group, group_results)
        if label.startswith("reuse"):
            records = check_reuse()
            group_ids = {item["task"] for item in group}
            if any(not record["definitive"] for record in records
                   if record["task"] in group_ids):
                # Tempo/segnale/interruzione: restituisce gli esiti operativi al
                # coordinatore; nessuna nuova simulazione e nessuna censura.
                break
        if label == "new_probe":
            probe = next(record for record in collect(sims_dir, tasks)["records"]
                         if record["task"] == group[0]["task"])
            if probe["technical_failure"]:
                raise CohortPipelineError(
                    "Prima simulazione nuova fallita: " + probe["task"] +
                    "; le restanti simulazioni NON vengono avviate. "
                    "Consultare status.json e worker.log.")
            if not probe["definitive"]:
                break
        if label == "new" and stop is not None and stop():
            break
    return results


def collect(sims_dir, tasks, n_reuse=cohort.N_REUSE):
    """Censimento completo: esiti definitivi, guasti tecnici, non conclusi, riusi."""
    sims_dir = Path(sims_dir)
    states, records = {}, []
    for item in tasks:
        folder = sims_dir / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        analysis = run_state.read_json(folder / "analysis.json", {}) or {}
        state = status.get("state", "missing")
        states[item["task"]] = state
        record = {
            "task": item["task"], "row_id": item["row_id"], "split": item["split"],
            "mode": item["mode"], "state": state,
            "terminal": state in cohort_task.TERMINAL_STATES,
            "definitive": state in cohort_task.DEFINITIVE_OUTCOMES,
            "technical_failure": state in cohort_task.TECHNICAL_FAILURES,
            "review_required": state in TECHNICAL_REVIEW_STATES,
            "reason": (status.get("reason") or
                       (analysis.get("outcome") or {}).get("reason")),
            "anchored_bursts": (analysis.get("burst") or {}).get("anchored"),
            "no_bursts": state == "no_bursts_legitimate",
            "features_measured": bool(analysis.get("features")),
            "negative_rate_samples": (analysis.get("rate") or {}).get("negative_samples"),
            "trace_saved": bool(analysis.get("trace_saved")),
            "wall_seconds": status.get("wall_seconds"),
            "reuse_verified": (str(item["mode"]) == REUSE_MODE and
                               bool((run_state.read_json(
                                   folder / "identity_report.json", {}) or {}).get("ok"))),
        }
        for name in feature_names():
            record["feature." + name] = (analysis.get("features") or {}).get(name)
        records.append(record)
    counts = {}
    for state in states.values():
        counts[state] = counts.get(state, 0) + 1
    definitive = sorted(task for task, state in states.items()
                        if state in cohort_task.DEFINITIVE_OUTCOMES)
    technical = sorted(task for task, state in states.items()
                       if state in cohort_task.TECHNICAL_FAILURES)
    review = sorted(task for task, state in states.items()
                    if state in TECHNICAL_REVIEW_STATES)
    unfinished = sorted(task for task, state in states.items()
                        if state not in cohort_task.TERMINAL_STATES)
    modes = {}
    for item in tasks:
        modes[item["mode"]] = modes.get(item["mode"], 0) + 1
    reused_ok = sum(1 for record in records if record["reuse_verified"])
    return {
        "tasks": len(tasks), "states": counts, "modes": modes,
        "reused_verified": int(reused_ok),
        "definitive": len(definitive), "technical_failures": len(technical),
        "technical_review_required": review,
        "unfinished": len(unfinished),
        "definitive_tasks": definitive, "technical_tasks": technical,
        "unfinished_tasks": unfinished,
        "measured_features": sum(1 for record in records if record["features_measured"]),
        "no_bursts": sum(1 for record in records if record["no_bursts"]),
        "excluded_feature_domain": sum(1 for record in records
                                       if record["state"] == "excluded_feature_domain"),
        "insufficient_statistic": sum(1 for record in records
                                      if record["state"] == "insufficient_statistic"),
        "analysis_pending": sum(1 for record in records
                                if record["state"] in ("analysis_pending", "reused",
                                                       "prepared", "simulating",
                                                       "extracting", "starting")),
        "records": records,
    }


def feature_names():
    import feature_contract as fc
    return fc.FEATURES_4


def fitting_blockers(census):
    """Motivi per cui il fitting NON puo partire (nessuno silenzioso)."""
    blockers = []
    if census["technical_failures"]:
        blockers.append("guasti tecnici: " + str(census["technical_failures"]) + " task (" +
                        ", ".join(census["technical_tasks"][:5]) + ")")
    if census.get("technical_review_required"):
        blockers.append("task che richiedono revisione esplicita: " +
                        ", ".join(census["technical_review_required"][:5]))
    if census["unfinished"]:
        blockers.append("task non conclusi: " + str(census["unfinished"]))
    return blockers
