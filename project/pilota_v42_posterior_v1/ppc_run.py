#!/usr/bin/env python3
"""PPC del pilota: primi 4 circuiti per fit e condizione eleggibile, 2 semi ciascuno.

Schema congelato:

* per ogni fit (i due NSF4 addestrati) e ogni condizione eleggibile (al massimo le
  tre a priorita fissa) si prendono i primi QUATTRO campioni nell'ordine di
  estrazione; nessuna selezione per densita e nessuna scelta del circuito migliore;
* due semi di simulazione NUOVI e accoppiati FRA i fit (stesso indice di replica,
  non necessariamente lo stesso circuito);
* totale massimo 2 fit x 3 condizioni x 4 circuiti x 2 semi = 48 simulazioni
  nuove, tutte a 200.1 s, con la stessa osservazione e lo stesso backend del
  training;
* tutti i task pianificati restano al denominatore, anche se falliscono o non
  partono: il report mostra gli esiti e le figure includono i fallimenti.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

import feature_contract as fc
import plot_figures
import run_state
import task_pool

DRAWS_PER_CONDITION = 4
# Due COPPIE fresche (random_seed, batch_seed). L'indice di replica sceglie la
# coppia; l'offset dipende da (condizione, circuito, replica) quindi i circuiti
# hanno semi distinti, e i due fit condividono la stessa coppia per la stessa
# terna (accoppiamento fra fit).
SIM_SEED_PAIRS = ((202610181, 202610281), (202610182, 202610282))
SEED_OFFSET_MODULUS = 100000
MAX_TASKS = 48
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_DEADLINE = 8
EXIT_TECHNICAL = 9

DEFINITIVE = ("analyzed", "no_bursts_legitimate", "insufficient_bursts", "early_stopped")
DEFINITIVE = DEFINITIVE + ("insufficient_statistic", "excluded_feature_domain")
TECHNICAL = ("simulation_error", "simulator_empty_return", "duration_mismatch",
             "duration_contract_mismatch", "missing_features", "features_out_of_domain",
             "reuse_mismatch", "observation_error", "timeout_review_required",
             "crash_review_required")
TERMINAL = DEFINITIVE + TECHNICAL


class PpcError(RuntimeError):
    pass


def task_pool_persist(ppc_dir, plan, results):
    """Scrive l'esito del pool nello stato di ogni candidato (riuso del censimento)."""
    import cohort_pipeline
    return cohort_pipeline.persist_pool_outcomes(Path(ppc_dir) / "candidates", plan,
                                                 results)


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    run_state.write_json(Path(path), payload)


def load_fit_samples(samples_root, fit, target, n_rows):
    """Prime `n_rows` righe NELL'ORDINE DEL FILE: nessun riordino."""
    path = Path(samples_root) / fit / target / "samples_physical.csv"
    if not path.is_file():
        raise PpcError("Campioni assenti per il fit " + fit + " e la condizione " +
                       target + ": " + str(path))
    frame = pd.read_csv(path)
    missing = [name for name in fc.THETA_NAMES if name not in frame.columns]
    if missing:
        raise PpcError("CSV senza i 28 parametri: " + ", ".join(missing[:4]))
    if len(frame) < n_rows:
        raise PpcError("Campioni insufficienti per " + fit + "/" + target + ": " +
                       str(len(frame)) + " < " + str(n_rows))
    head = frame.iloc[:int(n_rows)].copy()
    values = head[fc.THETA_NAMES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise PpcError("Campioni non finiti in " + fit + "/" + target)
    if "sample_index" in head.columns and not np.array_equal(
            head["sample_index"].to_numpy(), np.arange(int(n_rows))):
        raise PpcError("Il CSV di " + fit + "/" + target +
                       " non rispetta l'ordine di estrazione")
    return head.reset_index(drop=True)


def seed_pair(target, draw_index, replicate, pairs=SIM_SEED_PAIRS):
    """Coppia (random, batch) distinta per circuito, identica fra i fit."""
    digest = hashlib.sha256(
        ("pilota_v42|%s|%d|%d" % (str(target), int(draw_index), int(replicate))
         ).encode("utf-8")).hexdigest()
    offset = int(digest[:8], 16) % SEED_OFFSET_MODULUS
    base_random, base_batch = pairs[int(replicate)]
    return int(base_random) + offset, int(base_batch) + offset


def build_plan(fits, targets, draws=DRAWS_PER_CONDITION, pairs=SIM_SEED_PAIRS):
    """Piano dei task con coppie di semi accoppiate fra i fit e conteggio <= 48."""
    plan = []
    for fit in fits:
        for target in targets:
            for draw in range(1, int(draws) + 1):
                for replicate in range(len(pairs)):
                    random_seed, batch_seed = seed_pair(target, draw, replicate, pairs)
                    plan.append({
                        "task": "%s_%s_d%d_s%d" % (fit, target, draw, replicate),
                        "fit": fit, "arm": fit, "target": target,
                        "draw_index": int(draw), "replicate": int(replicate),
                        "seed": int(random_seed), "batch_seed": int(batch_seed),
                        "row_in_csv": int(draw) - 1})
    identifiers = [item["task"] for item in plan]
    if len(set(identifiers)) != len(identifiers):
        raise PpcError("Identificatori di task duplicati nel piano")
    if len(plan) > MAX_TASKS:
        raise PpcError("Piano con " + str(len(plan)) + " task: il massimo dichiarato e " +
                       str(MAX_TASKS))
    return plan


def pairing_report(plan, pairs=SIM_SEED_PAIRS):
    """Verifica: coppie identiche fra i fit, distinte fra i circuiti."""
    by_index, by_pair = {}, {}
    for item in plan:
        key = (item["target"], item["draw_index"], item["replicate"])
        by_index.setdefault(key, {})[item["fit"]] = (item["seed"], item["batch_seed"])
        by_pair.setdefault(key, set()).add((item["seed"], item["batch_seed"]))
    mismatched = []
    for key, mapping in sorted(by_index.items()):
        if len(set(mapping.values())) != 1:
            mismatched.append({"key": list(key),
                               "seeds": sorted(str(value) for value in
                                               set(mapping.values()))})
    pairs_used = sorted({value for values in by_pair.values() for value in values})
    by_draw = {}
    for key, values in sorted(by_pair.items()):
        by_draw.setdefault(key[:2], set()).update(values)
    odd_draws = {str(key): sorted(str(value) for value in values)
                 for key, values in by_draw.items() if len(values) != len(pairs)}
    return {"combinations": len(by_index), "mismatched": mismatched,
            "paired": not mismatched,
            "distinct_seed_pairs": len(pairs_used),
            "draws_with_unexpected_pair_count": odd_draws,
            "expected_pairs_per_draw": len(pairs),
            "seed_space": {"random": sorted({value[0] for value in pairs_used})[:5],
                           "batch": sorted({value[1] for value in pairs_used})[:5]},
            "rule": ("coppie (random, batch) fresche per indice di replica, identiche "
                     "fra i fit per la stessa (condizione, circuito, replica), distinte "
                     "fra i circuiti")}


def prepare_tasks(ppc_dir, plan, rows, draws):
    tasks = []
    for item in plan:
        folder = Path(ppc_dir) / "candidates" / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        frame = rows[(item["fit"], item["target"])]
        theta = frame.iloc[item["row_in_csv"]][fc.THETA_NAMES].to_dict()
        payload = {"task": item["task"], "arm": item["arm"], "fit": item["fit"],
                   "target": item["target"], "draw_index": item["draw_index"],
                   "replicate": item["replicate"], "seed": item["seed"],
                   "batch_seed": item["batch_seed"],
                   "theta": [float(theta[name]) for name in fc.THETA_NAMES],
                   "requested_duration_s": 200.1,
                   "drawing_rule": ("campione in posizione draw_index-1 nell'ordine di "
                                    "estrazione: nessuna selezione per densita")}
        write_json(folder / "task.json", payload)
        status = run_state.read_json(folder / "status.json", {}) or {}
        if status.get("state") not in TERMINAL:
            write_json(folder / "status.json", {
                "state": "prepared", "arm": item["arm"], "target": item["target"],
                "draw_index": item["draw_index"], "seed": item["seed"]})
        tasks.append((item["task"], item))
    return tasks


def worker_command(code_dir, ppc_dir, args, cache_dir):
    def build(task_id, item):
        return [sys.executable, "-u", str(Path(code_dir) / "ppc_task.py"),
                "--folder", str(Path(ppc_dir) / "candidates" / task_id),
                "--options", str(args.options), "--params", str(args.params),
                "--prior", str(args.prior), "--prior-sha256", args.prior_sha256,
                "--cache", str(cache_dir)]
    return build


def collect(ppc_dir, plan):
    ppc_dir = Path(ppc_dir)
    states, records = {}, []
    for item in plan:
        folder = ppc_dir / "candidates" / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        analysis = run_state.read_json(folder / "analysis.json", {}) or {}
        state = status.get("state", "missing")
        states[item["task"]] = state
        record = {
            "task": item["task"], "fit": item["fit"], "arm": item["arm"],
            "target": item["target"], "draw_index": item["draw_index"],
            "replicate": item["replicate"], "seed": item["seed"], "state": state,
            "terminal": state in TERMINAL, "definitive": state in DEFINITIVE,
            "technical_failure": state in TECHNICAL,
            "batch_seed": (json.loads((folder / "task.json").read_text(encoding="utf-8"))
                           .get("batch_seed")
                           if (folder / "task.json").is_file() else None),
            "reason": status.get("reason") or (analysis.get("outcome") or {}).get("reason"),
            "anchored_bursts": (analysis.get("burst") or {}).get("anchored"),
            "negative_rate_samples": (analysis.get("rate") or {}).get("negative_samples"),
            "trace_saved": bool(analysis.get("trace_saved")),
        }
        for name in fc.FEATURES_4:
            record["feature." + name] = (analysis.get("features") or {}).get(name)
        records.append(record)
    counts = {}
    for state in states.values():
        counts[state] = counts.get(state, 0) + 1
    return states, records, counts


def feature_spread(records):
    """Variabilita predittiva delle quattro feature per fit e condizione.

    E la dispersione fra i circuiti e i semi SIMULATI con lo stesso backend e la
    stessa osservazione del training: descrive quanto varia la previsione, non
    una significativita biologica.
    """
    groups = {}
    for record in records:
        key = (str(record["fit"]), str(record["target"]))
        entry = groups.setdefault(key, {"fit": record["fit"], "target": record["target"],
                                        "tasks": 0, "analyzed": 0,
                                        "legitimate_exclusions": 0,
                                        "technical_failures": 0, "features": {}})
        entry["tasks"] += 1
        if record["state"] == "analyzed":
            entry["analyzed"] += 1
        elif record["technical_failure"]:
            entry["technical_failures"] += 1
        else:
            entry["legitimate_exclusions"] += 1
        for name in fc.FEATURES_4:
            value = record.get("feature." + name)
            if value is not None and np.isfinite(float(value)):
                entry["features"].setdefault(name, []).append(float(value))
    out = []
    for key in sorted(groups):
        entry = groups[key]
        summary = {}
        for name in fc.FEATURES_4:
            values = entry["features"].get(name) or []
            summary[name] = {
                "n": len(values),
                "min": float(np.min(values)) if values else None,
                "median": float(np.median(values)) if values else None,
                "max": float(np.max(values)) if values else None,
                "spread": (float(np.max(values) - np.min(values)) if values else None),
            }
        out.append({"fit": entry["fit"], "target": entry["target"],
                    "tasks": entry["tasks"], "analyzed": entry["analyzed"],
                    "legitimate_exclusions": entry["legitimate_exclusions"],
                    "technical_failures": entry["technical_failures"],
                    "feature_summary": summary})
    return {"groups": out,
            "interpretation": ("dispersione predittiva fra circuiti e semi simulati: "
                               "descrittiva, senza significativita biologica formale")}


def execute(args):
    run_root = Path(args.run).resolve()
    code_dir = Path(__file__).resolve().parent
    ppc_dir = run_root / "ppc"
    (ppc_dir / "candidates").mkdir(parents=True, exist_ok=True)
    (ppc_dir / "logs").mkdir(parents=True, exist_ok=True)
    context = json.loads((run_root / "real" / "inputs_summary.json").read_text(
        encoding="utf-8"))
    eligible = json.loads((run_root / "real" / "support_gate.json").read_text(
        encoding="utf-8"))
    labels = [item["label"] for item in eligible["eligible"]]
    if not labels:
        raise PpcError("Nessuna condizione eleggibile: il PPC non parte (nessun "
                       "bersaglio forzato dentro il posterior)")
    fits = list(args.fits)
    rows = {}
    for fit in fits:
        for label in labels:
            rows[(fit, label)] = load_fit_samples(args.samples_root, fit, label,
                                                  DRAWS_PER_CONDITION)
    plan = build_plan(fits, labels, DRAWS_PER_CONDITION, tuple(args.seed_pairs))
    pairing = pairing_report(plan, tuple(args.seed_pairs))
    if not pairing["paired"]:
        raise PpcError("Semi non accoppiati fra i fit: " + json.dumps(pairing))
    if pairing["distinct_seed_pairs"] != len(args.seed_pairs) * \
            len({(item["target"], item["draw_index"]) for item in plan}):
        raise PpcError("Coppie di semi non distinte fra i circuiti: " +
                       json.dumps(pairing))
    tasks = prepare_tasks(ppc_dir, plan, rows, DRAWS_PER_CONDITION)
    write_json(ppc_dir / "ppc_plan.json", {
        "utc": utc(), "fits": fits, "targets": labels,
        "targets_detail": eligible["eligible"], "targets_skipped": eligible["skipped"],
        "context": {key: context.get(key) for key in
                    ("inputs_source", "primary_block_index", "priority_order")},
        "draws_per_condition": DRAWS_PER_CONDITION,
        "seed_pairs": [list(pair) for pair in args.seed_pairs],
        "tasks": len(plan), "max_tasks": MAX_TASKS, "pairing": pairing,
        "selection_rule": ("primi 4 campioni nell'ordine di estrazione per ogni fit e "
                           "condizione eleggibile: nessuna selezione per densita"),
        "items": plan})
    deadline_callback = getattr(args, "deadline_callback", None)
    stop_callback = getattr(args, "stop_callback", None)
    deadline = None
    if callable(deadline_callback):
        deadline = float(deadline_callback())
    else:
        end_time = os.environ.get("SLURM_JOB_END_TIME")
        if end_time:
            try:
                deadline = float(end_time) - float(args.report_reserve)
            except ValueError:
                deadline = None
    cache_dir = ppc_dir / "brian2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    control = {"deadline": deadline, "signal": None, "stopped": False}

    def handler(signum, frame):
        import signal as _signal
        control["signal"] = _signal.Signals(signum).name
        control["stopped"] = True
        control["deadline"] = time.time() + 1.0

    for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        signum = getattr(__import__("signal"), name, None)
        if signum is None:
            continue
        try:
            __import__("signal").signal(signum, handler)
        except (ValueError, OSError, RuntimeError):
            continue
    events = []

    def on_event(task_id, result):
        events.append(task_pool.safe_event(result))
        write_json(ppc_dir / "ppc_status.json", {
            "state": "running", "finished_tasks": len(events),
            "tasks": len(plan), "last_event": events[-1], "utc": utc()})

    pending = [(task_id, item) for task_id, item in tasks
               if (run_state.read_json(ppc_dir / "candidates" / task_id /
                                       "status.json", {}) or {}).get("state") not in TERMINAL]
    results = []
    if pending:
        def should_stop():
            return bool(control["stopped"] or (callable(stop_callback) and
                                              stop_callback()))

        results = task_pool.run_pool(
            pending, worker_command(code_dir, ppc_dir, args, cache_dir),
            ppc_dir / "logs", workers=int(args.workers),
            per_task_timeout=float(args.per_sim_walltime),
            deadline=lambda: control["deadline"], stop=should_stop,
            on_event=on_event)
        task_pool_persist(ppc_dir, plan, results)
    states, records, counts = collect(ppc_dir, plan)
    table = pd.DataFrame(records)
    (ppc_dir / "metrics").mkdir(exist_ok=True)
    table.to_csv(ppc_dir / "metrics" / "candidates.csv", index=False)
    terminal = sum(1 for record in records if record["terminal"])
    technical = sorted(record["task"] for record in records
                       if record["technical_failure"])
    unfinished = sorted(record["task"] for record in records if not record["terminal"])
    deadline_hit = any(result.get("state") == "not_run_deadline" for result in results)
    figures = plot_figures.generate_all(ppc_dir, plan, records, run_root / "real")
    spread = feature_spread(records)
    exit_code = EXIT_OK
    if unfinished or deadline_hit or control["signal"]:
        exit_code = EXIT_DEADLINE
    if technical:
        exit_code = EXIT_TECHNICAL
    report = {
        "utc": utc(), "tasks": len(plan), "terminal_tasks": terminal,
        "unfinished_or_missing": len(unfinished), "states": counts,
        "technical_failures": len(technical), "technical_tasks": technical,
        "unfinished_tasks": unfinished, "deadline_hit": bool(deadline_hit),
        "signal": control["signal"], "pairing": pairing, "figures": figures,
        "figure_errors": (figures or {}).get("errors", {}),
        "predictive_variation": spread,
        "targets": labels, "fits": fits,
        "design": ("fino a 2 fit x 3 condizioni x 4 circuiti x 2 semi = " +
                   str(len(plan)) + " simulazioni nuove a 200.1 s"),
        "failures_in_denominator": True,
        "interpretation": ("PPC su un solo organoide e un solo registro per condizione: "
                           "diagnostica esplorativa, non validazione scientifica. Il "
                           "bersaglio reale e condizionato dal QC del simulatore, e le "
                           "etichette delle condizioni sono provvisorie."),
    }
    write_json(ppc_dir / "ppc_report.json", report)
    write_json(ppc_dir / "job_exit_ppc.json", {
        "exit_code": int(exit_code), "state": counts, "utc": utc(),
        "terminal_tasks": terminal, "tasks": len(plan),
        "incomplete": int(exit_code) != 0})
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPC del pilota (≤48 simulazioni).")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--options", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--samples-root", required=True, type=Path)
    parser.add_argument("--fits", type=str, default="fit1,fit2")
    parser.add_argument("--seed-pairs", type=str,
                        default=";".join("%d,%d" % pair for pair in SIM_SEED_PAIRS),
                        help="coppie random,batch separate da ';'")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--per-sim-walltime", type=float, default=3600.0)
    parser.add_argument("--report-reserve", type=float, default=900.0)
    args = parser.parse_args(argv)
    args.fits = [value.strip() for value in str(args.fits).split(",") if value.strip()]
    pairs = []
    for chunk in str(args.seed_pairs).split(";"):
        if not chunk.strip():
            continue
        parts = [value.strip() for value in chunk.split(",")]
        if len(parts) != 2:
            raise PpcError("--seed-pairs richiede coppie `random,batch`: " + chunk)
        pairs.append((int(parts[0]), int(parts[1])))
    if not pairs:
        raise PpcError("Serve almeno una coppia di semi")
    args.seed_pairs = tuple(pairs)
    if not args.workers:
        args.workers = task_pool.environment_workers(8)
    try:
        return execute(args)
    except Exception:
        ppc_dir = Path(args.run).resolve() / "ppc"
        ppc_dir.mkdir(parents=True, exist_ok=True)
        (ppc_dir / "ppc_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(ppc_dir / "job_exit_ppc.json",
                   {"exit_code": EXIT_ERROR, "incomplete": True, "utc": utc()})
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
