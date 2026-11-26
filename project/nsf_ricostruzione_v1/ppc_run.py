#!/usr/bin/env python3
"""PPC armonizzato: 20 circuiti x 3 semi x 2 rami = 120 simulazioni accoppiate.

Schema congelato:

- due rami: `controllo_ufficiale` (posterior ufficiale, mai addestrato qui) e
  `nsf6_ricostruito` (NSF6 addestrata da zero nella fase 1);
- i primi 20 campioni di ciascun ramo NELL'ORDINE DI ESTRAZIONE: nessun ordinamento
  per densita, nessuna selezione dei migliori;
- per ogni circuito 3 semi di simulazione fissi, gli stessi per i due rami
  (accoppiamento per indice di circuito e replica, dichiarato);
- seme di campionamento e semi di simulazione separati;
- un processo figlio per task, con limite di tempo per simulazione e limite
  globale con margine di finalizzazione; il report esce anche se il job finisce
  prima, e un run incompleto NON esce con 0.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import signal
import sys
import time
import traceback

import numpy as np
import pandas as pd

import feature_contract as fc
import plot_figures
import pool_runner
import prior_guard
import ppc_worker
import run_state

ARMS = ("controllo_ufficiale", "nsf6_ricostruito")
DEFAULT_SIM_SEEDS = (2026093011, 2026093012, 2026093013)
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_DEADLINE = 8
EXIT_INCOMPLETE = 9

TERMINAL_WORKER_STATES = frozenset(ppc_worker.TERMINAL_STATES)
DEFINITIVE_WORKER_STATES = frozenset(ppc_worker.DEFINITIVE_OUTCOMES)
TECHNICAL_WORKER_STATES = frozenset(ppc_worker.TECHNICAL_FAILURES)


class PpcError(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_arm_samples(csv_path, n_circuits, arm):
    """Prime `n_circuits` righe NELL'ORDINE DEL FILE: nessun riordino."""
    frame = pd.read_csv(csv_path)
    missing = [name for name in fc.THETA_NAMES if name not in frame.columns]
    if missing:
        raise PpcError("CSV del ramo " + arm + " senza i 28 parametri: " + ", ".join(missing))
    if len(frame) < n_circuits:
        raise PpcError("Campioni insufficienti per il ramo " + arm + ": " +
                       str(len(frame)) + " < " + str(n_circuits))
    head = frame.iloc[:n_circuits].copy()
    values = head[fc.THETA_NAMES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise PpcError("Campioni non finiti nel ramo " + arm)
    if "sample_index" in head.columns:
        order = head["sample_index"].to_numpy()
        if not np.array_equal(order, np.arange(n_circuits)):
            raise PpcError("Il ramo " + arm + " non rispetta l'ordine di estrazione")
    return head.reset_index(drop=True)


def build_plan(arm_rows, n_circuits, sim_seeds):
    """Piano dei 120 task: (ramo, circuito, replica, seme) con semi accoppiati."""
    if len(sim_seeds) < 1:
        raise PpcError("Serve almeno un seme di simulazione")
    plan = []
    for arm in ARMS:
        if arm not in arm_rows:
            raise PpcError("Ramo mancante nel piano: " + arm)
        for circuit in range(1, int(n_circuits) + 1):
            for replicate, seed in enumerate(sim_seeds):
                plan.append({"task": "%s_c%03d_s%d" % (arm, circuit, replicate),
                             "arm": arm, "circuit": int(circuit),
                             "replicate": int(replicate), "seed": int(seed)})
    identifiers = [item["task"] for item in plan]
    if len(set(identifiers)) != len(identifiers):
        raise PpcError("Identificatori di task duplicati nel piano")
    expected = len(ARMS) * int(n_circuits) * len(sim_seeds)
    if len(plan) != expected:
        raise PpcError("Piano incompleto: " + str(len(plan)) + " invece di " + str(expected))
    return plan


def pairing_report(plan):
    """Verifica dell'accoppiamento dei semi fra i due rami."""
    by_branch = {}
    for item in plan:
        by_branch.setdefault(item["arm"], {})[(item["circuit"], item["replicate"])] = \
            item["seed"]
    left, right = by_branch[ARMS[0]], by_branch[ARMS[1]]
    shared = set(left) & set(right)
    mismatched = [(key, left[key], right[key]) for key in sorted(shared)
                  if left[key] != right[key]]
    return {"paired_keys": len(shared), "mismatched_seeds": mismatched,
            "paired": not mismatched and len(shared) == len(left) == len(right)}


def prepare_tasks(run_root, plan, arm_rows, params_sim, prior_as_dict, fill_params_dict):
    """Scrive `params_input.pickle` e `status.json` per ogni task."""
    tasks = []
    for item in plan:
        folder = run_root / "candidates" / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        row = arm_rows[item["arm"]].iloc[item["circuit"] - 1]
        df_samples = pd.DataFrame([row[fc.THETA_NAMES].to_dict()], columns=fc.THETA_NAMES)
        params_run = fill_params_dict(params_sim, df_samples, prior_as_dict, 1)
        if isinstance(params_run, list):
            params_run = params_run[0]
        if not isinstance(params_run, dict) or "params_settings" not in params_run:
            raise PpcError("fill_params_dict non ha restituito un dizionario atteso")
        params_run["params_settings"]["random_seed"] = int(item["seed"])
        with (folder / "params_input.pickle").open("wb") as handle:
            pickle.dump(params_run, handle, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(folder / "status.json", {
            "state": "prepared", "arm": item["arm"], "circuit": item["circuit"],
            "replicate": item["replicate"], "random_seed": int(item["seed"]),
            "requested_duration_s": 200.1, "seed_key": "params_settings.random_seed"})
        tasks.append((item["task"], item))
    return tasks


def worker_command(code_dir, task_root, target_dir, params_pickle, item, cache_dir,
                   analysis_seed):
    return [sys.executable, "-u", str(Path(code_dir) / "ppc_worker.py"),
            "--folder", str(task_root / "candidates" / item["task"]),
            "--target-dir", str(target_dir), "--params", str(params_pickle),
            "--seed", str(item["seed"]), "--arm", item["arm"],
            "--circuit", str(item["circuit"]), "--replicate", str(item["replicate"]),
            "--cache", str(cache_dir), "--analysis-seed", str(analysis_seed)]


def collect_task_states(run_root, plan):
    states, records = {}, []
    for item in plan:
        folder = run_root / "candidates" / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        analysis = run_state.read_json(folder / "analysis.json", {}) or {}
        state = status.get("state", "missing")
        states[item["task"]] = state
        record = {
            "task": item["task"], "arm": item["arm"], "circuit": item["circuit"],
            "replicate": item["replicate"], "seed": item["seed"], "state": state,
            "terminal": state in TERMINAL_WORKER_STATES,
            "definitive": state in DEFINITIVE_WORKER_STATES,
            "technical_failure": state in TECHNICAL_WORKER_STATES,
            "trace_saved": bool((analysis.get("trace_saved")
                                 if analysis else status.get("trace_saved"))),
            "t_end_source": (analysis.get("t_end_contract") or {}).get("source")
            or status.get("t_end_source"),
            "actual_sim_time_s": status.get("actual_sim_time_s"),
            "early_stopped": status.get("early_stopped"),
            "worst_screening_error": analysis.get("worst_screening_error",
                                                  status.get("worst_screening_error")),
            "burst_count": analysis.get("burst_count"),
            "quality_state": (analysis.get("quality") or {}).get("state"),
            "comparison_state": ((analysis.get("quality") or {}).get("comparison") or
                                 {}).get("state"),
        }
        for name in fc.FEATURES_6:
            record["feature." + name] = (analysis.get("features") or {}).get(name)
        records.append(record)
    return states, records


def summarize_outcomes(states, pool_results=None):
    """Classifica gli esiti dei task: definitivi, fallimenti tecnici, non conclusi.

    Un esito DEFINITIVO e un risultato che si puo riportare (anche `insufficient_bursts`:
    significa che quel circuito non ha abbastanza burst per le 6 feature). Un
    FALLIMENTO TECNICO e un guasto del simulatore o dell'analisi (ritorno vuoto della
    libreria, durata non valida, feature non interpretabili): va contato e mostrato,
    e non puo produrre un successo aggregato.
    """
    pool_results = pool_results or []
    counts = {}
    for state in states.values():
        counts[state] = counts.get(state, 0) + 1
    definitive = sorted(task for task, state in states.items()
                        if state in DEFINITIVE_WORKER_STATES)
    technical = sorted(task for task, state in states.items()
                       if state in TECHNICAL_WORKER_STATES)
    unfinished = sorted(task for task, state in states.items()
                        if state not in TERMINAL_WORKER_STATES)
    crashed = sorted(result["task"] for result in pool_results
                     if result.get("task") in unfinished
                     and result.get("state") in ("failed", "timeout"))
    return {"states": counts, "definitive": len(definitive),
            "technical_failures": len(technical),
            "unfinished_or_missing": len(unfinished),
            "crashed_or_timed_out": crashed,
            "definitive_tasks": definitive, "technical_tasks": technical,
            "unfinished_tasks": unfinished}


def aggregate_exit_code(summary, deadline_hit=False, signal=None):
    """Exit code del PPC: 8 se non e completo, 9 se ci sono guasti tecnici, 0 solo pulito."""
    if summary["unfinished_or_missing"] or deadline_hit or signal:
        return EXIT_DEADLINE
    if summary["technical_failures"] or summary["crashed_or_timed_out"]:
        return EXIT_INCOMPLETE
    return EXIT_OK


def execute(args):
    run_root = Path(args.run).resolve()
    code_dir = Path(__file__).resolve().parent
    ppc_dir = run_root / "ppc"
    (ppc_dir / "candidates").mkdir(parents=True, exist_ok=True)
    (ppc_dir / "logs").mkdir(parents=True, exist_ok=True)
    with (ppc_dir / "execution.lock").open("x", encoding="utf-8") as handle:
        handle.write("pid=" + str(os.getpid()) + " utc=" + utc() + "\n")

    # Ordine di import AutoMIND richiesto e gia verificato: brian2, sim, poi utils.
    import brian2 as b2  # noqa: F401  (fallisce subito se non e l'ambiente HPC)
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import data_utils
    if not os.environ.get("SLURM_JOB_ID") and not args.allow_interactive:
        raise PpcError("Il PPC gira solo in un job SLURM (usare il launcher).")

    arm_rows = {arm: load_arm_samples(args.samples[arm], args.n_circuits, arm)
                for arm in ARMS}
    plan = build_plan(arm_rows, args.n_circuits, args.sim_seeds)
    pairing = pairing_report(plan)
    if not pairing["paired"]:
        raise PpcError("Semi non accoppiati fra i rami: " + json.dumps(pairing))

    prior, prior_sha, matched = prior_guard.load_prior(args.prior, args.prior_sha256,
                                                       require_match=True)
    if not matched:
        raise PpcError("Hash del prior non corrispondente")
    with Path(args.params).open("rb") as handle:
        params_sim = pickle.load(handle)
    tasks = prepare_tasks(ppc_dir, plan, arm_rows, params_sim, prior.as_dict,
                          data_utils.fill_params_dict)
    write_json(ppc_dir / "ppc_plan.json", {
        "utc": utc(), "arms": list(ARMS), "n_circuits": int(args.n_circuits),
        "sim_seeds": [int(s) for s in args.sim_seeds],
        "sampling_seed": int(args.draw_seed),
        "replicates": len(args.sim_seeds), "tasks": len(plan),
        "pairing": pairing,
        "selection_rule": ("primi 20 campioni nell'ordine di estrazione di ciascun "
                           "ramo: nessun ranking, nessuna selezione dei migliori"),
        "sampling_and_simulation_seeds_separate": True,
        "prior": {"path": str(Path(args.prior).resolve()), "sha256": prior_sha},
        "analysis_seed": int(args.analysis_seed),
        "per_simulation_walltime_s": float(args.per_sim_walltime),
        "report_reserve_s": float(args.report_reserve),
        "items": plan})

    deadline = None
    end_time = os.environ.get("SLURM_JOB_END_TIME")
    if end_time:
        try:
            deadline = float(end_time) - float(args.report_reserve)
        except ValueError:
            deadline = None
    control = {"deadline": deadline, "signal": None}

    def handler(signum, frame):
        name = signal.Signals(signum).name
        control["signal"] = name
        control["deadline"] = time.time() + 1.0
        try:
            run_state.record_signal(run_root, name, detail="ricevuto dal PPC")
        except Exception:
            pass

    installed = []
    for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            signal.signal(signum, handler)
            installed.append(name)
        except (ValueError, OSError, RuntimeError):
            continue

    state = {"state": "running", "started_utc": utc(), "tasks": len(plan),
             "workers": int(args.workers), "per_simulation_walltime_s":
             float(args.per_sim_walltime), "deadline_epoch": deadline,
             "signal_handlers": installed, "new_simulations": len(plan),
             "official_posterior_overwritten": False}
    write_json(ppc_dir / "ppc_status.json", state)

    cache_dir = ppc_dir / "brian2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    events = []

    def on_event(task_id, result):
        events.append(pool_runner.safe_event(result))
        write_json(ppc_dir / "ppc_status.json",
                   {**state, "state": "running", "finished_tasks": len(events),
                    "last_event": events[-1]})

    results = pool_runner.run_pool(
        tasks,
        lambda task_id, item: worker_command(code_dir, ppc_dir, args.target_dir,
                                             args.params, item, cache_dir,
                                             args.analysis_seed),
        ppc_dir / "logs", workers=args.workers,
        per_task_timeout=float(args.per_sim_walltime),
        deadline_epoch=lambda: control["deadline"], on_event=on_event)

    states, records = collect_task_states(ppc_dir, plan)
    table = pd.DataFrame(records)
    (ppc_dir / "metrics").mkdir(exist_ok=True)
    table.to_csv(ppc_dir / "metrics" / "candidates.csv", index=False)
    counts = {key: sum(1 for value in states.values() if value == key)
              for key in sorted(set(states.values()))}
    terminal = sum(1 for record in records if record["terminal"])
    not_run = len(plan) - terminal
    deadline_hit = any(result["state"] == "not_run_deadline" for result in results)
    pool_failures = [result for result in results if result["state"] == "failed"]

    figures = plot_figures.generate_all(ppc_dir, plan, records, Path(args.target_dir))
    report = {
        "utc": utc(), "tasks": len(plan), "terminal_tasks": terminal,
        "not_run_or_unfinished": not_run, "states": counts,
        "deadline_hit": bool(deadline_hit), "signal": control["signal"],
        "pool_failures": [{key: value for key, value in item.items() if key != "tail"}
                          for item in pool_failures],
        "pairing": pairing,
        "figures": figures,
        "design": ("20 circuiti per ramo nell'ordine di estrazione, 3 semi di "
                   "simulazione fissi e accoppiati fra i rami, 120 simulazioni."),
        "unselected_ppc_note": ("Nessuna selezione per densita: il PPC e diverso dalla "
                                "selezione per densita a fattore 200 del notebook."),
        "failures_reported": True,
        "interpretation": ("PPC armonizzato su un unico riferimento reale: diagnostica, "
                           "non validazione scientifica."),
    }
    write_json(ppc_dir / "ppc_report.json", report)
    write_json(ppc_dir / "ppc_status.json", {**state, "state": "finished",
                                            "finished_utc": utc(),
                                            "terminal_tasks": terminal,
                                            "states": counts})
    exit_code = EXIT_OK
    if deadline_hit or control["signal"] or not_run:
        exit_code = EXIT_DEADLINE
    if pool_failures:
        exit_code = exit_code or EXIT_INCOMPLETE
    report["exit_code"] = exit_code
    write_json(ppc_dir / "ppc_report.json", report)
    return exit_code


def parse_samples(values):
    out = {}
    for value in values:
        if "=" not in value:
            raise PpcError("--samples richiede il formato RAMO=percorso.csv: " + value)
        arm, path = value.split("=", 1)
        out[arm] = Path(path)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPC armonizzato 20x3x2.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--target-dir", required=True, type=Path)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--samples", action="append", required=True,
                        help="RAMO=percorso.csv (uno per ramo)")
    parser.add_argument("--n-circuits", type=int, default=20)
    parser.add_argument("--draw-seed", type=int, default=2026093002)
    parser.add_argument("--sim-seeds", type=str,
                        default=",".join(str(s) for s in DEFAULT_SIM_SEEDS))
    parser.add_argument("--analysis-seed", type=int, default=2026093003)
    parser.add_argument("--workers", type=int, default=pool_runner.environment_workers(4))
    parser.add_argument("--per-sim-walltime", type=float, default=3000.0)
    parser.add_argument("--report-reserve", type=float, default=900.0)
    parser.add_argument("--allow-interactive", action="store_true")
    args = parser.parse_args(argv)
    args.samples = parse_samples(args.samples)
    seeds = tuple(int(value) for value in str(args.sim_seeds).split(",") if value.strip())
    args.sim_seeds = seeds
    try:
        return execute(args)
    except Exception:
        ppc_dir = Path(args.run) / "ppc"
        ppc_dir.mkdir(parents=True, exist_ok=True)
        (ppc_dir / "ppc_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(ppc_dir / "ppc_status.json",
                   {"state": "failed", "utc": utc(),
                    "exception": traceback.format_exc()})
        try:
            import report_nsf
            report_nsf.collect(Path(args.run))
        except Exception:
            pass
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
