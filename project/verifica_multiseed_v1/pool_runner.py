#!/usr/bin/env python3
"""Pool di processi figli con limiti di tempo per singolo task e globali.

Perche esiste: il PPC lancia 120 simulazioni (20 circuiti x 3 semi x 2 rami). Un
limite di tempo per singola simulazione e un limite globale con margine di
finalizzazione sono entrambi obbligatori; nessun figlio deve restare orfano se il
job viene troncato o se la simulazione si blocca.

Ogni figlio gira in un gruppo di processi proprio (`start_new_session` su POSIX,
`CREATE_NEW_PROCESS_GROUP` su Windows) e viene chiuso con TERM e poi KILL, come in
`timeout_guard`. Il risultato di ogni task e serializzabile e va scritto dal
chiamante (qui viene restituito).
"""
import os
import subprocess
import time
from pathlib import Path

import timeout_guard

POLL_SECONDS = 0.2


class PoolError(ValueError):
    pass


def plan_workers(requested, tasks):
    workers = int(requested or 1)
    if workers < 1:
        raise PoolError("Numero di worker non valido: " + str(requested))
    return max(1, min(workers, max(1, len(tasks))))


def _popen_kwargs():
    return timeout_guard._popen_kwargs()


def _kill(process, pgid, grace_s):
    timeout_guard._kill_tree(process, grace_s, pgid)


def run_pool(tasks, command_for, log_dir, workers=1, per_task_timeout=1800.0,
             deadline_epoch=None, grace_s=10.0, poll_s=POLL_SECONDS, on_event=None,
             cwd=None, env=None):
    """Esegue i task con concorrenza limitata; restituisce l'esito di ognuno.

    Esiti possibili: `ok`, `failed`, `timeout`, `not_run_deadline`.
    """
    tasks = list(tasks)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = plan_workers(workers, tasks)
    results = {}
    order = [task[0] for task in tasks]
    pending = list(tasks)
    running = {}
    stopped_for_deadline = False
    def deadline_reached():
        value = deadline_epoch() if callable(deadline_epoch) else deadline_epoch
        return value is not None and time.time() >= float(value)
    while pending or running:
        while pending and len(running) < workers and not stopped_for_deadline:
            if deadline_reached():
                stopped_for_deadline = True
                break
            task_id, payload = pending.pop(0)
            command = [str(part) for part in command_for(task_id, payload)]
            log_path = log_dir / (str(task_id) + ".log")
            log = log_path.open("wb")
            started = time.monotonic()
            try:
                process = subprocess.Popen(command, cwd=str(cwd) if cwd else None, env=env,
                                           stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, **_popen_kwargs())
            except OSError as exc:
                log.close()
                results[task_id] = {"task": task_id, "state": "failed", "started": started,
                                    "elapsed_s": 0.0, "returncode": None,
                                    "log": str(log_path),
                                    "error": type(exc).__name__ + ": " + str(exc)}
                if on_event:
                    on_event(task_id, results[task_id])
                continue
            running[task_id] = {"process": process, "log": log, "log_path": log_path,
                                "started": started, "payload": payload,
                                "timeout_s": float(per_task_timeout)}
        if not running:
            if stopped_for_deadline:
                for task_id, _ in pending:
                    results[task_id] = {"task": task_id, "state": "not_run_deadline",
                                        "elapsed_s": 0.0, "returncode": None,
                                        "note": "tempo globale esaurito prima dell'avvio"}
                    if on_event:
                        on_event(task_id, results[task_id])
                pending = []
            continue
        time.sleep(poll_s)
        for task_id in list(running):
            entry = running[task_id]
            process = entry["process"]
            returncode = process.poll()
            elapsed = time.monotonic() - entry["started"]
            if returncode is None and elapsed >= entry["timeout_s"]:
                _kill(process, process.pid, grace_s)
                returncode = process.poll()
                entry["log"].close()
                del running[task_id]
                results[task_id] = {"task": task_id, "state": "timeout",
                                    "elapsed_s": elapsed, "returncode": returncode,
                                    "timeout_s": entry["timeout_s"],
                                    "log": str(entry["log_path"])}
                if on_event:
                    on_event(task_id, results[task_id])
                continue
            if returncode is None and deadline_reached():
                _kill(process, process.pid, grace_s)
                returncode = process.poll()
                entry["log"].close()
                del running[task_id]
                results[task_id] = {"task": task_id, "state": "timeout",
                                    "elapsed_s": elapsed, "returncode": returncode,
                                    "timeout_s": entry["timeout_s"],
                                    "log": str(entry["log_path"]),
                                    "reason": "limite globale del job"}
                if on_event:
                    on_event(task_id, results[task_id])
                stopped_for_deadline = True
                continue
            if returncode is None:
                continue
            entry["log"].close()
            del running[task_id]
            results[task_id] = {
                "task": task_id, "state": "ok" if returncode == 0 else "failed",
                "elapsed_s": elapsed, "returncode": returncode,
                "log": str(entry["log_path"]),
                "tail": timeout_guard.tail_lines(entry["log_path"]) if returncode else ""}
            if on_event:
                on_event(task_id, results[task_id])
    return [results[task_id] for task_id in order]


def safe_event(payload):
    """Rende serializzabile un evento di pool (nessun oggetto processo)."""
    return {key: value for key, value in payload.items()
            if key in ("task", "state", "elapsed_s", "returncode", "timeout_s", "log",
                       "note", "reason", "error", "tail")}

def environment_workers(default=1):
    for key in ("SLURM_CPUS_PER_TASK", "NSF_PPC_WORKERS"):
        value = os.environ.get(key)
        if value:
            try:
                return max(1, int(float(value)))
            except ValueError:
                continue
    return int(default)
