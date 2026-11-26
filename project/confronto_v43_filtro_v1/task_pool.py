#!/usr/bin/env python3
"""Pool di processi figli con chiusura GARANTITA e stop cooperativo.

Sostituisce `pool_runner` (che resta congelato e non viene modificato) per tre
difetti concreti trovati nella revisione:

1. `pool_runner.run_pool` non ha un `try/finally`: se `on_event` o qualunque altro
   codice solleva un'eccezione, i figli in esecuzione restano orfani;
2. un timeout o un crash del figlio non lasciava traccia nello stato del task, che
   alla ripresa veniva silenziosamente rimesso in coda;
3. mancava uno stop cooperativo: il pool sapeva solo "scadenza", non "stop
   richiesto".

Qui ogni figlio gira in un gruppo di processi proprio (POSIX: nuova sessione;
Windows: nuovo gruppo) e viene chiuso con TERM e poi KILL dal `finally` esterno,
qualunque cosa succeda. Gli esiti sono distinti e serializzabili:

* `ok`, `failed`            -> il figlio ha deciso (codice di uscita);
* `timeout`                 -> limite per task superato (guasto tecnico da rivedere);
* `interrupted`             -> stop richiesto: il task puo essere ripreso;
* `not_run_deadline`        -> scadenza globale prima dell'avvio (riprendibile);
* `not_run_stop`            -> stop richiesto prima dell'avvio (riprendibile);
* `orphan_cleaned`          -> il leader era morto ma restavano discendenti.
"""
import os
import subprocess
import time
from pathlib import Path

POLL_SECONDS = 0.2
TERMINATE_GRACE_SECONDS = 10.0


class PoolError(ValueError):
    pass


def _popen_kwargs():
    if os.name == "posix":
        return {"start_new_session": True}
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags}


def _killpg_quiet(pid, sig):
    if os.name != "posix" or not pid:
        return False
    try:
        os.killpg(int(pid), sig)
        return True
    except OSError:
        return False


def _group_alive(pid):
    if os.name != "posix" or not pid:
        return False
    try:
        os.killpg(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _taskkill(pid, force=False):
    command = ["taskkill", "/PID", str(pid), "/T"]
    if force:
        command.append("/F")
    try:
        subprocess.run(command, capture_output=True, check=False)
    except OSError:
        pass


def kill_tree(process, grace_s=TERMINATE_GRACE_SECONDS):
    """TERM all'albero, attesa breve, poi KILL. Restituisce True se erano vivi."""
    pid = process.pid
    if os.name == "posix":
        _killpg_quiet(pid, 15) or _terminate(process)
    else:
        _taskkill(pid, force=False) or _terminate(process)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        _killpg_quiet(pid, 9) or _kill(process)
    else:
        _taskkill(pid, force=True) or _kill(process)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass


def _terminate(process):
    try:
        process.terminate()
        return True
    except OSError:
        return False


def _kill(process):
    try:
        process.kill()
        return True
    except OSError:
        return False


def _deadline_value(deadline):
    if deadline is None:
        return None
    value = deadline() if callable(deadline) else deadline
    return None if value is None else float(value)


def plan_workers(requested, tasks):
    workers = int(requested or 1)
    if workers < 1:
        raise PoolError("Numero di worker non valido: " + str(requested))
    return max(1, min(workers, max(1, len(tasks))))


def environment_workers(default=1):
    for key in ("SLURM_CPUS_PER_TASK", "PILOTA_WORKERS"):
        value = os.environ.get(key)
        if value:
            try:
                return max(1, int(float(value)))
            except ValueError:
                continue
    return int(default)


def tail_lines(path, lines=12, max_chars=2000):
    path = Path(path)
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tail = "\n".join([line for line in text.splitlines() if line.strip()][-lines:])
    return tail[-max_chars:]


def run_pool(tasks, command_for, log_dir, workers=1, per_task_timeout=1800.0,
             deadline=None, stop=None, grace_s=TERMINATE_GRACE_SECONDS,
             poll_s=POLL_SECONDS, on_event=None, cwd=None, env=None):
    """Esegue i task con concorrenza limitata; nessun figlio resta orfano."""
    tasks = list(tasks)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = plan_workers(workers, tasks)
    results = {}
    order = [task[0] for task in tasks]
    pending = list(tasks)
    running = {}
    stopped = False
    deadline_hit = False

    def stopped_now():
        return bool(stop is not None and stop())

    try:
        while pending or running:
            while pending and len(running) < workers and not stopped and not deadline_hit:
                if stopped_now():
                    stopped = True
                    break
                if _deadline_value(deadline) is not None and \
                        time.time() >= _deadline_value(deadline):
                    deadline_hit = True
                    break
                task_id, payload = pending.pop(0)
                command = [str(part) for part in command_for(task_id, payload)]
                log_path = log_dir / (str(task_id) + ".log")
                log = log_path.open("wb")
                started = time.monotonic()
                try:
                    process = subprocess.Popen(
                        command, cwd=str(cwd) if cwd else None, env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        **_popen_kwargs())
                except OSError as exc:
                    log.close()
                    result = {"task": task_id, "state": "failed", "elapsed_s": 0.0,
                              "returncode": None, "log": str(log_path),
                              "error": type(exc).__name__ + ": " + str(exc)}
                    results[task_id] = result
                    if on_event:
                        on_event(task_id, result)
                    continue
                running[task_id] = {"process": process, "log": log, "log_path": log_path,
                                    "started": started, "payload": payload,
                                    "timeout_s": float(per_task_timeout)}
            if not running:
                if stopped or deadline_hit:
                    for task_id, _payload in pending:
                        results[task_id] = {
                            "task": task_id,
                            "state": "not_run_stop" if stopped else "not_run_deadline",
                            "elapsed_s": 0.0, "returncode": None,
                            "note": ("stop richiesto prima dell'avvio" if stopped else
                                     "tempo globale esaurito prima dell'avvio")}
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
                if returncode is None and stopped_now():
                    stopped = True
                    kill_tree(process, grace_s)
                    entry["log"].close()
                    del running[task_id]
                    results[task_id] = {"task": task_id, "state": "interrupted",
                                        "elapsed_s": elapsed,
                                        "returncode": process.poll(),
                                        "log": str(entry["log_path"]),
                                        "note": ("stop richiesto: chiuso l'albero del "
                                                 "processo, task riprendibile")}
                    if on_event:
                        on_event(task_id, results[task_id])
                    continue
                if returncode is None and elapsed >= entry["timeout_s"]:
                    kill_tree(process, grace_s)
                    entry["log"].close()
                    del running[task_id]
                    results[task_id] = {
                        "task": task_id, "state": "timeout", "elapsed_s": elapsed,
                        "returncode": process.poll(), "timeout_s": entry["timeout_s"],
                        "log": str(entry["log_path"]),
                        "tail": tail_lines(entry["log_path"]),
                        "note": ("limite per task superato: guasto tecnico da rivedere, "
                                 "nessun ritentativo automatico")}
                    if on_event:
                        on_event(task_id, results[task_id])
                    continue
                value = _deadline_value(deadline)
                if returncode is None and value is not None and time.time() >= value:
                    deadline_hit = True
                    kill_tree(process, grace_s)
                    entry["log"].close()
                    del running[task_id]
                    results[task_id] = {"task": task_id, "state": "timeout",
                                        "elapsed_s": elapsed,
                                        "returncode": process.poll(),
                                        "timeout_s": entry["timeout_s"],
                                        "log": str(entry["log_path"]),
                                        "reason": "limite globale del job"}
                    if on_event:
                        on_event(task_id, results[task_id])
                    continue
                if returncode is None:
                    continue
                entry["log"].close()
                del running[task_id]
                results[task_id] = {
                    "task": task_id,
                    "state": "ok" if returncode == 0 else "failed",
                    "elapsed_s": elapsed, "returncode": returncode,
                    "log": str(entry["log_path"]),
                    "tail": tail_lines(entry["log_path"]) if returncode else ""}
                if on_event:
                    on_event(task_id, results[task_id])
    finally:
        # Nessun figlio orfano: qualunque eccezione, stop o ritorno chiude l'albero.
        for task_id, entry in list(running.items()):
            kill_tree(entry["process"], grace_s)
            try:
                entry["log"].close()
            except OSError:
                pass
            results.setdefault(task_id, {
                "task": task_id, "state": "interrupted",
                "elapsed_s": time.monotonic() - entry["started"],
                "returncode": None, "log": str(entry["log_path"]),
                "note": ("chiuso dal finally del pool (eccezione o uscita anticipata): "
                         "task riprendibile")})
        for task_id, entry in list(running.items()):
            if os.name == "posix" and _group_alive(entry["process"].pid):
                results[task_id]["orphan_cleaned"] = True
    return [results[task_id] for task_id in order]


def safe_event(payload):
    """Evento serializzabile (nessun oggetto processo)."""
    keys = ("task", "state", "elapsed_s", "returncode", "timeout_s", "log", "note",
            "reason", "error", "tail", "orphan_cleaned")
    return {key: value for key, value in payload.items() if key in keys}
