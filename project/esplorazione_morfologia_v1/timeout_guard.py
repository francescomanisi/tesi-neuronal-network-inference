#!/usr/bin/env python3
"""Esecuzione limitata nel tempo di stadi figli, con pulizia garantita.

Perche esiste: nel v1 il selftest invocava il campionamento per rejection
(`DirectPosterior.sample`) che ha accettato 0.000% dei campioni e ha consumato
tutto il limite Slurm senza mai tornare. Un limite di tempo "nel processo" non
basta: se il codice bloccato e in una libreria, l'unica garanzia e uccidere il
processo figlio (e i suoi discendenti). Qui lo stadio gira in un processo separato
con un budget di tempo duro, il suo stdout/stderr finisce in un log durevole e
l'esito e scritto in `stages/<nome>.json`.

Pulizia garantita:

- il figlio gira in una sessione/gruppo proprio (`start_new_session`, oppure
  `CREATE_NEW_PROCESS_GROUP` su Windows);
- il ciclo di attesa e dentro `try/finally`: qualunque eccezione, interruzione o
  limite scaduto chiude l'albero del figlio;
- se il leader e' morto ma il gruppo ha ancora membri (discendenti orfani), su
  POSIX il gruppo viene comunque chiuso con SIGKILL;
- una richiesta di stop (TERM/USR1 dal launcher) interrompe lo stadio attivo e
  lascia una registrazione durabile in `stages/<nome>_interrupted.json`.

Limite dichiarato: i segnali sono gestiti a livello Python/finally, quindi non
promettono una chiusura "gentile" di codice nativo che non restituisce il
controllo all'interprete. La protezione esterna (TERM/KILL di Slurm, finalizzatore
unico che riconcilia l'exit code) resta necessaria e viene mantenuta.
"""
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import run_state

TIMEOUT_EXIT_CODE = 124  # stessa convenzione di `timeout(1)`
POLL_SECONDS = 0.2
TERMINATE_GRACE_SECONDS = 10.0
STOP_EXIT_CODE_USR1 = 8  # "stop richiesto", coerente con run_pipeline.EXIT_DEADLINE

# Stato del processo figlio attivo e della richiesta di stop (una sola istanza per
# processo del pipeline: il pipeline e' single-stage).
_ACTIVE = {"process": None, "pgid": None, "stage": None, "run": None}
_STOP = {"requested": False, "signal": None, "reason": None}


class TimeoutExceeded(RuntimeError):
    """Limite di tempo superato in un blocco di codice nello stesso processo."""


# --------------------------------------------------------------------------- #
# Richieste di stop
# --------------------------------------------------------------------------- #
def request_stop(signal_name, run=None, reason=None):
    """Registra uno stop: il ciclo di attesa chiude il figlio attivo."""
    _STOP["requested"] = True
    _STOP["signal"] = str(signal_name)
    _STOP["reason"] = reason or ("stop richiesto dal segnale " + str(signal_name))
    _record_interruption(run)
    return stop_requested()


def stop_requested():
    return bool(_STOP["requested"])


def stop_signal():
    return _STOP["signal"]


def stop_reason():
    return _STOP["reason"]


def reset_stop():
    _STOP.update({"requested": False, "signal": None, "reason": None})


def stop_exit_code():
    """Codice di uscita convenzionale per lo stop ricevuto."""
    name = (_STOP["signal"] or "").upper()
    signum = getattr(signal, "SIG" + name, None) if name else None
    if name == "USR1" or signum is None:
        return STOP_EXIT_CODE_USR1
    return 128 + int(signum)


def _record_interruption(run=None):
    """Registrazione durabile dello stop sullo stadio attivo (se c'e)."""
    run = run or _ACTIVE.get("run")
    stage = _ACTIVE.get("stage")
    if not run or not stage:
        return None
    try:
        payload = {"stage": stage, "signal": _STOP["signal"], "reason": _STOP["reason"],
                   "utc": run_state.utc(), "child_pid": _ACTIVE.get("pgid"),
                   "note": ("stop richiesto durante lo stadio: il processo figlio viene "
                            "chiuso e lo stadio resta incompleto")}
        run_state.write_json(Path(run) / run_state.STAGE_DIR /
                             (str(stage) + "_interrupted.json"), payload)
        return payload
    except Exception:  # la registrazione non deve mai mascherare lo stop
        return None


# --------------------------------------------------------------------------- #
# Processi
# --------------------------------------------------------------------------- #
def _popen_kwargs():
    if os.name == "posix":
        return {"start_new_session": True}
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags}


def _group_alive(pgid):
    """True se il gruppo esiste ancora (anche con il leader gia morto)."""
    if os.name != "posix" or not pgid:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _killpg_quiet(pgid, sig):
    if os.name != "posix" or not pgid:
        return False
    try:
        os.killpg(int(pgid), sig)
        return True
    except OSError:
        return False


def _kill_tree(process, grace_s=TERMINATE_GRACE_SECONDS, pgid=None):
    """TERM all'albero del figlio, poi KILL se non muore entro la tolleranza."""
    pgid = pgid or process.pid
    if os.name == "posix":
        if not _killpg_quiet(pgid, signal.SIGTERM):
            try:
                process.terminate()
            except OSError:
                pass
    else:
        _taskkill(process.pid, force=False)
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        if not _killpg_quiet(pgid, signal.SIGKILL):
            try:
                process.kill()
            except OSError:
                pass
    else:
        _taskkill(process.pid, force=True)
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass


def _taskkill(pid, force=False):
    command = ["taskkill", "/PID", str(pid), "/T"]
    if force:
        command.append("/F")
    try:
        subprocess.run(command, capture_output=True, check=False)
    except OSError:
        pass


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


def run_bounded(command, timeout_s, log_path, cwd=None, env=None, poll_s=POLL_SECONDS,
                grace_s=TERMINATE_GRACE_SECONDS, run=None, stage=None):
    """Esegue `command` con un limite duro e restituisce un esito serializzabile.

    La pulizia e' garantita da `try/finally`: nessun figlio resta orfano se questo
    processo viene interrotto, se arriva un'eccezione o se scade il limite.
    """
    command = [str(part) for part in command]
    timeout_s = float(timeout_s)
    if timeout_s <= 0:
        raise ValueError("timeout_s deve essere positivo: " + str(timeout_s))
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    interrupted = False
    descendants_killed = False
    returncode = None
    process = None
    pgid = None
    previous = (_ACTIVE["process"], _ACTIVE["pgid"], _ACTIVE["stage"], _ACTIVE["run"])
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, cwd=str(cwd) if cwd else None, env=env,
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, **_popen_kwargs())
            pgid = process.pid
            _ACTIVE.update({"process": process, "pgid": pgid, "stage": stage, "run": run})
            while True:
                returncode = process.poll()
                if returncode is not None:
                    break
                if stop_requested():
                    interrupted = True
                    _record_interruption(run)
                    _kill_tree(process, grace_s, pgid)
                    returncode = process.poll()
                    break
                if time.monotonic() - started >= timeout_s:
                    timed_out = True
                    _kill_tree(process, grace_s, pgid)
                    returncode = process.poll()
                    break
                time.sleep(poll_s)
    finally:
        if process is not None:
            if process.poll() is None:
                _kill_tree(process, grace_s, pgid)
            elif os.name == "posix" and _group_alive(pgid):
                # Il leader e' morto ma restano discendenti nel gruppo: chiudili.
                descendants_killed = _killpg_quiet(pgid, signal.SIGKILL)
        _ACTIVE.update({"process": previous[0], "pgid": previous[1], "stage": previous[2],
                        "run": previous[3]})
    elapsed = time.monotonic() - started
    if interrupted:
        exit_status = "interrupted"
        effective = stop_exit_code()
        returncode = None
    elif timed_out:
        exit_status = "timeout"
        effective = TIMEOUT_EXIT_CODE
        returncode = None
    elif returncode == 0:
        exit_status = "ok"
        effective = 0
    else:
        exit_status = "failed"
        effective = run_state._positive(returncode)
    return {"command": command, "timeout_s": timeout_s, "elapsed_s": elapsed,
            "returncode": returncode, "timed_out": bool(timed_out),
            "interrupted": bool(interrupted), "stop_signal": _STOP["signal"],
            "descendants_killed_after_leader_exit": bool(descendants_killed),
            "exit_status": exit_status, "exit_code_effective": effective,
            "log": str(log_path)}


def run_stage(run, name, command, timeout_s, cwd=None, env=None,
              echo_tail_on_failure=True):
    """Stadio figlio con stato durabile in `stages/<name>.json`."""
    run = Path(run)
    log_path = run / run_state.STAGE_DIR / (name + ".log")
    started_utc = run_state.utc()
    result = run_bounded(command, timeout_s, log_path, cwd=cwd, env=env,
                         run=run, stage=name)
    payload = {"stage": name, "started_utc": started_utc, "finished_utc": run_state.utc(),
               "ok": result["exit_status"] == "ok", **result}
    run_state.write_stage_status(run, name, payload)
    if echo_tail_on_failure and not payload["ok"]:
        reason = ("interrotto da " + str(result["stop_signal"]) if result["interrupted"]
                  else "timeout" if result["timed_out"]
                  else "exit " + str(result["returncode"]))
        print("[stage " + name + "] " + reason + " dopo " +
              str(round(result["elapsed_s"], 1)) + "s; ultime righe del log:", flush=True)
        print(tail_lines(log_path) or "(log vuoto)", flush=True)
    return payload


def stage_failure_message(name, result):
    """Messaggio esplicito per lo stato del run (contiene il motivo reale)."""
    head = "Stage " + name + ": "
    if result.get("interrupted"):
        head += ("interrotto dal segnale " + str(result.get("stop_signal")) + ".")
    elif result.get("timed_out"):
        head += ("limite di tempo di " + str(result.get("timeout_s")) +
                 "s superato; processo figlio terminato.")
    else:
        head += ("uscita con codice " + str(result.get("returncode")) + ".")
    tail = tail_lines(result.get("log", ""))
    return head + (" Ultime righe: " + tail if tail else "")


@contextmanager
def stopwatch(seconds, name="blocco"):
    """Limite di tempo per codice nello stesso processo (solo POSIX).

    Su Windows/`signal.setitimer` assente il limite non e applicabile in
    processo: il chiamante deve comunque avere un limite duro esterno. Lo stato
    di disponibilita viene registrato dal chiamante in modo esplicito.
    """
    seconds = float(seconds or 0)
    if seconds <= 0 or not hasattr(signal, "setitimer"):
        yield False
        return

    def _raise(signum, frame):
        raise TimeoutExceeded(name + ": superato il limite di " + str(seconds) + "s")

    previous = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def default_interpreter():
    return sys.executable or "python"
