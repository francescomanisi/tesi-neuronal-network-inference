#!/usr/bin/env python3
"""Stato durabile del run: stato, exit code riconciliato, richieste di stop.

Perche esiste questo modulo: nel run v1 il job Slurm 143342 e stato cancellato
dal limite di tempo lasciando `run_status.json` a `started`/`selftest` e
`job_exit.json` con exit code 0. Uno stato incompleto non deve MAI poter
dichiarare un exit 0. Qui la riconciliazione e una funzione pura e testabile:
l'exit code finale e 0 solo se lo stato e `completed_for_review`.

Il modulo non importa torch/sbi: e usato dal pipeline, dai launcher Slurm e dai
test offline.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

RUN_STATUS = "run_status.json"
JOB_EXIT = "job_exit.json"
STAGE_DIR = "stages"
SIGNAL_DIR = "signal"
STOP_REQUEST = "stop_request.json"

# Codice usato solo dalla riconciliazione (distinto da quelli dello pipeline).
EXIT_INCOMPLETE = 20

COMPLETED_STATES = frozenset({"completed_for_review"})
TERMINAL_STATES = frozenset({
    "completed_for_review",
    "failed",
    "failed_input_changed",
    "failed_deadline",
    "failed_stop_requested",
    "failed_export",
    "terminated_by_signal",
})


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, payload):
    """Scrittura atomica: un file troncato non deve mai sembrare uno stato valido."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def read_status(run):
    return read_json(Path(run) / RUN_STATUS, {}) or {}


def update_status(run, **fields):
    """Aggiorna run_status.json preservando i campi gia scritti."""
    run = Path(run)
    payload = read_status(run)
    payload.update(fields)
    payload["updated_utc"] = utc()
    write_json(run / RUN_STATUS, payload)
    return payload


def write_stage_status(run, name, payload):
    """Progresso durabile di uno stadio figlio: stages/<name>.json."""
    run = Path(run)
    path = run / STAGE_DIR / (name + ".json")
    write_json(path, payload)
    return path


def read_stage_status(run, name):
    return read_json(Path(run) / STAGE_DIR / (name + ".json"), {}) or {}


def request_stop(run, reason, source=None):
    """Richiesta di stop durabile (usata dal segnale di anticipo Slurm)."""
    payload = {"reason": reason, "source": source, "utc": utc()}
    write_json(Path(run) / SIGNAL_DIR / STOP_REQUEST, payload)
    return payload


def stop_request(run):
    return read_json(Path(run) / SIGNAL_DIR / STOP_REQUEST, None)


def record_signal(run, name, detail=None):
    """Registra un segnale ricevuto in modo durabile.

    USR1 e il segnale di anticipo di Slurm (`--signal=B:USR1@N`): non uccide il
    job, chiede solo di fermarsi al prossimo confine di stadio.
    TERM/INT/HUP interrompono: lo stato incompleto diventa esplicito.
    """
    run = Path(run)
    name = str(name).upper()
    payload = {"signal": name, "detail": detail, "utc": utc()}
    write_json(run / SIGNAL_DIR / ("signal_" + name + ".json"), payload)
    if name == "USR1":
        request_stop(run, "segnale di anticipo " + name, source="slurm")
        update_status(run, advance_signal=payload)
        return payload
    status = read_status(run)
    if status.get("state") not in TERMINAL_STATES:
        update_status(run, state="terminated_by_signal", signal=payload,
                      exception=("job interrotto dal segnale " + name +
                                 "; stato incompleto, nessun exit 0"))
    return payload


def _positive(code):
    code = int(code or 0)
    if code < 0:  # processo terminato da un segnale
        code = 128 + (-code)
    return code


def reconcile_exit_code(run, exit_code):
    """Un run incompleto non puo uscire con 0.

    Regole:
    - exit negativo (killed by signal) -> 128+segnale;
    - exit 0 con stato diverso da `completed_for_review` -> EXIT_INCOMPLETE;
    - stato assente -> EXIT_INCOMPLETE (jobs morti prima di scrivere lo stato);
    - un exit NON zero non viene MAI riscritto a 0, qualunque sia lo stato:
      nessuna "assoluzione" basata sul JSON, che maschererebbe un segnale reale.

    Il codice del figlio arriva dal launcher Slurm tramite `pipeline_rc.txt`
    scritto dalla subshell che lo attende, quindi non contiene gli artefatti del
    `wait` interrotto dai trap; per questo la riconciliazione non deve correggere
    nulla al rialzo ne al ribasso.
    """
    status = read_status(run)
    state = status.get("state")
    code = _positive(exit_code)
    if code == 0 and state not in COMPLETED_STATES:
        code = EXIT_INCOMPLETE
    return code


def incomplete(run):
    status = read_status(run)
    return status.get("state") not in COMPLETED_STATES


def write_job_exit(run, exit_code, state=None, exit_file=JOB_EXIT, extra=None):
    run = Path(run)
    if state is None:
        state = read_status(run).get("state")
    payload = {"exit_code": int(exit_code), "state": state,
               "incomplete": state not in COMPLETED_STATES,
               "exit_file": str(exit_file), "utc": utc()}
    if extra:
        payload.update(extra)
    write_json(run / exit_file, payload)
    return payload
