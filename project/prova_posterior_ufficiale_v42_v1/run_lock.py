#!/usr/bin/env python3
"""Lock del run acquisito in modo ATOMICO, con identita completa del titolare.

Perche non basta il controllo "il pid e vivo":

* `read` + `write` non e atomico: due job che partono insieme sullo stesso run
  possono entrambi vedere "libero" e sovrascriversi il lock a vicenda;
* un pid senza nome dell'host non dice nulla se il processo gira su un altro nodo;
* un lock scaduto non va sovrascritto in silenzio: serve una ripresa esplicita e
  verificata.

Qui il lock e creato con `O_CREAT|O_EXCL` (fallisce se esiste), contiene host,
pid, id del job Slurm, identita del run e un token casuale, e puo essere RILASCIATO
solo dal titolare che conosce il token. Un secondo chiamante che perde la corsa
esce con `LockBusyError`: non tocca stato, report ne finalizzazione del run attivo.

`--check` e pensato per il launcher: dice se la cartella e occupata PRIMA di
qualunque copia di codice o invio di job.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import uuid

LOCK_NAME = "execution.lock"
EXIT_FREE = 0
EXIT_BUSY = 75


class LockError(RuntimeError):
    pass


class LockBusyError(LockError):
    """Un altro processo risulta titolare del run: nessuna azione consentita."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def hostname():
    return socket.gethostname()


def _read_lock(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def process_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def inspect(run):
    """Stato del lock: `free`, `missing`, `stale_same_host` o `busy`."""
    path = Path(run) / LOCK_NAME
    if not path.is_file():
        return {"state": "missing", "path": str(path)}
    payload = _read_lock(path)
    if payload is None:
        return {"state": "busy", "path": str(path), "reason": "lock illeggibile",
                "payload": None}
    same_host = payload.get("hostname") == hostname()
    if same_host and process_alive(payload.get("pid")):
        return {"state": "busy", "path": str(path), "payload": payload,
                "reason": "processo attivo sullo stesso nodo"}
    if same_host:
        return {"state": "stale_same_host", "path": str(path), "payload": payload,
                "reason": "pid non piu vivo sullo stesso nodo"}
    return {"state": "busy", "path": str(path), "payload": payload,
            "reason": ("titolare su un altro nodo (" + str(payload.get("hostname")) +
                       "): non verificabile da qui")}


def acquire(run, job_identity, token=None, recovery_evidence=None, force=False):
    """Crea il lock in modo atomico; fallisce se un titolare e ancora valido.

    `recovery_evidence` e una stringa che dichiara COME e stato verificato che il
    titolare precedente non lavora piu (es. `squeue -j <id>` vuoto). Senza quella
    evidenza un lock di un altro nodo non viene mai sovrascritto.
    """
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    path = run / LOCK_NAME
    token = token or uuid.uuid4().hex
    payload = {
        "hostname": hostname(), "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_nodename": os.environ.get("SLURMD_NODENAME"),
        "job_identity": str(job_identity), "token": token, "created_utc": utc(),
    }
    previous = inspect(run)
    if previous["state"] == "busy" and not force:
        raise LockBusyError(
            "Run occupato: " + str(previous.get("reason")) + " (titolare " +
            json.dumps({key: (previous.get("payload") or {}).get(key)
                        for key in ("hostname", "pid", "slurm_job_id", "created_utc")}) +
            "). Nessun dato di stato o report di quel run viene toccato.")
    if previous["state"] == "busy" and force:
        if not recovery_evidence:
            raise LockBusyError(
                "Ripresa forzata senza evidenza di verifica: indicare come e stato "
                "accertato che il titolare precedente non lavora piu.")
        payload["recovered_from"] = {"payload": previous.get("payload"),
                                     "evidence": str(recovery_evidence),
                                     "utc": utc()}
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise LockBusyError(
            "Un altro processo ha creato il lock nello stesso istante: nessuna "
            "azione, il run attivo resta intatto.") from exc
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    return payload


def release(run, token):
    """Rilascia il lock SOLO se il token e quello del titolare."""
    path = Path(run) / LOCK_NAME
    payload = _read_lock(path)
    if payload is None:
        return False
    if payload.get("token") != token:
        raise LockError("Il lock non appartiene a questo processo: nessun rilascio.")
    path.unlink()
    return True


def owner(run, token):
    payload = _read_lock(Path(run) / LOCK_NAME)
    return bool(payload) and payload.get("token") == token


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lock atomico del run.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="esce 3 se il run e occupato, 0 se libero o assente")
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--job-identity", default="cli")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--recovery-evidence", default=None)
    args = parser.parse_args(argv)
    if args.check:
        state = inspect(args.run)
        print(json.dumps(state, indent=2, ensure_ascii=False, default=str))
        return EXIT_BUSY if state["state"] == "busy" else EXIT_FREE
    if args.acquire:
        payload = acquire(args.run, args.job_identity, force=args.force,
                          recovery_evidence=args.recovery_evidence)
        print(payload["token"])
        return 0
    print(json.dumps(inspect(args.run), indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
