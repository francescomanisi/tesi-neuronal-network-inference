#!/usr/bin/env python3
"""Ciclo di vita del job: segnali, richiesta di stop e scadenza efficace.

Il difetto corretto: il pipeline non installava i gestori dei segnali, non
consumava la richiesta di stop e non aveva una scadenza quando `SLURM_JOB_END_TIME`
mancava; inoltre un USR1 non gestito uccide il processo di default e nessuno stadio
sapeva fermarsi in modo ordinato.

Qui:

* la scadenza e SEMPRE definita: `min(adesso + 11.5 h, fine job Slurm - riserva)`;
* USR1/TERM/INT/HUP sono gestiti: registrano il segnale, scrivono la richiesta di
  stop durabile e alzano una bandiera; nessuna eccezione dentro il gestore;
* la richiesta di stop precedente viene CONSUMATA (rimossa) solo dopo che lock e
  identita del run sono stati verificati, cosi una ripresa sana non eredita uno
  stop vecchio ma non perde l'informazione: il payload resta nel verbale.
"""
import json
import os
from pathlib import Path
import signal
import time

import run_state

HARD_LIMIT_HOURS = 11.5
STOP_SIGNALS = ("SIGTERM", "SIGINT", "SIGUSR1", "SIGHUP")
STOP_EXIT_CODE = 8


def effective_deadline(report_reserve=900.0, now=None, started=None):
    """Scadenza efficace in secondi epoch: sempre definita, mai oltre il job."""
    now = time.time() if now is None else float(now)
    started = now if started is None else float(started)
    candidates = [started + HARD_LIMIT_HOURS * 3600.0]
    raw = os.environ.get("SLURM_JOB_END_TIME")
    if raw:
        try:
            end = float(raw)
            if end > 0:
                candidates.append(end - float(report_reserve))
        except (TypeError, ValueError):
            pass
    return float(min(candidates))


def deadline_source(report_reserve=900.0, now=None, started=None):
    now = time.time() if now is None else float(now)
    started = now if started is None else float(started)
    software = started + HARD_LIMIT_HOURS * 3600.0
    raw = os.environ.get("SLURM_JOB_END_TIME")
    if raw:
        try:
            end = float(raw)
            if end > 0 and (end - float(report_reserve)) < software:
                return {"deadline": end - float(report_reserve),
                        "source": "SLURM_JOB_END_TIME - riserva",
                        "software_limit_epoch": software}
        except (TypeError, ValueError):
            pass
    return {"deadline": software, "source": "limite software 11.5 h dall'avvio",
            "software_limit_epoch": software}


def remaining(deadline, now=None):
    now = time.time() if now is None else float(now)
    return float(deadline) - now


class Control:
    """Bandiera di stop condivisa fra fasi, stadi figli e pool di task."""

    def __init__(self, run, deadline):
        self.run = Path(run)
        self.deadline = float(deadline)
        self.signals = []
        self.stop_requested = False
        self.installed = []

    def requested(self):
        if self.stop_requested:
            return True
        if run_state.stop_request(self.run):
            self.stop_requested = True
            return True
        return False

    def expired(self):
        return time.time() >= self.deadline

    def should_stop(self):
        return bool(self.requested() or self.expired())

    def reason(self):
        if self.requested():
            return ("stop richiesto" + ((" (" + ", ".join(self.signals) + ")")
                                       if self.signals else ""))
        if self.expired():
            return "scadenza efficace raggiunta"
        return None

    def as_dict(self):
        return {"deadline_epoch": self.deadline, "signals": list(self.signals),
                "stop_requested": bool(self.stop_requested),
                "remaining_s": remaining(self.deadline)}

    def install(self):
        """Installa i gestori dei segnali; nessuna eccezione dentro un gestore."""
        control = self

        def handler(signum, frame):
            name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
            control.signals.append(name)
            control.stop_requested = True
            try:
                run_state.record_signal(control.run, name,
                                        detail="ricevuto dal pipeline del pilota")
            except Exception:
                pass
            try:
                run_state.request_stop(control.run, "segnale " + name,
                                       source="pipeline")
            except Exception:
                pass

        for name in STOP_SIGNALS:
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                signal.signal(signum, handler)
                self.installed.append(name)
            except (ValueError, OSError, RuntimeError):
                continue
        return self.installed


def consume_previous_stop_request(run):
    """Rimuove la richiesta di stop PREGRESSA, registrandola nel verbale.

    Va chiamata solo dopo lock e verifica di identita: una ripresa sana non
    eredita lo stop del job precedente, ma il payload non viene perso.
    """
    run = Path(run)
    payload = run_state.stop_request(run)
    if not payload:
        return None
    record = dict(payload)
    record["consumed_utc"] = run_state.utc()
    run_state.write_json(run / "provenance" / "consumed_stop_requests.json", record)
    path = run / run_state.SIGNAL_DIR / run_state.STOP_REQUEST
    try:
        path.unlink()
    except OSError:
        pass
    return record


def phase_gate(control, minimum_seconds):
    """True se una fase nuova puo partire, False se si deve solo finalizzare."""
    if control.requested():
        return False
    return remaining(control.deadline) >= float(minimum_seconds)


def dump(path, control, **extra):
    payload = {"lifecycle": control.as_dict(), "installed_handlers": list(control.installed),
               "utc": run_state.utc()}
    payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    return payload
