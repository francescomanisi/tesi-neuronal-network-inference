#!/usr/bin/env python3
"""Pipeline completa 4 vs 6 feature, da eseguire in un job SLURM.

Ordine dei controlli (invariato nella sostanza rispetto al v1):

1. verifica hash degli archivi (prima di qualunque pickle fidato);
2. smoke test reale di sbi su dati sintetici (prima dello staging: se l'ambiente
   non regge un addestramento di 2 epoche, il job si ferma qui);
3. staging in streaming con gate QC e split per gruppo;
4. ricalcolo del target a 200.1 s con la configurazione ufficiale fornita;
5. addestramento (supporto del prior verificato su TUTTE le righe staged);
6. campionamento ed export dei 28 parametri fisici;
7. report, anche in caso di errore.

Differenze v2, tutte su tempi/stato e NESSUNA sulle definizioni scientifiche:

- selftest ed export girano come processi figli con limite duro
  (`--selftest-walltime`, `--export-walltime`) e log durabili in `stages/`;
  il selftest non invoca piu' il rejection sampling di DirectPosterior;
- il pipeline riserva tempo per il report (`--report-reserve`) e rifiuta di
  iniziare uno stadio quando il tempo residuo e' insufficiente;
- una richiesta di stop (segnale di anticipo Slurm `USR1`) ferma il run al
  confine dello stadio successivo con uno stato esplicito;
- l'exit code finale e' riconciliato con `run_status.json`: uno stato incompleto
  non puo' uscire con 0.

Il ledger degli input protetti (archivi, prior, heldout, spike di riferimento,
modulo di analisi) viene riverificato alla fine con un solo controllo esterno.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import dataset_stage
import prior_guard
import run_state
import target_recompute
import timeout_guard
import train_posterior

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_INPUT_CHANGED = 3
EXIT_NO_VALID_ROWS = 4
EXIT_TARGET_OUT_OF_DOMAIN = 5
EXIT_SELFTEST_FAILED = 6
EXIT_EXPORT_FAILED = 7
EXIT_DEADLINE = 8

DEFAULT_TIMEOUTS = {"selftest_walltime": 300.0, "export_walltime": 600.0,
                    "report_reserve": 900.0, "stage_min_seconds": 60.0}


class DeadlineStop(RuntimeError):
    """Tempo residuo insufficiente: il run si ferma prima di garrottare il report."""


class StopRequested(RuntimeError):
    """Richiesta di stop durabile (segnale di anticipo Slurm) ricevuta."""


class SelftestFailed(RuntimeError):
    pass


class SamplingFailed(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def _json(path, payload):
    run_state.write_json(path, payload)


def _with_defaults(args):
    """Rende `execute` robusto a chiamanti che non conoscono i nuovi argomenti."""
    for key, value in DEFAULT_TIMEOUTS.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def verify_archives(base, manifest_path, full=True):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ledger = {}
    for name, entry in manifest.items():
        path = Path(base) / name
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError("Archivio assente o incompleto: " + str(path))
        if full:
            observed = prior_guard.sha256(path)
            if observed != entry["sha256"]:
                raise ValueError("SHA256 diverso dal download verificato: " + name)
            ledger[str(path.resolve())] = observed
    return manifest, ledger


def deadline_epoch(report_reserve, env=None):
    """Limite "morbido": fine del job Slurm meno il tempo riservato al report."""
    env = os.environ if env is None else env
    raw = env.get("SLURM_JOB_END_TIME")
    if not raw:
        return None
    try:
        end = int(float(raw))
    except (TypeError, ValueError):
        return None
    if end <= 0:
        return None
    return end - max(0, int(report_reserve))


def gate(run, stage, needed_s, deadline, min_s=60.0):
    """Blocca l'inizio di uno stadio senza tempo a sufficienza.

    Restituisce il budget effettivo per lo stadio (mai oltre il tempo residuo).
    """
    if timeout_guard.stop_requested():
        raise StopRequested("stop richiesto (" + str(timeout_guard.stop_reason()) +
                            ") prima dello stadio " + stage)
    stop = run_state.stop_request(run)
    if stop:
        raise StopRequested("stop richiesto prima dello stadio " + stage + ": " +
                            str(stop.get("reason")))
    needed_s = float(needed_s)
    if deadline is None:
        return needed_s
    remaining = deadline - time.time()
    if remaining < float(min_s):
        raise DeadlineStop("tempo residuo " + str(int(round(remaining))) +
                           "s inferiore al minimo " + str(int(min_s)) +
                           "s per lo stadio " + stage)
    return float(min(needed_s, remaining))


def _stage_command(code_dir, script, extra):
    return [timeout_guard.default_interpreter(), "-u", str(Path(code_dir) / script)] + extra


def _raise_if_interrupted(result, stage):
    """Uno stadio interrotto da un segnale ferma il run con esito terminale nonzero."""
    if result.get("interrupted"):
        raise StopRequested(timeout_guard.stage_failure_message(stage, result))


def install_signal_handlers(run, control=None):
    """TERM/INT/USR1: registra lo stop in modo durabile e chiude lo stadio attivo.

    Il handler fa il minimo: scrive il marker durabile e alza la richiesta di stop.
    Il ciclo di attesa di `timeout_guard` chiude il processo figlio attivo e il
    flusso principale converte la richiesta in uno stato terminale nonzero,
    scrivendo comunque stato e report (modelli e campioni gia presenti restano).
    Non promette una chiusura gentile di codice nativo che non torna a Python:
    la protezione esterna (TERM/KILL di Slurm + finalizzatore) resta necessaria.
    """
    installed = []
    for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        short = name[3:]
        try:
            signal.signal(signum, _make_signal_handler(run, short, control))
        except (ValueError, OSError, RuntimeError):
            continue
        installed.append(short)
    return installed


def _make_signal_handler(run, short, control=None):
    def handler(signum, frame):
        already_stopping = timeout_guard.stop_requested()
        try:
            run_state.record_signal(run, short, detail="ricevuto dal processo del pipeline")
        except Exception:
            pass
        timeout_guard.request_stop(short, run=run,
                                   reason="segnale " + short + " ricevuto dal pipeline")
        # A bounded child is stopped by its polling loop. In-process training
        # has no such loop: unwind it at the next Python signal checkpoint.
        # Do not interrupt the final report or raise repeatedly during cleanup.
        if (not already_stopping and not (control or {}).get("finalizing")
                and timeout_guard._ACTIVE.get("process") is None):
            raise StopRequested("segnale " + short + " durante lo stadio attivo")
    return handler


def _progress_writer(run):
    def progress(substage, variant=None):
        run_state.update_status(run, stage="training", training_substage=substage,
                                training_variant=variant)
    return progress


def apply_stop_rule(state, exit_code):
    """Una richiesta di stop vista dal pipeline impedisce l'esito "completato".

    Se il segnale arriva a lavoro quasi finito, il run NON puo dichiararsi
    `completed_for_review`: lo stato diventa terminale nonzero e il report resta
    leggibile. Regola pura e testabile.
    """
    if timeout_guard.stop_requested() and state.get("state") in run_state.COMPLETED_STATES:
        signame = (timeout_guard.stop_signal() or "").upper()
        state["state"] = ("terminated_by_signal" if signame in ("TERM", "INT")
                          else "failed_stop_requested")
        state["exception"] = ("stop richiesto (" + str(timeout_guard.stop_reason()) +
                              ") durante il run: esito non completato")
        state["stop_signal"] = signame
        return timeout_guard.stop_exit_code()
    return exit_code


def execute(args):
    args = _with_defaults(args)
    timeout_guard.reset_stop()
    base = Path(args.base).resolve()
    run = Path(args.output).resolve()
    code_dir = Path(__file__).resolve().parent
    run.mkdir(parents=True, exist_ok=True)
    with (run / "execution.lock").open("x", encoding="utf-8") as handle:
        handle.write("pid=" + str(os.getpid()) + " utc=" + utc() + "\n")
    (run / "provenance").mkdir(exist_ok=True)
    (run / run_state.STAGE_DIR).mkdir(exist_ok=True)
    signal_control = {"finalizing": False}
    installed_signals = install_signal_handlers(run, signal_control)

    deadline = deadline_epoch(args.report_reserve)
    slurm = {key: value for key, value in os.environ.items() if key.startswith("SLURM_")}
    state = {"state": "started", "started_utc": utc(), "base": str(base),
             "exploratory_training_label": ("Addestramento esplorativo esplicitamente "
                                            "etichettato; provenienza di tutti i batch del "
                                            "training non certificata."),
             "coarse_six_feature_experiment": ("Esperimento grezzo a 6 feature: non e un "
                                               "posterior condizionato sulla forma d'onda."),
             "new_simulations_during_training": 0,
             "official_posterior_overwritten": False,
             "timeouts": {key: float(getattr(args, key)) for key in DEFAULT_TIMEOUTS},
             "soft_deadline_epoch": deadline,
             "slurm": slurm,
             "signal_handlers_installed": installed_signals,
             "signal_handling_limit": ("gestione Python/finally: la chiusura di codice "
                                       "nativo che non torna all'interprete non e "
                                       "promessa; il backstop e TERM/KILL di Slurm piu il "
                                       "finalizzatore che riconcilia l'exit code"),
             "stop_requested": None}
    _json(run / "run_status.json", state)
    ledger = {}
    exit_code = EXIT_ERROR
    try:
        if not os.environ.get("SLURM_JOB_ID") and not args.allow_interactive:
            raise RuntimeError("Addestramento consentito solo in un job SLURM. Usare il launcher.")
        manifest, ledger = verify_archives(base, args.archives, full=True)
        _json(run / "input_archives.json", manifest)
        prior_path = Path(args.prior).resolve()
        if not args.prior_sha256:
            raise RuntimeError("--prior-sha256 e obbligatorio: nessun pickle fidato senza hash")
        ledger[str(prior_path)] = prior_guard.sha256(prior_path)
        _json(run / "provenance" / "protected_inputs.json", ledger)

        # ---------------------------------------------------------------- selftest
        budget = gate(run, "selftest", args.selftest_walltime, deadline,
                      min_s=args.stage_min_seconds)
        state["stage"] = "selftest"
        _json(run / "run_status.json", state)
        selftest_stage = timeout_guard.run_stage(
            run, "selftest",
            _stage_command(code_dir, "selftest_sbi.py",
                           ["--out", str(run / "selftest"), "--prior", str(prior_path),
                            "--prior-sha256", args.prior_sha256,
                            "--seed", str(args.selftest_seed),
                            "--walltime", str(int(budget))]),
            budget, cwd=code_dir)
        _raise_if_interrupted(selftest_stage, "selftest")
        selftest = run_state.read_json(run / "selftest" / "selftest_report.json", {}) or {}
        if not selftest_stage["ok"]:
            raise SelftestFailed(timeout_guard.stage_failure_message("selftest",
                                                                    selftest_stage))
        if not selftest:
            raise SelftestFailed("Selftest senza selftest_report.json: nessuna evidenza")
        if selftest.get("rejection_sampling_invoked"):
            raise SelftestFailed("Il selftest ha invocato il rejection sampling: non ammesso "
                                 "come prerequisito del training")
        state["selftest"] = {"sbi_version": selftest.get("sbi_version"),
                             "variants": sorted(selftest.get("variants", {})),
                             "synthetic_smoke_only": bool(selftest.get("synthetic_smoke_only")),
                             "rejection_sampling_invoked": bool(
                                 selftest.get("rejection_sampling_invoked")),
                             "scientific_samples_produced": bool(
                                 selftest.get("scientific_samples_produced")),
                             "stage": selftest_stage}

        # ---------------------------------------------------------------- staging
        gate(run, "staging", args.stage_min_seconds, deadline, min_s=args.stage_min_seconds)
        state["stage"] = "staging"
        _json(run / "run_status.json", state)
        stage_report = dataset_stage.stage(
            base / "training.zip", manifest["training.zip"]["csv"], run / "staged",
            progress=lambda rows, acc: print("Staging: " + str(rows) + " / " + str(acc),
                                             flush=True),
            expected_csv_bytes=manifest["training.zip"]["csv_bytes"])
        if stage_report["counts"]["rows_accepted"] == 0:
            exit_code = EXIT_NO_VALID_ROWS
            raise RuntimeError("Nessuna riga supera il gate QC: nessun addestramento")
        state.update(staged_rows=stage_report["counts"]["rows_accepted"])

        # ----------------------------------------------------------------- target
        gate(run, "target", args.stage_min_seconds, deadline, min_s=args.stage_min_seconds)
        state["stage"] = "target"
        _json(run / "run_status.json", state)
        target_report = target_recompute.recompute(base, run / "target", args.spikes,
                                                   base / "heldout.zip", None)
        ledger.update(target_report.get("protected_inputs", {}))
        _json(run / "provenance" / "protected_inputs.json", ledger)

        # --------------------------------------------------------------- training
        gate(run, "training", args.stage_min_seconds, deadline, min_s=args.stage_min_seconds)
        state["stage"] = "training"
        state["training_substage"] = "starting"
        _json(run / "run_status.json", state)
        train_posterior.execute(argparse.Namespace(
            staged=run / "staged", prior=prior_path, prior_sha256=args.prior_sha256,
            out=run / "models", chunk_epochs=args.chunk_epochs, max_rounds=args.max_rounds,
            early_stopping_patience=args.early_stopping_patience,
            validation_fraction=args.validation_fraction, batch_size=args.batch_size,
            sample_count=args.sample_count, score_chunk=args.score_chunk,
            proper_subset=args.proper_subset, seed=args.seed, threads=args.threads,
            device=args.device, density_estimator=args.density_estimator,
            min_train_rows=args.min_train_rows), progress=_progress_writer(run))

        # --------------------------------------------------------------- sampling
        state["stage"] = "sampling"
        state["training_substage"] = "done"
        _json(run / "run_status.json", state)
        sampling = {}
        for model_dir in sorted((run / "models").glob("posterior_*")):
            if not (model_dir / "model.json").is_file():
                continue
            name = model_dir.name
            budget = gate(run, "export_" + name, args.export_walltime, deadline,
                          min_s=args.stage_min_seconds)
            result = timeout_guard.run_stage(
                run, "export_" + name,
                _stage_command(code_dir, "sample_export.py",
                               ["--model", str(model_dir),
                                "--target", str(run / "target" / "target.json"),
                                "--out", str(run / "samples" / name),
                                "--staged", str(run / "staged"),
                                "--n-samples", str(args.sample_count),
                                "--seed", str(args.sample_seed),
                                "--proper-subset", str(args.proper_subset),
                                "--score-chunk", str(args.score_chunk)]),
                budget, cwd=code_dir)
            _raise_if_interrupted(result, "export_" + name)
            if not result["ok"]:
                raise SamplingFailed(timeout_guard.stage_failure_message("export_" + name,
                                                                        result))
            report = run_state.read_json(
                run / "samples" / name / (name + "_sampling_report.json"), {}) or {}
            if not report:
                raise SamplingFailed("Export " + name + " senza report di campionamento")
            sampling[name] = report
        if not sampling:
            raise RuntimeError("Nessun modello esportato: campionamento non eseguito")
        state.update(stage="report", sampling=sampling, target=target_report["target"])
        exit_code = EXIT_OK
        state["state"] = "completed_for_review"
    except StopRequested as exc:
        signame = (timeout_guard.stop_signal() or "").upper()
        exit_code = timeout_guard.stop_exit_code()
        state["state"] = ("terminated_by_signal" if signame in ("TERM", "INT")
                          else "failed_stop_requested")
        state["exception"] = str(exc)
        state["stop_signal"] = signame
        state["stop_requested"] = run_state.stop_request(run)
    except DeadlineStop as exc:
        exit_code = EXIT_DEADLINE
        state["state"] = "failed_deadline"
        state["exception"] = str(exc)
    except SelftestFailed as exc:
        exit_code = EXIT_SELFTEST_FAILED
        state["state"] = "failed"
        state["exception"] = str(exc)
    except SamplingFailed as exc:
        exit_code = EXIT_EXPORT_FAILED
        state["state"] = "failed_export"
        state["exception"] = str(exc)
    except Exception as exc:
        state["state"] = "failed"
        state["exception"] = str(exc)
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        signal_control["finalizing"] = True
        exit_code = apply_stop_rule(state, exit_code)
        changed = []
        for path, digest in ledger.items():
            try:
                if prior_guard.sha256(path) != digest:
                    changed.append(path)
            except OSError:
                changed.append(path)
        if changed:
            exit_code = EXIT_INPUT_CHANGED
            state["state"] = "failed_input_changed"
        exit_code = apply_stop_rule(state, exit_code)
        state.update(finished_utc=utc(), exit_code=exit_code, changed_inputs=changed,
                     protected_files=len(ledger))
        _json(run / "run_status.json", state)
        reconciled = run_state.reconcile_exit_code(run, exit_code)
        if reconciled != exit_code:
            exit_code = reconciled
            state["exit_code"] = reconciled
            state["exit_code_reconciled"] = True
            _json(run / "run_status.json", state)
        # Stato durabile anche senza il trap Slurm: se il processo viene ucciso
        # dopo questo punto, job_exit.json e' gia coerente con lo stato.
        run_state.write_job_exit(run, exit_code, state.get("state"))
        _json(run / "provenance" / "protected_inputs.json", ledger)
        try:
            import report_posterior
            report_posterior.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline posterior 4 vs 6 feature.")
    parser.add_argument("--base", type=Path, default=target_recompute.BASE)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archives", type=Path,
                        default=Path(__file__).parent / "ARCHIVES.json")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True,
                        help="obbligatorio: nessun pickle fidato senza hash noto")
    parser.add_argument("--spikes", type=Path, default=None)
    parser.add_argument("--chunk-epochs", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-count", type=int, default=2000)
    parser.add_argument("--sample-seed", type=int, default=2026092502)
    parser.add_argument("--score-chunk", type=int, default=4096)
    parser.add_argument("--proper-subset", type=int, default=0,
                        help=("righe per la densita posteriore propria (diagnostico costoso); "
                              "0 (default) = non calcolato"))
    parser.add_argument("--selftest-seed", type=int, default=2026092511)
    parser.add_argument("--selftest-walltime", type=float, default=300.0,
                        help="limite duro dello stadio selftest, in secondi")
    parser.add_argument("--export-walltime", type=float, default=600.0,
                        help="limite duro per ogni export di campioni, in secondi")
    parser.add_argument("--report-reserve", type=float, default=900.0,
                        help="secondi riservati a finalizzazione e report prima del limite Slurm")
    parser.add_argument("--stage-min-seconds", type=float, default=60.0,
                        help="tempo residuo minimo per iniziare uno stadio")
    parser.add_argument("--seed", type=int, default=2026092501)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--density-estimator", default="maf")
    parser.add_argument("--min-train-rows", type=int, default=200)
    parser.add_argument("--allow-interactive", action="store_true",
                        help="solo per smoke test locali: nessun risultato scientifico")
    args = parser.parse_args(argv)
    code = execute(args)
    print("Exit code: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
