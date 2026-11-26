#!/usr/bin/env python3
"""Fase 1 in un solo job SLURM: dal pacchetto verificato ai campioni dei due rami.

Ordine dei controlli:

1. hash degli archivi (prima di qualunque pickle fidato);
2. smoke test reale di sbi come processo figlio con limite duro (rete NSF6 e
   architettura verificate PRIMA del training lungo, con una sola chiamata a
   `sbi.train()` e snapshot dei soli pesi);
3. staging in streaming con gate QC e split per gruppo;
4. riferimento armonizzato a 200.1 s con il dizionario di analisi originale;
5. campionamento del CONTROLLO ufficiale (pickle immutabile, hash obbligatorio);
6. addestramento NSF6 da zero con checkpoint, poi salvataggio immediato;
7. campionamento NSF6;
8. report, anche in caso di errore.

Ogni stadio ha un limite duro e il pipeline riserva tempo per la finalizzazione:
un run incompleto non puo uscire con 0.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import dataset_stage
import official_control
import prior_guard
import run_state
import target_recompute
import timeout_guard

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_INPUT_CHANGED = 3
EXIT_NO_VALID_ROWS = 4
EXIT_TARGET_INVALID = 5
EXIT_SELFTEST_FAILED = 6
EXIT_EXPORT_FAILED = 7
EXIT_DEADLINE = 8
EXIT_TRAINING_FAILED = 9

DEFAULT_TIMEOUTS = {"selftest_walltime": 900.0, "export_walltime": 900.0,
                    "report_reserve": 900.0, "stage_min_seconds": 60.0}

ARMS = ("controllo_ufficiale", "nsf6_ricostruito")


class DeadlineStop(RuntimeError):
    pass


class StopRequested(RuntimeError):
    pass


class StageFailed(RuntimeError):
    def __init__(self, message, exit_code=EXIT_ERROR):
        super().__init__(message)
        self.exit_code = exit_code


def utc():
    return datetime.now(timezone.utc).isoformat()


def stage_command(code_dir, script, extra):
    return [timeout_guard.default_interpreter(), "-u", str(Path(code_dir) / script)] + extra


def deadline_epoch(report_reserve, env=None):
    env = os.environ if env is None else env
    raw = env.get("SLURM_JOB_END_TIME")
    if not raw:
        return None
    try:
        end = float(raw)
    except (TypeError, ValueError):
        return None
    return end - max(0.0, float(report_reserve)) if end > 0 else None


def gate(run, stage, needed_s, deadline, min_s):
    if timeout_guard.stop_requested():
        raise StopRequested("stop richiesto prima dello stadio " + stage)
    stop = run_state.stop_request(run)
    if stop:
        raise StopRequested("stop richiesto prima dello stadio " + stage)
    needed_s = float(needed_s)
    if deadline is None:
        return needed_s
    remaining = float(deadline) - time.time()
    if remaining < float(min_s):
        raise DeadlineStop("tempo residuo " + str(int(round(remaining))) +
                           "s inferiore al minimo " + str(int(min_s)) +
                           "s per lo stadio " + stage)
    return float(min(needed_s, remaining))


def verify_archives(base, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ledger = {}
    for name, entry in manifest.items():
        path = Path(base) / name
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise StageFailed("Archivio assente o incompleto: " + str(path))
        observed = prior_guard.sha256(path)
        if observed != entry["sha256"]:
            raise StageFailed("SHA256 diverso dal download verificato: " + name)
        ledger[str(path.resolve())] = observed
    return manifest, ledger


def install_signal_handlers(run, control):
    installed = []
    for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        short = name[3:]

        def handler(signum, frame, short=short):
            already = timeout_guard.stop_requested()
            try:
                run_state.record_signal(run, short, detail="ricevuto dal processo del pipeline")
            except Exception:
                pass
            timeout_guard.request_stop(short, run=run,
                                       reason="segnale " + short + " ricevuto dal pipeline")
            if not already and not control.get("finalizing") and \
                    timeout_guard._ACTIVE.get("process") is None:
                raise StopRequested("segnale " + short + " durante lo stadio attivo")

        try:
            signal.signal(signum, handler)
            installed.append(short)
        except (ValueError, OSError, RuntimeError):
            continue
    return installed


def run_stage(run, name, command, budget, code_dir):
    result = timeout_guard.run_stage(run, name, command, budget, cwd=code_dir)
    if result.get("interrupted"):
        raise StopRequested(timeout_guard.stage_failure_message(name, result))
    return result


def export_samples(run, code_dir, name, args, deadline):
    budget = gate(run, "export_" + name, args.export_walltime, deadline,
                  args.stage_min_seconds)
    if name == "controllo_ufficiale":
        command = stage_command(code_dir, "control_export.py", [
            "--posterior", str(args.official_posterior),
            "--posterior-sha256", args.official_posterior_sha256,
            "--target", str(run / "target" / "target.json"),
            "--out", str(run / "samples" / name),
            "--n-samples", str(args.sample_count), "--seed", str(args.draw_seed)])
    else:
        command = stage_command(code_dir, "sample_export.py", [
            "--model", str(run / "models" / "nsf6_ricostruito"),
            "--target", str(run / "target" / "target.json"),
            "--out", str(run / "samples" / name),
            "--n-samples", str(args.sample_count), "--seed", str(args.draw_seed)])
    result = run_stage(run, "export_" + name, command, budget, code_dir)
    if not result["ok"]:
        raise StageFailed(timeout_guard.stage_failure_message("export_" + name, result),
                          EXIT_EXPORT_FAILED)
    directory = run / "samples" / name
    reports = sorted(directory.glob("*_sampling_report.json"))
    if not reports:
        raise StageFailed("Export " + name + " senza report di campionamento",
                          EXIT_EXPORT_FAILED)
    return run_state.read_json(reports[0], {}) or {}


def execute(args):
    for key, value in DEFAULT_TIMEOUTS.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    timeout_guard.reset_stop()
    base = Path(args.base).resolve()
    run = Path(args.output).resolve()
    code_dir = Path(__file__).resolve().parent
    run.mkdir(parents=True, exist_ok=True)
    with (run / "execution.lock").open("x", encoding="utf-8") as handle:
        handle.write("pid=" + str(os.getpid()) + " utc=" + utc() + "\n")
    (run / "provenance").mkdir(exist_ok=True)
    (run / run_state.STAGE_DIR).mkdir(exist_ok=True)
    control = {"finalizing": False}
    installed = install_signal_handlers(run, control)
    deadline = deadline_epoch(args.report_reserve)
    state = {
        "state": "started", "started_utc": utc(), "base": str(base),
        "pipeline": "nsf_ricostruzione_fase1",
        "timeouts": {key: float(getattr(args, key)) for key in DEFAULT_TIMEOUTS},
        "soft_deadline_epoch": deadline,
        "signal_handlers_installed": installed,
        "official_posterior_overwritten": False,
        "fresh_training_not_fine_tuning": True,
        "new_simulations": 0,
        "slurm": {key: value for key, value in os.environ.items()
                  if key.startswith("SLURM_")},
    }
    run_state.update_status(run, **state)
    ledger, exit_code = {}, EXIT_ERROR
    try:
        if not os.environ.get("SLURM_JOB_ID") and not args.allow_interactive:
            raise StageFailed("Fase 1 consentita solo in un job SLURM. Usare il launcher.")
        manifest, ledger = verify_archives(base, args.archives)
        run_state.write_json(run / "input_archives.json", manifest)

        protected = {
            "prior": (Path(args.prior), args.prior_sha256),
            "official_posterior": (Path(args.official_posterior),
                                   args.official_posterior_sha256),
            "params": (Path(args.params), target_recompute.PARAMS_SHA256),
        }
        for key, (path, expected) in protected.items():
            if not expected:
                raise StageFailed("Hash obbligatorio assente per " + key)
            observed = prior_guard.sha256(path)
            if observed != expected:
                raise StageFailed("SHA256 di " + key + " diverso dall'atteso: " + observed)
            ledger[str(path.resolve())] = observed
        reference = Path(args.reference) if args.reference else (
            base / target_recompute.BENCHMARK / "target" / "spikes_seconds.pickle")
        if reference.is_file():
            ledger[str(reference.resolve())] = prior_guard.sha256(reference)
        else:
            fallback = base / target_recompute.NATIVE_RECORDING
            if not fallback.is_file():
                raise StageFailed("Riferimento Demo 2 assente: " + str(reference))
            ledger[str(fallback.resolve())] = prior_guard.sha256(fallback)
        run_state.write_json(run / "provenance" / "protected_inputs.json", ledger)

        # ------------------------------------------------------------ selftest
        budget = gate(run, "selftest", args.selftest_walltime, deadline,
                      args.stage_min_seconds)
        state["stage"] = "selftest"
        run_state.update_status(run, **state)
        result = run_stage(run, "selftest", stage_command(code_dir, "selftest_nsf.py", [
            "--out", str(run / "selftest"), "--prior", str(args.prior),
            "--prior-sha256", args.prior_sha256, "--seed", str(args.selftest_seed),
            "--walltime", str(int(budget)),
            "--epochs", str(args.selftest_epochs),
            "--patience", str(args.selftest_patience)]), budget, code_dir)
        selftest = run_state.read_json(run / "selftest" / "selftest_report.json", {}) or {}
        if not result["ok"]:
            raise StageFailed(timeout_guard.stage_failure_message("selftest", result),
                              EXIT_SELFTEST_FAILED)
        if not selftest:
            raise StageFailed("Selftest senza selftest_report.json", EXIT_SELFTEST_FAILED)
        if selftest.get("rejection_sampling_invoked"):
            raise StageFailed("Il selftest ha invocato il rejection sampling",
                              EXIT_SELFTEST_FAILED)
        if not (selftest.get("architecture") or {}).get("verified"):
            raise StageFailed("Architettura NSF6 non verificata nel selftest",
                              EXIT_SELFTEST_FAILED)
        state["selftest"] = {
            "sbi_version": selftest.get("sbi_version"),
            "architecture_verified": True,
            "single_train_call": (selftest.get("training") or {}).get("single_train_call"),
            "callback_declared_by_signature": (selftest.get("training") or {}).get(
                "callback_declared_by_signature"),
            "periodic_snapshots_written": (selftest.get("training") or {}).get(
                "periodic_snapshots_written"),
            "stage": result}
        run_state.update_status(run, **state)

        # ------------------------------------------------------------- staging
        gate(run, "staging", args.stage_min_seconds, deadline, args.stage_min_seconds)
        state["stage"] = "staging"
        run_state.update_status(run, **state)
        stage_report = dataset_stage.stage(
            base / "training.zip", manifest["training.zip"]["csv"], run / "staged",
            progress=lambda rows, accepted: print(
                "Staging: " + str(rows) + " righe, " + str(accepted) + " accettate",
                flush=True),
            expected_csv_bytes=manifest["training.zip"]["csv_bytes"])
        if stage_report["counts"]["rows_accepted"] == 0:
            raise StageFailed("Nessuna riga supera il gate QC: nessun addestramento",
                              EXIT_NO_VALID_ROWS)
        state["staged_rows"] = stage_report["counts"]["rows_accepted"]

        # -------------------------------------------------------------- target
        gate(run, "target", args.stage_min_seconds, deadline, args.stage_min_seconds)
        state["stage"] = "target"
        run_state.update_status(run, **state)
        try:
            target_report = target_recompute.recompute(
                base, run / "target", args.reference, None, args.params,
                args.analysis_seed)
        except target_recompute.TargetError as exc:
            raise StageFailed(str(exc), EXIT_TARGET_INVALID) from exc
        ledger.update(target_report.get("protected_inputs", {}))
        state["target"] = target_report["target"]
        run_state.update_status(run, **state)

        # ------------------------------------------------- controllo ufficiale
        state["stage"] = "export_controllo_ufficiale"
        run_state.update_status(run, **state)
        control_report = export_samples(run, code_dir, "controllo_ufficiale", args, deadline)
        state["control_sampling"] = control_report

        # ------------------------------------------------------------ training
        gate(run, "training", args.stage_min_seconds, deadline, args.stage_min_seconds)
        state["stage"] = "training"
        run_state.update_status(run, **state)
        import nsf_training

        def progress(substage, *_):
            run_state.update_status(run, training_substage=substage)

        try:
            nsf_training.train(run / "staged", run / "models" / "nsf6_ricostruito",
                               args.prior, args.prior_sha256, {
                                   "seed": args.seed, "batch_size": args.batch_size,
                                   "learning_rate": args.learning_rate,
                                   "max_epochs": args.max_epochs,
                                   "patience": args.patience,
                                   "snapshot_every": args.snapshot_every,
                                   "threads": args.threads,
                                   "score_chunk": args.score_chunk}, progress)
        except Exception as exc:
            raise StageFailed("Addestramento NSF6 fallito: " + str(exc),
                              EXIT_TRAINING_FAILED) from exc

        # ------------------------------------------------------- export NSF6
        state["stage"] = "export_nsf6_ricostruito"
        run_state.update_status(run, **state)
        nsf6_report = export_samples(run, code_dir, "nsf6_ricostruito", args, deadline)
        state["nsf6_sampling"] = nsf6_report
        state["state"] = "completed_for_review"
        exit_code = EXIT_OK
    except StopRequested as exc:
        signame = (timeout_guard.stop_signal() or "").upper()
        exit_code = timeout_guard.stop_exit_code()
        state["state"] = ("terminated_by_signal" if signame in ("TERM", "INT")
                          else "failed_stop_requested")
        state["exception"] = str(exc)
        state["stop_signal"] = signame
    except DeadlineStop as exc:
        exit_code = EXIT_DEADLINE
        state["state"] = "failed_deadline"
        state["exception"] = str(exc)
    except StageFailed as exc:
        exit_code = exc.exit_code
        state["state"] = "failed"
        state["exception"] = str(exc)
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    except Exception as exc:
        exit_code = EXIT_ERROR
        state["state"] = "failed"
        state["exception"] = type(exc).__name__ + ": " + str(exc)
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        control["finalizing"] = True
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
        state.update(finished_utc=utc(), exit_code=exit_code, changed_inputs=changed,
                     protected_files=len(ledger), stage="done")
        run_state.update_status(run, **state)
        reconciled = run_state.reconcile_exit_code(run, exit_code)
        if reconciled != exit_code:
            exit_code = reconciled
            run_state.update_status(run, exit_code=reconciled, exit_code_reconciled=True)
        run_state.write_job_exit(run, exit_code, run_state.read_status(run).get("state"))
        run_state.write_json(run / "provenance" / "protected_inputs.json", ledger)
        try:
            import report_nsf
            report_nsf.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fase 1: staging, target, NSF6, campioni.")
    parser.add_argument("--base", type=Path, default=target_recompute.BASE)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archives", type=Path,
                        default=Path(__file__).parent / "ARCHIVES.json")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--official-posterior", required=True, type=Path)
    parser.add_argument("--official-posterior-sha256", required=True)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026093001)
    parser.add_argument("--draw-seed", type=int, default=2026093002)
    parser.add_argument("--analysis-seed", type=int, default=2026093003)
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--score-chunk", type=int, default=4096)
    parser.add_argument("--selftest-seed", type=int, default=2026093001)
    parser.add_argument("--selftest-epochs", type=int, default=2)
    parser.add_argument("--selftest-patience", type=int, default=2)
    parser.add_argument("--selftest-walltime", type=float, default=900.0)
    parser.add_argument("--export-walltime", type=float, default=900.0)
    parser.add_argument("--report-reserve", type=float, default=900.0)
    parser.add_argument("--stage-min-seconds", type=float, default=60.0)
    parser.add_argument("--allow-interactive", action="store_true")
    args = parser.parse_args(argv)
    code = execute(args)
    print("Exit code: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
