#!/usr/bin/env python3
"""Finalizzatore unico del run: stato, exit code riconciliato, report e archivio.

Usato dai trap del launcher Slurm, cosi esiste un solo posto che decide l'exit code:

  python -u finalize_run.py --signal USR1 RUN          # segnale di anticipo Slurm
  python -u finalize_run.py --fail MOTIVO --exit-code 2 RUN
  python -u finalize_run.py RUN RC

Regola non negoziabile: un run incompleto NON puo uscire con 0, e un exit non zero
non viene mai riscritto a 0.
"""
import argparse
from pathlib import Path
import sys
import traceback

import run_state

EXIT_REPORT_FAILED = 2


def finalize(run, rc, run_report=True):
    run = Path(run)
    status = run_state.read_status(run)
    code = run_state.reconcile_exit_code(run, rc)
    extra = {"reconciled_from": int(rc or 0),
             "state_source": ("run_status.json" if status
                              else "run_status.json assente")}
    run_state.write_job_exit(run, code, status.get("state"), extra=extra)
    if run_report:
        try:
            import report_pilota
            report_pilota.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(),
                                                  encoding="utf-8")
            if code == 0:
                code = EXIT_REPORT_FAILED
            run_state.write_job_exit(run, code, status.get("state"),
                                     extra={**extra, "report_failed": True})
    print("Finalize: stato=" + str(status.get("state")) + " exit_code=" + str(code),
          flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Finalizza il run del pilota.")
    parser.add_argument("run", type=Path)
    parser.add_argument("rc", nargs="?", type=int, default=0)
    parser.add_argument("--signal", default=None,
                        help="registra un segnale ricevuto (USR1 = anticipo Slurm)")
    parser.add_argument("--fail", default=None,
                        help="registra un prerequisito fallito con stato durabile")
    parser.add_argument("--exit-code", type=int, default=2)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args(argv)
    if args.signal:
        payload = run_state.record_signal(args.run, args.signal)
        print("Segnale registrato: " + str(payload), flush=True)
        return 0
    if args.fail:
        run_state.update_status(args.run, state="failed_prerequisites",
                                exception=str(args.fail), stage="prerequisites",
                                exit_code=int(args.exit_code),
                                finished_utc=run_state.utc())
        print("Prerequisito fallito: " + str(args.fail), flush=True)
        return finalize(args.run, int(args.exit_code),
                        run_report=not args.no_report)
    return finalize(args.run, args.rc, run_report=not args.no_report)


if __name__ == "__main__":
    sys.exit(main())
