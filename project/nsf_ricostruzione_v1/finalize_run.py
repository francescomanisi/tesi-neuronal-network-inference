#!/usr/bin/env python3
"""Finalizzatore unico di un run: stato, exit code riconciliato, report compatto.

Usato dai trap dei launcher Slurm, cosi esiste un solo posto che decide l'exit
code finale:

  python -u finalize_run.py --signal USR1 RUN          # segnale di anticipo
  python -u finalize_run.py --fail MOTIVO --exit-code 2 RUN
  python -u finalize_run.py RUN RC

Regola non negoziabile: l'exit code scritto in `job_exit.json` e quello restituito
dalla shell sono riconciliati con `run_status.json`. Un run incompleto NON puo
uscire con 0. Adattato da `posterior_morfologico_v4/finalize_run.py`: cambia solo
il modulo di report (`report_nsf`) e il nome del file di uscita per la fase PPC.
"""
import argparse
from pathlib import Path
import sys
import traceback

import run_state

EXIT_REPORT_FAILED = 2


def finalize(run, rc, exit_file=run_state.JOB_EXIT, run_report=True, reconcile=True):
    run = Path(run)
    status = run_state.read_status(run)
    code = run_state.reconcile_exit_code(run, rc) if reconcile else int(rc or 0)
    extra = {"reconciled_from": int(rc or 0),
             "reconciled": bool(reconcile),
             "state_source": ("run_status.json" if status else "run_status.json assente")}
    run_state.write_job_exit(run, code, status.get("state"), exit_file=exit_file,
                             extra=extra)
    if run_report:
        try:
            import report_nsf
            report_nsf.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(),
                                                  encoding="utf-8")
            if code == 0:
                code = EXIT_REPORT_FAILED
            run_state.write_job_exit(run, code, status.get("state"), exit_file=exit_file,
                                     extra={**extra, "report_failed": True})
    print("Finalize: stato=" + str(status.get("state")) + " exit_code=" + str(code) +
          " job_exit=" + str(exit_file), flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Finalizza un run e riconcilia l'exit code.")
    parser.add_argument("run", type=Path)
    parser.add_argument("rc", nargs="?", type=int, default=0)
    parser.add_argument("--signal", default=None,
                        help="registra un segnale ricevuto (USR1 = anticipo Slurm)")
    parser.add_argument("--fail", default=None,
                        help="registra un prerequisito fallito con stato durabile")
    parser.add_argument("--exit-code", type=int, default=2)
    parser.add_argument("--exit-file", default=run_state.JOB_EXIT,
                        help="percorso relativo alla cartella del run")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-reconcile", action="store_true",
                        help=("non riconciliare con run_status.json: usato dalla fase 2, "
                              "che ha uno stato proprio in ppc/"))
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
        return finalize(args.run, int(args.exit_code), exit_file=args.exit_file,
                        run_report=not args.no_report, reconcile=not args.no_reconcile)
    return finalize(args.run, args.rc, exit_file=args.exit_file,
                    run_report=not args.no_report, reconcile=not args.no_reconcile)


if __name__ == "__main__":
    sys.exit(main())
