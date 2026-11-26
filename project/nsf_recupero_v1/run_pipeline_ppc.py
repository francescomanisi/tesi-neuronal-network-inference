#!/usr/bin/env python3
"""Fase 2 (job separato): 120 simulazioni PPC, figure e report.

Rifiuta di partire su un run non completato. Alla fine scrive sempre un report,
anche se il job viene troncato: `ppc/job_exit_ppc.json` e l'exit code della shell
sono riconciliati con `ppc/ppc_report.json` (un run incompleto non esce con 0).
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import run_state


def utc():
    return datetime.now(timezone.utc).isoformat()


def execute(args):
    run = Path(args.run).resolve()
    status = run_state.read_status(run)
    if status.get("state") != "completed_for_review":
        raise RuntimeError(
            "Run non completato (stato " + str(status.get("state")) +
            "): il PPC non viene lanciato su un run parziale.")
    target_dir = run / "target"
    missing = [name for name in ("target.json", "analysis_options.pickle",
                                 "quality_summary.json", "quality_profiles.npz",
                                 "reference_trace.npz")
               if not (target_dir / name).is_file()]
    if missing:
        raise RuntimeError("Artefatti del target mancanti: " + ", ".join(missing))
    samples = list(args.samples)
    for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
        if not any(item.startswith(arm + "=") for item in samples):
            raise RuntimeError("Campioni mancanti per il ramo " + arm)

    import ppc_run

    ppc_args = argparse.Namespace(
        run=run, target_dir=target_dir, params=Path(args.params),
        prior=Path(args.prior), prior_sha256=args.prior_sha256,
        samples=ppc_run.parse_samples(samples), n_circuits=args.n_circuits,
        draw_seed=args.draw_seed,
        sim_seeds=tuple(int(value) for value in str(args.sim_seeds).split(",")),
        analysis_seed=args.analysis_seed, workers=args.workers,
        per_sim_walltime=args.per_sim_walltime, report_reserve=args.report_reserve,
        allow_interactive=args.allow_interactive)
    code = ppc_run.execute(ppc_args)
    ppc_dir = run / "ppc"
    report = run_state.read_json(ppc_dir / "ppc_report.json", {}) or {}
    # Nessun "falso 0": se il report dice che il PPC non e completo, l'exit code
    # non puo restare 0, qualunque cosa abbia restituito il passo precedente.
    complete = (int(report.get("terminal_tasks") or 0) == int(report.get("tasks") or -1)
                and not report.get("deadline_hit") and not report.get("signal")
                and not report.get("pool_failures"))
    if int(code) == 0 and not complete:
        code = 9
    run_state.write_json(ppc_dir / "job_exit_ppc.json", {
        "exit_code": int(code), "state": report.get("states"),
        "terminal_tasks": report.get("terminal_tasks"), "tasks": report.get("tasks"),
        "incomplete": int(code) != 0, "utc": utc()})
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="PPC armonizzato (fase 2).")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--samples", action="append", required=True)
    parser.add_argument("--n-circuits", type=int, default=20)
    parser.add_argument("--draw-seed", type=int, default=2026093002)
    parser.add_argument("--sim-seeds", type=str, default="2026093011,2026093012,2026093013")
    parser.add_argument("--analysis-seed", type=int, default=2026093003)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--per-sim-walltime", type=float, default=3000.0)
    parser.add_argument("--report-reserve", type=float, default=900.0)
    parser.add_argument("--allow-interactive", action="store_true")
    args = parser.parse_args(argv)
    if not args.workers:
        import pool_runner
        args.workers = pool_runner.environment_workers(4)
    run = Path(args.run).resolve()
    code = 2
    try:
        code = execute(args)
    except Exception:
        ppc_dir = run / "ppc"
        ppc_dir.mkdir(parents=True, exist_ok=True)
        (ppc_dir / "ppc_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run_state.write_json(ppc_dir / "job_exit_ppc.json",
                             {"exit_code": 2, "incomplete": True, "utc": utc()})
    finally:
        try:
            import report_nsf
            report_nsf.collect(run)
        except Exception:
            (run / "report_error.txt").write_text(traceback.format_exc(),
                                                  encoding="utf-8")
    print("Exit code PPC: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
