#!/usr/bin/env python3
"""Pipeline completa 4 vs 6 feature, da eseguire in un job SLURM.

Ordine dei controlli, pensato per non bruciare ore di calcolo su prerequisiti che
potevano fallire subito:

1. verifica hash degli archivi (prima di qualunque pickle fidato);
2. smoke test reale di sbi su dati sintetici (prima dello staging: se l'ambiente
   non regge un addestramento di 2 epoche, il job si ferma qui);
3. staging in streaming con gate QC e split per gruppo;
4. ricalcolo del target a 200.1 s con la configurazione ufficiale fornita;
5. addestramento (supporto del prior verificato su TUTTE le righe staged);
6. campionamento ed export dei 28 parametri fisici;
7. report, anche in caso di errore.

Il ledger degli input protetti (archivi, prior, heldout, spike di riferimento,
modulo di analisi) viene riverificato alla fine con un solo controllo esterno.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import sys
import traceback
from pathlib import Path

import dataset_stage
import prior_guard
import sample_export
import selftest_sbi
import target_recompute
import train_posterior

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_INPUT_CHANGED = 3
EXIT_NO_VALID_ROWS = 4
EXIT_TARGET_OUT_OF_DOMAIN = 5
EXIT_SELFTEST_FAILED = 6


def utc():
    return datetime.now(timezone.utc).isoformat()


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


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


def execute(args):
    base = Path(args.base).resolve()
    run = Path(args.output).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "execution.lock").open("x", encoding="utf-8") as handle:
        handle.write("pid=" + str(os.getpid()) + " utc=" + utc() + "\n")
    (run / "provenance").mkdir(exist_ok=True)

    state = {"state": "started", "started_utc": utc(), "base": str(base),
             "exploratory_training_label": ("Addestramento esplorativo esplicitamente "
                                            "etichettato; provenienza di tutti i batch del "
                                            "training non certificata."),
             "coarse_six_feature_experiment": ("Esperimento grezzo a 6 feature: non e un "
                                               "posterior condizionato sulla forma d'onda."),
             "new_simulations_during_training": 0,
             "official_posterior_overwritten": False}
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

        state["stage"] = "selftest"
        _json(run / "run_status.json", state)
        try:
            selftest = selftest_sbi.run_selftest(run / "selftest", prior_path,
                                                 args.prior_sha256, args.selftest_seed)
        except Exception as exc:
            exit_code = EXIT_SELFTEST_FAILED
            raise RuntimeError("Smoke test sbi fallito: " + str(exc)) from exc
        state["selftest"] = {"sbi_version": selftest.get("sbi_version"),
                             "variants": sorted(selftest.get("variants", {}))}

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

        state["stage"] = "target"
        _json(run / "run_status.json", state)
        target_report = target_recompute.recompute(base, run / "target", args.spikes,
                                                   base / "heldout.zip", None)
        ledger.update(target_report.get("protected_inputs", {}))
        _json(run / "provenance" / "protected_inputs.json", ledger)

        state["stage"] = "training"
        _json(run / "run_status.json", state)
        train_posterior.execute(argparse.Namespace(
            staged=run / "staged", prior=prior_path, prior_sha256=args.prior_sha256,
            out=run / "models", chunk_epochs=args.chunk_epochs, max_rounds=args.max_rounds,
            early_stopping_patience=args.early_stopping_patience,
            validation_fraction=args.validation_fraction, batch_size=args.batch_size,
            sample_count=args.sample_count, score_chunk=args.score_chunk,
            proper_subset=args.proper_subset, seed=args.seed, threads=args.threads,
            device=args.device, density_estimator=args.density_estimator,
            min_train_rows=args.min_train_rows))

        state["stage"] = "sampling"
        _json(run / "run_status.json", state)
        sampling = {}
        for model_dir in sorted((run / "models").glob("posterior_*")):
            if not (model_dir / "model.json").is_file():
                continue
            sampling[model_dir.name] = sample_export.export(
                model_dir, target_report["target"], run / "staged",
                run / "samples" / model_dir.name, args.sample_count, args.sample_seed,
                args.proper_subset, args.score_chunk)
        if not sampling:
            raise RuntimeError("Nessun modello esportato: campionamento non eseguito")
        state.update(stage="report", sampling=sampling, target=target_report["target"])
        exit_code = EXIT_OK
        state["state"] = "completed_for_review"
    except Exception as exc:
        state["state"] = "failed"
        state["exception"] = str(exc)
        (run / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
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
                     protected_files=len(ledger))
        _json(run / "provenance" / "protected_inputs.json", ledger)
        _json(run / "run_status.json", state)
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
    parser.add_argument("--proper-subset", type=int, default=128)
    parser.add_argument("--selftest-seed", type=int, default=2026092511)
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
