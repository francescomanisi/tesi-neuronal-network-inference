#!/usr/bin/env python3
"""Report e archivio leggero, leggibili anche senza importare AutoMIND."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tarfile


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def collect(run):
    run = run.resolve()
    if not run.is_dir():
        raise ValueError("Directory del run inesistente.")
    status = read_json(run / "run_status.json", {"state": "not_started_or_no_status"})
    target = read_json(run / "target" / "reference_check.json", {})
    candidates = [read_json(p, {"state": "unreadable_status", "path": str(p)})
                  for p in sorted((run / "candidates").glob("*/status.json"))]
    counts = dict(Counter(c.get("state", "unknown") for c in candidates))
    eligible = sorted((c for c in candidates if c.get("eligible_complete_simulation") and c.get("distance_demo_log_l1") is not None),
                      key=lambda c: (c["distance_demo_log_l1"], c["candidate_id"]))
    scheduler = read_json(run / "job_exit.json", {})
    unfinished = [c.get("candidate_id") for c in candidates if c.get("state") in ("queued", "running", "simulated")]
    declared_n = status.get("n_samples", 20)
    report = ["# Benchmark completo Demo 2 — report operativo", "",
              f"Generato: {datetime.now(timezone.utc).isoformat()}",
              f"Directory HPC: `{run}`", "",
              f"Stato registrato: **{status.get('state')}**.",
              f"Exit code dello script: {status.get('exit_code', 'non disponibile')}.",
              f"Exit code del job: {scheduler.get('exit_code', 'non disponibile o job ancora attivo')}.",
              f"Candidati con file di stato: {len(candidates)}/{declared_n}.",
              f"Candidati in attesa, in corso o non ancora analizzati: {unfinished}.",
              f"Conteggi degli stati: `{counts}`.", "",
              "## Riferimento prima del campionamento", "",
              f"Feature grezze compatibili con il notebook: {target.get('raw_matches', 'non disponibile')}.",
              f"Vettore standardizzato compatibile: {target.get('standard_matches', 'non disponibile')}.",
              f"Feature grezze: `{target.get('raw', [])}`.",
              f"Feature standardizzate: `{target.get('standardized', [])}`.", "",
              "## Esiti delle simulazioni", "",
              f"Simulazioni complete con le quattro feature positive e finite: **{len(eligible)}**.",
              "Questo conteggio descrive candidati valutabili; non e una percentuale di buoni fit.",
              "La distanza principale riproduce la L1 logaritmica della demo. Le distanze standardizzate sono diagnostiche aggiuntive.", "",
              "| ID | Seed | Stato | Early stop | Picchi | Durata simulata s | Distanza demo |",
              "|---:|---:|---|---|---:|---:|---:|"]
    for c in candidates:
        distance = c.get("distance_demo_log_l1")
        dist_text = f"{distance:.8g}" if isinstance(distance, (int, float)) else "—"
        report.append(f"| {c.get('candidate_id', '—')} | {c.get('random_seed', '—')} | {c.get('state')} | {c.get('early_stopped', '—')} | {c.get('detected_peaks', '—')} | {c.get('actual_sim_time_s', '—')} | {dist_text} |")
    report.extend(["", "## Interpretazione e integrita", "",
                   f"Input ricontrollati a fine esecuzione: {status.get('protected_inputs_checked', False)}.",
                   f"Input cambiati: `{status.get('changed_inputs', [])}`.",
                   "Il benchmark non assegna automaticamente un'etichetta di validazione scientifica al fit.",
                   "Per giudicare la compatibilita servono feature, distribuzione delle distanze e grafici; un rango 1 non basta.",
                   "Gli arresti anticipati conservano l'analisi ufficiale, che puo includere un intervallo piu lungo del tempo simulato; sono esclusi dalla classifica delle simulazioni complete.",
                   "I pickle grezzi e i log completi restano nella cartella HPC. Questo archivio contiene solo report, tabelle, codice/configurazioni testuali e figure.", ""])
    if eligible:
        report.extend([f"Candidato completo con distanza minore: **{eligible[0]['candidate_id']:03d}**; distanza **{eligible[0]['distance_demo_log_l1']:.8g}**.", ""])
    else:
        report.extend(["**Nessun candidato completo valutabile e disponibile nel report corrente.** Consultare gli stati e i log, senza scegliere un 'migliore' per forza.", ""])
    if status.get("error"):
        report.extend(["## Errore principale", "", "```text", status["error"], "```", ""])
    (run / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    compact = {"run": str(run), "run_status": status, "job_exit": scheduler,
               "reference": target, "candidate_state_counts": counts, "candidates": candidates}
    (run / "REPORT.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # I log possono essere molto grandi: allega soltanto le ultime righe in un file dedicato.
    tails = []
    log_paths = list(run.glob("*.out")) + list(run.glob("*.err")) + list((run / "candidates").glob("*/*.log"))
    for path in sorted(log_paths):
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 16000))
            tail = f.read().decode("utf-8", errors="replace")
        tails.append(f"\n### {path.relative_to(run)}\n{tail}")
    (run / "log_tails.txt").write_text("\n".join(tails), encoding="utf-8")
    # Controlla esplicitamente i percorsi: non includere pickle, cache o symlink.
    chosen = [run / n for n in ("REPORT.md", "REPORT.json", "log_tails.txt", "run_status.json", "job_exit.json", "submission.json", "error.txt")]
    for directory in ("tables", "figures", "provenance", "target"):
        chosen.extend(p for p in (run / directory).glob("*") if p.suffix in (".json", ".csv", ".txt", ".py", ".md", ".png"))
    chosen.extend((run / "candidates").glob("*/status.json"))
    archive = run / "report_da_condividere.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in sorted(set(chosen)):
            if p.is_file() and not p.is_symlink():
                tar.add(p, arcname=p.relative_to(run).as_posix(), recursive=False)
    print("REPORT: " + str(run / "REPORT.md"))
    print("ARCHIVIO: " + str(archive))
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    collect(parser.parse_args().run)
