#!/usr/bin/env python3
"""Recupero del PPC di `nsf_ricostruzione_v1` senza nuove simulazioni ne training.

Lavora su una cartella di run GIA ESISTENTE e non modifica nessun file originale:
tutto cio che produce va in una cartella nuova `<run>/recupero_v1` (o con un
suffisso temporale se esiste gia).

Passi:

1. inventario dei dati conservati per ogni task del piano (`disponibilita_dati.csv`);
2. rianalisi dei task `simulation_error` la cui simulazione e arrivata a 200.1 s
   e ha lasciato `simulation_raw.pickle`: stessa funzione di analisi del worker
   (`ppc_worker.analyze_simulation`), stesso `analysis_options.pickle`, stesso
   seme di analisi 2026093003; i non finiti vanno in JSON come null con
   registro esplicito. Dove la v1 aveva gia salvato `rate_trace.npz`, la traccia
   ricalcolata viene confrontata con quella originale (controllo di identita);
3. tabella dei candidati, figure corrette (profili su -1..+3 s), controllo delle
   figure (`controllo_figure.csv`), valutazione congiunta tempi + forma;
4. rapporto `RAPPORTO_RECUPERO.md` e archivio leggero da scaricare.

Exit code: 0 = recupero completo e figure senza problemi di specifica;
3 = recupero parziale (task non recuperabili o dati mancanti dichiarati);
2 = errore.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import time
import traceback

import numpy as np

import feature_contract as fc
import figure_spec
import joint_eval
import json_safe
import plot_figures
import ppc_worker
import trace_utils

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PARTIAL = 3
ANALYSIS_SEED = 2026093003
NAN_JSON_MARKER = "Out of range float values are not JSON compliant"
CANDIDATE_FILES = ("status.json", "analysis.json", "rate_trace.npz", "quality_profiles.npz",
                   "simulation_raw.pickle", "params_input.pickle", "worker.log")


class RecoveryError(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def output_dir(run, name="recupero_v1"):
    out = Path(run) / name
    if out.exists():
        out = Path(run) / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True)
    return out


# --------------------------------------------------------------------------- #
# 1. Inventario
# --------------------------------------------------------------------------- #
def inventory(ppc_dir, plan):
    rows = []
    for item in plan:
        folder = Path(ppc_dir) / "candidates" / item["task"]
        status = read_json(folder / "status.json", {}) or {}
        row = {"task": item["task"], "arm": item["arm"], "circuit": item["circuit"],
               "replicate": item["replicate"], "seed": item["seed"],
               "original_state": status.get("state", "missing"),
               "actual_sim_time_s": status.get("actual_sim_time_s"),
               "early_stopped": status.get("early_stopped")}
        for name in CANDIDATE_FILES:
            path = folder / name
            row[name] = int(path.stat().st_size) if path.is_file() else None
        reason = str(status.get("reason") or "")
        row["failure_is_nan_json"] = NAN_JSON_MARKER in reason
        row["recoverable_from_raw"] = (row["original_state"] == "simulation_error" and
                                       row["simulation_raw.pickle"] is not None)
        rows.append(row)
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key)
                             for key in keys})


# --------------------------------------------------------------------------- #
# 2. Rianalisi da simulation_raw.pickle
# --------------------------------------------------------------------------- #
def automind_modules():
    """Import nell'ordine richiesto da AutoMIND: brian2, sim, poi utils."""
    import brian2 as b2
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import analysis_utils
    return b2.second, analysis_utils


def compare_traces(original_npz, recovered_npz):
    if not Path(original_npz).is_file():
        return {"checked": False, "reason": "rate_trace.npz originale assente"}
    if not Path(recovered_npz).is_file():
        return {"checked": False, "reason": "rate_trace.npz ricalcolato assente"}
    with np.load(original_npz) as a, np.load(recovered_npz) as b:
        same = all(key in b.files and a[key].shape == b[key].shape and
                   np.array_equal(a[key], b[key]) for key in a.files)
        return {"checked": True, "identical": bool(same),
                "keys": sorted(a.files)}


def recover_task(item, ppc_dir, out_dir, target_dir, second_unit, analysis_utils,
                 analysis_seed=ANALYSIS_SEED):
    """Rianalizza UN task dal suo simulation_raw.pickle, scrivendo solo in out_dir."""
    source = Path(ppc_dir) / "candidates" / item["task"]
    folder = Path(out_dir) / "candidates" / item["task"]
    folder.mkdir(parents=True, exist_ok=True)
    original = read_json(source / "status.json", {}) or {}
    reason = str(original.get("reason") or "")
    recovery = {"source": "simulation_raw.pickle", "original_state": original.get("state"),
                "original_reason_last_line": reason.strip().splitlines()[-1]
                if reason.strip() else None,
                "original_failure_is_nan_json": NAN_JSON_MARKER in reason,
                "new_simulation": False, "analysis_seed": int(analysis_seed),
                "code": "nsf_recupero_v1/recover_run.py -> ppc_worker.analyze_simulation",
                "started_utc": utc()}
    status = {key: value for key, value in original.items() if key != "reason"}
    status.update({"state": "recovering", "recovery": recovery})
    json_safe.write_json(folder / "status.json", status)
    started = time.monotonic()
    try:
        raw = source / "simulation_raw.pickle"
        recovery["raw_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
        with raw.open("rb") as handle:
            result = pickle.load(handle)
        with (folder / "worker_recovery.log").open("w", encoding="utf-8") as log:
            from contextlib import redirect_stderr, redirect_stdout
            with redirect_stdout(log), redirect_stderr(log):
                state = ppc_worker.analyze_simulation(
                    folder, result, target_dir, item["arm"], item["circuit"],
                    item["replicate"], item["seed"], analysis_seed, second_unit,
                    analysis_utils, started)
    except Exception:
        state = "recovery_failed"
        recovery["error"] = traceback.format_exc()
    recovery["finished_utc"] = utc()
    recovery["recovered_state"] = state
    recovery["trace_identity"] = compare_traces(source / "rate_trace.npz",
                                                folder / "rate_trace.npz")
    ppc_worker.update_status(folder, state=state, recovery=recovery)
    return state, recovery


# --------------------------------------------------------------------------- #
# 3. Record, tabelle, figure
# --------------------------------------------------------------------------- #
def collect_records(plan, out_dir, ppc_dir):
    records = []
    for item in plan:
        recovered = Path(out_dir) / "candidates" / item["task"]
        original = Path(ppc_dir) / "candidates" / item["task"]
        status = read_json(recovered / "status.json") or read_json(original / "status.json",
                                                                   {}) or {}
        analysis = (read_json(recovered / "analysis.json") or
                    read_json(original / "analysis.json", {}) or {})
        record = {"task": item["task"], "arm": item["arm"], "circuit": item["circuit"],
                  "replicate": item["replicate"], "seed": item["seed"],
                  "state": status.get("state", "missing"),
                  "recovered": bool(status.get("recovery")),
                  "original_state": (status.get("recovery") or {}).get("original_state",
                                                                       status.get("state")),
                  "trace_saved": analysis.get("trace_saved"),
                  "burst_count": analysis.get("burst_count"),
                  "worst_screening_error": analysis.get("worst_screening_error"),
                  "quality_state": (analysis.get("quality") or {}).get("state"),
                  "comparison_state": ((analysis.get("quality") or {}).get("comparison")
                                       or {}).get("state"),
                  "non_finite_fields": (analysis.get("non_finite_fields") or {}).get("count",
                                                                                     0)}
        for name in fc.FEATURES_6:
            record["feature." + name] = (analysis.get("features") or {}).get(name)
        for name in fc.FEATURES_6:
            record["screening_error." + name] = (
                analysis.get("screening_error_per_feature") or {}).get(name)
        comparison = (analysis.get("quality") or {}).get("comparison") or {}
        for key in figure_spec.METRIC_KEYS:
            record["shape." + key] = comparison.get(key)
        records.append(record)
    return records


def figure_check(index, plan):
    rows = []
    for info in index.get("figures", []):
        png = Path(info.get("png") or "")
        panels = info.get("panels") or []
        empty = [panel for panel in panels if not panel["has_data"]]
        rows.append({"figure": png.name, "kind": info.get("kind"),
                     "task": info.get("task"), "state": info.get("state"),
                     "png_bytes": png.stat().st_size if png.is_file() else None,
                     "panels": len(panels), "panels_with_data": len(panels) - len(empty),
                     "empty_panels": "; ".join("%s: %s" % (p["panel"], p["empty_reason"])
                                               for p in empty),
                     "spec_problems": len(info.get("spec_problems") or [])})
    candidate_figures = {row["task"] for row in rows if row["kind"] == "candidate"}
    missing = [item["task"] for item in plan if item["task"] not in candidate_figures]
    return rows, missing


def export_profiles(enriched, reference, path):
    """Profili mediani e quartili di tutti i candidati + riferimento, griglia inclusa."""
    payload = {"grid_s": trace_utils.profile_grid()}
    band, _ = figure_spec._profile_band(reference.get("profiles", {}))
    if band is not None:
        payload.update({"reference_q25": band[0], "reference_median": band[1],
                        "reference_q75": band[2]})
    for item in enriched:
        band, _ = figure_spec._profile_band(item["candidate"].get("profiles", {}))
        if band is not None:
            for name, values in zip(("q25", "median", "q75"), band):
                payload[item["task"] + "__" + name] = values
    np.savez_compressed(path, **payload)
    return len([key for key in payload if key.endswith("__median")])


# --------------------------------------------------------------------------- #
# 4. Rapporto e archivio
# --------------------------------------------------------------------------- #
def report_markdown(context):
    lines = ["# Recupero del PPC NSF6 contro controllo ufficiale", "",
             "Pacchetto `nsf_recupero_v1`. Nessuna nuova simulazione, nessun nuovo "
             "addestramento: analisi e figure ricostruite dai dati gia conservati nel run.",
             "", "Run: `%s`" % context["run"], "Cartella del recupero: `%s`" % context["out"],
             "Esito del recupero: **%s** (exit code %d)" % (context["outcome"],
                                                            context["exit_code"]), "",
             "## Che cosa e stato corretto", "",
             "1. **Profili vuoti**: i profili normalizzati sono salvati sulla griglia "
             "dell'epoca -1..+3 s (4001 campioni, `legacy_core.GRID`), ma i pannelli "
             "usavano -1..+1 s (2001 campioni) e il renderer scartava ogni curva di "
             "lunghezza diversa senza segnalarlo. Ora asse e profili coincidono e una "
             "lunghezza incompatibile e scritta sul pannello e contata nel controllo.",
             "2. **4 analisi perse per NaN nel JSON**: simulazioni complete a 200.1 s "
             "fallite alla scrittura di `analysis.json` per un NaN (attraversamento di "
             "livello assente in un'epoca). I non finiti sono ora `null` con registro "
             "`non_finite_fields`; mai convertiti in zero.",
             "3. **Impaginazione**: titolo e sottotitolo a capo, note sopra i pannelli, "
             "zoom nativo -1..+3 s separato per riferimento e simulazione, tabella dei "
             "valori del candidato, gallerie con assi condivisi e motivo dei dati "
             "mancanti per cella.",
             "4. **Feature e metriche di gruppo**: punti posizionati per (circuito, seme), "
             "non piu linee su indici compattati che mescolavano circuiti diversi.",
             "5. **Una figura per ogni simulazione** (%d/%d), anche senza dati." % (
                 context["candidate_figures"], context["planned"]), "",
             "## Dati disponibili sul cluster", "",
             "| File | Task con il file (su %d) |" % context["planned"], "|---|---:|"]
    for name, count in context["availability"].items():
        lines.append("| %s | %d |" % (name, count))
    lines += ["", "## Rianalisi dei task falliti", ""]
    if context["recoveries"]:
        lines += ["| Task | Stato originale | Causa | Stato recuperato | Traccia identica "
                  "alla v1 | Valori non finiti -> null |", "|---|---|---|---|---|---:|"]
        for task, info in context["recoveries"].items():
            identity = info.get("trace_identity") or {}
            lines.append("| %s | %s | %s | %s | %s | %s |" % (
                task, info.get("original_state"),
                "NaN nel JSON" if info.get("original_failure_is_nan_json") else
                (info.get("original_reason_last_line") or "?"),
                info.get("recovered_state"),
                ("si" if identity.get("identical") else "NO") if identity.get("checked")
                else "non verificabile", info.get("non_finite_count", "n/d")))
    else:
        lines.append("Nessun task da rianalizzare.")
    if context["not_recoverable"]:
        lines += ["", "Task falliti NON recuperabili (simulation_raw.pickle assente): " +
                  ", ".join(context["not_recoverable"])]
    lines += ["", "## Controllo delle figure", "",
              "- Figure rese: %d; saltate: %d; problemi di specifica: %d." % (
                  context["figures"]["rendered"], context["figures"]["skipped"],
                  context["figures"]["spec_problems"]),
              "- Figure per candidato mancanti: %s." % (
                  ", ".join(context["missing_figures"]) or "nessuna"),
              "- Pannelli senza dati (dettaglio in `controllo_figure.csv`): %d, "
              "tutti con motivo dichiarato sul pannello." % context["empty_panels"],
              "- Riepilogo dei pannelli vuoti per motivo:"]
    for reason, count in sorted(context["empty_reasons"].items(), key=lambda kv: -kv[1]):
        lines.append("  - %s: %d" % (reason, count))
    lines += ["", context["joint_markdown"], "## Che cosa NON e cambiato", "",
              "- Piano 20 circuiti x 3 semi x 2 rami, semi, campioni, pesi, riferimento e "
              "dizionario di analisi: invariati (letti dal run).",
              "- Funzioni di analisi ufficiali, QC morfologico (`quality_core`), scale "
              "dell'errore di screening: invariati.",
              "- Nessun file del run originale e stato modificato: il recupero scrive solo "
              "in `%s`." % Path(context["out"]).name, "",
              "## Limiti", "",
              "- Le metriche di forma si calcolano solo sui candidati con almeno 3 epoche "
              "accettate dal QC: i due rami hanno n diversi.",
              "- Il confronto ufficiale contro ricostruito non isola l'effetto delle due "
              "feature aggiunte (servirebbe un NSF4 con la stessa ricetta).",
              "- Un solo riferimento reale; ampiezze native non calibrate; soglie del QC "
              "esplorative."]
    return "\n".join(lines) + "\n"


def make_archive(out_dir, name="nsf_recupero_da_condividere.tar.gz"):
    out_dir = Path(out_dir)
    archive = out_dir / name
    skip_suffixes = (".pickle",)
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out_dir.rglob("*")):
            if not path.is_file() or path == archive or path.suffix in skip_suffixes:
                continue
            if path.name == "rate_trace.npz":
                continue
            tar.add(path, arcname=str(Path(out_dir.name) / path.relative_to(out_dir)))
    return archive


# --------------------------------------------------------------------------- #
# Orchestrazione
# --------------------------------------------------------------------------- #
def execute(args, modules=None):
    run = Path(args.run).resolve()
    ppc_dir = run / "ppc"
    target_dir = run / "target"
    plan_payload = read_json(ppc_dir / "ppc_plan.json")
    if not plan_payload or not plan_payload.get("items"):
        raise RecoveryError("ppc/ppc_plan.json assente o vuoto: niente da recuperare")
    plan = plan_payload["items"]
    for name in ("target.json", "analysis_options.pickle", "quality_summary.json",
                 "quality_profiles.npz", "reference_trace.npz"):
        if not (target_dir / name).is_file():
            raise RecoveryError("Artefatto del target mancante: " + name)
    out = output_dir(run, args.out_name)
    (out / "execution.lock").write_text("pid=%d utc=%s\n" % (os.getpid(), utc()),
                                        encoding="utf-8")
    json_safe.write_json(out / "recupero_status.json", {"state": "running",
                                                        "started_utc": utc(),
                                                        "run": str(run)})

    rows = inventory(ppc_dir, plan)
    write_csv(out / "disponibilita_dati.csv", rows)
    availability = {name: sum(1 for row in rows if row[name] is not None)
                    for name in CANDIDATE_FILES}

    recoveries, not_recoverable = {}, []
    targets = [row for row in rows if row["original_state"] == "simulation_error"]
    if targets and not args.skip_reanalysis:
        second_unit, analysis_utils = modules if modules else automind_modules()
        by_task = {item["task"]: item for item in plan}
        for row in targets:
            if not row["recoverable_from_raw"]:
                not_recoverable.append(row["task"])
                continue
            state, info = recover_task(by_task[row["task"]], ppc_dir, out, target_dir,
                                       second_unit, analysis_utils, args.analysis_seed)
            analysis = read_json(out / "candidates" / row["task"] / "analysis.json", {}) or {}
            info["non_finite_count"] = (analysis.get("non_finite_fields") or {}).get("count",
                                                                                     0)
            recoveries[row["task"]] = info
            print("Recupero %s: %s -> %s" % (row["task"], info.get("original_state"), state))
    elif targets:
        not_recoverable = [row["task"] for row in targets]

    records = collect_records(plan, out, ppc_dir)
    write_csv(out / "metrics" / "candidates.csv", records)
    enriched = plot_figures.enrich(records, out / "candidates", ppc_dir / "candidates")
    evaluation = joint_eval.evaluate(enriched, plan)
    json_safe.write_json(out / "valutazione_congiunta.json",
                         {key: value for key, value in evaluation.items()})
    figures = plot_figures.generate_all(out, plan, records, target_dir,
                                        candidates_dir=out / "candidates",
                                        fallback_candidates_dir=ppc_dir / "candidates",
                                        evaluation=evaluation)
    index = read_json(out / "figures_index.json", {}) or {}
    check_rows, missing_figures = figure_check(index, plan)
    write_csv(out / "controllo_figure.csv", check_rows)
    empty_reasons = {}
    for info in index.get("figures", []):
        for panel in info.get("panels") or []:
            if not panel["has_data"]:
                key = str(panel["empty_reason"])
                empty_reasons[key] = empty_reasons.get(key, 0) + 1
    reference = figure_spec.reference_artifacts(target_dir)
    exported = export_profiles(enriched, reference, out / "profili_normalizzati.npz")

    failed = [task for task, info in recoveries.items()
              if info.get("recovered_state") in ("recovery_failed", "simulation_error")]
    identity_broken = [task for task, info in recoveries.items()
                       if (info.get("trace_identity") or {}).get("checked") and
                       not info["trace_identity"].get("identical")]
    partial = bool(failed or not_recoverable or missing_figures or identity_broken or
                   figures["spec_problems"] or figures["skipped"])
    exit_code = EXIT_PARTIAL if partial else EXIT_OK
    context = {"run": str(run), "out": str(out), "planned": len(plan),
               "outcome": "parziale" if partial else "completo", "exit_code": exit_code,
               "availability": availability, "recoveries": recoveries,
               "not_recoverable": not_recoverable, "figures": figures,
               "missing_figures": missing_figures,
               "candidate_figures": sum(1 for row in check_rows
                                        if row["kind"] == "candidate"),
               "empty_panels": sum(empty_reasons.values()), "empty_reasons": empty_reasons,
               "joint_markdown": joint_eval.markdown(evaluation)}
    (out / "RAPPORTO_RECUPERO.md").write_text(report_markdown(context), encoding="utf-8",
                                              newline="\n")
    summary = {"state": "finished", "finished_utc": utc(), "exit_code": exit_code,
               "outcome": context["outcome"], "recovered": recoveries,
               "not_recoverable": not_recoverable, "failed": failed,
               "identity_broken": identity_broken, "missing_figures": missing_figures,
               "figures": figures, "profiles_exported": exported,
               "new_simulations": 0, "new_training": False}
    json_safe.write_json(out / "recupero_status.json", summary)
    archive = make_archive(out)
    print("Rapporto: " + str(out / "RAPPORTO_RECUPERO.md"))
    print("Archivio da scaricare: " + str(archive))
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recupero analisi e figure del PPC NSF6.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out-name", default="recupero_v1")
    parser.add_argument("--analysis-seed", type=int, default=ANALYSIS_SEED)
    parser.add_argument("--skip-reanalysis", action="store_true",
                        help="solo figure e tabelle (QA locale senza AutoMIND)")
    args = parser.parse_args(argv)
    try:
        code = execute(args)
    except Exception:
        traceback.print_exc()
        code = EXIT_ERROR
    print("Exit code recupero: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
