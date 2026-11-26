#!/usr/bin/env python3
"""Rapporto Markdown e archivio condivisibile del Job 1B.

Il rapporto dichiara SEMPRE:

- quali input ha analizzato (percorsi del run mirato e del riferimento) e se
  sono il run HPC reale o una fixture sintetica;
- quali risultati del Job 1 restano invariati e quali sono audit aggiuntivo;
- la limitazione delle 6 feature ufficiali (non ricalcolabili dalla sola traccia);
- i numeri con il loro denominatore e i casi `null` con motivo.

L'archivio `report_1b_da_condividere.tar.gz` viene creato DOPO lo stato finale.
"""
import json
import tarfile
from pathlib import Path

import audit_contract as ac


def _fmt(value, digits=4):
    if value is None:
        return "n/d"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if value != value or value in (float("inf"), float("-inf")):
        return "n/d"
    return "%.*g" % (digits, value)


def _pct(part, total, digits=1):
    if not total:
        return "n/d"
    return ("%%.%df%%" % digits) % (100.0 * part / float(total))


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _input_language(summary):
    inputs = summary.get("inputs") or {}
    synthetic = inputs.get("synthetic_fixture")
    if synthetic is None:
        return ("Il run analizzato non si dichiara sintetico ne' reale: il rapporto "
                "non lo presenta come misura reale (campo `synthetic_fixture` "
                "assente).")
    if synthetic:
        return ("ATTENZIONE: gli input di questa esecuzione sono una FIXTURE "
                "SINTETICA costruita per i test. Non sono il run HPC reale e i "
                "numeri non sono misure del run del 2-3 ottobre 2026.")
    return ("Gli input sono il run HPC reale del Job 1 dichiarato dal suo "
            "`run_status.json` (synthetic_fixture = false) e il run di riferimento "
            "indicato negli argomenti.")


def _reproduction_section(summary):
    lines = ["## 1. Audit di riproduzione delle 6 feature", ""]
    data = summary.get("reproduction") or {}
    counts = data.get("state_counts") or {}
    lines.append("Task nel piano: **%s**. Stati registrati: %s."
                 % (data.get("inputs", {}).get("plan_tasks", "n/d"),
                    ", ".join("%s=%s" % (key, value)
                              for key, value in sorted(counts.items())) or "n/d"))
    lines.append("")
    lines.append("| misura | valore | denominatore |")
    lines.append("|---|---:|---|")
    lines.append("| task con feature osservate | %d | %d |"
                 % (data.get("n_with_observed", 0), data.get("n_tasks", 0)))
    lines.append("| riproduzione esatta (denominatore esplicito) | %d | %d |"
                 % (data.get("n_exact_explicit", 0), data.get("n_with_observed", 0)))
    lines.append("| entro 5%% (denominatore esplicito) | %d | %d |"
                 % (data.get("n_within_5pct_explicit", 0),
                    data.get("n_with_observed", 0)))
    lines.append("| riproduzione esatta (formula Job 1) | %d | %d |"
                 % (data.get("n_exact_job1_style", 0),
                    data.get("n_job1_style_compared", 0)))
    lines.append("| entro 5%% (formula Job 1) | %d | %d |"
                 % (data.get("n_within_5pct_job1_style", 0),
                    data.get("n_job1_style_compared", 0)))
    lines.append("")
    lines.append("Task con feature originali nel piano (solo training): %d; task "
                 "senza feature originali (perturbazioni): %d; task con originali ma "
                 "senza osservate: %d."
                 % (data.get("n_tasks", 0) - data.get("n_no_original_features", 0),
                    data.get("n_no_original_features", 0),
                    data.get("n_missing_observed", 0)))
    lines.append("")
    lines.append("### Stratificazione")
    lines.append("")
    lines.append("| strato | task | confrontabili | esatti (esplicito) | entro 5% "
                 "(esplicito) | esatti (Job 1) | entro 5% (Job 1) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, bucket in sorted((data.get("by_stratum") or {}).items()):
        lines.append("| %s | %d | %d | %d | %d | %d | %d |"
                     % (key or "n/d", bucket.get("n", 0),
                        bucket.get("n_with_observed", 0),
                        bucket.get("n_exact_explicit", 0),
                        bucket.get("n_within_5pct_explicit", 0),
                        bucket.get("n_exact_job1_style", 0),
                        bucket.get("n_within_5pct_job1_style", 0)))
    lines.append("")
    lines.append("Semi/theta: %d record con semi mancanti, %d discrepanze di seme, "
                 "%d task con theta verificato e %d con theta diverso dal piano."
                 % (data.get("n_seed_records_missing", 0),
                    data.get("n_seed_mismatch", 0), data.get("n_theta_checked", 0),
                    data.get("n_theta_mismatch", 0)))
    lines.append("")
    prior = data.get("prior_report_check") or {}
    if prior.get("state") == "compared":
        lines.append("Confronto con il rapporto verificato del Job 1 (formula Job 1 "
                     "ricalcolata): %s."
                     % ("i conteggi COINCIDONO" if prior.get("all_match")
                        else "DIVERGENZA su " + ", ".join(
                            key for key, value in (prior.get("matches") or {}).items()
                            if not value)))
        lines.append("")
        lines.append("| conteggio | Job 1 verificato | audit ricalcolato |")
        lines.append("|---|---:|---:|")
        for key in ("n_compared", "n_reproduced_exact", "n_within_5pct"):
            lines.append("| %s | %s | %s |"
                         % (key, prior.get("prior", {}).get(key),
                            prior.get("audit", {}).get(key)))
    else:
        lines.append("Rapporto del Job 1 non disponibile in questa esecuzione: il "
                     "confronto dei conteggi resta dichiarato come non eseguito.")
    lines.append("")
    lines.append("### Compatibilita' temporale ORIGINALE vs CORRENTE")
    lines.append("")
    lines.append("Confrontabili: %d. Compatibili con le feature originali: %d; con "
                 "le feature correnti: %d; accordo: %d, disaccordo: %d."
                 % (data.get("temporal_comparable", 0),
                    data.get("temporal_original", 0), data.get("temporal_observed", 0),
                    data.get("temporal_agreement", 0),
                    data.get("temporal_disagreement", 0)))
    lines.append("")
    lines.append("### Prime discrepanze")
    lines.append("")
    examples = summary.get("reproduction_examples") or {}
    for key, label in (("by_contract_screening_error",
                        "scala CONGELATA del contratto"),
                       ("by_absolute_error", "errore assoluto"),
                       ("by_explicit_relative_error_excluding_near_zero",
                        "errore relativo (esclusi gli originali vicini a zero)")):
        items = (examples.get(key) or [])[:5]
        if not items:
            continue
        lines.append("**Prime 5 per %s**" % label)
        lines.append("")
        lines.append("| task | strato | feature | originale | osservato | valore "
                     "| vicino a zero |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for item in items:
            detail = item.get("worst_feature_contract") if key == (
                "by_contract_screening_error") else (
                item.get("worst_feature_absolute") if key == "by_absolute_error"
                else item.get("worst_feature_relative"))
            value = (detail or {}).get("screen_error_contract",
                                       (detail or {}).get(
                                           "abs_error", (detail or {}).get(
                                               "relative_error")))
            lines.append("| %s | %s | %s | %s | %s | %s | %s |"
                         % (item.get("task"), item.get("stratum"),
                            (detail or {}).get("feature"), _fmt(
                                (detail or {}).get("original")),
                            _fmt((detail or {}).get("observed")), _fmt(value),
                            (detail or {}).get("near_zero_original")))
        lines.append("")
    lines.append("Limite dichiarato: %s" % (data.get("limitation") or "n/d"))
    return lines


def _background_section(summary):
    lines = ["## 2. Audit del background (riferimento e candidati)", ""]
    background = summary.get("background") or {}
    lines.append("Riferimento: stato %s, duty %s, gap %s s, gap/picco %s."
                 % (background.get("reference_state"),
                    _fmt(background.get("reference_duty_fraction")),
                    _fmt(background.get("reference_gap_duration_s")),
                    _fmt(background.get("reference_gap_median_over_peak"))))
    lines.append("")
    lines.append("Stati dei task: %s."
                 % ", ".join("%s=%s" % (key, value) for key, value in sorted(
                     (background.get("states") or {}).items())))
    lines.append("")
    lines.append("| gruppo | task | gap validi | duty mediano | gap/picco "
                 "mediano | frazione gap sotto soglia |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for group, bucket in sorted((background.get("by_group") or {}).items()):
        lines.append("| %s | %d | %d | %s | %s | %s |"
                     % (group, bucket.get("n", 0), bucket.get("n_gap_ok", 0),
                        _fmt(bucket.get("duty_fraction_median")),
                        _fmt(bucket.get("gap_median_over_peak_median")),
                        _fmt(bucket.get("gap_fraction_below_low_threshold_median"))))
    lines.append("")
    lines.append(ac.BACKGROUND["caveat"])
    return lines


def _event_section(summary):
    lines = ["## 3. Stabilita' a livello di evento", ""]
    event = summary.get("event") or {}
    lines.append("Stati: %s." % ", ".join("%s=%s" % (key, value) for key, value in
                                          sorted((event.get("states") or {}).items())))
    lines.append("")
    lines.append("| gruppo | task | con profilo ricalcolato | epoche accettate "
                 "mediane | riverberazioni per epoca (mediana) | task con >= 1 "
                 "riverberazione | RMSE evento mediano |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for group, bucket in sorted((event.get("by_group") or {}).items()):
        lines.append("| %s | %d | %d | %s | %s | %d | %s |"
                     % (group, bucket.get("n", 0), bucket.get("n_profiles", 0),
                        _fmt(bucket.get("epochs_median")),
                        _fmt(bucket.get("reverb_count_median")),
                        bucket.get("n_with_reverb", 0),
                        _fmt(bucket.get("event_rmse_median"))))
    lines.append("")
    lines.append("Riferimento: %s epoche accettate ricalcolate, riverberazioni "
                 "sulla mediana ricalcolata: %s."
                 % (event.get("reference_epochs"),
                    event.get("reference_median_reverb_count")))
    lines.append("")
    lines.append("I profili sono ricalcolati con `quality_core` e i valori negativi "
                 "sono conservati; un profilo salvato non e' mai usato come valore.")
    return lines


def _joint_section(summary):
    lines = ["## 4. Compromessi forma/tempi", ""]
    joint = summary.get("joint") or {}
    denominators = joint.get("denominators") or {}
    lines.append("Denominatori: %d task totali, %d valutabili, %d esclusi (%s)."
                 % (denominators.get("n_total", 0), denominators.get("n_evaluable", 0),
                    denominators.get("n_excluded", 0),
                    ", ".join("%s=%d" % (key, value) for key, value in sorted(
                        (denominators.get("excluded_reasons") or {}).items())) or
                    "nessuno"))
    lines.append("")
    lines.append("Con le soglie congelate del Job 1 (tempi < 1.0, distanza < 1.0): "
                 "%d compatibili temporali, %d vicini sulla forma, %d compatibili "
                 "congiunti."
                 % ((joint.get("counts") or {}).get("temporal_compatible", 0),
                    (joint.get("counts") or {}).get("shape_close", 0),
                    (joint.get("counts") or {}).get("joint_compatible", 0)))
    lines.append("")
    lines.append("Fronte di Pareto sui valori finiti: %d task non dominati."
                 % joint.get("n_frontier", 0))
    lines.append("")
    lines.append("### Rappresentanti mostrati (unione dichiarata)")
    lines.append("")
    lines.append("| task | motivo | immagine |")
    lines.append("|---|---|---|")
    for item in joint.get("representatives") or []:
        lines.append("| %s | %s | `figure/esempi/%s.png` |"
                     % (item.get("task"), " + ".join(item.get("reasons") or []),
                        item.get("task")))
    lines.append("")
    lines.append(ac.JOINT["caveat"])
    return lines


def _figures_section(summary):
    figures = summary.get("figures") or {}
    lines = ["## 5. Figure", ""]
    lines.append("Backend dichiarato: `%s`; figure rese: %d; saltate: %d; problemi di "
                 "specifica: %d."
                 % (figures.get("backend"), figures.get("rendered"),
                    figures.get("skipped"), figures.get("spec_problems")))
    missing = figures.get("missing_mandatory") or []
    if missing:
        lines.append("")
        lines.append("Figure obbligatorie NON rese in questa esecuzione: %s."
                     % ", ".join("`%s`" % item for item in missing))
    if figures.get("skipped_details"):
        lines.append("")
        lines.append("| figura | motivo |")
        lines.append("|---|---|")
        for item in figures["skipped_details"]:
            lines.append("| %s | %s |" % (item.get("figure_id"),
                                          str(item.get("reason"))[:150]))
    lines.append("")
    lines.append("L'indice completo (backend, pannelli, sorgenti) e' in "
                 "`figures_index.json`.")
    return lines


def markdown(summary, worker_note=None):
    """Rapporto Markdown completo del Job 1B."""
    lines = ["# Round mirato 1B - audit delle tracce salvate", ""]
    lines.append("Esito: **%s** (exit code %s)."
                 % (summary.get("state"), summary.get("exit_code")))
    lines.append("")
    lines.append(_input_language(summary))
    lines.append("")
    inputs = summary.get("inputs") or {}
    lines.append("| input | percorso |")
    lines.append("|---|---|")
    lines.append("| run mirato (sola lettura) | `%s` |" % inputs.get("round_run"))
    lines.append("| run di riferimento (sola lettura) | `%s` |"
                 % inputs.get("reference_run"))
    lines.append("| cartella di output | `%s` |" % inputs.get("output"))
    lines.append("")
    lines.append("Tracciabilita' input: %s"
                 % ((summary.get("integrity") or {}).get("summary") or "n/d"))
    lines.append("")
    lines.extend(_reproduction_section(summary))
    lines.append("")
    lines.extend(_background_section(summary))
    lines.append("")
    lines.extend(_event_section(summary))
    lines.append("")
    lines.extend(_joint_section(summary))
    lines.append("")
    lines.extend(_figures_section(summary))
    lines.append("")
    lines.append("## 6. Limiti e prossimo checkpoint")
    lines.append("")
    lines.append("- Le 6 feature ufficiali non si ricalcolano dalla sola traccia di "
                 "rate: l'audit non produce un surrogato e si appoggia alle feature "
                 "registrate dal Job 1.")
    lines.append("- I conteggi e le soglie del Job 1 restano archiviati: questo audit "
                 "e' aggiuntivo e non ritocca le soglie per dichiarare successo.")
    lines.append("- Le metriche di background sono descrittive, dipendono dal "
                 "rilevatore di picchi del Job 1 e non calibrano le ampiezze native "
                 "MEA/modello.")
    lines.append("- Prossimo passo: revisione dei rappresentanti e del fronte di "
                 "Pareto; nessuna nuova simulazione o training e' stato eseguito.")
    if worker_note:
        lines.append("")
        lines.append(worker_note)
    return "\n".join(lines) + "\n"


def write_report(out, summary, worker_note=None):
    out = Path(out)
    path = out / "AUDIT_1B.md"
    path.write_text(markdown(summary, worker_note), encoding="utf-8", newline="\n")
    return path


def shareable_archive(out, name="report_1b_da_condividere.tar.gz", include=None):
    """Archivio condivisibile: report, riassunti, CSV, JSON per task e figure."""
    out = Path(out)
    archive = out / name
    include = include or ["AUDIT_1B.md", "audit_summary.json",
                          "reproduction_summary.json", "reproduction_examples.json",
                          "reproduction_rows.csv", "joint_summary.json",
                          "joint_rows.csv", "per_task_audit.csv",
                          "background_summary.json", "event_summary.json",
                          "figures_index.json", "manifest_paths.json",
                          "audit_status.json", "job_exit.json",
                          "AUDIT_CONTRACT.json", "FROZEN_SOURCES.json",
                          "SHA256SUMS"]
    with tarfile.open(archive, "w:gz") as tar:
        for item in include:
            path = out / item
            if path.is_file():
                tar.add(path, arcname=str(out.name) + "/" + item)
        tasks_dir = out / "tasks"
        if tasks_dir.is_dir():
            for path in sorted(tasks_dir.rglob("*.json")):
                tar.add(path, arcname=str(out.name) + "/" + str(path.relative_to(out)))
        figure_dir = out / "figure"
        if figure_dir.is_dir():
            for path in sorted(figure_dir.rglob("*")):
                if path.is_file():
                    tar.add(path,
                            arcname=str(out.name) + "/" + str(path.relative_to(out)))
    return archive
