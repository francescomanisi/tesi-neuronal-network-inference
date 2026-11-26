#!/usr/bin/env python3
"""Rapporto Markdown della verifica multi-seme, con le etichette CORRETTE.

Correzioni esplicite rispetto ai pacchetti precedenti:

- denominatori separati planned/prepared/attempted/completed/early/failed/timeout/
  missing, conteggio primario `analyzed` su 10 semi e conteggi per-asse;
- la frazione temporale NON dipende dalla disponibilita' morfologica (e viceversa);
- il replay e' confrontato con l'ORIGINALE del run sorgente (feature ufficiali e,
  se disponibile, la traccia salvata); il confronto con le feature CSV di training
  e' un blocco SECONDARIO separato;
- le statistiche di evento primarie sono per-seme; il pooling fra semi e' un
  istogramma SECONDARIO dichiarato; i valori a basso QC restano in un blocco
  separato;
- un conteggio di riverberazione pari a 0 resta "0"; `None` resta "n/d"; i flag
  senza asse restano "n/d";
- il sottotitolo delle figure sulle riverberazioni usa gli stessi numeri della
  tabella (entrambi da `median_reverb_numbers`).
"""
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import round_protocol as rp


def fmt(value, digits=4):
    """Formatta un valore: None/non finito -> 'n/d'; uno zero resta '0'."""
    if value is None:
        return "n/d"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/d"
    return "%.*g" % (digits, number)


def number_or_none(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def compatibility_label(value):
    """Flag congiunto: None (escluso) -> 'n/d', non 'False'."""
    if value is None:
        return "n/d"
    return "si" if value else "no"


def reverb_count_label(count):
    """Conteggio sulla mediana: None -> 'n/d'; 0 -> '0' (valore valido)."""
    if count is None:
        return "n/d"
    try:
        return str(int(count))
    except (TypeError, ValueError):
        return fmt(count)


def median_reverb_numbers(summary):
    """Gli STESSI numeri per tabella e sottotitolo (una sola fonte)."""
    block = summary.get("median_profile_reverb") or {}
    return {
        "n_evaluable": block.get("n_evaluable"),
        "n_with_reverb": block.get("n_with_reverb"),
        "fraction_with_reverb": (block.get("fraction_with_reverb") or {}).get("value"),
        "counts_0_1_2_3plus": [
            (block.get("histogram") or {}).get("n_with_0"),
            (block.get("histogram") or {}).get("n_with_1"),
            (block.get("histogram") or {}).get("n_with_2"),
            (block.get("histogram") or {}).get("n_with_3plus")],
    }


def reverb_median_label(summary):
    numbers = median_reverb_numbers(summary)
    return ("mediana delle epoche accettate: valutabili=%s, con riverberazione=%s, "
            "conteggi 0/1/2/3+=%s" % (
                fmt(numbers["n_evaluable"]), fmt(numbers["n_with_reverb"]),
                "/".join(fmt(value) for value in numbers["counts_0_1_2_3plus"])))


def reverb_subtitle(summary):
    """Sottotitolo della figura: STESSI numeri della tabella (mediana)."""
    return "conteggi sulla MEDIANA | " + reverb_median_label(summary)


def per_event_reverb_label(summary):
    """Statistiche PER SEME (primarie) + pooling SECONDARIO, mai confusi."""
    block = summary.get("event_per_seed") or {}
    stats = block.get("per_seed_median_event_count") or {}
    pooled = (summary.get("event_pooled_secondary") or {}).get("histogram") or {}
    return ("per evento, per seme (primario): n_semi=%s, mediana=%s, q25=%s, q75=%s | "
            "pooled SECONDARIO: epoche=%s, 0/1/2/3+=%s/%s/%s/%s"
            % (fmt(stats.get("n")), fmt(stats.get("median")), fmt(stats.get("q25")),
               fmt(stats.get("q75")), fmt((summary.get("event_pooled_secondary") or {}).get(
                   "n_epochs")), fmt(pooled.get("n_with_0")), fmt(pooled.get("n_with_1")),
               fmt(pooled.get("n_with_2")), fmt(pooled.get("n_with_3plus"))))


def input_language(summary):
    if summary.get("synthetic_fixture"):
        return ("ATTENZIONE: questa esecuzione usa una FIXTURE SINTETICA costruita "
                "per i test. NON sono simulazioni Brian reali e i numeri NON sono "
                "misure del run HPC del 2-3 ottobre 2026.")
    return ("Gli input sono il run HPC reale e il piano del round mirato dichiarati "
            "dagli argomenti (synthetic_fixture = false).")


def _stats_cells(stats):
    stats = stats or {}
    return [fmt(stats.get("median")), fmt(stats.get("q25")), fmt(stats.get("q75")),
            fmt(stats.get("min")), fmt(stats.get("max")), fmt(stats.get("n"))]


def _source_section(summary):
    validation = summary.get("source_validation") or {}
    versions = summary.get("versions") or {}
    lines = ["## 1. Validazione della sorgente (non si fida dell'hash memorizzato)"]
    lines.append("")
    lines.append("| controllo | esito |")
    lines.append("|---|---|")
    lines.append("| protocol_sha256 del piano = contratto Job 1 | %s |"
                 % ("OK" if validation.get("protocol_match") else "DIVERGENZA"))
    lines.append("| hash del piano ricostruito dal contenuto = campo `sha256` | %s |"
                 % ("OK" if validation.get("plan_selfhash_match") else "DIVERGENZA"))
    lines.append("| `reference_run` del piano = riferimento ricevuto | %s |"
                 % ("OK" if validation.get("reference_run_match") else "DIVERGENZA"))
    lines.append("| fingerprint del riferimento (formula Job 1) = campo del piano | %s |"
                 % ("OK" if validation.get("reference_fingerprint_match") else
                    ("non dichiarato" if validation.get("reference_fingerprint_match")
                     is None else "DIVERGENZA")))
    lines.append("| theta_names del piano (se presenti) = ordine congelato | %s |"
                 % ("non dichiarati" if not validation.get("theta_names_present")
                    else ("OK" if validation.get("theta_names_match") else "DIVERGENZA")))
    lines.append("")
    lines.append("Hash: piano sorgente `%s` (dichiarato `%s`); riferimento `%s`; "
                 "codice `%s`; protocollo `%s`."
                 % (str(summary.get("source_plan_sha256"))[:16],
                    str(summary.get("source_plan_declared_sha256"))[:16],
                    str(summary.get("reference_run_fingerprint_sha256"))[:16],
                    str((versions.get("code_sha256") or ""))[:16],
                    str(summary.get("protocol_sha256"))[:16]))
    lines.append("")
    lines.append("Versioni: Python `%s`, numpy `%s`, matplotlib disponibile: %s."
                 % (str(versions.get("python", "")).split(" ")[0],
                    versions.get("numpy"), versions.get("matplotlib_available")))
    problems = validation.get("problems") or []
    lines.append("")
    lines.append("Problemi di validazione: %s." % (", ".join(problems) if problems
                                                   else "nessuno"))
    return lines


def _design_section(summary):
    lines = ["## 2. Protocollo e disegno dei semi"]
    lines.append("")
    lines.append("3 configurazioni scelte per ID ESATTO: %s."
                 % ", ".join("`%s`" % config["task"]
                             for config in (summary.get("configurations") or [])))
    lines.append("")
    lines.append("| configurazione | ruolo | motivo | theta sha256 |")
    lines.append("|---|---|---|---|")
    for config in summary.get("configurations") or []:
        lines.append("| %s | %s | %s | `%s` |"
                     % (config.get("task"), config.get("role"), config.get("reason"),
                        (config.get("theta_sha256") or "")[:16]))
    lines.append("")
    lines.append("| # | random_seed | batch_seed |")
    lines.append("|---:|---:|---:|")
    for pair in summary.get("seed_pairs") or []:
        lines.append("| %s | %s | %s |" % (pair.get("index"), pair.get("random_seed"),
                                           pair.get("batch_seed")))
    lines.append("")
    seed_check = summary.get("seed_propagation") or {}
    lines.append("Propagazione dei semi (params_input.pickle consumato dal worker): "
                 "verificati %s task; problemi: %s."
                 % (fmt(seed_check.get("checked")),
                    ", ".join(seed_check.get("problems") or []) or "nessuno"))
    return lines


def _configuration_section(summary):
    lines = ["### %s (%s)" % (summary["task"], summary.get("role")), ""]
    fractions = summary.get("fractions") or {}
    for key, label in (("temporal_compatible", "tempi"), ("shape_close", "forma"),
                       ("joint_compatible", "congiunto")):
        item = fractions.get(key + "_all_planned") or {}
        lines.append("Compatibilita' %s su TUTTI i semi pianificati: **%s/%s** "
                     "(mancanti non contati come successi)." % (
                         label, fmt(item.get("n")), fmt(item.get("denominator"))))
    denominators = summary.get("denominators") or {}
    lines.append("Denominatori (10 semi nuovi): planned=%s, prepared=%s, attempted=%s, "
                 "analyzed=%s, insufficient_bursts=%s, early_stopped=%s, failed=%s, "
                 "timeout=%s, missing=%s."
                 % (fmt(denominators.get("planned")), fmt(denominators.get("prepared")),
                    fmt(denominators.get("attempted")), fmt(denominators.get("analyzed")),
                    fmt(denominators.get("insufficient_bursts")),
                    fmt(denominators.get("early_stopped")),
                    fmt(denominators.get("failed")), fmt(denominators.get("timeout")),
                    fmt(denominators.get("missing"))))
    primary = summary.get("primary_success") or {}
    lines.append("Conteggio primario (analyzed): **%s/%s**%s."
                 % (fmt(primary.get("n_analyzed")), fmt(primary.get("denominator")),
                    "" if primary.get("value") is None
                    else " (%.0f%%)" % (100.0 * primary["value"])))
    axes = summary.get("axis_evaluable") or {}
    lines.append("Denominatori per asse: planned=%s, temporal=%s, shape=%s, joint=%s, "
                 "event_qc=%s, background_gap=%s."
                 % (fmt(axes.get("planned")), fmt(axes.get("temporal")),
                    fmt(axes.get("shape")), fmt(axes.get("joint")),
                    fmt(axes.get("event_qc")), fmt(axes.get("background_gap"))))
    lines.append("")
    fractions = summary.get("fractions") or {}
    for key, label in (("temporal_compatible", "temporale compatibile"),
                       ("shape_close", "vicino sulla forma"),
                       ("joint_compatible", "compatibile congiunto")):
        block = fractions.get(key) or {}
        value = block.get("value")
        lines.append("- %s: %s/%s = %s" % (
            label, fmt(block.get("n")), fmt(block.get("denominator")),
            ("n/d" if value is None else "%.1f%%" % (100.0 * value))))
    lines.append("")
    lines.append("| grandezza | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, label in (("temporal_max", "errore temporale massimo (asse temporale)"),
                       ("temporal_max_all_planned",
                        "errore temporale massimo (tutti i 10 pianificati)"),
                       ("shape_distance", "distanza di forma (asse morfologico)"),
                       ("event_rmse_vs_reference", "RMSE per evento (eventi QC ok)"),
                       ("accepted_epochs", "epoche accettate (eventi QC ok)")):
        lines.append("| %s | %s | %s | %s | %s | %s | %s |"
                     % tuple([label] + _stats_cells(summary.get(key))))
    lines.append("")
    lines.append("| feature temporale | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in fc.FEATURES_4:
        stats = (summary.get("temporal_error_per_feature") or {}).get(name) or {}
        lines.append("| %s | %s |" % (name, " | ".join(_stats_cells(stats))))
    lines.append("")
    lines.append("Riverberazioni SULLA MEDIANA delle epoche accettate: %s."
                 % reverb_median_label(summary))
    lines.append("Statistiche per-evento PRIMARIE e pooling SECONDARIO: %s."
                 % per_event_reverb_label(summary))
    low_qc = summary.get("event_low_qc") or {}
    lines.append("Task a basso QC (descrittivi, esclusi dalle statistiche primarie): "
                 "%s (%s)." % (fmt(low_qc.get("n")),
                               ", ".join(str(row.get("task")) for row in
                                         (low_qc.get("rows") or [])[:10]) or "nessuno"))
    lines.append("")
    background = summary.get("background") or {}
    lines.append("Background fuori-burst: stati %s; gap validi=%s."
                 % (json.dumps(background.get("states") or {}, sort_keys=True),
                    fmt(background.get("n_with_gap_metrics"))))
    lines.append("")
    lines.append("| metrica di background | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, label in (("duty_fraction", "frazione di servizio (duty)"),
                       ("gap_median_over_peak", "gap mediano / picco"),
                       ("gap_q90_over_peak", "gap q90 / picco"),
                       ("gap_duration_s", "durata di gap (s)")):
        lines.append("| %s | %s |" % (label, " | ".join(
            _stats_cells(background.get(key)))))
    replay = summary.get("replay")
    if replay:
        lines.append("")
        lines.append("Replay (semi originali, ESCLUSO dai riassunti sui 10 semi): "
                     "stato=%s, errore temporale massimo=%s, distanza di forma=%s, "
                     "compatibile congiunto=%s."
                     % (replay.get("state"), fmt(replay.get("temporal_max")),
                        fmt(replay.get("shape_distance")),
                        compatibility_label((replay.get("flags") or {}).get(
                            "joint_compatible"))))
    return lines


def _reference_section(summary):
    reference = summary.get("reference") or {}
    lines = ["Riferimento (descrittivo, NON una realizzazione indipendente): "
             "epoche accettate ricalcolate=%s, stato evento=%s, qc=%s, riverberazioni "
             "sulla mediana=%s, duty=%s, gap/picco=%s."
             % (fmt(reference.get("event_epochs")), reference.get("event_state"),
                reference.get("qc_state"),
                reverb_count_label(reference.get("median_profile_reverb_count")),
                fmt((reference.get("background") or {}).get("duty_fraction")),
                fmt((reference.get("background") or {}).get("gap_median_over_peak")))]
    lines.append("")
    lines.append("| caratteristica del riferimento | valore |")
    lines.append("|---|---:|")
    for name in fc.FEATURES_6:
        lines.append("| %s | %s |" % (name, fmt((reference.get("official") or {}).get(
            name))))
    for key in ("rise_10_90_s", "decay_90_10_s", "width_50_s", "late_area_fraction",
                "occupancy80_first_second", "tail_level_2p5_3", "reverb_count",
                "reverb_max_height"):
        lines.append("| %s | %s |" % (key, fmt((reference.get("flat") or {}).get(key))))
    return lines


def _denominator_table(summary):
    lines = ["## 4. Denominatori e stati (nessuna esclusione favorevole)"]
    lines.append("")
    lines.append("| configurazione | planned | prepared | attempted | analyzed | "
                 "insufficient | early | failed | timeout | missing | missing_trace | "
                 "never_attempted | qc_comparable |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for config_summary in summary.get("configuration_summaries") or []:
        denominators = config_summary.get("denominators") or {}
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
                     "%s |"
                     % tuple([config_summary["task"]] + [
                         fmt(denominators.get(key)) for key in (
                             "planned", "prepared", "attempted", "analyzed",
                             "insufficient_bursts", "early_stopped", "failed",
                             "timeout", "missing", "missing_trace",
                             "never_attempted", "qc_comparable")]))
    lines.append("")
    lines.append("Il conteggio primario e' `analyzed` su 10 semi nuovi per "
                 "configurazione; `missing` comprende task mai tentati o senza "
                 "traccia, `timeout` i task interrotti dal pool.")
    return lines


def _replay_section(summary, records):
    lines = ["## 5. Confronto descrittivo replay vs ORIGINALE (run sorgente)"]
    lines.append("")
    lines.append("Il replay riusa esattamente i semi originali ed e' confrontato con "
                 "le feature ufficiali del RUN SORGENTE (`features/<id>.json`, "
                 "ripiego `tasks/<id>/analysis.json`) e, se la traccia originale e' "
                 "disponibile, con la traccia stessa. Nessuna promessa di uguaglianza "
                 "bit a bit.")
    lines.append("")
    comparisons = summary.get("replay_comparisons") or []
    if not comparisons:
        lines.append("Nessun replay registrato.")
        return lines
    lines.append("| configurazione | sorgente | hash sorgente | max diff assoluta | "
                 "confronto traccia |")
    lines.append("|---|---|---|---:|---|")
    for item in comparisons:
        replay = item.get("replay_vs_source") or {}
        provenance = replay.get("provenance") or {}
        differences = [value.get("absolute_difference") for value in
                       (replay.get("differences") or {}).values()]
        finite = [value for value in differences if value is not None]
        trace = replay.get("trace_comparison") or {}
        trace_label = trace.get("state")
        if trace.get("state") == "compared":
            trace_label = ("max |diff| %s, r=%s"
                           % (fmt(trace.get("max_absolute_difference")),
                              fmt(trace.get("pearson_r"))))
        lines.append("| %s | %s | `%s` | %s | %s |"
                     % (item.get("config_task"), provenance.get("source") or "n/d",
                        str(provenance.get("sha256") or "n/d")[:16],
                        fmt(max(finite) if finite else None), trace_label))
    lines.append("")
    for item in comparisons:
        replay = item.get("replay_vs_source") or {}
        if (replay.get("state") or "") != "compared":
            lines.append("- %s: confronto non disponibile (%s)."
                         % (item.get("config_task"),
                            (replay.get("provenance") or {}).get("reason")))
    lines.append("")
    lines.append("| configurazione | feature | sorgente | replay | differenza "
                 "ASSOLUTA |")
    lines.append("|---|---|---:|---:|---:|")
    for item in comparisons:
        replay = item.get("replay_vs_source") or {}
        for name, values in (replay.get("differences") or {}).items():
            lines.append("| %s | %s | %s | %s | %s |"
                         % (item.get("config_task"), name, fmt(values.get("source")),
                            fmt(values.get("replay")),
                            fmt(values.get("absolute_difference"))))
    lines.append("")
    lines.append("La colonna e' una differenza ASSOLUTA (non un rapporto relativo): "
                 "nessun errore di etichetta come nel Job 1.")
    training = [record for record in records
                if record.get("training_csv_reproduction")]
    if training:
        lines.append("")
        lines.append("### Confronto SECONDARIO con le feature CSV di training")
        lines.append("")
        lines.append("Le feature CSV dello staging di training possono essere medie "
                     "del centro o statistiche della riga, NON la sorgente della "
                     "risimulazione: restano un blocco separato e non sostituiscono "
                     "il confronto con il run sorgente.")
        lines.append("")
        lines.append("| task | feature | differenza ASSOLUTA |")
        lines.append("|---|---|---:|")
        for record in training:
            block = record.get("training_csv_reproduction") or {}
            for name, value in (block.get("per_feature_absolute_diff") or {}).items():
                lines.append("| %s | %s | %s |" % (record.get("task"), name,
                                                   fmt(value)))
    return lines


def _figures_section(summary, manifest):
    figures = summary.get("figures") or {}
    lines = ["## 6. Figure, archivio e artefatti"]
    lines.append("")
    lines.append("Backend dichiarato: `%s`; figure rese: %s; saltate: %s; problemi di "
                 "specifica: %s." % (figures.get("backend"),
                                     fmt(figures.get("rendered")),
                                     fmt(figures.get("skipped")),
                                     fmt(figures.get("spec_problems"))))
    missing = figures.get("missing_mandatory") or []
    lines.append("")
    lines.append("Figure obbligatorie: %s; non rese: %s."
                 % (fmt(len(figures.get("mandatory") or [])),
                    ", ".join("`%s`" % item for item in missing) or "nessuna"))
    lines.append("")
    lines.append("Le viste per-seme (traccia completa e zoom) e la galleria dei "
                 "profili hanno 10 slot FISSI per configurazione: uno slot senza dati "
                 "resta un pannello dichiarato, non un buco silenzioso.")
    if manifest is not None:
        lines.append("")
        lines.append("Tracce compresse dei task elencate in `manifest_paths.json` "
                     "(%s voci): restano sul run HPC, l'archivio non le include."
                     % fmt(len(manifest.get("entries") or [])))
    lines.append("")
    lines.append("Il sottotitolo delle figure sulle riverberazioni usa gli STESSI "
                 "numeri della tabella (entrambi da `median_reverb_numbers`).")
    return lines


def markdown(summary, records, manifest=None):
    lines = ["# Verifica multi-seme (AutoMIND) - robustezza a parametri fissi", ""]
    lines.append("Esito: **%s** (exit code %s)."
                 % (summary.get("state", "finished"), summary.get("exit_code")))
    lines.append("")
    lines.append(input_language(summary))
    lines.append("")
    lines.append("| campo | valore |")
    lines.append("|---|---|")
    lines.append("| protocollo | `%s` |" % summary.get("protocol"))
    lines.append("| piano sorgente | `%s` |" % summary.get("source_plan"))
    lines.append("| riferimento (sola lettura) | `%s` |" % summary.get("reference_run"))
    counts = summary.get("counts") or {}
    lines.append("| task | %s (nuovi=%s, replay=%s) |"
                 % (fmt(counts.get("total")), fmt(counts.get("new")),
                    fmt(counts.get("replay"))))
    lines.append("")
    lines.extend(_source_section(summary))
    lines.append("")
    lines.extend(_design_section(summary))
    lines.append("")
    lines.append("## 3. Riassunti per configurazione (10 semi NUOVI)")
    lines.append("")
    lines.append("Le soglie sono quelle CONGELATE del Job 1 (temporale < %s, "
                 "distanza di forma < %s); il riferimento e' descrittivo e con 10 "
                 "semi NON si dichiara significativita' statistica."
                 % (fmt(rp.JOINT["temporal_threshold"]),
                    fmt(rp.JOINT["shape_distance_threshold"])))
    lines.append("")
    lines.extend(_reference_section(summary))
    lines.append("")
    for config_summary in summary.get("configuration_summaries") or []:
        lines.extend(_configuration_section(config_summary))
        lines.append("")
    lines.extend(_denominator_table(summary))
    lines.append("")
    lines.extend(_replay_section(summary, records))
    lines.append("")
    lines.extend(_figures_section(summary, manifest))
    lines.append("")
    lines.append("## 7. Limiti e prossimo checkpoint")
    lines.append("")
    lines.append("- Test di robustezza a VETTORE di parametri fisso: NON verifica la "
                 "connettivita' identica al variare dei semi di rete.")
    lines.append("- 10 semi nuovi piu' 1 replay per configurazione: nessuna "
                 "significativita' statistica viene dichiarata.")
    lines.append("- Le statistiche di evento primarie sono per-seme; il pooling fra "
                 "semi e' secondario e dichiarato.")
    lines.append("- Le metriche di background dipendono dal rilevatore di picchi del "
                 "Job 1 e non calibrano le ampiezze native.")
    lines.append("- Le riverberazioni sono una misura ESPLORATIVA, non una prova "
                 "biologica.")
    lines.append("- Prossimo passo: revisione dei risultati per configurazione e del "
                 "confronto replay; nessun training e' stato eseguito.")
    return "\n".join(lines) + "\n"


def write_report(out, summary, records, manifest=None):
    out = Path(out)
    path = out / "REPORT_MULTISEED.md"
    path.write_text(markdown(summary, records, manifest), encoding="utf-8",
                    newline="\n")
    return path
