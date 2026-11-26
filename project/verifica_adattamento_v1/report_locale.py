#!/usr/bin/env python3
"""Rapporto Markdown della verifica dell'adattamento (dose-risposta) attorno a 0018.

Etichette corrette:

- le sei feature ufficiali sono riportate con le loro unita' fisiche, SEPARATE
  dagli scarti scalati (T, S, L, G, D);
- le statistiche di evento primarie sono per-seme; il pooling e' SECONDARIO e
  dichiarato; i valori a basso QC restano in un blocco separato;
- i sottopicchi ufficiali (`burst_numsubpeaks_mean`) sono distinti dalle
  riverberazioni esplorative;
- un conteggio di riverberazione pari a 0 resta "0"; `None` resta "n/d";
- la tabella di sensitivity riporta il passo RICHIESTO e quello REALE (clamp);
- la selezione e' etichettata ESPLORATIVA e la validazione e' separata dallo
  screening (nessun raggruppamento dei semi).
"""
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import locale_protocol as lp
import round_protocol as rp

AXES = tuple(lp.SELECTION["axes"])
AXIS_LABELS = {"T": "T errore temporale massimo (adim)",
               "S": "S distanza di forma (adim)",
               "L": "L |late_area_fraction - rif| / 0.1",
               "G": "G |gap mediano/picco - rif| / 0.05",
               "D": "D |duty fraction - rif| / 0.05"}
FEATURE_UNITS = {
    "burst_interval_mean": "s", "burst_interval_cv": "adim",
    "burst_width_mean": "s", "burst_offset_time_mean": "s",
    "burst_mean_fr_mean": "rate (Hz)", "burst_numsubpeaks_mean": "conteggio"}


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
    if value is None:
        return "n/d"
    return "si" if value else "no"


def reverb_count_label(count):
    if count is None:
        return "n/d"
    try:
        return str(int(count))
    except (TypeError, ValueError):
        return fmt(count)


def median_reverb_numbers(summary):
    block = summary.get("median_profile_reverb") or {}
    return {
        "n_evaluable": block.get("n_evaluable"),
        "n_with_reverb": block.get("n_with_reverb"),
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


def per_event_reverb_label(summary):
    block = summary.get("event_per_seed") or {}
    stats = block.get("per_seed_median_event_count") or {}
    pooled = (summary.get("event_pooled_secondary") or {}).get("histogram") or {}
    return ("per evento, per seme (primario): n_semi=%s, mediana=%s, q25=%s, q75=%s | "
            "pooled SECONDARIO: epoche=%s, 0/1/2/3+=%s/%s/%s/%s"
            % (fmt(stats.get("n")), fmt(stats.get("median")), fmt(stats.get("q25")),
               fmt(stats.get("q75")),
               fmt((summary.get("event_pooled_secondary") or {}).get("n_epochs")),
               fmt(pooled.get("n_with_0")), fmt(pooled.get("n_with_1")),
               fmt(pooled.get("n_with_2")), fmt(pooled.get("n_with_3plus"))))


def input_language(summary):
    if summary.get("synthetic_fixture"):
        return ("ATTENZIONE: questa esecuzione usa una FIXTURE SINTETICA costruita "
                "per i test. NON sono simulazioni Brian reali e i numeri NON sono "
                "misure del run HPC.")
    return ("Gli input sono il run HPC reale, il piano del round mirato e il run "
            "multi-seme precedente dichiarati dagli argomenti "
            "(synthetic_fixture = false). I numeri di questo rapporto sono MISURE "
            "del run; le verifiche locali del pacchetto restano distinte e "
            "dichiarate come tali.")


def verification_language(summary):
    """Distingue cio' che e' stato misurato da cio' che resta NON verificato."""
    figures = summary.get("figures") or {}
    backend = figures.get("backend")
    lines = ["### Cosa e' stato verificato e cosa no", ""]
    lines.append("- **Misurato localmente**: la pipeline completa su fixture "
                 "sintetica (pool reale, worker reali, analisi reali), i conteggi "
                 "del piano sul piano reale, la disgiunzione dei semi e "
                 "l'integrita' SHA256/LF del pacchetto e delle figure.")
    lines.append("- **Verificato in modo automatico, non umano**: le figure sono "
                 "controllate a livello di pixel (dimensione, dispersione, numero "
                 "di colori) dal fallback Pillow; NON e' un'ispezione visiva umana "
                 "di ogni pannello.")
    lines.append("- **NON verificato qui**: la simulazione Brian/AutoMIND reale, il "
                 "rendering con matplotlib (%s in questa esecuzione) e la resa dei "
                 "grafici sull'HPC."
                 % ("disponibile" if str(backend) == "matplotlib" else "assente"))
    return lines


def _stats_cells(stats):
    stats = stats or {}
    return [fmt(stats.get("median")), fmt(stats.get("q25")), fmt(stats.get("q75")),
            fmt(stats.get("min")), fmt(stats.get("max")), fmt(stats.get("n"))]


def _source_section(summary):
    validation = summary.get("source_validation") or {}
    versions = summary.get("versions") or {}
    lines = ["## 1. Validazione della sorgente (non si fida dell'hash memorizzato)", ""]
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
    lines.append("| theta_names del piano = ordine congelato | %s |"
                 % ("non dichiarati" if not validation.get("theta_names_present")
                    else ("OK" if validation.get("theta_names_match")
                          else "DIVERGENZA")))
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
    lines.append("Problemi di validazione: %s."
                 % (", ".join(problems) if problems else "nessuno"))
    return lines


def _design_section(summary):
    lines = ["## 2. Disegno dose-risposta e piani dei semi congelati", "",
             "Configurazioni OLTRE IL PRIOR (dichiarate prima del run): %s. Le coppie "
             "della fase A sono quelle della validazione del round locale: il centro "
             "e' un replay di quel run." % ", ".join(
                 lp.as_dict()["outside_prior_configs"]), ""]
    center = summary.get("center") or {}
    lines.append("Centro: `%s` (theta sha256 `%s`), selezionato per ID ESATTO dal "
                 "piano del round mirato."
                 % (center.get("task"), str(center.get("theta_sha256"))[:16]))
    counts = summary.get("oat_counts") or {}
    lines.append("")
    lines.append("OAT: %s dimensioni, %s varianti richieste, %s mantenute, %s omesse "
                 "con motivo, %s configurazioni totali."
                 % (fmt(counts.get("dimensions")), fmt(counts.get("requested_variants")),
                    fmt(counts.get("kept_variants")), fmt(counts.get("omitted")),
                    fmt(counts.get("configs"))))
    shortfalls = summary.get("shortfalls") or []
    if shortfalls:
        lines.append("")
        lines.append("| variante omessa | dimensione | direzione | motivo |")
        lines.append("|---|---|---|---|")
        for item in shortfalls:
            lines.append("| %s | %s | %s | %s |"
                         % (item.get("config_id"), item.get("dimension_name"),
                            item.get("direction"), item.get("reason")))
    lines.append("")
    lines.append("| stadio | generatore | coppie |")
    lines.append("|---|---:|---:|")
    lines.append("| screening | %s | %s |" % (lp.SCREEN_DESIGN["generator_seed"],
                                              fmt(lp.SCREEN_DESIGN["n_pairs"])))
    lines.append("| validazione | %s | %s |"
                 % (lp.VALIDATION_DESIGN["generator_seed"],
                    fmt(lp.VALIDATION_DESIGN["n_pairs"])))
    disjoint = summary.get("seed_disjoint") or {}
    lines.append("")
    lines.append("Coppie del piano sorgente: %s; screening disgiunto dai precedenti: "
                 "%s; validazione disgiunta dallo screening: %s."
                 % (fmt(disjoint.get("source_plan_pairs")),
                    disjoint.get("screening_disjoint_from_previous"),
                    disjoint.get("validation_disjoint_from_screening")))
    lines.append("")
    lines.append("| # | screening random | screening batch | validazione random | "
                 "validazione batch |")
    lines.append("|---:|---:|---:|---:|---:|")
    screen = summary.get("screening_seed_pairs") or []
    valid = summary.get("validation_seed_pairs") or []
    for index in range(max(len(screen), len(valid))):
        left = screen[index] if index < len(screen) else {}
        right = valid[index] if index < len(valid) else {}
        lines.append("| %s | %s | %s | %s | %s |"
                     % (index + 1, fmt(left.get("random_seed")),
                        fmt(left.get("batch_seed")), fmt(right.get("random_seed")),
                        fmt(right.get("batch_seed"))))
    return lines


def _screening_section(summary):
    lines = ["## 3. Fase A (7 semi appaiati): assi e dose-risposta", ""]
    sensitivity = summary.get("sensitivity_table") or {}
    center_axes = sensitivity.get("center_axes") or {}
    lines.append("Assi del CENTRO sugli stessi semi di screening: %s."
                 % ", ".join("%s=%s" % (axis, fmt(center_axes.get(axis)))
                             for axis in AXES))
    lines.append("")
    lines.append("| variante | dim | passo richiesto | passo reale | clamp | "
                 + " | ".join(AXIS_LABELS[axis] for axis in AXES) + " |")
    lines.append("|---|---:|---:|---:|:--:|" + "---:|" * len(AXES))
    for row in sensitivity.get("rows") or []:
        axes = row.get("axes") or {}
        lines.append("| %s (%s) | %s | %s | %s | %s | %s |"
                     % (row.get("config_id"), row.get("direction"),
                        row.get("dimension_index"), fmt(row.get("requested_delta")),
                        fmt(row.get("actual_delta")),
                        "si" if row.get("clamped") else "no",
                        " | ".join(fmt(axes.get(axis)) for axis in AXES)))
    lines.append("")
    lines.append("DL = passo REALE applicato alla dimensione (dopo il clamp ai bounds "
                 "del prior); una variante con passo reale nullo e' stata omessa.")
    return lines


def _configuration_block(summary, title, seed_label):
    lines = ["### %s (%s) - %s" % (summary.get("config_id"),
                                  summary.get("role") or summary.get("kind"),
                                  seed_label), ""]
    for key, label in (("temporal_compatible", "tempi"), ("shape_close", "forma"),
                       ("joint_compatible", "congiunto")):
        item = (summary.get("fractions") or {}).get(key + "_all_planned") or {}
        lines.append("Compatibilita' %s su tutti i task pianificati: **%s/%s** "
                     "(mancanti non contati come successi)."
                     % (label, fmt(item.get("n")), fmt(item.get("denominator"))))
    denominators = summary.get("denominators") or {}
    lines.append("Denominatori: planned=%s, prepared=%s, attempted=%s, analyzed=%s, "
                 "insufficient_bursts=%s, early_stopped=%s, failed=%s, timeout=%s, "
                 "missing=%s."
                 % (fmt(denominators.get("planned")), fmt(denominators.get("prepared")),
                    fmt(denominators.get("attempted")), fmt(denominators.get("analyzed")),
                    fmt(denominators.get("insufficient_bursts")),
                    fmt(denominators.get("early_stopped")),
                    fmt(denominators.get("failed")), fmt(denominators.get("timeout")),
                    fmt(denominators.get("missing"))))
    axes = summary.get("axis_evaluable") or {}
    lines.append("Denominatori per asse: planned=%s, temporal=%s, shape=%s, joint=%s, "
                 "event_qc=%s, background_gap=%s."
                 % (fmt(axes.get("planned")), fmt(axes.get("temporal")),
                    fmt(axes.get("shape")), fmt(axes.get("joint")),
                    fmt(axes.get("event_qc")), fmt(axes.get("background_gap"))))
    lines.append("")
    lines.append("| asse di selezione | mediana | q25 | q75 | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for axis in AXES:
        stats = (summary.get("selection_components") or {}).get(axis) or {}
        lines.append("| %s | %s | %s | %s | %s |"
                     % (AXIS_LABELS[axis], fmt(stats.get("median")),
                        fmt(stats.get("q25")), fmt(stats.get("q75")),
                        fmt(stats.get("n"))))
    lines.append("")
    lines.append("| grandezza | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key, label in (("temporal_max", "errore temporale massimo (T)"),
                       ("shape_distance", "distanza di forma (S)"),
                       ("event_rmse_vs_reference", "RMSE per evento (QC ok)"),
                       ("accepted_epochs", "epoche accettate (QC ok)")):
        lines.append("| %s | %s |" % (label, " | ".join(
            _stats_cells(summary.get(key)))))
    lines.append("")
    lines.append("| feature temporale | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in fc.FEATURES_4:
        stats = (summary.get("temporal_error_per_feature") or {}).get(name) or {}
        lines.append("| %s | %s |" % (name, " | ".join(_stats_cells(stats))))
    lines.append("")
    lines.append("| feature ufficiale (unita') | mediana | q25 | q75 | min | max | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in fc.FEATURES_6:
        stats = (summary.get("official_features") or {}).get(name) or {}
        lines.append("| %s (%s) | %s |" % (name, FEATURE_UNITS.get(name, ""),
                                           " | ".join(_stats_cells(stats))))
    lines.append("")
    lines.append("| componente di forma (non scalata) | mediana | q25 | q75 | n |")
    lines.append("|---|---:|---:|---:|---:|")
    for key in ("rise_10_90_s", "decay_90_10_s", "width_50_s", "late_area_fraction",
                "occupancy80_first_second", "time_above50_postpeak_s",
                "tail_level_2p5_3", "reverb_count", "reverb_max_height"):
        stats = (summary.get("new_features") or {}).get(key) or {}
        lines.append("| %s | %s | %s | %s | %s |"
                     % (key, fmt(stats.get("median")), fmt(stats.get("q25")),
                        fmt(stats.get("q75")), fmt(stats.get("n"))))
    lines.append("")
    lines.append("Riverberazioni SULLA MEDIANA delle epoche accettate (ESPLORATIVE, "
                 "distinte dai sottopicchi ufficiali `burst_numsubpeaks_mean`): %s."
                 % reverb_median_label(summary))
    lines.append("Statistiche per-evento PRIMARIE e pooling SECONDARIO: %s."
                 % per_event_reverb_label(summary))
    low_qc = summary.get("event_low_qc") or {}
    lines.append("Task a basso QC (descrittivi, esclusi dalle statistiche primarie): "
                 "%s (%s)." % (fmt(low_qc.get("n")), ", ".join(
                     str(row.get("task")) for row in (low_qc.get("rows") or [])[:10])
                     or "nessuno"))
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
    return lines


def _selection_section(summary, selection):
    lines = ["## 4. Selezione (ESPLORATIVA, congelata prima della validazione)", ""]
    lines.append("Frontiera di Pareto: %s. Idonei sul fronte: %s."
                 % (", ".join(selection.get("front") or []) or "nessuno",
                    fmt(selection.get("n_eligible_candidates"))))
    lines.append("")
    lines.append("| rank | configurazione | max asse | somma assi | selezionato |")
    lines.append("|---:|---|---:|---:|:--:|")
    selected = set(selection.get("selected") or [])
    for index, row in enumerate(selection.get("ranked_front") or [], start=1):
        lines.append("| %s | %s | %s | %s | %s |"
                     % (index, row.get("config_id"), fmt(row.get("max_axis")),
                        fmt(row.get("sum_axis")),
                        "si" if row.get("config_id") in selected else "no"))
    lines.append("")
    lines.append("Selezionati per la validazione: %s."
                 % (", ".join(selection.get("selected") or []) or
                    "nessuno (fase B saltata)"))
    divergence = summary.get("selection_divergence")
    if divergence:
        lines.append("")
        lines.append("**Divergenza registrata.** La selezione congelata e' stata "
                     "RIUSATA senza riscriverla: i record di screening non la "
                     "riproducono piu' (%s). Il run resta parziale per revisione "
                     "umana." % "; ".join(divergence.get("problems") or []))
    else:
        lines.append("")
        lines.append("Policy documentata: una selezione congelata COERENTE non "
                     "viene mai riscritta; se i record di screening non la "
                     "riproducono piu' viene riusata e la divergenza finisce in "
                     "`selection_divergence.json` con il run marcato parziale. Un "
                     "file INCOERENTE con se stesso (sha256 del contenuto) fa "
                     "fallire il resume.")
    ineligible = [row for row in selection.get("configs") or []
                  if not row.get("eligible")]
    if ineligible:
        lines.append("")
        lines.append("Configurazioni non idonee: %s."
                     % fmt(len(ineligible)))
        lines.append("")
        lines.append("| configurazione | motivo |")
        lines.append("|---|---|")
        for row in ineligible[:40]:
            lines.append("| %s | %s |" % (row.get("config_id"),
                                          "; ".join(row.get("ineligibility_reasons")
                                                    or [])))
    lines.append("")
    lines.append("T e S riusano le soglie congelate del Job 1 (T<1, S<1) come FLAG "
                 "descrittivi; L, G e D sono scale esplorative di selezione. La "
                 "selezione NON e' un criterio biologico e non prova il supporto "
                 "congiunto.")
    return lines


def _validation_section(summary):
    lines = ["## 5. Validazione (7 coppie appaiate, separata dallo screening)", ""]
    state = summary.get("validation_state") or {}
    if state.get("state") != "validated":
        lines.append("Fase B non eseguita: %s." % state.get("reason", state.get("state")))
        return lines
    paired = summary.get("paired_validation") or {}
    lines.append("Semi di validazione: %s; confronto dei candidati contro il centro "
                 "sugli STESSI semi." % fmt(paired.get("n_validation_seeds")))
    lines.append("")
    lines.append("Le righe per-seme sono conservate tutte (seme, task, valore del "
                 "centro, valore del candidato, delta e motivo se manca): le "
                 "statistiche usano SOLO i delta finiti e riportano `n` e "
                 "`n_missing`.")
    lines.append("")
    lines.append("| candidato | asse | mediana delta | q25 | q75 | n |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for config_id, block in (paired.get("candidates") or {}).items():
        for axis in AXES:
            stats = (block.get("per_axis") or {}).get(axis) or {}
            lines.append("| %s | %s | %s | %s | %s | %s |"
                         % (config_id, axis, fmt(stats.get("median")),
                            fmt(stats.get("q25")), fmt(stats.get("q75")),
                            fmt(stats.get("n"))))
    lines.append("")
    lines.append("| candidato | feature ufficiale (unita') | mediana delta | q25 | "
                 "q75 | n |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for config_id, block in (paired.get("candidates") or {}).items():
        for name in fc.FEATURES_6:
            stats = (block.get("official_features") or {}).get(name)
            if not stats:
                lines.append("| %s | %s (%s) | %s | %s | %s | %s |"
                             % (config_id, name, FEATURE_UNITS.get(name, ""), "n/d",
                                "n/d", "n/d", "0"))
                continue
            lines.append("| %s | %s (%s) | %s | %s | %s | %s |"
                         % (config_id, name, FEATURE_UNITS.get(name, ""),
                            fmt(stats.get("median")), fmt(stats.get("q25")),
                            fmt(stats.get("q75")), fmt(stats.get("n"))))
    lines.append("")
    lines.append("Delta = candidato - centro su ogni seme; con %s coppie NON si "
                 "dichiara significativita' statistica." % fmt(
                     paired.get("n_validation_seeds")))
    for config_id, block in (paired.get("candidates") or {}).items():
        lines.append("")
        lines.append("#### %s: delta per-seme sui %s semi pianificati"
                     % (config_id, fmt(paired.get("n_validation_seeds_planned"))))
        lines.append("")
        lines.append("| seme | random_seed | batch_seed | "
                     + " | ".join("delta " + axis for axis in AXES) + " | motivi |")
        lines.append("|---:|---:|---:|" + "---:|" * len(AXES) + "---|")
        per_axis = block.get("per_axis") or {}
        n_expected = int(paired.get("n_validation_seeds_planned") or 0)
        for position in range(n_expected):
            row, seed_values = {}, (None, None)
            reasons = []
            for axis in AXES:
                rows = (per_axis.get(axis) or {}).get("rows") or []
                if position < len(rows):
                    item = rows[position]
                    row[axis] = item.get("delta")
                    if item.get("delta") is None and item.get("reason"):
                        reasons.append("%s: %s" % (axis, item["reason"]))
                    if axis == "T":
                        seed_values = (item.get("random_seed"),
                                       item.get("batch_seed"))
                else:
                    row[axis] = None
            lines.append("| %s | %s | %s | %s | %s |"
                         % (position + 1, fmt(seed_values[0]), fmt(seed_values[1]),
                            " | ".join(fmt(row.get(axis)) for axis in AXES),
                            "; ".join(reasons) or "nessuno"))
    return lines


def _figures_section(summary, manifest):
    figures = summary.get("figures") or {}
    lines = ["## 6. Figure, archivio e artefatti", ""]
    lines.append("Backend dichiarato: `%s`; figure rese: %s; saltate: %s; problemi di "
                 "specifica: %s." % (figures.get("backend"), fmt(figures.get("rendered")),
                                     fmt(figures.get("skipped")),
                                     fmt(figures.get("spec_problems"))))
    missing = figures.get("missing_mandatory") or []
    lines.append("")
    lines.append("Figure obbligatorie: %s; non rese: %s."
                 % (fmt(len(figures.get("mandatory") or [])),
                    ", ".join("`%s`" % item for item in missing) or "nessuna"))
    lines.append("")
    lines.append("Le gallerie di validazione hanno %s slot FISSI per configurazione: "
                 "uno slot senza dati resta un pannello dichiarato, non un buco "
                 "silenzioso." % fmt(lp.VALIDATION_DESIGN["n_pairs"]))
    lines.append("")
    lines.append("Le ampiezze delle tracce sono NATIVE e non calibrate fra riferimento "
                 "e candidato: si confrontano forma e distribuzione, non l'ampiezza "
                 "assoluta.")
    if manifest is not None:
        lines.append("")
        lines.append("Tracce compresse dei task elencate in `manifest_paths.json` "
                     "(%s voci): restano sul run HPC, l'archivio non le include."
                     % fmt(len(manifest.get("entries") or [])))
    return lines


def markdown(summary, records, manifest=None, selection=None):
    selection = selection or summary.get("selection") or {}
    lines = ["# Verifica dell'adattamento attorno alla theta 0018 (AutoMIND) - "
             "dose-risposta (sensitivity)",
             ""]
    lines.append("Esito: **%s** (exit code %s)%s."
                 % (summary.get("state", "finished"), summary.get("exit_code"),
                    " - parziale: " + "; ".join(summary.get("partial_reasons") or [])
                    if summary.get("partial") else ""))
    lines.append("")
    lines.append(input_language(summary))
    lines.append("")
    lines.append("| campo | valore |")
    lines.append("|---|---|")
    lines.append("| protocollo | `%s` |" % summary.get("protocol"))
    lines.append("| piano sorgente | `%s` |" % summary.get("source_plan"))
    lines.append("| riferimento (sola lettura) | `%s` |" % summary.get("reference_run"))
    lines.append("| run multi-seme (sola lettura) | `%s` |"
                 % (summary.get("multiseed_run") or "non fornito"))
    counts = summary.get("counts") or {}
    lines.append("| configurazioni | %s (varianti=%s, omesse=%s) |"
                 % (fmt(counts.get("configs")), fmt(counts.get("variants")),
                    fmt(counts.get("omitted_variants"))))
    lines.append("| task pianificati | screening=%s, validazione=%s, totale=%s |"
                 % (fmt(counts.get("screening_tasks")),
                    fmt(counts.get("validation_tasks_planned")),
                    fmt(counts.get("tasks_total_planned"))))
    lines.append("| tetto TEORICO / tetto REALE di questo piano | %s / %s |"
                 % (fmt(counts.get("tasks_max_contract")),
                    fmt(counts.get("tasks_total_planned"))))
    lines.append("| task con almeno un AVVIO reale | %s |"
                 % fmt(counts.get("tasks_attempted_unique")))
    lines.append("| avvii totali (i ritentativi contano piu' volte) | %s |"
                 % fmt(counts.get("total_attempts")))
    lines.append("| task mai avviati | %s |"
                 % fmt(counts.get("tasks_never_attempted")))
    lines.append("")
    lines.extend(verification_language(summary))
    lines.append("")
    lines.extend(_source_section(summary))
    lines.append("")
    lines.extend(_design_section(summary))
    lines.append("")
    lines.extend(_sensitivity_section(summary))
    lines.append("")
    lines.append("### Screening per configurazione")
    lines.append("")
    for config_summary in summary.get("screening_summaries") or []:
        lines.extend(_configuration_block(config_summary, "screening", "7 semi"))
        lines.append("")
    lines.extend(_selection_section(summary, selection))
    lines.append("")
    lines.extend(_validation_section(summary))
    lines.append("")
    lines.append("### Validazione per configurazione")
    lines.append("")
    for config_summary in summary.get("validation_summaries") or []:
        lines.extend(_configuration_block(config_summary, "validazione", "7 semi"))
        lines.append("")
    lines.extend(_figures_section(summary, manifest))
    lines.append("")
    lines.append("## 7. Limiti e prossimo checkpoint")
    lines.append("")
    lines.append("- Sensitivity LOCALE one-at-a-time: NON e' una ricerca globale, non "
                 "stima interazioni fra dimensioni e non e' un campione da un "
                 "posterior.")
    lines.append("- Nessun training, nessuna nuova theta, nessun posterior: le "
                 "definizioni scientifiche riusano i contratti congelati del Job 1 e "
                 "1B.")
    lines.append("- Con 7 coppie appaiate NON si dichiara significativita' statistica; "
                 "lo screening e la validazione restano separati e non vengono "
                 "raggruppati.")
    lines.append("- Le riverberazioni sono una misura ESPLORATIVA, distinta dai "
                 "sottopicchi ufficiali.")
    lines.append("- Le metriche di background dipendono dal rilevatore di picchi del "
                 "Job 1 e non calibrano le ampiezze native.")
    return "\n".join(lines) + "\n"


def _sensitivity_section(summary):
    lines = ["## 3b. Tabella di sensitivity (passo reale e assi)", ""]
    sensitivity = summary.get("sensitivity_table") or {}
    rows = sensitivity.get("rows") or []
    if not rows:
        lines.append("Nessuna variante OAT registrata.")
        return lines
    lines.append("| variante | dim | direzione | passo reale (theta) | clamp | "
                 + " | ".join("delta " + axis for axis in AXES) + " |")
    lines.append("|---|---:|---|---:|:--:|" + "---:|" * len(AXES))
    for row in rows:
        deltas = row.get("delta_vs_center") or {}
        lines.append("| %s | %s | %s | %s | %s | %s |"
                     % (row.get("config_id"), fmt(row.get("dimension_index")),
                        row.get("direction"), fmt(row.get("actual_delta")),
                        "si" if row.get("clamped") else "no",
                        " | ".join(fmt(deltas.get(axis)) for axis in AXES)))
    lines.append("")
    lines.append("Delta = mediana(variante) - mediana(centro) sugli stessi semi di "
                 "screening. L, G e D sono scarti scalati esplorativi; T e S sono le "
                 "metriche congelate del Job 1.")
    return lines


def write_report(out, summary, records, manifest=None, selection=None):
    out = Path(out)
    path = out / "REPORT_ADATTAMENTO.md"
    path.write_text(markdown(summary, records, manifest, selection),
                    encoding="utf-8", newline="\n")
    return path
