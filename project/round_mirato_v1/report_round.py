#!/usr/bin/env python3
"""Rapporto Markdown del round mirato (job 1: dataset con tracce, nessun training).

Il rapporto distingue esplicitamente VERIFICATO (calcolato dai dati del run),
IPOTESI (letture descrittive) e DA FARE (cio' che richiede un run HPC reale o il
job 2), e non dichiara mai un miglioramento morfologico generale: il confronto
temporale sta accanto a quello di forma.
"""
import round_protocol as rp


def _f(value, digits=4):
    if value is None:
        return "n/d"
    try:
        return "%.*g" % (digits, float(value))
    except (TypeError, ValueError):
        return str(value)


def _pct(value, digits=1):
    if value is None:
        return "n/d"
    return "%.*f%%" % (digits, 100.0 * float(value))


def _summary_table(group_summaries, reference_flat, keys):
    lines = ["| Feature | Riferimento | Gruppo | n finiti | mediana | q05-q95 |",
             "|---|---:|---|---:|---:|---:|"]
    for key in keys:
        reference = reference_flat.get(key)
        first = True
        for group in rp.GROUPS:
            summary = (group_summaries.get(group) or {}).get(key)
            if not summary:
                continue
            cells = ("%s | %d/%d | %s | %s-%s" % (
                rp.GROUP_LABELS.get(group, group), summary["n_finite"],
                summary["n_total"], _f(summary["median"]), _f(summary["q05"]),
                _f(summary["q95"])))
            if first:
                lines.append("| `%s` | %s | %s |" % (key, _f(reference), cells))
                first = False
            else:
                lines.append("| | | %s |" % cells)
    return lines


def _reverb_table(reverb_counts):
    lines = ["| Gruppo | Task | Valutabili | Con riverberazione | Quota sui "
             "valutabili |", "|---|---:|---:|---:|---:|"]
    for group in rp.GROUPS:
        entry = reverb_counts.get(group)
        if not entry:
            continue
        share = (entry["n_with_reverb"] / entry["n_evaluable"]
                 if entry["n_evaluable"] else None)
        lines.append("| %s | %d | %d | %d | %s |" % (
            rp.GROUP_LABELS.get(group, group), entry["n_tasks"],
            entry["n_evaluable"], entry["n_with_reverb"], _pct(share)))
    return lines


def _top_table(top20):
    lines = ["| Posizione | Task | Gruppo | Distanza di forma | Tempi compatibili | "
             "Congiunto | Errore temporale peggiore | Feature temporali |",
             "|---:|---|---|---:|:--:|:--:|---:|---|"]
    for item in top20:
        errors = item.get("temporal_screening_error") or {}
        values = [value for value in errors.values()
                  if value is not None and isinstance(value, (int, float))]
        worst = max(values) if values else None
        lines.append("| %d | `%s` | %s | %s | %s | %s | %s | %s |" % (
            item["rank"], item["task"],
            rp.GROUP_LABELS.get(item["group"], item["group"]),
            _f(item.get("shape_distance")),
            "si" if item.get("temporal_compatible") else "no",
            "si" if item.get("joint_compatible") else "no",
            _f(worst),
            ", ".join("%s=%s" % (name.replace("burst_", ""), _f(value, 3))
                      for name, value in sorted(errors.items()))))
    return lines


def _joint_section(joint):
    lines = [joint["rule"], "",
             "| Voce | Valore |", "|---|---:|",
             "| Task valutabili | %d |" % joint["n_evaluable"],
             "| Esclusi (feature mancanti) | %d |" % joint["n_excluded"],
             "| Temporalmente compatibili | %d |" % joint["n_temporally_compatible"],
             "| Vicini sulla forma | %d |" % joint["n_shape_close"],
             "| **Compatibili congiunti** | **%d** |" % joint["n_joint_compatible"],
             "| Soglie | temporale < %s, distanza di forma < %s |" % (
                 _f(joint["thresholds"]["temporal"]),
                 _f(joint["thresholds"]["shape_distance"])),
             "",
             joint["note"], ""]
    if joint["tasks_joint_compatible"]:
        lines.append("Task compatibili congiunti: " +
                     ", ".join("`%s`" % task
                               for task in joint["tasks_joint_compatible"][:20]) + ".")
        lines.append("")
    return lines


def _reproduction_section(reproduction):
    return ["| Voce | Valore |", "|---|---:|",
            "| Task di training risimulati | %d |" % reproduction["n_training_tasks"],
            "| Confrontati con le feature originali | %d |" %
            reproduction["n_compared"],
            "| Riprodotti esattamente (< 1e-6 rel.) | %d |" %
            reproduction["n_reproduced_exact"],
            "| Entro il 5%% | %d |" % reproduction["n_within_5pct"],
            "| Mediana dello scostamento massimo | %s |" %
            _f(reproduction["median_max_relative_diff"]),
            "| Scostamento massimo | %s |" % _f(reproduction["max_relative_diff"]),
            "",
            reproduction["note"], ""]


def _official_reference_table(reference):
    official = reference.get("official") or {}
    lines = ["| Feature ufficiale | Valore del riferimento |", "|---|---:|"]
    for key, value in official.items():
        lines.append("| `%s` | %s |" % (key, _f(value)))
    lines += ["", "Fonte: %s." % reference.get("official_source", "n/d"), ""]
    return lines


def _coverage_section(coverage):
    lines = ["| Voce | Valore |", "|---|---:|",
             "| Task nel dataset | %d |" % coverage.get("n_records", 0),
             "| Task con TUTTE le feature obbligatorie | %d |" %
             coverage.get("n_complete_mandatory", 0),
             "| Riferimento con le feature obbligatorie | %s |" %
             ("si" if coverage.get("reference_mandatory_complete") else "NO"),
             "",
             "| Feature obbligatoria | Task con dato calcolato |", "|---|---:|"]
    for key, value in (coverage.get("per_feature_finite") or {}).items():
        lines.append("| `%s` | %d |" % (key, value))
    lines += ["", coverage.get("note", ""), ""]
    return lines


def _classification_section(classification):
    lines = ["## Classificazione descrittiva dei parametri", ""]
    state = classification.get("state", "non eseguita")
    lines.append("Stato: **%s**" % state)
    lines.append("")
    lines.append("- Etichette preregistrate: " + "; ".join(
        "%s = %s" % (key, value) for key, value in classification.get("labels",
                                                                      {}).items()))
    lines.append("- Task etichettabili: %d su %d (senza etichetta: %d)." % (
        classification.get("n_labeled", 0), classification.get("n_records", 0),
        classification.get("n_unlabeled", 0)))
    if classification.get("classes"):
        classes = classification["classes"]
        lines.append("- Classi osservate: %s; tenute: %s; escluse (rade): %s." % (
            ", ".join(classes["observed"]), ", ".join(classes["kept"]) or "nessuna",
            ", ".join(classes["excluded"]) or "nessuna"))
        lines.append("- Supporto train: %s; holdout: %s." % (
            classes["support_train"], classes["support_holdout"]))
    if classification.get("balanced_accuracy_holdout") is not None:
        lines.append("- Accuratezza bilanciata sull'holdout: %s." %
                     _f(classification["balanced_accuracy_holdout"], 3))
    if classification.get("rules"):
        lines.append("- Regole dell'albero (profondita' massima %s):" %
                     classification.get("max_depth"))
        for rule in classification["rules"][:12]:
            lines.append("    - `%s`" % rule)
    importance = [item for item in classification.get("importance", [])
                  if item.get("importance_mean") is not None]
    if importance:
        lines.append("- Importanza per permutazione (prime 8): " + ", ".join(
            "%s=%s" % (item["feature"], _f(item["importance_mean"], 3))
            for item in importance[:8]) + ".")
    if classification.get("confounding"):
        lines.append("- Confondimento proposal/strato (etichetta, gruppo, strato): " +
                     "; ".join("%s/%s/%s=%d" % (item["label"], item["group"],
                                                item["stratum"], item["n"])
                               for item in classification["confounding"][:12]) + ".")
    if classification.get("caveat"):
        lines.append("- Avvertenza: " + classification["caveat"] + ".")
    return lines


def markdown(summary, records, figures, manifest):
    lines = ["# Round mirato v1 - Job 1 (dataset con tracce, nessun training)", ""]
    if summary.get("synthetic_fixture"):
        lines += ["**FIXTURE SINTETICA**: questa esecuzione usa un simulatore finto "
                  "per la validazione end-to-end. Non e' un risultato HPC e non "
                  "descrive il modello AutoMIND.", ""]
    lines += [
        "## Stato",
        "",
        "- **Verificato in questo run**: piano immutabile con %d task (%d di training, "
        "%d perturbazioni), feature nuove calcolate con la stessa funzione per "
        "riferimento e simulazioni, conteggi di finitezza, conteggio delle "
        "riverberazioni con la regola congelata." % (
            summary["counts"]["total"], summary["counts"]["training"],
            summary["counts"]["perturbazione"]),
        "- **Ipotesi (descrittive, non causali)**: la distanza di forma a pesi uguali "
        "e la classificazione dei parametri sono letture del campione osservato, con "
        "il confondimento di proposal/strato dichiarato accanto.",
        "- **Da fare**: validazione su HPC reale (nessuna simulazione vera e' "
        "dichiarata qui), revisione del supporto congiunto tempi + forma, e solo "
        "dopo il job 2 condizionato.",
        "",
        "Nessuna affermazione di miglioramento morfologico generale: la distanza di "
        "forma non e' un successo congiunto sui tempi.",
        "",
        "### Esito del run",
        "",
        "- Exit code dichiarato: **%s**%s." % (
            summary.get("exit_code", "n/d"),
            "" if not summary.get("partial") else " (PARZIALE)"),
        "- Motivi del parziale: %s." % (
            "; ".join(summary.get("partial_reasons") or []) or "nessuno"),
        "- Copertura obbligatoria: %d/%d task con tutte le feature obbligatorie "
        "(riferimento completo: %s)." % (
            summary.get("coverage", {}).get("n_complete_mandatory", 0),
            summary.get("coverage", {}).get("n_records", 0),
            "si" if summary.get("coverage", {}).get("reference_mandatory_complete")
            else "NO"),
        "- Archivio: percorso e stato definitivi in `run_status.json` "
        "(l'archivio condiviso viene costruito DOPO questo rapporto, cosi' "
        "contiene lo stato finale).",
        "",
        "## Cosa cambia rispetto ai pacchetti precedenti",
        "",
        "- Nuovo pacchetto `round_mirato_v1`: riusa byte-per-byte i moduli di "
        "`esplorazione_morfologia_v1` (simulazione, analisi, figure, guardie) e "
        "aggiunge selezione dataset, perturbazioni, feature di forma, "
        "classificatore e orchestrazione.",
        "- Nessun training, nessuna modifica al run di riferimento, nessun "
        "`simulation_raw.pickle` nuovo (`--drop-raw`).",
        "",
        "## Selezione del training",
        "",
        "| Voce | Valore |",
        "|---|---:|",
    ]
    selection = summary.get("selection", {})
    selected = selection.get("selected", {})
    lines += [
        "| Righe accettate dal QC | %d |" % selection.get("accepted_rows", 0),
        "| Righe con sottopicchi | %d |" % selection.get("with_subpeaks", 0),
        "| Righe senza sottopicchi | %d |" % selection.get("without_subpeaks", 0),
        "| Selezionate con sottopicchi | %d (richieste %d) |" % (
            selected.get("with_subpeaks", 0),
            selection.get("requested", {}).get("with_subpeaks", 0)),
        "| Selezionate senza sottopicchi | %d (richieste %d) |" % (
            selected.get("without_subpeaks", 0),
            selection.get("requested", {}).get("without_subpeaks", 0)),
        "| Shortfall colmato senza duplicare row_id | %d |" % selection.get(
            "shortfall_filled_from_remaining", 0),
        "| Probabilita' di inclusione (con sottopicchi) | %s |" % _f(
            selection.get("inclusion_probability", {}).get("with_subpeaks")),
        "| Probabilita' di inclusione (senza sottopicchi) | %s |" % _f(
            selection.get("inclusion_probability", {}).get("without_subpeaks")),
        "| Seme della selezione | %s |" % selection.get("seed"),
        "",
        "La selezione e' discovery-only: le righe riusate dal vecchio split di test "
        "NON sono evidenza su un test intatto.",
        "",
        "## Perturbazioni",
        "",
        "| Cella (centro, sigma) | Task |",
        "|---|---:|",
    ]
    for cell in summary.get("perturbation_cells", []):
        lines.append("| centro rango %s, sigma %s | %d |" % (
            cell["center_rank"], cell["sigma"], cell["count"]))
    lines += ["", "Centri (`vicini_6feature` ranghi %s), provenienza: %s." % (
        ", ".join(str(item["center_rank"]) for item in summary.get("centers", [])),
        (summary.get("center_meta") or {}).get("provenance", "n/d")), "",
        "| Centro | row_id | split | clipping medio (dimensione) | task con "
        "clipping | max |", "|---|---:|---|---:|---:|---:|"]
    clipped = {}
    for record in records:
        if record["group"] != "perturbazione":
            continue
        clipped.setdefault(record["center_rank"], []).append(record)
    for center in summary.get("centers", []):
        items = clipped.get(center["center_rank"], [])
        fractions = [record.get("clipped_fraction") or 0.0 for record in items]
        max_clip = max([(record.get("max_clip_magnitude") or 0.0) for record in items]
                       or [0.0])
        lines.append("| rango %s | %d | %s | %s | %d/%d | %s |" % (
            center["center_rank"], center["center_row_id"], center["center_split"],
            _f(sum(fractions) / len(fractions) if fractions else None, 3),
            sum(1 for value in fractions if value > 0), len(items), _f(max_clip, 3)))
    lines += ["", "Il misto con clipping e' una **proposal**: " +
              summary.get("proposal_note", ""), ""]
    contract = summary.get("prepare_contract") or {}
    if contract:
        lines += ["### Contratto di preparazione dei parametri", "",
                  "- Chiamata: `%s`" % contract.get("call"),
                  "- Chiamante provato: `%s`" % contract.get("proven_caller"),
                  "- Righe per chiamata: %s, colonne theta: %d." % (
                      contract.get("rows_per_call"),
                      len(contract.get("frame_columns") or [])),
                  "- Durata attesa: %s s (%s)." % (
                      _f(contract.get("expected_duration_s")),
                      contract.get("duration_source")),
                  "- Task preparati: %d (riusati %d), falliti: %d, durate conformi: %s."
                  % (contract.get("n_prepared", 0), contract.get("n_reused", 0),
                     contract.get("n_failed", 0),
                     "si" if contract.get("all_durations_ok") else "NO"),
                  ""]

    reference = summary.get("reference_features", {})
    flat = summary.get("reference_flat", {})
    lines += ["## Feature del riferimento (stessa funzione delle simulazioni)", "",
              "| Feature | Valore | Percentile nel campione | Motivo se mancante |",
              "|---|---:|---:|---|"]
    percentiles = summary.get("reference_percentile", {})
    for key in rp.NEW_FEATURE_KEYS:
        lines.append("| `%s` | %s | %s | %s |" % (
            key, _f(flat.get(key)), _f(percentiles.get(key), 1),
            "; ".join(reference.get("reasons") or [])))
    lines += ["", "### Le 6 feature ufficiali del riferimento", ""]
    lines += _official_reference_table(reference)

    lines += ["## Distribuzioni per gruppo", ""]
    lines += _summary_table(summary.get("group_summaries", {}), flat,
                            list(rp.NEW_FEATURE_KEYS))
    lines += ["", "### Copertura delle feature obbligatorie", ""]
    lines += _coverage_section(summary.get("coverage", {}))
    lines += ["", "## Riverberazioni", ""]
    lines += _reverb_table(summary.get("reverb_counts", {}))
    lines += ["", "## Top 20 sulla forma", ""]
    lines += ["Distanza a pesi uguali con scale fisiche dichiarate; task esclusi per "
              "feature mancanti: %d su %d. I tempi sono accanto, non sono un "
              "successo congiunto." % (
                  summary["top20_denominator"]["excluded"],
                  summary["top20_denominator"]["total"]), ""]
    lines += _top_table(summary.get("top20", []))
    lines += ["", "## Riproducibilita delle righe di training", ""]
    lines += _reproduction_section(summary.get("reproduction", {}))
    lines += ["", "## Controllo congiunto tempi + forma", ""]
    lines += _joint_section(summary.get("joint_check", {}))
    lines += ["", "## Figure", ""]
    for name, value in sorted(figures.items()):
        if isinstance(value, dict) and "backend" in value:
            lines.append("- %s: backend %s, %d rese, %d saltate, %d obbligatorie "
                         "mancanti, %d problemi di specifica; elenco in "
                         "`figures_index.json`." % (
                             name, value.get("backend"), value.get("rendered", 0),
                             value.get("skipped", 0),
                             len(value.get("missing_mandatory") or []),
                             value.get("spec_problems", 0)))
            for detail in value.get("skipped_details") or []:
                lines.append("  - saltata `%s`: %s" % (
                    detail.get("figure_id") or detail.get("task"),
                    detail.get("reason")))
            for detail in value.get("problem_details") or []:
                lines.append("  - problemi di specifica in `%s`: %s" % (
                    detail.get("figure_id"), detail.get("spec_problems")))
            if value.get("error_traceback"):
                lines.append("  - traceback del guasto figure:")
                lines.append("")
                lines.append("```")
                lines.extend(value["error_traceback"].strip().splitlines()[-25:])
                lines.append("```")
        elif isinstance(value, dict):
            lines.append("- %s: %s" % (name, value))
        else:
            lines.append("- %s: %s" % (name, value))
    lines += ["", "## Tracciature conservate", "",
              "Le tracce di rate compresse e i profili QC restano sul run HPC: %d "
              "file registrati in `manifest_paths.json` (sha256 e percorso). "
              "L'archivio condivisibile NON li include per dimensione." % len(
                  manifest.get("entries", [])), ""]
    lines += _classification_section(summary.get("classification", {}))
    lines += ["", "## Confini del job 2 (solo documentato)", "",
              rp.as_dict()["job2_boundary"], "",
              "## Errori registrati", "",
              "- Errori di preparazione: %d (`prepare_failures.json`)." %
              summary.get("prepare_failures", 0),
              "- Errori di feature: %d (`feature_errors.json`)." %
              len(summary.get("feature_errors", []) or []),
              "- Stato del resume: %s." % summary.get("resume_state"),
              ""]
    return "\n".join(lines) + "\n"
