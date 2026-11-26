#!/usr/bin/env python3
"""Rapporto Markdown dell'esplorazione della morfologia."""
import misura_mea as mm


def _f(value, digits=3):
    if value is None:
        return "n/d"
    try:
        return "%.*g" % (digits, float(value))
    except (TypeError, ValueError):
        return str(value)


def _measure_table(summary):
    lines = ["| Metrica | Riferimento | Tutti i neuroni | 64 neuroni | 64 canali | Distanza "
             "recuperata (64 canali) |", "|---|---:|---:|---:|---:|---:|"]
    for entry in summary["table"]:
        cells = ["%s [%s-%s] (n=%d)" % (_f(entry[v]["median"]), _f((entry[v]["iqr"] or
                                                                   (None, None))[0]),
                                       _f((entry[v]["iqr"] or (None, None))[1]), entry[v]["n"])
                 for v in mm.VARIANTS]
        shift = entry["toward_canali64"]["median"]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            entry["metric"].replace("shape.", "forma: "), _f(entry["reference"]), cells[0],
            cells[1], cells[2], "n/d" if shift is None else "%.0f%%" % (100 * shift)))
    return lines


def markdown(meta, reference, summary_ppc, verdict_ppc, summary_vicini, repro, similarity,
             chosen, figures):
    lines = ["# Esplorazione della morfologia del burst", "",
             "Domanda: la forma del burst del riferimento e irraggiungibile per il modello, "
             "o la differenza dipende dalla misura (64 canali MEA) o dalla rarita della "
             "regione nel training? Nessun addestramento.", "",
             "## Sintesi", "",
             "- **Parte 1, misura**: %s." % verdict_ppc,
             "- **Parte 2, vicini del training**: %d risimulati, %d analizzati, %d riprodotti "
             "esattamente e %d entro il 5%% su tutte le 6 feature; %d hanno ancora "
             "sottopicchi dopo la risimulazione, %d hanno "
             "rapporto medio/picco < 0.6; RMSE del profilo: mediana %s, minimo %s "
             "(controllo ufficiale nel PPC: mediana 0.343)." % (
                 similarity["simulated"], similarity["analyzed"],
                 similarity["reproduced_exactly"], similarity["reproduced_within_5pct"],
                 similarity["with_subpeaks_after_resim"],
                 similarity["mean_fr_below_0.6"], _f(similarity["profile_rmse_median"]),
                 _f(similarity["profile_rmse_min"])), "",
             "## Parte 1: le simulazioni del PPC osservate come MEA", "",
             "Riferimento: %d canali, %s spike/s per canale. Ogni simulazione e osservata "
             "con tutti i neuroni, con 64 neuroni singoli e con 64 canali multi-unita (k "
             "neuroni per canale, k mediano %s, scelto perche il rate per canale sia quello "
             "del riferimento); %d ripetizioni per variante. Valori: mediana fra "
             "simulazioni [q25-q75]. \"Distanza recuperata\" = quota della distanza dal "
             "riferimento che sparisce passando da tutti i neuroni a 64 canali (mediana fra "
             "simulazioni; 100%% = coincide, 0%% = nessun effetto, negativo = si allontana)." % (
                 meta["reference_channels"], _f(meta["reference_rate_per_channel_hz"]),
                 _f(summary_ppc["k_median"]), meta["repeats"]), ""]
    lines += _measure_table(summary_ppc)
    if meta.get("part2_error"):
        lines += ["", "## ATTENZIONE: parte 2 interrotta", "",
                  "La parte 1 e completa; la parte 2 si e fermata con questo errore:", "",
                  "```", meta["part2_error"].strip()[-3000:], "```"]
    lines += ["", "## Parte 2: i vicini del training risimulati", "",
              "Selezione (solo righe accettate dal QC con almeno un sottopicco: %d su %d, "
              "%.1f%%): 30 piu vicine sulle 6 feature e 10 piu vicine sulla sola "
              "morfologia." % (meta["selection"]["with_subpeaks"],
                               meta["selection"]["accepted_rows"],
                               100 * meta["selection"]["fraction_with_subpeaks"]), "",
              "| Task | Riga | Stato | Max diff. relativa CSV/risim. | Sottopicchi CSV -> risim. "
              "| Medio/picco CSV -> risim. | RMSE profilo |", "|---|---:|---|---:|---|---|---:|"]
    for row in repro:
        lines.append("| %s | %d | %s | %s | %s -> %s | %s -> %s | %s |" % (
            row["task"], row["row_id"], row["state"], _f(row["max_rel_diff"]),
            _f(row.get("csv.burst_numsubpeaks_mean")), _f(row.get("resim.burst_numsubpeaks_mean")),
            _f(row.get("csv.burst_mean_fr_mean")), _f(row.get("resim.burst_mean_fr_mean")),
            _f(row.get("profile_rmse"))))
    lines += ["", "### I vicini osservati come MEA", ""]
    lines += _measure_table(summary_vicini)
    lines += ["", "## Come leggere il risultato", "",
              "- Se la Parte 1 recupera gran parte della distanza su rapporto medio/picco, "
              "variabilita e sottopicchi, il confronto fra riferimento e simulazioni va fatto "
              "con la stessa misura (ipotesi B) prima di qualsiasi nuovo training.",
              "- Se qualche vicino risimulato ha profilo, sottopicchi e rapporto medio/picco "
              "simili al riferimento, la morfologia e raggiungibile ma rara (ipotesi A): un "
              "round mirato da quella regione ha senso.",
              "- Se nessuna delle due cose accade, la classe di modelli con questo prior non "
              "riproduce la morfologia (ipotesi C).",
              "- La riproducibilita dice se le righe del training possono essere rigenerate: "
              "differenze piccole sono attese se l'analisi originale usava un seme diverso.",
              "", "## Figure", ""]
    for name, value in figures.items():
        if isinstance(value, list):
            lines.append("- %s: %d file in `figure/vicini/` e gallerie" % (name, len(value)))
        else:
            lines.append("- %s: `%s`" % (name, value))
    lines += ["", "## Dati mancanti", "",
              "Simulazioni del PPC escluse dalla Parte 1: " + (", ".join(
                  "%s (%s)" % item for item in sorted(meta["ppc_skipped"].items())) or
                                                            "nessuna")]
    return "\n".join(lines) + "\n"
