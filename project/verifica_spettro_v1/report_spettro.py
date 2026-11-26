#!/usr/bin/env python3
"""Rapporto Markdown della verifica dello spettro."""
from pathlib import Path

import spectral_check as sc


def _f(value, digits=3):
    if value is None:
        return "n/d"
    try:
        return "%.*g" % (digits, float(value))
    except (TypeError, ValueError):
        return str(value)


def markdown(result, reading, meta, figures):
    c = sc.CRITERIA
    lines = ["# Verifica dello spettro come condizionamento del posterior", "",
             "Nessun addestramento e nessuna nuova simulazione. Scopo: decidere se "
             "condizionare un posterior sullo spettro (colonne `psd_*` del training) prima "
             "di spendere ore di training.", "",
             "## Decisione proposta", "", "**" + reading["decision"] + "**", "",
             "| Controllo | Esito |", "|---|---|",
             "| Riferimento supera il filtro degli autori (`manual_filter_logPSD`) | %s |" % (
                 "si" if reading["reference_passes_author_filter"] else "**no**"),
             "| Spettro a bassa frequenza (0.5-10 o 0.5-20 Hz) dentro il supporto | %s |" % (
                 "si" if reading["low_bands_in_support"] else "**no**"),
             "| Potenze di banda legate alla forma (PPC) | %s |" % (
                 result["shape"].get("verdict_bands")),
             "| Bande gia spiegate dalle 4 temporali (R2 >= %.1f) | %s |" % (
                 c["redundancy_r2_high"],
                 ", ".join(reading["bands_redundant_with_temporal"]) or "nessuna"), "",
             "Criteri esplorativi fissati prima di vedere i dati: supporto ok se tutti i "
             "percentili < %g (margine < %g); forma informativa se |Spearman| >= %g con "
             "n >= %d; ridondanza se R2 >= %g." % (
                 c["support_percentile_ok"], c["support_percentile_borderline"],
                 c["shape_abs_spearman_informative"], c["shape_min_n"],
                 c["redundancy_r2_high"]), "",
             "## Dati e controlli di coerenza", "",
             "- Righe del training accettate dal QC (staging del run): %d; trovate nel CSV: "
             "%d; righe con le 6 feature diverse dallo staging: %d." % (
                 meta["alignment"]["rows_requested"], meta["alignment"]["rows_found"],
                 meta["alignment"]["rows_feature_mismatch"]),
             "- Asse delle frequenze: %d valori, %s-%s Hz, passo %s Hz." % (
                 result["f_axis"]["n"], _f(result["f_axis"]["min"]),
                 _f(result["f_axis"]["max"]), _f(result["f_axis"]["step"])),
             "- Filtro degli autori sul training: %d tenute, %d scartate. Copia locale "
             "identica alla funzione ufficiale: %s." % (
                 result["filter"]["kept"], result["filter"]["dropped"],
                 (result["filter"]["copy_vs_official"] or {}).get("identical_to_official",
                                                                  "non verificata")),
             "- Opzioni di analisi: quelle salvate del riferimento/PPC, con la sola modifica "
             "`do_psd=True` (prima: %s). Parametri dello spettro: %s." % (
                 meta["options"]["do_psd_before"], meta["options"]["psd_settings"]),
             "- Le 6 feature di burst del riferimento ricalcolate coincidono con "
             "`target.json`: %s." % ("si" if meta["reference_burst_consistent_with_target"]
                                    else "**no**"), "",
             "## 1. Supporto dello spettro normalizzato", "",
             "Normalizzazione degli autori: log10, banda selezionata, media della riga "
             "sottratta. PCA a 10 componenti stimata sul solo train.", "",
             "| Banda | Varianza spiegata | Mahalanobis (perc.) | kNN (perc.) | Residuo fuori "
             "PC (perc.) | Esito |", "|---|---:|---:|---:|---:|---|"]
    for key, info in result["support"].items():
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            key, _f(info["explained_variance"]), _f(info["mahalanobis_percentile"], 4),
            _f(info["knn_percentile"], 4), _f(info["residual_percentile"], 4),
            info["verdict"]))
    nf = result["noise_floor"]
    lines += ["", "## 2. Rumore di fondo", "",
              "Dinamica (decadi) fra il massimo a 0.5-10 Hz e la mediana a 200-490 Hz: "
              "riferimento %s, al %s percentile del training (mediana training %s). Un "
              "valore molto basso indica un fondo di rumore piu alto del training (meno "
              "unita sommate)." % (_f(nf["reference"]), _f(nf["train"]["percentile"]),
                                    _f(nf["train"].get("q50"))), "",
              "## 3. Potenze relative di banda", "",
              "| Banda | Riferimento | Percentile nel training | R2 dalle 4 temporali |",
              "|---|---:|---:|---:|"]
    for name, info in result["bands"].items():
        lines.append("| %s | %s | %s | %s |" % (name.replace("rel_logpow_", ""),
                                                 _f(info["reference"]),
                                                 _f(info["train"]["percentile"]),
                                                 _f(info["r2_from_4_temporal"])))
    lines += ["", "## 4. Feature di burst (usate e candidate)", "",
              "| Feature | Riferimento | Percentile | Quota di zeri nel training | q5-q95 "
              "training | R2 dalle 4 temporali |", "|---|---:|---:|---:|---|---:|"]
    for name, info in result["burst_features"].items():
        t = info["train"]
        lines.append("| %s | %s | %s | %s | %s-%s | %s |" % (
            name, _f(info["reference"]), _f(t.get("percentile")),
            _f(t.get("fraction_zero")), _f(t.get("q05")), _f(t.get("q95")),
            _f(info["r2_from_4_temporal"])))
    shape = result["shape"]
    lines += ["", "## 5. Spettro e forma sulle simulazioni del PPC", "",
              "Simulazioni con spettro: %s; con metriche di forma confrontabili: %s." % (
                  shape.get("n_ppc_with_spectrum"), shape.get("n_ppc_with_shape", "n/d")),
              "- Potenze di banda: **%s**; correlazione piu forte: %s." % (
                  shape.get("verdict_bands"), _best(shape.get("best_bands"))),
              "- Feature di burst candidate (salita, correlazione fra burst, variabilita "
              "della durata): **%s**; correlazione piu forte: %s." % (
                  shape.get("verdict_extra"), _best(shape.get("best_extra")))]
    if result.get("ppc_missing"):
        lines += ["", "Simulazioni senza spettro (motivo): " + "; ".join(
            "%s: %s" % item for item in sorted(result["ppc_missing"].items()))]
    lines += ["", "## Figure", ""]
    for name, path in figures.items():
        lines.append("- %s: `%s`" % (name, Path(path).name if path and not
                                     str(path).startswith("ERRORE") else path))
    lines += ["", "## Limiti", "",
              "- Gli autori disattivano PSD e PCA nell'analisi degli organoidi "
              "(`organoid_utils.run_organoid_analysis`) senza motivazione scritta: questo "
              "controllo misura la confrontabilita, non la sostituisce con una loro conferma.",
              "- Le correlazioni con la forma usano le 120 simulazioni del PPC (due posterior "
              "diversi): sono indicative, non stime sul prior.",
              "- I criteri numerici sono esplorativi e servono solo a decidere il prossimo "
              "esperimento."]
    return "\n".join(lines) + "\n"


def _best(row):
    if not row:
        return "n/d"
    return "%s contro %s, Spearman %s (n=%d)" % (row.get("band"), row.get("metric"),
                                                  _f(row.get("spearman")), row.get("n", 0))
