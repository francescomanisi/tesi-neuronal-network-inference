#!/usr/bin/env python3
"""Valutazione congiunta tempi + forma dei due rami, con fallimenti ed esclusioni.

Solo statistiche descrittive gia previste dal protocollo:

- esiti di TUTTE le simulazioni del ramo (denominatore = piano, 60 per ramo);
- errore di screening per feature (scale congelate di `feature_contract`), solo
  per i candidati con le sei feature (`analyzed`);
- metriche di forma di `quality_core.compare`, solo per i candidati con confronto
  morfologico eseguito (`compared`), in valore assoluto tranne l'RMSE;
- elenco delle esclusioni con il motivo, per ramo.

Nessuna soglia di successo e nessuna sintesi in un numero unico: la lettura
"chi e piu vicino" e fatta metrica per metrica e accompagnata dagli n. I circuiti
dei due rami sono campioni diversi da posterior diversi: si confrontano
distribuzioni, non coppie di circuiti (solo i semi di simulazione sono accoppiati).
"""
import numpy as np

import feature_contract as fc
import figure_spec

ARMS = figure_spec.ARMS
OUTCOMES = ("analyzed", "insufficient_bursts", "early_stopped", "features_out_of_domain",
            "simulation_error", "altro")
SHAPE_KEYS = figure_spec.METRIC_KEYS
LABELS = {**{name: name.replace("burst_", "").replace("_mean", "").replace("_", " ")
             for name in fc.FEATURES_6}, **{
    "normalized_profile_rmse": "RMSE profilo",
    "late_area_fraction_difference": "area tardiva",
    "occupancy80_first_second_difference": "occup. >=80% 1 s",
    "time_above50_postpeak_s_difference": "tempo >50%",
    "width_50_s_difference": "larghezza 50%"}}


def _stats(values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                        dtype=float)
    if not len(values):
        return {"n": 0, "median": None, "q25": None, "q75": None}
    return {"n": int(len(values)), "median": float(np.median(values)),
            "q25": float(np.percentile(values, 25)), "q75": float(np.percentile(values, 75))}


def _analysis(record):
    return record["candidate"].get("analysis") or {}


def _comparison(record):
    comparison = (_analysis(record).get("quality") or {}).get("comparison") or {}
    return comparison if comparison.get("state") == "compared" else None


def exclusion_reason(record):
    """Perche il candidato non entra nelle metriche di forma (None se entra)."""
    state = record["state"]
    if state != "analyzed":
        return "stato " + state
    quality = _analysis(record).get("quality") or {}
    comparison = quality.get("comparison") or {}
    if comparison.get("state") == "compared":
        return None
    if quality.get("state") and quality.get("state") != "qc_comparable":
        return "QC morfologico " + str(quality.get("state"))
    return "confronto " + str(comparison.get("state") or "non eseguito")


def evaluate(enriched, plan):
    result = {"arms": {}, "labels": LABELS,
              "categories": {"feature_errors": list(fc.FEATURES_6),
                             "shape_abs": list(SHAPE_KEYS),
                             "outcomes": list(OUTCOMES)},
              "rules": {"denominator": "tutte le simulazioni del piano per ramo",
                        "feature_errors": "solo candidati analyzed (sei feature)",
                        "shape": "solo candidati con confronto morfologico eseguito",
                        "thresholds": "nessuna soglia di successo",
                        "pairing": "si confrontano distribuzioni: i circuiti dei due "
                                   "rami sono campioni diversi"}}
    for arm in ARMS:
        group = [record for record in enriched if record["arm"] == arm]
        planned = sum(1 for item in plan if item["arm"] == arm)
        outcomes = {}
        for record in group:
            key = record["state"] if record["state"] in OUTCOMES else "altro"
            outcomes[key] = outcomes.get(key, 0) + 1
        analyzed = [record for record in group if record["state"] == "analyzed"]
        errors = {name: _stats([(_analysis(r).get("screening_error_per_feature") or {})
                                .get(name) for r in analyzed])
                  for name in fc.FEATURES_6}
        compared = [record for record in group if _comparison(record)]
        shape = {}
        for key in SHAPE_KEYS:
            values = [_comparison(r).get(key) for r in compared]
            if key != "normalized_profile_rmse":
                values = [abs(v) if v is not None else None for v in values]
            shape[key] = _stats(values)
        signed = {key: _stats([_comparison(r).get(key) for r in compared])
                  for key in SHAPE_KEYS}
        exclusions = {}
        for record in group:
            reason = exclusion_reason(record)
            if reason:
                exclusions[reason] = exclusions.get(reason, 0) + 1
        per_candidate = []
        for record in analyzed:
            errs = _analysis(record).get("screening_error_per_feature") or {}
            temporal = [errs.get(n) for n in fc.FEATURES_4 if errs.get(n) is not None]
            morph = [errs.get(n) for n in fc.FEATURES_MORPH if errs.get(n) is not None]
            comparison = _comparison(record) or {}
            per_candidate.append({
                "task": record["task"], "circuit": record["circuit"],
                "replicate": record["replicate"],
                "temporal_error_mean": float(np.mean(temporal)) if temporal else None,
                "morph_error_mean": float(np.mean(morph)) if morph else None,
                "profile_rmse": comparison.get("normalized_profile_rmse"),
                "recovered": bool((record["candidate"].get("status") or {})
                                  .get("recovery"))})
        circuits = {}
        for record in group:
            circuits.setdefault(record["circuit"], []).append(record["state"])
        result["arms"][arm] = {
            "planned": planned, "observed_records": len(group), "outcomes": outcomes,
            "analyzed": len(analyzed), "compared": len(compared),
            "feature_errors": errors, "shape_abs": shape, "shape_signed": signed,
            "temporal_error_mean": _stats([c["temporal_error_mean"] for c in per_candidate]),
            "morph_error_mean": _stats([c["morph_error_mean"] for c in per_candidate]),
            "exclusions": exclusions, "per_candidate": per_candidate,
            "circuits_with_all_seeds_analyzed": sum(
                1 for states in circuits.values() if states.count("analyzed") == len(states)),
            "circuits_with_no_seed_analyzed": sum(
                1 for states in circuits.values() if "analyzed" not in states),
            "circuits": len(circuits)}
    result["closer_by_metric"] = _closer(result)
    return result


def _closer(result):
    """Per metrica: quale ramo ha la mediana piu bassa (descrittivo, con n)."""
    rows = []
    for block, keys in (("feature_errors", fc.FEATURES_6), ("shape_abs", SHAPE_KEYS)):
        for key in keys:
            a = result["arms"][ARMS[0]][block][key]
            b = result["arms"][ARMS[1]][block][key]
            if a["median"] is None or b["median"] is None:
                closer = "non confrontabile"
            elif np.isclose(a["median"], b["median"], rtol=0.05, atol=1e-9):
                closer = "simile (differenza delle mediane < 5%)"
            else:
                closer = ARMS[0] if a["median"] < b["median"] else ARMS[1]
            rows.append({"block": block, "metric": key, "label": LABELS.get(key, key),
                         "group": ("temporale" if key in fc.FEATURES_4 else
                                   "morfologica" if key in fc.FEATURES_MORPH else "forma"),
                         ARMS[0]: a, ARMS[1]: b, "closer_median": closer})
    return rows


def _f(value, digits=3):
    return "n/d" if value is None else "%.*g" % (digits, value)


def markdown(evaluation):
    """Sezione del rapporto: tabelle e lettura prudente, senza soglie."""
    out = ["## Valutazione congiunta tempi + forma", "",
           "Statistiche descrittive; nessuna soglia di successo. I circuiti dei due "
           "rami sono campioni diversi: si confrontano distribuzioni.", "",
           "### Esiti sul denominatore completo", "",
           "| Esito | " + " | ".join(figure_spec.ARM_LABELS[a] for a in ARMS) + " |",
           "|---|" + "---:|" * len(ARMS)]
    for outcome in OUTCOMES:
        values = [evaluation["arms"][a]["outcomes"].get(outcome, 0) for a in ARMS]
        if any(values):
            out.append("| %s | %s |" % (outcome, " | ".join(str(v) for v in values)))
    out.append("| **totale (piano)** | %s |" % " | ".join(
        str(evaluation["arms"][a]["planned"]) for a in ARMS))
    out.append("| con sei feature (analyzed) | %s |" % " | ".join(
        str(evaluation["arms"][a]["analyzed"]) for a in ARMS))
    out.append("| con confronto di forma | %s |" % " | ".join(
        str(evaluation["arms"][a]["compared"]) for a in ARMS))
    out += ["", "### Metrica per metrica (mediana [q25-q75], n)", "",
            "| Gruppo | Metrica | " + " | ".join(figure_spec.ARM_LABELS[a] for a in ARMS) +
            " | Mediana piu bassa |", "|---|---|" + "---|" * len(ARMS) + "---|"]
    for row in evaluation["closer_by_metric"]:
        cells = ["%s [%s-%s], n=%d" % (_f(row[a]["median"]), _f(row[a]["q25"]),
                                       _f(row[a]["q75"]), row[a]["n"]) for a in ARMS]
        closer = figure_spec.ARM_LABELS.get(row["closer_median"], row["closer_median"])
        out.append("| %s | %s | %s | %s |" % (row["group"], row["label"],
                                              " | ".join(cells), closer))
    out += ["", "Errori di feature: errore di screening (scale congelate del contratto). "
            "Forma: |simulazione - riferimento|, RMSE per il profilo.", "",
            "### Esclusioni dalle metriche di forma, per motivo", ""]
    for arm in ARMS:
        items = evaluation["arms"][arm]["exclusions"]
        out.append("- **%s**: %s" % (figure_spec.ARM_LABELS[arm], ", ".join(
            "%s (%d)" % item for item in sorted(items.items())) or "nessuna"))
    out += ["", "### Coerenza fra semi", ""]
    for arm in ARMS:
        info = evaluation["arms"][arm]
        out.append("- **%s**: %d/%d circuiti con tutti i semi analizzati, %d senza "
                   "alcun seme analizzato." % (figure_spec.ARM_LABELS[arm],
                                               info["circuits_with_all_seeds_analyzed"],
                                               info["circuits"],
                                               info["circuits_with_no_seed_analyzed"]))
    temporal = [r for r in evaluation["closer_by_metric"] if r["group"] == "temporale"]
    morph = [r for r in evaluation["closer_by_metric"] if r["group"] == "morfologica"]
    shape = [r for r in evaluation["closer_by_metric"] if r["group"] == "forma"]

    def count(rows, arm):
        return sum(1 for r in rows if r["closer_median"] == arm)

    nsf, ctl = ARMS[1], ARMS[0]
    out += ["", "### Lettura", "",
            "- Feature temporali: NSF6 ha la mediana d'errore piu bassa in %d/4, il "
            "controllo in %d/4." % (count(temporal, nsf), count(temporal, ctl)),
            "- Feature morfologiche: NSF6 piu bassa in %d/2, controllo in %d/2." % (
                count(morph, nsf), count(morph, ctl)),
            "- Metriche di forma del profilo: NSF6 piu bassa in %d/5, controllo in "
            "%d/5." % (count(shape, nsf), count(shape, ctl)),
            "- Un vantaggio su una metrica non compensa un peggioramento su un'altra: "
            "**il risultato va letto come misto se le direzioni non concordano**, e "
            "nessuna conclusione di miglioramento morfologico generale e tratta da "
            "questa tabella.",
            "- Le metriche di forma sono calcolate solo sui candidati confrontabili: "
            "i due rami hanno n diversi, e i candidati senza burst sufficienti restano "
            "fallimenti del ramo, non dati mancanti a caso."]
    return "\n".join(out) + "\n"
