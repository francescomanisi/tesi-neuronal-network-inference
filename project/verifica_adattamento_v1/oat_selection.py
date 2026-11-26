#!/usr/bin/env python3
"""Selezione dei candidati OAT sul fronte di Pareto, con file IMMUTABILE.

Regole congelate in `locale_protocol.SELECTION`:

- il centro e' escluso dalla selezione;
- un candidato e' idoneo solo se TUTTE le 7 repliche della fase A pianificate
  sono `analyzed` con >= 3 epoche accettate e con i cinque componenti finiti
  (T = temporal_max, S = shape_distance, L = |late_area_fraction - rif|/0.1,
  G = |gap_median_over_peak - rif|/0.05, D = |duty_fraction - rif|/0.05);
- gli assi per configurazione sono la MEDIANA dei componenti sulle 7 repliche
  (nessuna esclusione favorevole: una replica mancante rende il candidato non
  idoneo);
- fronte non dominato sui 5 assi; rank per forma S, poi massimo, poi somma, poi
  ID (la forma e' l'obiettivo, tempi e fondo vincolano il fronte); fino a 3
  selezionati SOLO dal fronte (nessun riempimento dai dominati).

`selection.json` viene scritto una sola volta prima della validazione e contiene
hash del contenuto, frontiera, rank, idoneita' e motivi di esclusione per TUTTE
le configurazioni. Un resume ricalcola la selezione dai record di screening e
rifiuta qualunque divergenza: un file alterato non viene mai accettato.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import json_safe
import locale_protocol as lp

AXES = tuple(lp.SELECTION["axes"])
MAX_SELECTED = int(lp.SELECTION["max_selected"])
MIN_EPOCHS = int(lp.SELECTION["eligibility"]["min_accepted_epochs_per_run"])


class SelectionError(ValueError):
    """Selezione non riproducibile o file immutabile alterato."""


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def _finite(value):
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _median(values):
    finite = [float(value) for value in values if _finite(value)]
    if len(finite) != len(values) or not finite:
        return None
    return float(np.median(finite))


def config_axis_table(records, expected_runs=3):
    """Assi (mediana su tutte le repliche pianificate) e idoneita' per configurazione."""
    by_config = {}
    for record in records:
        by_config.setdefault(record["config_id"], []).append(record)
    table = []
    for config_id, rows in sorted(by_config.items()):
        rows = sorted(rows, key=lambda row: int(row.get("seed_index") or 0))
        reasons = []
        if len(rows) != expected_runs:
            reasons.append("repliche di screening %d invece di %d"
                           % (len(rows), expected_runs))
        per_seed = []
        for row in rows:
            components = row.get("components") or {}
            epochs = ((row.get("event") or {}).get(
                "n_epochs_with_recomputed_profile") or 0)
            row_reasons = []
            if row.get("state") != "analyzed":
                row_reasons.append("stato %s" % row.get("state"))
            if epochs < MIN_EPOCHS:
                row_reasons.append("epoche accettate %s < %d" % (epochs, MIN_EPOCHS))
            for axis in AXES:
                if not _finite(components.get(axis)):
                    row_reasons.append("componente %s non finito" % axis)
            per_seed.append({"task": row.get("task"),
                             "seed_index": row.get("seed_index"),
                             "state": row.get("state"), "accepted_epochs": epochs,
                             "components": {axis: components.get(axis)
                                            for axis in AXES},
                             "reasons": row_reasons})
            reasons.extend("%s: %s" % (row.get("task"), reason)
                           for reason in row_reasons)
        axes = {axis: _median([(row.get("components") or {}).get(axis)
                               for row in rows]) for axis in AXES}
        for axis in AXES:
            if axes[axis] is None and not any("componente %s" % axis in reason
                                              for reason in reasons):
                reasons.append("asse %s non calcolabile" % axis)
        table.append({
            "config_id": config_id,
            "kind": rows[0].get("kind"),
            "role": rows[0].get("role"),
            "dimension_index": rows[0].get("dimension_index"),
            "dimension_name": rows[0].get("dimension_name"),
            "direction": rows[0].get("direction"),
            "actual_delta": rows[0].get("actual_delta"),
            "clamped": rows[0].get("clamped"),
            "n_runs": len(rows), "axes": axes, "per_seed": per_seed,
            "eligible": not reasons, "ineligibility_reasons": reasons,
        })
    return table


def dominates(candidate, other, keys):
    """`candidate` domina `other`: <= su tutti gli assi e < su almeno uno."""
    better_or_equal = all(float(candidate[key]) <= float(other[key]) for key in keys)
    strictly_better = any(float(candidate[key]) < float(other[key]) for key in keys)
    return better_or_equal and strictly_better


def pareto_front(rows, keys=AXES):
    """Fronte non dominato deterministico; i pari merito restano sul fronte."""
    usable = [row for row in rows
              if all(_finite(row["axes"].get(key)) for key in keys)]
    front = []
    for candidate in usable:
        if any(dominates(other["axes"], candidate["axes"], keys) for other in usable
               if other is not candidate):
            continue
        front.append(candidate)
    front.sort(key=lambda row: (row["config_id"],))
    return front


def rank_key(row, keys=AXES):
    """Ordine sul fronte: forma S, poi massimo, poi somma degli assi, poi ID."""
    values = [float(row["axes"][key]) for key in keys]
    return (float(row["axes"]["S"]), max(values), sum(values), str(row["config_id"]))


def select(records, expected_runs=3, center_id="center_0018"):
    """Calcola tabella, fronte, rank e selezione (deterministici)."""
    table = config_axis_table(records, expected_runs=expected_runs)
    candidates = [row for row in table
                  if row["eligible"] and row["config_id"] != center_id]
    center = next((row for row in table if row["config_id"] == center_id), None)
    front = pareto_front(candidates)
    ranked = sorted(front, key=rank_key)
    selected = [row["config_id"] for row in ranked[:MAX_SELECTED]]
    payload = {
        "protocol": lp.PROTOCOL_NAME,
        "axes": list(AXES),
        "components": dict(lp.SELECTION["components"]),
        "scale_note": ("T e S sono le metriche congelate del Job 1; L, G e D sono "
                       "SCALE ESPLORATIVE di selezione dichiarate prima del run. Le "
                       "etichette vecchie (T<1, S<1) restano separate e non cambiano "
                       "significato."),
        "expected_screening_runs_per_config": expected_runs,
        "n_configs": len(table),
        "n_eligible_candidates": len(candidates),
        "n_eligible_configs_including_center": sum(1 for row in table
                                                  if row["eligible"]),
        "front": [row["config_id"] for row in front],
        "ranked_front": [{"config_id": row["config_id"], "axes": row["axes"],
                          "shape_axis": rank_key(row)[0], "max_axis": rank_key(row)[1],
                          "sum_axis": rank_key(row)[2]}
                         for row in ranked],
        "selected": selected,
        "selection_empty": not selected,
        "configs": table,
        "center": center,
        "note": ("selezione ESPLORATORIA: T/S restano descrittivi, L/G/D sono scale "
                 "dichiarate prima del run; nessuna soglia biologica nuova viene "
                 "introdotta e la validazione e' separata dallo screening."),
    }
    payload["sha256"] = hashlib.sha256(canonical(
        {key: value for key, value in payload.items() if key != "sha256"}
    ).encode("utf-8")).hexdigest()
    return payload


def selection_hash(payload):
    return hashlib.sha256(canonical(
        {key: value for key, value in payload.items() if key != "sha256"}
    ).encode("utf-8")).hexdigest()


def read_selection(path):
    """Legge `selection.json`.

    Ritorna `None` SOLO se il file non esiste. Un file presente ma illeggibile,
    non-JSON o non-dizionario fa fallire con `SelectionError`: una selezione
    congelata corrotta non viene mai trattata come "assente" e non viene mai
    sovrascritta.
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SelectionError(
            "selection.json presente ma illeggibile/corrotto (%s): il file "
            "congelato non viene mai sovrascritto" % type(exc).__name__)
    if not isinstance(payload, dict):
        raise SelectionError("selection.json presente ma non e' un oggetto JSON: "
                             "il file congelato non viene mai sovrascritto")
    return payload


def reconcile(existing, computed):
    """Confronta la selezione memorizzata con quella ricalcolata.

    Ritorna (state, problems). `state` e':
    - 'fresh' se non esiste;
    - 'match' se la selezione memorizzata e' identica a quella ricalcolata;
    - 'tampered' se il campo `sha256` del file non corrisponde al suo contenuto
      (file alterato a mano);
    - 'divergence' se il file e' coerente con se stesso ma i record di screening
      non lo riproducono piu' (es. una traccia e' andata persa dopo la selezione).
    """
    if existing is None:
        return "fresh", []
    if existing.get("sha256") != selection_hash(existing):
        return "tampered", ["il campo sha256 di selection.json non corrisponde al "
                            "suo contenuto: selezione alterata"]
    problems = []
    for key in ("selected", "front", "axes", "n_configs"):
        if existing.get(key) != computed.get(key):
            problems.append("selection.json diverso dalla selezione ricalcolata "
                            "per %s" % key)
    if existing.get("sha256") != computed.get("sha256"):
        problems.append("sha256 della selezione memorizzata diverso da quello "
                        "ricalcolato")
    if problems:
        return "divergence", problems
    return "match", []


def write_immutable(path, payload):
    """Scrive la selezione solo se assente; se presente deve essere identica."""
    path = Path(path)
    existing = read_selection(path)
    if existing is not None:
        if existing.get("sha256") != selection_hash(existing):
            raise SelectionError("selection.json alterato: il campo sha256 non "
                                 "corrisponde al suo contenuto")
        if existing.get("sha256") != payload.get("sha256"):
            raise SelectionError("selection.json gia' presente e diverso: "
                                 "la selezione congelata non viene riscritta")
        return path, "unchanged"
    json_safe.write_json(path, payload)
    return path, "written"
