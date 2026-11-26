#!/usr/bin/env python3
"""Compromessi forma/tempi con le definizioni del Job 1 mantenute ESATTE.

La distanza di forma e i flag del Job 1 non vengono ridefiniti:

- `shape_distance`: presa da `shape_ranking.csv` quando presente (valore ESATTO
  del Job 1) oppure ricalcolata con le scale congelate di
  `round_protocol.DISTANCE` (stessa formula, pesi uguali);
- `temporal_max`: massimo dei 4 errori di screening temporali del Job 1
  (`fc.FEATURES_4`), con la soglia congelata `round_protocol.JOINT`;
- i flag `temporal_compatible`, `shape_close`, `joint_compatible` usano la stessa
  regola preregistrata e restano SEPARATI.

Su questi due assi finiti si calcola un fronte di Pareto deterministico (i pari
merito restano sul fronte); la discrepanza di background rispetto al riferimento
e' un asse/colore separato, non una nuova soglia. L'unione dei rappresentanti
mostrati nelle figure e' dichiarata e limitata (cap 25).
"""
import csv
import json
from pathlib import Path

import numpy as np

import audit_contract as ac
import feature_contract as fc
import round_protocol as rp


class JointError(ValueError):
    """Dati incoerenti nell'analisi congiunta."""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _float_or_none(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _int_or_none(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def load_shape_ranking(path):
    """task -> riga di `shape_ranking.csv` del Job 1 (valore esatto)."""
    path = Path(path)
    if not path.is_file():
        return {}
    rows = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            task = row.get("task")
            if not task:
                continue
            rows[task] = {
                "task": task, "group": row.get("group"),
                "excluded": str(row.get("excluded")).strip().lower() == "true",
                "shape_distance": _float_or_none(row.get("shape_distance")),
                "rank": _int_or_none(row.get("rank")),
                "missing_features": [item for item in
                                     str(row.get("missing_features") or "").split("|")
                                     if item],
                "source": "shape_ranking.csv",
            }
    return rows


def distance_from_flat(flat, reference_flat):
    """Formula del Job 1 (`run_round.distance_table`), riusata per verifica."""
    scales = rp.DISTANCE["scales"]
    terms, missing = [], []
    for key, scale in scales.items():
        value = (flat or {}).get(key)
        reference = (reference_flat or {}).get(key)
        if value is None or reference is None or not np.isfinite(value) \
                or not np.isfinite(reference):
            missing.append(key)
            continue
        terms.append(abs(float(value) - float(reference)) / float(scale))
    if missing:
        return None, missing
    return (float(np.mean(terms)) if terms else None), []


def temporal_max(screening_error):
    """Massimo dei 4 errori di screening temporali (regola Job 1), o None."""
    if not screening_error:
        return None, True
    values = [screening_error.get(name) for name in fc.FEATURES_4]
    finite = [float(value) for value in values
              if value is not None and np.isfinite(value)]
    if len(finite) != len(fc.FEATURES_4):
        return None, True
    return float(max(finite)), False


def flags(shape_distance, temporal_max_value):
    """Flag preregistrati del Job 1; None se un asse manca (escluso)."""
    if shape_distance is None or temporal_max_value is None:
        return {"temporal_compatible": None, "shape_close": None,
                "joint_compatible": None, "evaluable": False}
    temporal = temporal_max_value < rp.JOINT["temporal_threshold"]
    shape = shape_distance < rp.JOINT["shape_distance_threshold"]
    return {"temporal_compatible": bool(temporal), "shape_close": bool(shape),
            "joint_compatible": bool(temporal and shape), "evaluable": True}


def pareto_frontier(points, x_key="shape_distance", y_key="temporal_max"):
    """Fronte di Pareto deterministico; i pari merito restano (nessuno scartato)."""
    usable = [point for point in points
              if point.get(x_key) is not None and point.get(y_key) is not None]
    frontier = []
    for candidate in usable:
        x, y = float(candidate[x_key]), float(candidate[y_key])
        dominated = False
        for other in usable:
            if other is candidate:
                continue
            ox, oy = float(other[x_key]), float(other[y_key])
            if ox <= x and oy <= y and (ox < x or oy < y):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    frontier.sort(key=lambda item: (float(item[x_key]), float(item[y_key]),
                                    str(item.get("task"))))
    return frontier


def pareto_representatives(frontier, limit=None):
    """Fino a `limit` rappresentanti deterministici distribuiti sul fronte."""
    limit = int(limit or ac.JOINT["representatives"]["pareto"])
    size = len(frontier)
    if size <= limit:
        return list(frontier)
    indices = [int(round(index * (size - 1) / float(limit - 1)))
               for index in range(limit)]
    seen, chosen = set(), []
    for index in indices:
        if index in seen:
            continue
        seen.add(index)
        chosen.append(frontier[index])
    return chosen


def old_top_tasks(shape_rows, limit=None):
    """I migliori per distanza di forma del Job 1 (rank, poi task)."""
    limit = int(limit or ac.JOINT["representatives"]["old_top"])
    usable = [row for row in shape_rows.values()
              if row.get("shape_distance") is not None]
    usable.sort(key=lambda row: (float(row["shape_distance"]), str(row["task"])))
    return [row["task"] for row in usable[:limit]]


def best_perturbation(records):
    """Task con la distanza di forma minore fra le perturbazioni."""
    usable = [record for record in records
              if str(record.get("group_label") or "").startswith("perturbazione")
              and record.get("shape_distance") is not None]
    if not usable:
        return None
    usable.sort(key=lambda record: (float(record["shape_distance"]),
                                    str(record["task"])))
    return usable[0]["task"]


def temporal_compatible_tasks(records):
    """Task temporalmente compatibili (regola congelata), ordine deterministico."""
    usable = [record for record in records
              if (record.get("flags") or {}).get("temporal_compatible")]
    usable.sort(key=lambda record: (float(record.get("shape_distance") or 0.0),
                                    str(record.get("task"))))
    return [record["task"] for record in usable]


def representative_union(records, shape_rows, prior_summary=None):
    """Unione dichiarata dei rappresentanti (dedupe per task, cap 25)."""
    config = ac.JOINT["representatives"]
    frontier = pareto_frontier(records)
    chosen = []
    available = {record.get("task") for record in records}

    def add(task, reason):
        if task is None or task not in available:
            return
        for item in chosen:
            if item["task"] == task:
                if reason not in item["reasons"]:
                    item["reasons"].append(reason)
                return
        chosen.append({"task": task, "reasons": [reason]})

    for task in old_top_tasks(shape_rows, config["old_top"]):
        add(task, "top_job1_forma")
    add(best_perturbation(records), "migliore_perturbazione")
    prior_temporal = ((prior_summary or {}).get("joint_check") or {}).get(
        "tasks_temporally_compatible")
    temporal = list(prior_temporal) if prior_temporal else temporal_compatible_tasks(records)
    for task in temporal[:config["temporally_compatible"]]:
        add(task, "compatibile_temporale")
    for point in pareto_representatives(frontier, config["pareto"]):
        add(point["task"], "rappresentante_pareto")
    return chosen[:config["cap"]]


def evaluate(records, shape_rows, prior_summary=None, background_discrepancies=None):
    """Riassunto congiunto: denominatori, flag, fronte e rappresentanti."""
    background_discrepancies = background_discrepancies or {}
    excluded_reasons = {}
    evaluable = 0
    counts = {"temporal_compatible": 0, "shape_close": 0, "joint_compatible": 0}
    rows = []
    for record in records:
        shape_distance = record.get("shape_distance")
        temporal_value = record.get("temporal_max")
        flag = flags(shape_distance, temporal_value)
        record["flags"] = flag
        if not flag["evaluable"]:
            reason = ("distanza di forma mancante"
                      if shape_distance is None else "errore temporale mancante")
            excluded_reasons[reason] = excluded_reasons.get(reason, 0) + 1
        else:
            evaluable += 1
            for key in counts:
                counts[key] += int(bool(flag[key]))
        rows.append({
            "task": record["task"], "group_label": record.get("group_label"),
            "stratum": record.get("stratum"), "state": record.get("state"),
            "shape_distance": shape_distance, "shape_rank": record.get("shape_rank"),
            "shape_source": record.get("shape_source"),
            "temporal_max": temporal_value,
            "temporal_per_feature": record.get("temporal_per_feature"),
            "temporal_compatible": flag["temporal_compatible"],
            "shape_close": flag["shape_close"],
            "joint_compatible": flag["joint_compatible"],
            "background_discrepancy": background_discrepancies.get(record["task"]),
        })
    rows.sort(key=lambda row: (row["shape_distance"] is None,
                               row["shape_distance"] if row["shape_distance"]
                               is not None else float("inf"), str(row["task"])))
    position = 0
    for row in rows:
        if row["shape_distance"] is not None:
            position += 1
            row["rank"] = position
    frontier = pareto_frontier(rows)
    union = representative_union(records, shape_rows, prior_summary)
    return {
        "thresholds": dict(rp.JOINT),
        "denominators": {
            "n_total": len(records), "n_evaluable": evaluable,
            "n_excluded": len(records) - evaluable,
            "excluded_reasons": excluded_reasons,
            "note": ("i task con un asse mancante restano nel denominatore delle "
                     "esclusioni: nessuna esclusione silenziosa"),
        },
        "counts": counts,
        "frontier": [{"task": point["task"],
                      "shape_distance": point["shape_distance"],
                      "temporal_max": point["temporal_max"],
                      "group_label": point.get("group_label")} for point in frontier],
        "n_frontier": len(frontier),
        "representatives": union,
        "rows": rows,
        "note": ac.JOINT["caveat"],
    }


def write_rows_csv(path, rows):
    """CSV con tutti gli assi, i flag e la discrepanza di background."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["rank", "task", "group_label", "stratum", "state", "shape_distance",
               "shape_rank", "shape_source", "temporal_max", "temporal_compatible",
               "shape_close", "joint_compatible", "background_discrepancy"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            discrepancy = row.get("background_discrepancy") or {}
            output["background_discrepancy"] = discrepancy.get("max_abs_difference")
            writer.writerow(output)
    return path
