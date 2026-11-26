#!/usr/bin/env python3
"""Coorte pilota: prefisso deterministico di 1.024 righe della piscina QC NSF.

Regole congelate dal piano:

* la piscina e lo staging QC del run NSF esistente (`staged/*.npz`), letto con
  `load_staged` (stessa funzione usata dal pacchetto di fattibilita);
* l'ordine e la permutazione con seme `SELECTION_SEED = 20261015`, mai un
  ordinamento per feature, densita o valore di risultato;
* le prime 320 righe sono le posizioni 0..319 della PERMUTAZIONE (prima
  dell'ordinamento per `row_id`) e devono coincidere con `B_selection.json` del run
  originale: stesse posizioni, stessi `row_id`, stessi `batch_seed`/`random_seed` e
  stesse feature di screening. NON e "i 320 row_id piu piccoli fra i 1.024": il
  prefisso e definito sulla sequenza della permutazione, e l'ordinamento per
  `row_id` e solo la forma di presentazione;
* solo le righe di quelle 320 possono riusare il raw originale, e solo dopo il
  controllo di identita sui parametri; le altre 704 vanno simulate;
* uno stesso circuito (theta identico) non cambia mai split, e un theta condiviso
  da piu righe non puo attraversare due split diversi.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc

SELECTION_SEED = 20261015
N_COHORT = 1024
N_REUSE = 320
SPLITS = ("train", "validation", "test")
SELECTION_FILE = "B_selection.json"
SIMULATION_DIR = "B_simulazioni"
# Nomi di cartella che non possono contenere il run B da riusare: la cartella dei
# run di questo pilota e i suoi sottoprodotti.
EXCLUDED_RUN_DIRS = ("pilota_v42_posterior",)


class CohortError(ValueError):
    pass


def load_staged(run):
    """Staging QC del run NSF: theta, feature, row_id, semi e split per riga."""
    run = Path(run)
    parts = {key: [] for key in ("theta", "features", "row_id", "batch_seed",
                                 "random_seed", "split")}
    groups = []
    for name in SPLITS:
        path = run / "staged" / (name + ".npz")
        if not path.is_file():
            raise CohortError("Split di staging assente: " + str(path))
        with np.load(path) as archive:
            n = len(archive["row_id"])
            for key in ("theta", "features", "row_id", "batch_seed", "random_seed"):
                parts[key].append(np.asarray(archive[key]))
            if "group_id" in archive.files:
                groups.append(np.asarray(archive["group_id"]))
            parts["split"].append(np.full(n, name))
    staged = {key: (np.vstack(value) if key in ("theta", "features")
                    else np.concatenate(value))
              for key, value in parts.items()}
    staged["group_id"] = (np.concatenate(groups) if groups
                          else np.asarray([int.from_bytes(fc.group_key(row)[:8], "big")
                                           for row in staged["theta"]], dtype=np.uint64))
    if staged["theta"].shape[1] != fc.THETA_DIM:
        raise CohortError("Dimensione di theta diversa dal contratto congelato")
    if not np.isfinite(staged["theta"]).all():
        raise CohortError("theta dello staging contiene valori non finiti")
    return staged


def permutation_order(n_rows, seed=SELECTION_SEED):
    """Permutazione deterministica della piscina: stesso seme, stesso prefisso."""
    return np.random.default_rng(int(seed)).permutation(int(n_rows))


def choose_rows(staged, n, seed=SELECTION_SEED):
    """Prefisso di `n` righe della permutazione, presentato ordinato per row_id."""
    row_id = np.asarray(staged["row_id"])
    order = permutation_order(len(row_id), seed)[:int(n)]
    if len(order) < int(n):
        raise CohortError("Piscina piu piccola del prefisso richiesto")
    chosen = []
    for position, index in enumerate(order):
        chosen.append({
            "task": "riga_%07d" % int(row_id[index]),
            "row_id": int(row_id[index]),
            "permutation_position": int(position),
            "split": str(staged["split"][index]),
            "theta": [float(value) for value in staged["theta"][index]],
            "batch_seed": float(staged["batch_seed"][index]),
            "random_seed": float(staged["random_seed"][index]),
            "group_id": int(staged["group_id"][index]),
            "features_csv": dict(zip(fc.FEATURES_6, map(float, staged["features"][index]))),
        })
    chosen.sort(key=lambda entry: entry["row_id"])
    return chosen


def identity(entry, with_theta=True):
    """Sottoinsieme confrontabile con `B_selection.json` (senza theta)."""
    keys = ("task", "row_id", "split", "batch_seed", "random_seed", "features_csv")
    out = {key: entry[key] for key in keys}
    if with_theta:
        out["theta"] = entry["theta"]
    return out


def _feature_differences(left, right, tolerance=1e-9):
    keys = sorted(set(left) | set(right))
    differences = []
    for key in keys:
        a, b = left.get(key), right.get(key)
        if a is None or b is None or not np.isclose(float(a), float(b), rtol=1e-9,
                                                   atol=tolerance):
            differences.append({"feature": key, "selection": a, "staged": b})
    return differences


def verify_prefix_against_b_selection(chosen, selection_payload, n_reuse=N_REUSE,
                                      tolerance=1e-9):
    """Le prime `n_reuse` posizioni della permutazione sono il run B originale.

    Il prefisso e definito sulla SEQUENZA della permutazione: le righe con
    `permutation_position` 0..n_reuse-1. La stessa verifica viene fatta anche
    sull'interpretazione errata piu insidiosa ("i 320 row_id piu piccoli dei
    1.024") perche quel numero venga registrato e non confuso con il prefisso.
    """
    recorded = list(selection_payload.get("chosen") or [])
    if len(recorded) != int(n_reuse):
        raise CohortError("B_selection.json con " + str(len(recorded)) +
                          " righe invece di " + str(int(n_reuse)))
    recorded_seed = selection_payload.get("seed")
    if recorded_seed is not None and int(recorded_seed) != int(SELECTION_SEED):
        raise CohortError(
            "B_selection.json e stato prodotto con il seme " + str(recorded_seed) +
            " invece di " + str(SELECTION_SEED) + ": il prefisso non e quello congelato")
    if len(chosen) < int(n_reuse):
        raise CohortError("Prefisso della coorte piu corto delle righe da riusare")
    prefix = [entry for entry in chosen
              if entry.get("permutation_position") is not None
              and int(entry["permutation_position"]) < int(n_reuse)]
    positions = sorted(int(entry["permutation_position"]) for entry in prefix)
    if positions != list(range(int(n_reuse))):
        raise CohortError("Posizioni della permutazione non contigue: " +
                          str(positions[:5]) + " ...")
    prefix.sort(key=lambda entry: entry["row_id"])
    sorted_alternative = sorted(chosen, key=lambda entry: entry["row_id"])[:int(n_reuse)]
    alternative_ids = [entry["row_id"] for entry in sorted_alternative]
    prefix_ids = [entry["row_id"] for entry in prefix]
    alternative_difference = len(set(alternative_ids) - set(prefix_ids))
    mismatches = []
    for position, (mine, theirs) in enumerate(zip(prefix, recorded)):
        if int(mine["row_id"]) != int(theirs["row_id"]):
            mismatches.append({"position": position, "field": "row_id",
                               "selection": theirs["row_id"],
                               "staged": mine["row_id"]})
            continue
        if str(mine["split"]) != str(theirs["split"]):
            mismatches.append({"position": position, "field": "split",
                               "selection": theirs["split"], "staged": mine["split"]})
        for field in ("batch_seed", "random_seed"):
            a, b = theirs.get(field), mine.get(field)
            if a is None or b is None or not np.isclose(float(a), float(b), rtol=0,
                                                       atol=tolerance):
                mismatches.append({"position": position, "field": field,
                                   "selection": a, "staged": b})
        mismatches.extend({"position": position, **item} for item in
                          _feature_differences(theirs.get("features_csv") or {},
                                               mine["features_csv"], tolerance))
    if mismatches:
        raise CohortError(
            "Le prime " + str(int(n_reuse)) + " posizioni della permutazione non "
            "coincidono con il run B originale: " + json.dumps(mismatches[:10]) +
            (" (e altre " + str(len(mismatches) - 10) + ")" if len(mismatches) > 10 else ""))
    return {"verified_rows": int(n_reuse),
            "seed": int(selection_payload.get("seed", SELECTION_SEED)),
            "accepted_rows_in_pool": selection_payload.get("accepted_rows"),
            "prefix_definition": ("posizioni 0.." + str(int(n_reuse) - 1) +
                                  " della permutazione, prima dell'ordinamento per "
                                  "row_id"),
            "prefix_permutation_positions": [int(value) for value in positions],
            "alternative_interpretation": {
                "definition": ("i " + str(int(n_reuse)) + " row_id piu piccoli della "
                               "coorte di 1.024"),
                "rows_differing_from_prefix": int(alternative_difference),
                "is_the_same_set": bool(alternative_difference == 0),
                "note": ("questa interpretazione NON e quella usata: se coincidesse "
                         "con il prefisso lo direbbe, altrimenti il numero di righe "
                         "diverse e registrato qui")},
            "nested_in_cohort_permutation": True}


def find_b_run(base, explicit=None, n_reuse=N_REUSE):
    """Trova il run B esatto per censimento di `B_selection.json`, mai per data.

    Un candidato e valido solo se contiene `B_selection.json` con esattamente
    `n_reuse` righe e, per ogni riga, la cartella `B_simulazioni/<task>` con
    `params_input.pickle`. Se i candidati validi sono piu di uno il run si ferma:
    scegliere il piu recente sarebbe una selezione non dichiarata.
    """
    if explicit:
        candidate = Path(explicit)
        if not (candidate / SELECTION_FILE).is_file():
            raise CohortError("Run B indicato senza B_selection.json: " + str(candidate))
        return candidate, describe_candidate(candidate, n_reuse)
    base = Path(base)
    if not base.is_dir():
        raise CohortError("Base assente per la ricerca del run B: " + str(base))
    candidates = sorted({path.parent for path in base.glob("**/" + SELECTION_FILE)
                         if not (set(path.parts) & set(EXCLUDED_RUN_DIRS))})
    valid, problems = [], []
    for candidate in candidates:
        try:
            describe_candidate(candidate, n_reuse)
            valid.append(candidate)
        except CohortError as exc:
            problems.append({"run": str(candidate), "reason": str(exc)})
    if not valid:
        raise CohortError("Nessun run B valido con " + SELECTION_FILE + " completo. " +
                          json.dumps(problems[:5]))
    if len(valid) > 1:
        raise CohortError("Piu run B compatibili: " + json.dumps([str(p) for p in valid]) +
                          ". Indicare il run con --b-run: la scelta non e automatica.")
    return valid[0], describe_candidate(valid[0], n_reuse)


def describe_candidate(run, n_reuse=N_REUSE):
    """Censimento di un candidato run B: righe, task e raw disponibili."""
    run = Path(run)
    payload = json.loads((run / SELECTION_FILE).read_text(encoding="utf-8"))
    recorded = list(payload.get("chosen") or [])
    if len(recorded) != int(n_reuse):
        raise CohortError("B_selection.json con " + str(len(recorded)) +
                          " righe invece di " + str(int(n_reuse)))
    tasks, missing_params = [], []
    for entry in recorded:
        task = str(entry.get("task"))
        tasks.append(task)
        if not (run / SIMULATION_DIR / task / "params_input.pickle").is_file():
            missing_params.append(task)
    if len(set(tasks)) != len(tasks):
        raise CohortError("Task duplicati in B_selection.json")
    if missing_params:
        raise CohortError("params_input.pickle assente per " + str(len(missing_params)) +
                          " task (es. " + ", ".join(missing_params[:3]) + ")")
    selection_sha = hashlib.sha256((run / SELECTION_FILE).read_bytes()).hexdigest()
    return {"run": str(run.resolve()), "rows": len(recorded),
            "selection_sha256": selection_sha, "seed": payload.get("seed"),
            "accepted_rows_in_pool": payload.get("accepted_rows"),
            "simulations_dir": str((run / SIMULATION_DIR).resolve())}


def raw_path(b_run, task):
    return Path(b_run) / SIMULATION_DIR / task / "simulation_raw.pickle"


def params_path(b_run, task):
    return Path(b_run) / SIMULATION_DIR / task / "params_input.pickle"


def census(chosen, staged):
    """Censimento della coorte: split, gruppi, duplicati che attraversano split."""
    row_id = np.asarray(staged["row_id"])
    index = {int(value): position for position, value in enumerate(row_id)}
    missing = [entry["row_id"] for entry in chosen if entry["row_id"] not in index]
    if missing:
        raise CohortError("Righe della coorte assenti dallo staging: " + str(missing[:5]))
    by_split, by_group = {}, {}
    for entry in chosen:
        by_split[entry["split"]] = by_split.get(entry["split"], 0) + 1
        by_group.setdefault(entry["group_id"], set()).add(entry["split"])
    crossing = sorted(str(key) for key, splits in by_group.items() if len(splits) > 1)
    if crossing:
        raise CohortError("Gruppi di theta presenti in piu split: " + str(crossing[:5]))
    keys = [fc.group_key(np.asarray(entry["theta"], dtype=np.float64)) for entry in chosen]
    duplicate_groups = len(keys) - len(set(keys))
    return {
        "rows": len(chosen), "split_counts": by_split, "groups": len(by_group),
        "theta_duplicates_within_cohort": int(duplicate_groups),
        "group_split_overlap": 0,
        "pool_rows": int(len(row_id)),
        "selection_seed": SELECTION_SEED,
        "prefix_rule": ("permutazione con seme fisso della piscina QC NSF, prefisso "
                        "deterministico, nessun ordinamento per valore di risultato"),
    }


def write_selection(path, chosen, staged, reuse, extra=None):
    payload = {
        "census": census(chosen, staged),
        "n_cohort": len(chosen), "n_reuse": int(reuse),
        "seed": SELECTION_SEED,
        "reuse_rule": ("solo le righe alle posizioni 0.." + str(int(reuse) - 1) +
                       " della permutazione possono riusare il raw originale, dopo il "
                       "controllo di identita dei parametri"),
        "chosen": [{**identity(entry, with_theta=False),
                    "permutation_position": entry["permutation_position"]}
                   for entry in chosen],
        "band_runs": None if extra is None else extra,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_tmp = path.with_name(path.name + ".tmp")
    payload_tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                      allow_nan=False) + "\n", encoding="utf-8")
    import os
    os.replace(payload_tmp, path)
    return payload
