#!/usr/bin/env python3
"""Piano dei semi: 10 coppie NUOVE deterministiche + 1 replay per configurazione.

Regole congelate in `multiseed_protocol.SEED_DESIGN`:

- le 10 coppie di semi sono la STESSA lista per tutte e 3 le configurazioni
  (disegno appaiato);
- una coppia nuova non coincide con una coppia originale delle configurazioni
  scelte, ne' con un'altra coppia nuova, ne' con un ID gia' usato;
- il replay usa `random_seed`/`batch_seed` ESATTAMENTE originali del piano.

Il piano e' deterministico: dato `generator_seed` e l'insieme dei vincoli, il
risultato non dipende dall'ordine di esecuzione. Il piano risolto viene scritto
PRIMA di qualsiasi simulazione (`seed_pairs.json` + `plan.json`).
"""
import hashlib
import json

import numpy as np

import multiseed_protocol as mp


class SeedPlanError(ValueError):
    """Vincoli di semi non rispettati o piano incoerente."""


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def original_pairs(configs):
    """Coppie (random_seed, batch_seed) originali delle configurazioni scelte."""
    return {(int(config["random_seed"]),
             (int(config["batch_seed"]) if config["batch_seed"] is not None else None))
            for config in configs}


def choose_seed_pairs(generator_seed=None, n_pairs=None, forbidden_pairs=None,
                      forbidden_ids=None, bounds=None):
    """Coppie di semi nuove, deterministiche, senza collisioni."""
    design = mp.SEED_DESIGN
    generator_seed = int(design["generator_seed"] if generator_seed is None
                         else generator_seed)
    n_pairs = int(design["n_new_pairs"] if n_pairs is None else n_pairs)
    bounds = bounds or design["range"]
    low, high = int(bounds[0]), int(bounds[1])
    if not (0 < low < high):
        raise SeedPlanError("intervallo dei semi non valido: %r" % (bounds,))
    forbidden_pairs = set(forbidden_pairs or set())
    forbidden_ids = set(forbidden_ids or set())
    rng = np.random.default_rng(generator_seed)
    pairs = []
    seen = set()
    guard = 0
    while len(pairs) < n_pairs:
        guard += 1
        if guard > 100000:
            raise SeedPlanError("impossibile trovare %d coppie senza collisioni"
                                % n_pairs)
        random_seed = int(rng.integers(low, high + 1))
        batch_seed = int(rng.integers(low, high + 1))
        pair = (random_seed, batch_seed)
        if pair in forbidden_pairs or pair in seen:
            continue
        seen.add(pair)
        pairs.append({"index": len(pairs) + 1,
                      "random_seed": random_seed, "batch_seed": batch_seed})
    return pairs


def build_tasks(configs, pairs):
    """Costruisce i 33 task (10 nuovi + 1 replay per configurazione)."""
    tasks = []
    for config in configs:
        cid = config["task"]
        for pair in pairs:
            tasks.append(_task(config, pair["index"], pair, "new"))
        tasks.append(_task(config, None, {"random_seed": config["random_seed"],
                                          "batch_seed": config["batch_seed"]},
                           "replay"))
    identifiers = [item["task"] for item in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise SeedPlanError("task duplicati nel piano dei semi")
    return tasks


def _task(config, index, pair, label):
    cid = config["task"]
    suffix = ("replay" if label == "replay" else "new%02d" % int(index))
    return {
        "task": cid + "__" + suffix,
        "config_task": cid,
        "role": config["role"],
        "label": label,
        "seed_index": index,
        "group": config["group"],
        "stratum": config["stratum"],
        "row_id": config["row_id"],
        "sigma": config["sigma"],
        "center_rank": config["center_rank"],
        "center_row_id": config["center_row_id"],
        "split_group_key": config["split_group_key"],
        "circuit": config["circuit"],
        "replicate": config["replicate"],
        "theta": list(config["theta"]),
        "theta_sha256": config["theta_sha256"],
        "random_seed": int(pair["random_seed"]),
        "batch_seed": (int(pair["batch_seed"]) if pair["batch_seed"] is not None
                       else None),
        "features_csv": config.get("features_csv"),
        "clipped_fraction": config.get("clipped_fraction"),
        "n_clipped": config.get("n_clipped"),
        "proposal": config.get("proposal"),
        "replay_of": ({"random_seed": config["random_seed"],
                       "batch_seed": config["batch_seed"]}
                      if label == "replay" else None),
    }


def validate_tasks(tasks, configs, pairs):
    """Verifica conteggi, etichette, replay esatto e assenza di collisioni."""
    config_ids = [config["task"] for config in configs]
    counts = {"total": len(tasks), "new": 0, "replay": 0,
              "per_configuration": {}}
    expected = 33
    if len(tasks) != expected:
        raise SeedPlanError("task totali %d invece di %d" % (len(tasks), expected))
    original = {}
    for config in configs:
        original[config["task"]] = (int(config["random_seed"]),
                                    (int(config["batch_seed"])
                                     if config["batch_seed"] is not None else None))
    expected_pairs = {(int(pair["random_seed"]), int(pair["batch_seed"]))
                      for pair in pairs}
    new_pairs_by_config = {}
    problems = []
    for item in tasks:
        cid = item["config_task"]
        if cid not in config_ids:
            problems.append("configurazione sconosciuta: " + str(cid))
        bucket = counts["per_configuration"].setdefault(
            cid, {"new": 0, "replay": 0})
        if item["label"] == "new":
            counts["new"] += 1
            bucket["new"] += 1
            pair = (item["random_seed"], item["batch_seed"])
            seen_here = new_pairs_by_config.setdefault(cid, {})
            if pair in seen_here:
                problems.append("coppia nuova duplicata in %s: %r" % (cid, pair))
            seen_here[pair] = item["task"]
            if pair in original.values():
                problems.append("coppia nuova collide con un originale: %r" % (pair,))
        elif item["label"] == "replay":
            counts["replay"] += 1
            bucket["replay"] += 1
            if (item["random_seed"], item["batch_seed"]) != original.get(cid):
                problems.append("replay di %s non usa i semi originali" % cid)
        else:
            problems.append("etichetta non riconosciuta: " + str(item["label"]))
    for cid, bucket in counts["per_configuration"].items():
        if bucket["new"] != len(pairs) or bucket["replay"] != 1:
            problems.append("configurazione %s con %d nuovi / %d replay invece di "
                            "%d/1" % (cid, bucket["new"], bucket["replay"],
                                      len(pairs)))
        observed = set(new_pairs_by_config.get(cid, {}))
        if observed != expected_pairs:
            problems.append("configurazione %s non usa la STESSA lista di coppie "
                            "(disegno appaiato violato)" % cid)
    if problems:
        raise SeedPlanError("; ".join(problems))
    return counts


def plan_hash(pairs, tasks):
    return hashlib.sha256(canonical({"pairs": pairs, "tasks": tasks}).encode(
        "utf-8")).hexdigest()
