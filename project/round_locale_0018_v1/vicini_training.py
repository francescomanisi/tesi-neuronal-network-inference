#!/usr/bin/env python3
"""Selezione delle simulazioni di training piu vicine al riferimento sulla forma.

Solo le righe accettate dal QC (staging del run, stesso sottoinsieme del training
di NSF6) e con almeno un sottopicco (`burst_numsubpeaks_mean > 0`, il 1.7% circa):
le altre non possono avere la morfologia del riferimento (1.86 sottopicchi).

Due gruppi, deterministici (parita risolte per row_id):

- `vicini_6feature`: le N_ALL righe con l'errore di screening medio piu basso sulle
  6 feature (scale congelate di `feature_contract.screening_error`);
- `vicini_morfologia`: le N_MORPH righe successive con l'errore piu basso sulle
  sole 2 feature morfologiche (rapporto medio/picco, sottopicchi).

Nessuna soglia: si prendono i primi in classifica e si risimulano con i loro semi.
"""
from pathlib import Path

import numpy as np

import feature_contract as fc

SPLITS = ("train", "validation", "test")
N_ALL = 30
N_MORPH = 10


def load_staged(run):
    parts = {key: [] for key in ("theta", "features", "row_id", "batch_seed",
                                 "random_seed", "split")}
    for name in SPLITS:
        path = Path(run) / "staged" / (name + ".npz")
        with np.load(path) as archive:
            n = len(archive["row_id"])
            for key in ("theta", "features", "row_id", "batch_seed", "random_seed"):
                parts[key].append(np.asarray(archive[key]))
            parts["split"].append(np.full(n, name))
    return {key: np.concatenate(value) if key != "theta" and key != "features"
            else np.vstack(value) for key, value in parts.items()}


def select(staged, target, n_all=N_ALL, n_morph=N_MORPH):
    features = np.asarray(staged["features"], dtype=float)
    target_values = np.asarray([target[name] for name in fc.FEATURES_6], dtype=float)
    errors = fc.screening_error(features, fc.FEATURES_6, target_values)
    morph_idx = [fc.FEATURES_6.index(name) for name in fc.FEATURES_MORPH]
    score_all = errors.mean(1)
    score_morph = errors[:, morph_idx].mean(1)
    eligible = np.flatnonzero(features[:, fc.FEATURES_6.index("burst_numsubpeaks_mean")] > 0)
    row_id = np.asarray(staged["row_id"])
    order_all = eligible[np.lexsort((row_id[eligible], score_all[eligible]))]
    group_all = list(order_all[:n_all])
    rest = [i for i in eligible if i not in set(group_all)]
    rest = np.asarray(rest, dtype=int)
    order_morph = rest[np.lexsort((row_id[rest], score_morph[rest]))] if len(rest) else rest
    group_morph = list(order_morph[:n_morph])
    chosen = []
    for group, indices in (("vicini_6feature", group_all), ("vicini_morfologia", group_morph)):
        for rank, i in enumerate(indices, start=1):
            chosen.append({
                "task": "%s_r%02d" % (group, rank), "group": group, "rank": rank,
                "row_id": int(row_id[i]), "split": str(staged["split"][i]),
                "theta": [float(v) for v in staged["theta"][i]],
                "batch_seed": float(staged["batch_seed"][i]),
                "random_seed": float(staged["random_seed"][i]),
                "features_csv": dict(zip(fc.FEATURES_6, map(float, features[i]))),
                "screening_error_csv": dict(zip(fc.FEATURES_6, map(float, errors[i]))),
                "score_all": float(score_all[i]), "score_morph": float(score_morph[i])})
    summary = {"accepted_rows": int(len(features)), "with_subpeaks": int(len(eligible)),
               "fraction_with_subpeaks": float(len(eligible) / max(1, len(features))),
               "selected": len(chosen),
               "score_all_reference_scale": "errore di screening medio sulle 6 feature",
               "best_score_all": float(score_all[group_all[0]]) if group_all else None,
               "best_score_morph": float(score_morph[group_morph[0]]) if group_morph else None}
    return chosen, summary
