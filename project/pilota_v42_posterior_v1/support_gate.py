#!/usr/bin/env python3
"""Gate di supporto: vicino piu prossimo contro il 99esimo percentile del train.

Il posterior condizionato a una coorte QC e definito in una zona dello spazio
trasformato e standardizzato sul train. Prima di condizionare una condizione reale
si verifica che essa cada DENTRO quella zona, con una regola dichiarata:

* le righe identiche del train vengono accorpate (la deduplicazione serve solo al
  calcolo del supporto, non modifica il training);
* per ogni riga unica del train si calcola la distanza dal vicino piu prossimo fra
  le ALTRE righe uniche (leave-one-out);
* soglia = 99esimo percentile di quelle distanze;
* il candidato e supportato se la sua distanza dal train piu vicino e <= soglia.

Nessun aggiustamento per far passare un bersaglio: se il calcolo e degenere
(meno di due righe uniche) la soglia non e definita, il gate e `invalid` e
l'inferenza su quel bersaglio si ferma.
"""
import json
from pathlib import Path

import numpy as np

SUPPORT_PERCENTILE = 99.0


class SupportError(ValueError):
    pass


def unique_rows(values, decimals=12):
    """Indici delle righe uniche, con la prima occorrenza come rappresentante."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise SupportError("Matrice del supporto non bidimensionale")
    if not np.isfinite(values).all():
        raise SupportError("Matrice del supporto con valori non finiti")
    rounded = np.round(values, int(decimals))
    _, index = np.unique(rounded, axis=0, return_index=True)
    return np.sort(index), len(rounded) - len(index)


def nearest_distances(queries, pool, exclude_self=False, block=256):
    """Distanza euclidea minima (a blocchi) di ogni riga di `queries` dal `pool`."""
    queries = np.asarray(queries, dtype=float)
    pool = np.asarray(pool, dtype=float)
    if pool.shape[1] != queries.shape[1]:
        raise SupportError("Dimensioni diverse fra righe interrogate e piscina")
    pool_sq = (pool ** 2).sum(1)
    out = np.empty(len(queries), dtype=float)
    for start in range(0, len(queries), int(block)):
        chunk = queries[start:start + int(block)]
        d2 = (chunk ** 2).sum(1)[:, None] + pool_sq[None, :] - 2.0 * chunk @ pool.T
        np.maximum(d2, 0.0, out=d2)
        # sottrarre se stesso: distanza 0 solo sulla riga corrispondente
        for offset in range(len(chunk)):
            if exclude_self:
                d2[offset, start + offset] = np.inf
        out[start:start + len(chunk)] = np.sqrt(d2.min(axis=1))
    return out


def build_threshold(train_x, percentile=SUPPORT_PERCENTILE, decimals=12):
    """Soglia del supporto dal train (leave-one-out sulle righe uniche)."""
    train_x = np.asarray(train_x, dtype=float)
    if train_x.ndim != 2 or not np.isfinite(train_x).all():
        raise SupportError("Train del supporto non valido")
    index, duplicates = unique_rows(train_x, decimals)
    unique = train_x[index]
    report = {"train_rows": int(len(train_x)), "unique_rows": int(len(unique)),
              "duplicate_rows_removed": int(duplicates),
              "percentile": float(percentile),
              "dedup_decimals": int(decimals),
              "dedup_note": ("la deduplicazione serve solo al calcolo della soglia di "
                             "supporto: il training usa tutte le righe")}
    if len(unique) < 2:
        report.update({"state": "invalid",
                       "reason": "meno di due righe uniche: soglia non definita"})
        report["threshold"] = None
        return None, report
    loo = nearest_distances(unique, unique, exclude_self=True)
    finite = loo[np.isfinite(loo)]
    if len(finite) < 2:
        report.update({"state": "invalid",
                       "reason": "distanze leave-one-out insufficienti"})
        report["threshold"] = None
        return None, report
    threshold = float(np.percentile(finite, float(percentile)))
    report.update({"state": "defined", "threshold": threshold,
                   "loo_min": float(finite.min()), "loo_median": float(np.median(finite)),
                   "loo_max": float(finite.max())})
    return threshold, report


def evaluate(candidate_x, train_x, percentile=SUPPORT_PERCENTILE):
    """Esito del gate per un bersaglio: supportato, non supportato o invalido."""
    threshold, report = build_threshold(train_x, percentile)
    candidate = np.asarray(candidate_x, dtype=float).reshape(1, -1)
    if not np.isfinite(candidate).all():
        raise SupportError("Bersaglio con valori non finiti")
    if candidate.shape[1] != np.asarray(train_x).shape[1]:
        raise SupportError("Bersaglio con dimensione diversa dal train")
    distance = float(nearest_distances(candidate, np.asarray(train_x, dtype=float))[0])
    report["candidate_distance"] = distance
    if threshold is None:
        report["supported"] = None
        report["verdict"] = "invalid"
        return {"state": "invalid", "supported": None, "distance": distance,
                "threshold": None, "detail": report}
    loo = nearest_distances(np.asarray(train_x, dtype=float),
                            np.asarray(train_x, dtype=float), exclude_self=True)
    finite = np.sort(loo[np.isfinite(loo)])
    percentile_of_candidate = float(100.0 * np.mean(finite < distance))
    supported = bool(distance <= threshold)
    report.update({"candidate_percentile_of_train_distances": percentile_of_candidate,
                   "supported": supported,
                   "label_heuristic": ("il gate e un'euristica operativa, non una prova "
                                       "di supporto o di calibrazione")})
    return {"state": "supported" if supported else "not_supported",
            "supported": supported, "distance": distance, "threshold": threshold,
            "candidate_percentile_of_train_distances": percentile_of_candidate,
            "detail": report}


def write_report(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    import os
    os.replace(tmp, path)
    return path
