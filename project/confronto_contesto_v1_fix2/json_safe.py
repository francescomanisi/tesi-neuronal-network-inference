#!/usr/bin/env python3
"""Scrittura JSON con gestione ESPLICITA dei valori non finiti.

Il PPC di `nsf_ricostruzione_v1` ha perso l'analisi di 4 simulazioni complete
(200.1 s) perche `json.dumps(..., allow_nan=False)` rifiutava un NaN in una
metrica di epoca (attraversamento di livello assente -> `crossing()` = NaN).

Regola di questo modulo:

- NaN, +inf e -inf diventano `null` in JSON: un valore mancante resta mancante,
  MAI zero e mai un numero inventato;
- ogni sostituzione e elencata per percorso (`non_finite_fields`), con il tipo
  di valore originale (nan / inf / -inf), cosi chi legge il file sa che cosa era
  stato calcolato come non finito;
- `allow_nan=False` resta attivo: se un non finito sfuggisse alla
  sanificazione, la scrittura fallisce ancora in modo esplicito.
- gli ndarray sono convertiti attraverso un array base NumPy: `Quantity.tolist()`
  di Brian2 puo restituire un'altra Quantity scalare e causare ricorsione;
  le quantita sono salvate con valore SI e dimensione espliciti.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

POLICY = ("valori non finiti (NaN/inf) scritti come null: sono dati mancanti o non "
          "definiti, non zeri; elenco completo dei percorsi in `paths`")
MAX_LISTED_PATHS = 500


def _kind(value):
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def sanitize(obj, path="$", found=None):
    """Copia JSON-compatibile di `obj`; restituisce (copia, [(percorso, tipo), ...])."""
    if found is None:
        found = []
    if isinstance(obj, dict):
        return {str(key): sanitize(value, path + "." + str(key), found)[0]
                for key, value in obj.items()}, found
    if isinstance(obj, (list, tuple)):
        return [sanitize(value, "%s[%d]" % (path, index), found)[0]
                for index, value in enumerate(obj)], found
    if isinstance(obj, np.ndarray):
        # Non chiamare il metodo della sottoclasse: Brian2 conserva le unita
        # anche nello scalare restituito da .tolist(). np.asarray rimuove la
        # sottoclasse senza cambiare i valori, gia espressi in unita SI.
        values = np.asarray(obj).tolist()
        dimension = getattr(obj, "dim", None)
        if dimension is not None:
            return sanitize({"kind": "quantity", "value": values, "unit": "SI",
                             "dim": str(dimension)}, path, found)
        return sanitize(values, path, found)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj), found
    if isinstance(obj, (int, np.integer)):
        return int(obj), found
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not math.isfinite(value):
            found.append((path, _kind(value)))
            return None, found
        return value, found
    return obj, found


def annotated(payload):
    """Payload sanificato; per un dizionario aggiunge il registro `non_finite_fields`."""
    clean, found = sanitize(payload)
    # Un payload riletto da disco (es. status.json aggiornato) ha gia i null e il
    # registro precedente: se qui non si trovano nuovi non finiti il registro resta.
    if isinstance(clean, dict) and found:
        clean["non_finite_fields"] = {
            "count": len(found),
            "by_kind": {kind: sum(1 for _, k in found if k == kind)
                        for kind in sorted({k for _, k in found})},
            "paths": [{"path": p, "original": k} for p, k in found[:MAX_LISTED_PATHS]],
            "paths_truncated": len(found) > MAX_LISTED_PATHS,
            "policy": POLICY}
    return clean, found


def dumps(payload):
    clean, _ = annotated(payload)
    return json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False,
                      default=str) + "\n"


def write_json(path, payload):
    """Scrittura atomica (tmp + replace) del payload sanificato."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(payload), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path
