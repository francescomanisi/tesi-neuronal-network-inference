#!/usr/bin/env python3
"""Staging della coorte completata: NPZ per split + censimento delle esclusioni.

Regole scientifiche:

* entrano nel training SOLO le righe con le quattro feature finite e nel dominio
  del contratto; nessuna imputazione, nessun clipping, nessuna riga sostituita;
* le esclusioni matematiche legittime (nessun burst, un solo burst, statistica non
  definita su una traccia completa, feature fuori dominio) e i guasti tecnici
  restano DISTINTI, ognuna con il proprio motivo, e sono elencate per riga;
* lo split e quello della piscina QC sorgente (lo stesso circuito non cambia mai
  split) e un theta condiviso da piu righe non puo attraversare due split: se
  succede lo staging si ferma;
* i minimi dichiarati (300 train / 50 validation / 50 test) non hanno ripieghi.

Regole di robustezza (revisione):

* lo staging e scritto in una cartella temporanea e pubblicato con un rename:
  una interruzione non lascia uno split a meta, e una ripresa trova o lo staging
  COMPLETO (con `stage_report.json`) o nulla;
* una cartella `staged` non vuota senza report valido non viene mai sovrascritta
  in silenzio: e un errore esplicito.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

import feature_contract as fc
import run_state

MIN_ROWS = {"train": 300, "validation": 50, "test": 50}
# Esclusioni legittime di una traccia completa: NON sono guasti tecnici.
LEGITIMATE_EXCLUSIONS = ("no_bursts_legitimate", "insufficient_bursts",
                         "insufficient_statistic", "excluded_feature_domain",
                         "early_stopped")
TECHNICAL_FAILURES = ("simulation_error", "simulator_empty_return", "duration_mismatch",
                      "duration_contract_mismatch", "missing_features",
                      "reuse_mismatch", "observation_error",
                      "timeout_review_required", "crash_review_required")


class StageError(RuntimeError):
    pass


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_rows(sims_dir, tasks):
    """Legge gli esiti per riga: feature (se calcolate) e motivo dell'esclusione."""
    sims_dir = Path(sims_dir)
    rows = []
    for item in tasks:
        folder = sims_dir / item["task"]
        status = run_state.read_json(folder / "status.json", {}) or {}
        analysis = run_state.read_json(folder / "analysis.json", {}) or {}
        state = status.get("state", "missing")
        features = analysis.get("features") or {}
        values = [features.get(name) for name in fc.FEATURES_4]
        finite = all(value is not None and np.isfinite(float(value)) for value in values)
        outcome = analysis.get("outcome") or {}
        rows.append({
            "task": item["task"], "row_id": int(item["row_id"]),
            "split": str(item["split"]), "group_id": int(item["group_id"]),
            "mode": str(item["mode"]), "state": state,
            "features": [float(value) for value in values] if finite else None,
            "reason": (status.get("reason") or outcome.get("reason") or state),
            "anchored_bursts": (analysis.get("burst") or {}).get("anchored"),
            "nonfinite_features": outcome.get("nonfinite_features"),
        })
    return rows


def classify(rows):
    """Le righe utilizzabili e il censimento completo delle esclusioni."""
    usable, excluded = [], []
    counts = {"rows": len(rows)}

    def note(reason):
        counts[reason] = counts.get(reason, 0) + 1

    for row in rows:
        if row["features"] is None:
            reason = row["reason"] if row["state"] != "analyzed" else "features_nonfinite"
            excluded.append({"task": row["task"], "row_id": row["row_id"],
                             "state": row["state"], "reason": reason,
                             "kind": ("technical" if row["state"] in TECHNICAL_FAILURES
                                      else "legitimate" if row["state"] in
                                      LEGITIMATE_EXCLUSIONS else "unfinished"),
                             "anchored_bursts": row["anchored_bursts"],
                             "nonfinite_features": row["nonfinite_features"]})
            note(row["state"] if row["state"] in LEGITIMATE_EXCLUSIONS or
                 row["state"] in TECHNICAL_FAILURES else "features_nonfinite")
            continue
        matrix = np.asarray(row["features"], dtype=float)[None, :]
        if not np.isfinite(matrix).all() or not fc.valid_mask(matrix, fc.FEATURES_4)[0]:
            excluded.append({"task": row["task"], "row_id": row["row_id"],
                             "state": row["state"], "reason": row["reason"] or
                             "excluded_feature_domain", "kind": "legitimate",
                             "values": row["features"]})
            note("excluded_feature_domain")
            continue
        if len(row["features"]) != len(fc.FEATURES_4):
            raise StageError("Riga con numero di feature inatteso: " + row["task"])
        usable.append(row)
        note("accepted")
    return usable, excluded, counts


def _lookup(staged_source, row_id):
    index = {int(value): position for position, value in
             enumerate(np.asarray(staged_source["row_id"]))}
    position = index.get(int(row_id))
    if position is None:
        raise StageError("Riga " + str(row_id) + " assente dalla piscina QC sorgente")
    return position


def _theta_for(rows, staged_source):
    return [np.asarray(staged_source["theta"][_lookup(staged_source, row["row_id"])],
                       dtype=np.float64) for row in rows]


def _seeds_for(rows, staged_source):
    positions = [_lookup(staged_source, row["row_id"]) for row in rows]
    return {
        "batch_seed": np.asarray([float(staged_source["batch_seed"][i])
                                  for i in positions], dtype=np.float64),
        "random_seed": np.asarray([float(staged_source["random_seed"][i])
                                   for i in positions], dtype=np.float64),
    }


def _build(work_dir, sims_dir, tasks, staged_source):
    """Costruisce gli split nel percorso temporaneo e restituisce il report."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=False)
    rows = read_rows(sims_dir, tasks)
    usable, excluded, counts = classify(rows)
    splits = {}
    for name in ("train", "validation", "test"):
        selected = sorted((row for row in usable if row["split"] == name),
                          key=lambda row: row["row_id"])
        if not selected:
            raise StageError("Split " + name + " vuoto: gating automatico interrotto")
        theta = np.asarray(_theta_for(selected, staged_source), dtype=np.float64)
        payload = {
            "theta": theta,
            "features": np.asarray([row["features"] for row in selected],
                                   dtype=np.float64),
            "row_id": np.asarray([row["row_id"] for row in selected], dtype=np.int64),
            "group_id": np.asarray([row["group_id"] for row in selected],
                                   dtype=np.uint64),
            "split": np.asarray([row["split"] for row in selected]),
            "source_state": np.asarray([row["state"] for row in selected]),
        }
        payload.update(_seeds_for(selected, staged_source))
        np.savez_compressed(work_dir / (name + ".npz"), **payload)
        splits[name] = {
            "rows": int(theta.shape[0]),
            "groups": int(len(set(payload["group_id"].tolist()))),
            "theta_sha256": hashlib.sha256(
                np.ascontiguousarray(theta).tobytes()).hexdigest(),
            "split_source": "staging QC della piscina NSF (invariata)",
        }
    digest_index = {}
    for name in ("train", "validation", "test"):
        with np.load(work_dir / (name + ".npz")) as archive:
            for row in archive["theta"]:
                digest_index.setdefault(fc.group_key(row), set()).add(name)
    crossing = [key.hex() for key, names in digest_index.items() if len(names) > 1]
    if crossing:
        raise StageError("Gruppi di theta in piu split: " + str(crossing[:5]))
    missing_minima = {name: {"rows": splits[name]["rows"], "minimum": minimum}
                      for name, minimum in MIN_ROWS.items()
                      if splits[name]["rows"] < minimum}
    if missing_minima:
        raise StageError("Minimi di righe non raggiunti (nessun ripiego a soglie piu "
                         "basse): " + json.dumps(missing_minima))
    return {
        "source": str(Path(sims_dir).resolve()),
        "cohort_tasks": len(tasks), "counts": counts,
        "feature_order": fc.FEATURES_4, "theta_order": fc.THETA_NAMES,
        "minima": MIN_ROWS, "splits": splits, "exclusions": excluded,
        "exclusion_semantics": {
            "no_bursts_legitimate": ("nessun burst ancorato: esclusione matematica "
                                     "legittima, traccia completa e salvata"),
            "insufficient_bursts": ("un solo burst: nessuna larghezza/IBI calcolabile"),
            "insufficient_statistic": ("statistica non definita su una traccia completa "
                                       "(es. deviazione degenere)"),
            "excluded_feature_domain": ("feature calcolate ma fuori dal dominio del "
                                        "contratto (es. CV non positivo)"),
            "early_stopped": "esclusione del QC (simulazione interrotta presto)",
            "technical": ("guasti tecnici del simulatore o dell'analisi: non sono "
                          "assenze biologiche e bloccano il fitting"),
        },
        "no_imputation": True, "no_clipping": True, "target_used_for_selection": False,
        "selection_note": ("la coorte e un prefisso deterministico della piscina QC "
                           "campionata uniformemente: NON e il prior non condizionato"),
    }


def stage(sims_dir, tasks, out_dir, staged_source):
    """Pubblica lo staging in modo atomico: nessuno split a meta."""
    out_dir = Path(out_dir)
    existing = out_dir / "stage_report.json"
    if existing.is_file():
        # Staging gia completato: non viene rifatto ne toccato.
        return json.loads(existing.read_text(encoding="utf-8"))
    if out_dir.exists():
        if any(out_dir.iterdir()) and not existing.is_file():
            raise StageError(
                "Cartella di staging non vuota e senza stage_report.json valido: " +
                str(out_dir) + ". Un artefatto incoerente non viene sovrascritto in "
                "silenzio; va rivisto (o rimosso) esplicitamente.")
        out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir.parent / (out_dir.name + ".partial." + str(os.getpid()))
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    try:
        report = _build(work_dir, sims_dir, tasks, staged_source)
        _json(work_dir / "stage_report.json", report)
        if out_dir.exists():
            # out_dir esiste ma e vuota: la sostituzione atomica non e possibile su
            # tutte le piattaforme, quindi si rimuove solo la cartella VUOTA.
            out_dir.rmdir()
        os.replace(work_dir, out_dir)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    return report
