#!/usr/bin/env python3
"""Selezione deterministica del dataset del round mirato (nessun training).

Due gruppi, entrambi con seme congelato e probabilita di inclusione registrate:

- training: 1000 righe accettate con sottopicchi + 500 righe accettate rimanenti
  (campionamento uniforme senza reimmissione). Se uno strato e' troppo piccolo,
  lo shortfall e' dichiarato e colmato in modo deterministico senza duplicare
  nessun row_id;
- perturbazioni: 500 task bilanciati su 6 centri `vicini_6feature` (ranghi 5, 6,
  12, 13, 23, 30) e 2 sigma (0.05, 0.10), rumore gaussiano additivo nel box
  unitario del prior, clip a [0, 1], ritorno allo spazio fisico, semi nuovi.

Il misto con clipping e' una PROPOSAL dichiarata, non un campione da un futuro
prior locale uniforme: il rapporto lo scrive nel piano e nel rapporto finale.
"""
from pathlib import Path

import numpy as np

import feature_contract as fc
import round_protocol as rp
import vicini_training

SUBPEAK = "burst_numsubpeaks_mean"
SPLITS = ("train", "validation", "test")


class SelectionError(ValueError):
    """Dataset non selezionabile come da protocollo."""


def load_staged(run):
    """Staging accettato dal QC (delega a `vicini_training.load_staged`)."""
    return vicini_training.load_staged(run)


def _seed_row(row_id, theta):
    """Chiave di gruppo per lo split: riga (training) o centro (perturbazioni)."""
    return int(row_id)


def _sample(order, count, rng):
    order = np.asarray(order, dtype=int)
    if count <= 0 or order.size == 0:
        return np.zeros(0, dtype=int)
    count = int(min(count, order.size))
    chosen = rng.choice(order, size=count, replace=False)
    return np.sort(chosen)


def _row_record(index, staged, stratum, probability, fill, features, row_id):
    return {
        "row_id": int(row_id[index]),
        "theta": [float(value) for value in staged["theta"][index]],
        "random_seed": float(staged["random_seed"][index]),
        "batch_seed": float(staged["batch_seed"][index]),
        "split": str(staged["split"][index]),
        "group": "training",
        "stratum": stratum,
        "shortfall_fill": bool(fill),
        "selection_probability": float(probability),
        "split_group_key": _seed_row(row_id[index], staged["theta"][index]),
        "features_csv": {name: float(features[index, fc.FEATURES_6.index(name)])
                         for name in fc.FEATURES_6},
    }


def select_training(staged, n_pos=None, n_rest=None, seed=None):
    """Righe di training selezionate + riassunto della selezione."""
    n_pos = int(rp.DATASET["stratum_with_subpeaks"] if n_pos is None else n_pos)
    n_rest = int(rp.DATASET["stratum_without_subpeaks"] if n_rest is None else n_rest)
    seed = int(rp.DATASET["seed"] if seed is None else seed)
    features = np.asarray(staged["features"], dtype=float)
    row_id = np.asarray(staged["row_id"])
    if features.ndim != 2 or features.shape[1] != len(fc.FEATURES_6):
        raise SelectionError("matrice delle feature di forma inattesa")
    column = features[:, fc.FEATURES_6.index(SUBPEAK)]
    finite = np.isfinite(column)
    positive = np.flatnonzero(finite & (column > 0))
    negative = np.flatnonzero((~finite) | (column <= 0))
    rng = np.random.default_rng(seed)
    order_positive = np.sort(positive)
    order_negative = np.sort(negative)
    selected_positive = _sample(order_positive, n_pos, rng)
    positive_shortfall = max(0, n_pos - int(selected_positive.size))
    # Lo strato 2 e' per definizione "le altre righe accettate", cioe' le righe
    # SENZA sottopicchi: il campione e le eventuali righe di riempimento non
    # possono includere righe dello strato 1.
    pool_negative = order_negative
    selected_negative = _sample(pool_negative, n_rest + positive_shortfall, rng)
    # Righe di riempimento REALMENTE usate: quelle prese OLTRE la quota dello
    # strato 2. Con dataset piccoli il pool puo' esaurirsi e il riempimento
    # effettivo e' minore di quello richiesto: qui si riporta il conteggio vero.
    fill_used = int(min(positive_shortfall,
                        max(0, int(selected_negative.size) - n_rest)))
    negative_shortfall = max(0, n_rest - int(selected_negative.size))
    rows = []
    probability_positive = (float(selected_positive.size / order_positive.size)
                            if order_positive.size else 0.0)
    probability_negative = (float(selected_negative.size / pool_negative.size)
                            if pool_negative.size else 0.0)
    for index in selected_positive:
        rows.append(_row_record(index, staged, "with_subpeaks", probability_positive,
                                False, features, row_id))
    for position, index in enumerate(selected_negative):
        # Le prime righe (in ordine di row_id) colmano lo shortfall dello strato
        # con sottopicchi; sono marcate esplicitamente, mai spacciate per righe
        # del proprio strato.
        rows.append(_row_record(index, staged, "without_subpeaks", probability_negative,
                                position < fill_used, features, row_id))
    rows.sort(key=lambda item: item["row_id"])
    summary = {
        "accepted_rows": int(len(row_id)),
        "with_subpeaks": int(order_positive.size),
        "without_subpeaks": int(order_negative.size),
        "requested": {"with_subpeaks": n_pos, "without_subpeaks": n_rest},
        "selected": {"with_subpeaks": int(selected_positive.size),
                     "without_subpeaks": int(selected_negative.size),
                     "total": int(len(rows))},
        "shortfall": {"with_subpeaks": int(positive_shortfall),
                      "without_subpeaks": int(negative_shortfall)},
        "shortfall_requested_from_remaining": int(positive_shortfall),
        "shortfall_filled_from_remaining": fill_used,
        "inclusion_probability": {"with_subpeaks": probability_positive,
                                  "without_subpeaks": probability_negative},
        "seed": seed,
        "unique_row_ids": int(len({row["row_id"] for row in rows})),
        "duplicates": int(len(rows) - len({row["row_id"] for row in rows})),
        "total_shortfall": int(n_pos + n_rest - len(rows)),
        "sampling": rp.DATASET["sampling"],
        "shortfall_rule": rp.DATASET["shortfall_rule"],
        "note": ("La selezione e' discovery-only: le righe riusate dal vecchio split "
                 "di test non sono evidenza di test intatto."),
    }
    if summary["unique_row_ids"] != len(rows):
        raise SelectionError("selezione con row_id duplicati: protocollo violato")
    return rows, summary


# --------------------------------------------------------------------------- #
# Centri delle perturbazioni
# --------------------------------------------------------------------------- #
def resolve_centers(run, staged, target, n_all=30, n_morph=10):
    """Centri `vicini_6feature` ai ranghi congelati, con provenienza dichiarata.

    Se esiste il record del run di esplorazione, i centri DEVONO coincidere con
    quelli registrati: una qualunque differenza (task assente, row_id diverso,
    theta diverso, JSON illeggibile) e' un errore esplicito con il dettaglio, non
    un ricalcolo silenzioso di centri diversi.
    """
    chosen, selection = vicini_training.select(staged, target, n_all, n_morph)
    recomputed = {item["task"]: item for item in chosen}
    provenance = "recomputed_from_staged"
    record_path = Path(run) / "esplorazione_morfologia_v1" / "esplorazione.json"
    if record_path.is_file():
        import json
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SelectionError(
                "record di esplorazione illeggibile (%s): %s. Rimuovi/rinomina il "
                "record oppure correggi il file prima di ricalcolare i centri."
                % (record_path, exc))
        if not isinstance(payload, dict) or not isinstance(payload.get("selection"),
                                                          list):
            raise SelectionError(
                "record di esplorazione presente ma senza la lista 'selection': "
                + str(record_path))
        recorded = {item.get("task"): item for item in payload["selection"]
                    if isinstance(item, dict)}
        mismatches = []
        for task, item in recomputed.items():
            other = recorded.get(task)
            if other is None:
                mismatches.append(task + ": assente nel record")
                continue
            if int(other.get("row_id", -1)) != int(item["row_id"]):
                mismatches.append("%s: row_id %s nel record, %s ricalcolato" % (
                    task, other.get("row_id"), item["row_id"]))
                continue
            left = np.asarray(item["theta"], dtype=float)
            right = np.asarray(other.get("theta", []), dtype=float)
            if left.shape != right.shape or not np.allclose(left, right, rtol=0, atol=0):
                mismatches.append("%s: theta diverso (forma %s contro %s)" % (
                    task, right.shape, left.shape))
        if mismatches:
            raise SelectionError(
                "centri non coerenti con il record di esplorazione %s: %s. "
                "Nessun ricalcolo silenzioso: risolvi la discrepanza o rimuovi il "
                "record." % (record_path, "; ".join(mismatches[:8])))
        provenance = "finished_exploration_record:" + str(record_path)
    centers = []
    for rank in rp.PERTURBATION["centers_ranks"]:
        task = "%s_r%02d" % (rp.PERTURBATION["centers_group"], rank)
        item = recomputed.get(task)
        if item is None:
            raise SelectionError(
                "centro non disponibile nello staging: " + task +
                " (righe con sottopicchi: %d)" % selection["with_subpeaks"])
        centers.append({
            "center_rank": int(rank), "center_task": task,
            "center_row_id": int(item["row_id"]), "center_split": str(item["split"]),
            "theta_center": [float(value) for value in item["theta"]],
            "random_seed_center": float(item["random_seed"]),
            "batch_seed_center": float(item["batch_seed"]),
            "features_csv": dict(item["features_csv"]),
        })
    return centers, {"provenance": provenance, "selection": selection}


# --------------------------------------------------------------------------- #
# Perturbazioni
# --------------------------------------------------------------------------- #
def unit_box(theta, bounds):
    theta = np.asarray(theta, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (fc.THETA_DIM, 2):
        raise SelectionError("limiti del prior con forma inattesa")
    span = bounds[:, 1] - bounds[:, 0]
    if (span <= 0).any():
        raise SelectionError("limiti del prior non crescenti")
    return (theta - bounds[:, 0]) / span


def from_unit_box(unit, bounds):
    unit = np.asarray(unit, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    span = bounds[:, 1] - bounds[:, 0]
    return bounds[:, 0] + unit * span


def perturbation_cells(centers, sigmas=None, total=None):
    """Celle (centro, sigma) in ordine congelato, con conteggi bilanciati."""
    sigmas = list(rp.PERTURBATION["sigmas"] if sigmas is None else sigmas)
    total = int(rp.PERTURBATION["total"] if total is None else total)
    cells = [(center, float(sigma)) for center in centers for sigma in sigmas]
    base, remainder = divmod(total, len(cells))
    counts = [base + (1 if index < remainder else 0) for index in range(len(cells))]
    return [(center, sigma, count) for (center, sigma), count in zip(cells, counts)]


def build_perturbations(centers, bounds, total=None, sigmas=None, seed=None):
    """500 task di perturbazione, deterministici, con clip e semi dichiarati."""
    total = int(rp.PERTURBATION["total"] if total is None else total)
    seed = int(rp.PERTURBATION["seed"] if seed is None else seed)
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (fc.THETA_DIM, 2):
        raise SelectionError("limiti del prior con forma inattesa")
    cells = perturbation_cells(centers, sigmas, total)
    planned = sum(count for _center, _sigma, count in cells)
    if planned != total:
        raise SelectionError("celle di perturbazione non coperenti il totale richiesto")
    tasks = []
    for cell_index, (center, sigma, count) in enumerate(cells):
        center_unit = unit_box(center["theta_center"], bounds)
        for replicate in range(count):
            noise_rng = np.random.default_rng([seed, cell_index, replicate])
            noise = noise_rng.normal(0.0, 1.0, size=fc.THETA_DIM) * sigma
            raw = center_unit + noise
            clipped = np.clip(raw, 0.0, 1.0)
            clipped_dims = np.flatnonzero(clipped != raw)
            theta = from_unit_box(clipped, bounds)
            seed_rng = np.random.default_rng([seed, 100000 + cell_index, replicate])
            random_seed = int(seed_rng.integers(1, 2 ** 31 - 1))
            batch_seed = int(seed_rng.integers(1, 2 ** 31 - 1))
            magnitudes = np.abs(clipped[clipped_dims] - raw[clipped_dims])
            tasks.append({
                "task": "pert_c%02d_s%03d_%04d" % (center["center_rank"],
                                                   int(round(sigma * 100)), replicate),
                "group": "perturbazione",
                "sigma": float(sigma),
                "center_rank": int(center["center_rank"]),
                "center_row_id": int(center["center_row_id"]),
                "center_task": center["center_task"],
                "center_split": center["center_split"],
                "theta_center": [float(value) for value in center["theta_center"]],
                "theta": [float(value) for value in theta],
                "random_seed": random_seed,
                "batch_seed": batch_seed,
                "noise_seed": [seed, cell_index, replicate],
                "clipped_dims": [int(index) for index in clipped_dims],
                "clipped_names": [fc.THETA_NAMES[index] for index in clipped_dims],
                "n_clipped": int(clipped_dims.size),
                "clipped_fraction": float(clipped_dims.size / fc.THETA_DIM),
                "max_clip_magnitude": (float(magnitudes.max()) if magnitudes.size
                                       else 0.0),
                "proposal": "gaussian_unit_box_clipped",
                "split_group_key": int(center["center_row_id"]),
            })
    unique = {task["task"] for task in tasks}
    if len(unique) != len(tasks):
        raise SelectionError("task di perturbazione duplicati")
    return tasks
