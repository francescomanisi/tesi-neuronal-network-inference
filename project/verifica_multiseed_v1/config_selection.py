#!/usr/bin/env python3
"""Selezione per ID ESATTO delle 3 configurazioni dal piano reale del round.

Regole (nessuna e' negoziabile a valle):

- l'ID esiste esattamente UNA volta nel piano; un ID mancante o duplicato e' un
  errore esplicito, NON un invito a sostituire la configurazione;
- theta ha 28 valori, tutti finiti, nell'ordine congelato di
  `feature_contract.THETA_NAMES`; il valore e' copiato ESATTAMENTE dalla
  sorgente (confronto per uguaglianza dei float) e il suo digest e' registrato;
- `random_seed` e `batch_seed` vengono dai metadati reali del piano, mai scritti a
  mano;
- i bounds del prior (gia' verificati con hash) contengono tutti i 28 valori.

Nessun unpickle: solo JSON del piano. Questo modulo non scrive nulla.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import multiseed_protocol as mp
import round_protocol as rp


class ConfigSelectionError(ValueError):
    """Configurazione mancante/duplicata o non conforme al contratto congelato."""


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def load_plan(path):
    plan = read_json(path)
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
        raise ConfigSelectionError("piano assente o senza lista `tasks`: " + str(path))
    return plan


def index_tasks(plan):
    index = {}
    duplicates = []
    for item in plan["tasks"]:
        task = item.get("task")
        if task is None:
            raise ConfigSelectionError("task senza campo `task`")
        if task in index:
            duplicates.append(task)
        index[task] = item
    if duplicates:
        raise ConfigSelectionError("ID duplicati nel piano: " + ", ".join(sorted(set(
            duplicates))))
    return index


def _theta_checks(item, theta_names):
    theta = item.get("theta")
    if not isinstance(theta, list):
        raise ConfigSelectionError("theta non e' una lista per " + str(item.get("task")))
    if len(theta) != len(theta_names):
        raise ConfigSelectionError(
            "theta di %s ha %d valori invece di %d" % (item.get("task"), len(theta),
                                                       len(theta_names)))
    values = np.asarray(theta, dtype=float)
    if not np.isfinite(values).all():
        raise ConfigSelectionError("theta non finito per " + str(item.get("task")))
    return values


def verify_theta_names(theta, theta_names=None):
    """Mappa nome->valore e verifica ordine/dimensione del contratto."""
    names = list(theta_names or fc.THETA_NAMES)
    values = np.asarray(theta, dtype=float)
    if values.ndim != 1 or values.shape[0] != len(names):
        raise ConfigSelectionError("theta con forma diversa dai %d nomi" % len(names))
    return {name: float(value) for name, value in zip(names, values)}


def select_configurations(plan, configurations=None, theta_names=None):
    """Ritorna (configs, provenance): 3 configurazioni selezionate per ID esatto."""
    configurations = tuple(configurations or mp.CONFIGURATIONS)
    theta_names = list(theta_names or fc.THETA_NAMES)
    index = index_tasks(plan)
    configs = []
    missing = []
    for spec in configurations:
        task = spec["task"]
        item = index.get(task)
        if item is None:
            missing.append(task)
            continue
        values = _theta_checks(item, theta_names)
        if item.get("random_seed") is None:
            raise ConfigSelectionError("random_seed assente per " + task)
        if item.get("batch_seed") is None:
            raise ConfigSelectionError(
                "batch_seed assente per " + task + ": entrambi i semi originali sono "
                "obbligatori per il replay")
        theta = [float(value) for value in item["theta"]]
        theta_digest = hashlib.sha256(np.asarray(theta, dtype=np.float64).tobytes()
                                      ).hexdigest()
        configs.append({
            "task": task, "role": spec["role"], "reason": spec["reason"],
            "group": item.get("group"), "stratum": item.get("stratum"),
            "row_id": item.get("row_id"), "sigma": item.get("sigma"),
            "center_rank": item.get("center_rank"),
            "center_row_id": item.get("center_row_id"),
            "split_group_key": item.get("split_group_key"),
            "circuit": item.get("circuit"), "replicate": item.get("replicate"),
            "theta": theta, "theta_named": verify_theta_names(theta, theta_names),
            "theta_sha256": theta_digest,
            "random_seed": int(item["random_seed"]),
            "batch_seed": (int(item["batch_seed"])
                           if item.get("batch_seed") is not None else None),
            "features_csv": item.get("features_csv"),
            "clipped_fraction": item.get("clipped_fraction"),
            "n_clipped": item.get("n_clipped"),
            "proposal": item.get("proposal"),
        })
    if missing:
        raise ConfigSelectionError(
            "configurazione(i) NON trovata(e) per ID esatto, nessuna sostituzione: "
            + ", ".join(missing))
    provenance = {
        "source_plan_protocol": plan.get("protocol"),
        "source_plan_sha256": plan.get("sha256"),
        "source_plan_tasks": len(plan["tasks"]),
        "theta_names": theta_names,
        "theta_dim": len(theta_names),
        "selected_ids": [config["task"] for config in configs],
        "selection_sha256": hashlib.sha256(canonical([{
            "task": config["task"], "role": config["role"],
            "theta_sha256": config["theta_sha256"],
            "random_seed": config["random_seed"],
            "batch_seed": config["batch_seed"]} for config in configs
        ]).encode("utf-8")).hexdigest(),
    }
    return configs, provenance


def plan_selfhash(plan):
    """Ricostruisce l'hash del piano con la STESSA formula del Job 1.

    Un piano il cui campo `sha256` non corrisponde al contenuto viene rifiutato:
    non ci si fida del campo memorizzato.
    """
    payload = {key: value for key, value in plan.items()
               if key not in ("sha256", "created_utc")}
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


# File usati dal fingerprint del riferimento nel Job 1 (staged + target).
ROUND_REFERENCE_FILES = (
    "staged/train.npz", "staged/validation.npz", "staged/test.npz",
    "target/target.json", "target/analysis_options.pickle",
    "target/quality_summary.json", "target/quality_profiles.npz",
    "target/reference_trace.npz", "target/spikes_seconds_200p1.pickle",
)


def round_reference_fingerprint(reference_run):
    """Ricalcola il fingerprint del riferimento con la formula ESATTA del Job 1.

    Serve a confrontare il run di riferimento con quello dichiarato dal piano
    originale, non solo a hashare i file correnti per il resume futuro.
    """
    reference_run = Path(reference_run)
    files, missing = {}, []
    for name in ROUND_REFERENCE_FILES:
        path = reference_run / name
        if not path.is_file():
            missing.append(str(path))
            continue
        files[name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    return {"reference_run": str(reference_run.resolve()), "files": files,
            "missing": missing,
            "sha256": hashlib.sha256(canonical(files).encode("utf-8")).hexdigest()}


def validate_source(plan, reference_run, expected_protocol_sha256=None,
                    require_reference_fingerprint=True, reference_fingerprint=None):
    """Confronta il piano e il riferimento con i fingerprint ORIGINALI del round.

    Controlli (nessuno "fidato" per costruzione):
    1. `protocol_sha256` del piano uguale al digest del contratto del Job 1;
    2. `reference_run` del piano uguale al run di riferimento ricevuto;
    3. hash ricostruito dal contenuto del piano uguale al campo `sha256`;
    4. `theta_names` (se presenti nel piano) uguali all'ordine congelato;
    5. fingerprint del riferimento ricalcolato con la formula del Job 1 uguale a
       `reference_run_fingerprint_sha256` del piano (fallisce chiaramente se il
       riferimento e' un altro o se mancano file).
    """
    problems = []
    expected_protocol_sha256 = expected_protocol_sha256 or hashlib.sha256(
        canonical(rp.as_dict()).encode("utf-8")).hexdigest()
    report = {"expected_protocol_sha256": expected_protocol_sha256,
              "plan_protocol_sha256": plan.get("protocol_sha256"),
              "plan_protocol": plan.get("protocol"),
              "plan_declared_sha256": plan.get("sha256")}
    report["protocol_match"] = (plan.get("protocol_sha256") ==
                                expected_protocol_sha256)
    if not report["protocol_match"]:
        problems.append("protocol_sha256 del piano diverso dal contratto del Job 1 "
                        "(%r invece di %r)" % (plan.get("protocol_sha256"),
                                               expected_protocol_sha256))
    recomputed = plan_selfhash(plan)
    report["plan_recomputed_sha256"] = recomputed
    report["plan_selfhash_match"] = (recomputed == plan.get("sha256"))
    report["plan_selfhash_field_matches_content"] = report["plan_selfhash_match"]
    if plan.get("sha256") and not report["plan_selfhash_match"]:
        problems.append("hash del piano ricostruito diverso dal campo `sha256`: il "
                        "piano e' stato modificato dopo il congelamento")
    plan_reference = plan.get("reference_run")
    report["plan_reference_run"] = plan_reference
    report["reference_run_arg"] = str(Path(reference_run).resolve())
    report["reference_run_match"] = (plan_reference is not None and
                                     Path(plan_reference).resolve() ==
                                     Path(reference_run).resolve())
    if plan_reference is None:
        problems.append("il piano non dichiara `reference_run`")
    elif not report["reference_run_match"]:
        problems.append("reference_run del piano (%r) diverso da quello ricevuto (%r)"
                        % (plan_reference, report["reference_run_arg"]))
    names = plan.get("theta_names")
    if names is not None:
        report["theta_names_present"] = True
        report["theta_names_match"] = list(names) == list(fc.THETA_NAMES)
        if not report["theta_names_match"]:
            problems.append("theta_names del piano diversi dall'ordine congelato")
    else:
        report["theta_names_present"] = False
        report["theta_names_match"] = None
    declared_fp = plan.get("reference_run_fingerprint_sha256")
    report["plan_reference_fingerprint_sha256"] = declared_fp
    if reference_fingerprint is None:
        reference_fingerprint = round_reference_fingerprint(reference_run)
    report["reference_fingerprint_sha256"] = reference_fingerprint["sha256"]
    report["reference_fingerprint_missing"] = reference_fingerprint["missing"]
    if declared_fp is None:
        report["reference_fingerprint_match"] = None
        if require_reference_fingerprint:
            problems.append("il piano non dichiara "
                            "`reference_run_fingerprint_sha256`: riferimento non "
                            "verificabile contro il run originale")
    else:
        match = (reference_fingerprint["sha256"] == declared_fp)
        report["reference_fingerprint_match"] = match
        if not match:
            problems.append(
                "fingerprint del riferimento diverso da quello del piano originale "
                "(%r invece di %r)%s" % (reference_fingerprint["sha256"], declared_fp,
                                         " - file mancanti: " + ", ".join(
                                             reference_fingerprint["missing"])
                                         if reference_fingerprint["missing"] else ""))
    report["problems"] = problems
    report["ok"] = not problems
    return report


def verify_prior_bounds(configs, bounds, tolerance=0.0):
    """Verifica che ogni theta selezionato stia nei bounds del prior verificato."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ConfigSelectionError("bounds del prior con forma inattesa")
    report = []
    outside_total = 0
    for config in configs:
        theta = np.asarray(config["theta"], dtype=float)
        if theta.shape[0] != bounds.shape[0]:
            raise ConfigSelectionError("theta e bounds con dimensioni diverse")
        inside = ((theta >= bounds[:, 0] - tolerance) &
                  (theta <= bounds[:, 1] + tolerance))
        outside = np.flatnonzero(~inside)
        outside_total += int(outside.size)
        report.append({"task": config["task"], "n_outside": int(outside.size),
                       "outside_indices": outside[:20].tolist()})
    return {"n_configs": len(configs), "n_outside": outside_total,
            "all_inside": outside_total == 0, "tolerance": float(tolerance),
            "per_config": report}


def configs_fingerprint(configs):
    """Digest delle configurazioni selezionate (theta + semi + ID)."""
    payload = [{"task": config["task"], "theta_sha256": config["theta_sha256"],
                "random_seed": config["random_seed"],
                "batch_seed": config["batch_seed"]} for config in configs]
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
