#!/usr/bin/env python3
"""Selezione per ID ESATTO del centro 0018 e controllo di provenienza.

Adattato da `project/verifica_multiseed_v1/config_selection.py` (stessa logica
di guardia; il round locale usa UN solo centro, non tre configurazioni).

Regole (nessuna e' negoziabile a valle):

- l'ID del centro esiste esattamente UNA volta nel piano; un ID mancante o
  duplicato e' un errore esplicito, NON un invito a sostituire la theta;
- theta ha 28 valori finiti, nell'ordine congelato di `feature_contract.THETA_NAMES`;
  il valore e' copiato ESATTAMENTE dalla sorgente e il digest e' registrato;
- `random_seed` e `batch_seed` vengono dai metadati reali del piano, mai scritti a
  mano;
- il piano non viene creduto sulla parola: l'hash viene ricostruito dal contenuto,
  `protocol_sha256` e il fingerprint del riferimento sono confrontati con il
  contratto del Job 1.

Nessun unpickle: solo JSON del piano. Questo modulo non scrive nulla.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import feature_contract as fc
import locale_protocol as lp
import round_protocol as rp


class SourceGuardError(ValueError):
    """Configurazione mancante/duplicata o piano non conforme al contratto."""


class DisjointnessError(ValueError):
    """Run non disgiunto da un input di sola lettura."""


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
        raise SourceGuardError("piano assente o senza lista `tasks`: " + str(path))
    return plan


def index_tasks(plan):
    index, duplicates = {}, []
    for item in plan["tasks"]:
        task = item.get("task")
        if task is None:
            raise SourceGuardError("task senza campo `task`")
        if task in index:
            duplicates.append(task)
        index[task] = item
    if duplicates:
        raise SourceGuardError("ID duplicati nel piano: "
                               + ", ".join(sorted(set(duplicates))))
    return index


def plan_selfhash(plan):
    """Hash del piano con la STESSA formula del Job 1 (campo memorizzato a parte)."""
    payload = {key: value for key, value in plan.items()
               if key not in ("sha256", "created_utc")}
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def _theta_checks(item, theta_names):
    theta = item.get("theta")
    if not isinstance(theta, list):
        raise SourceGuardError("theta non e' una lista per " + str(item.get("task")))
    if len(theta) != len(theta_names):
        raise SourceGuardError(
            "theta di %s ha %d valori invece di %d" % (item.get("task"), len(theta),
                                                       len(theta_names)))
    values = np.asarray(theta, dtype=float)
    if not np.isfinite(values).all():
        raise SourceGuardError("theta non finito per " + str(item.get("task")))
    return values


def verify_theta_names(theta, theta_names=None):
    names = list(theta_names or fc.THETA_NAMES)
    values = np.asarray(theta, dtype=float)
    if values.ndim != 1 or values.shape[0] != len(names):
        raise SourceGuardError("theta con forma diversa dai %d nomi" % len(names))
    return {name: float(value) for name, value in zip(names, values)}


def theta_sha256(theta):
    return hashlib.sha256(np.asarray(theta, dtype=np.float64).tobytes()).hexdigest()


def select_center(plan, center=None, theta_names=None):
    """Ritorna (config, provenance) per il centro 0018, selezionato per ID esatto."""
    center = dict(center or lp.CENTER)
    theta_names = list(theta_names or fc.THETA_NAMES)
    index = index_tasks(plan)
    task = center["task"]
    item = index.get(task)
    if item is None:
        raise SourceGuardError(
            "centro NON trovato per ID esatto, nessuna sostituzione: " + task)
    _theta_checks(item, theta_names)
    if item.get("random_seed") is None:
        raise SourceGuardError("random_seed assente per " + task)
    if item.get("batch_seed") is None:
        raise SourceGuardError("batch_seed assente per " + task)
    theta = [float(value) for value in item["theta"]]
    config = {
        "task": task, "role": center["role"], "reason": center["reason"],
        "group": item.get("group"), "stratum": item.get("stratum"),
        "row_id": item.get("row_id"), "sigma": item.get("sigma"),
        "center_rank": item.get("center_rank"),
        "center_row_id": item.get("center_row_id"),
        "split_group_key": item.get("split_group_key"),
        "circuit": item.get("circuit"), "replicate": item.get("replicate"),
        "theta": theta, "theta_named": verify_theta_names(theta, theta_names),
        "theta_sha256": theta_sha256(theta),
        "random_seed": int(item["random_seed"]),
        "batch_seed": int(item["batch_seed"]),
        "features_csv": item.get("features_csv"),
        "clipped_fraction": item.get("clipped_fraction"),
        "n_clipped": item.get("n_clipped"),
        "proposal": item.get("proposal"),
    }
    provenance = {
        "source_plan_protocol": plan.get("protocol"),
        "source_plan_sha256": plan.get("sha256"),
        "source_plan_tasks": len(plan["tasks"]),
        "theta_names": theta_names,
        "theta_dim": len(theta_names),
        "selected_ids": [task],
        "selection_sha256": hashlib.sha256(canonical([{
            "task": task, "role": config["role"],
            "theta_sha256": config["theta_sha256"],
            "random_seed": config["random_seed"],
            "batch_seed": config["batch_seed"]}]).encode("utf-8")).hexdigest(),
    }
    return config, provenance


def source_seed_pairs(plan):
    """Tutte le coppie (random_seed, batch_seed) presenti nel piano sorgente.

    Serve a rendere le coppie nuove del round locale disgiunte da QUALUNQUE coppia
    gia' usata dal piano del round mirato (non solo le tre configurazioni note).
    """
    pairs = set()
    for item in plan.get("tasks") or []:
        random_seed = item.get("random_seed")
        batch_seed = item.get("batch_seed")
        if random_seed is None or batch_seed is None:
            continue
        pairs.add((int(random_seed), int(batch_seed)))
    return pairs


# File usati dal fingerprint del riferimento nel Job 1 (staged + target).
ROUND_REFERENCE_FILES = (
    "staged/train.npz", "staged/validation.npz", "staged/test.npz",
    "target/target.json", "target/analysis_options.pickle",
    "target/quality_summary.json", "target/quality_profiles.npz",
    "target/reference_trace.npz", "target/spikes_seconds_200p1.pickle",
)


def round_reference_fingerprint(reference_run):
    """Fingerprint del riferimento con la formula ESATTA del Job 1."""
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
    """Confronta il piano e il riferimento con i fingerprint ORIGINALI del round."""
    problems = []
    expected_protocol_sha256 = expected_protocol_sha256 or hashlib.sha256(
        canonical(rp.as_dict()).encode("utf-8")).hexdigest()
    report = {"expected_protocol_sha256": expected_protocol_sha256,
              "plan_protocol_sha256": plan.get("protocol_sha256"),
              "plan_protocol": plan.get("protocol"),
              "plan_declared_sha256": plan.get("sha256")}
    report["protocol_match"] = (plan.get("protocol_sha256")
                                == expected_protocol_sha256)
    if not report["protocol_match"]:
        problems.append("protocol_sha256 del piano diverso dal contratto del Job 1 "
                        "(%r invece di %r)" % (plan.get("protocol_sha256"),
                                               expected_protocol_sha256))
    recomputed = plan_selfhash(plan)
    report["plan_recomputed_sha256"] = recomputed
    report["plan_selfhash_match"] = (recomputed == plan.get("sha256"))
    if plan.get("sha256") and not report["plan_selfhash_match"]:
        problems.append("hash del piano ricostruito diverso dal campo `sha256`: il "
                        "piano e' stato modificato dopo il congelamento")
    plan_reference = plan.get("reference_run")
    report["plan_reference_run"] = plan_reference
    report["reference_run_arg"] = str(Path(reference_run).resolve())
    report["reference_run_match"] = (plan_reference is not None
                                     and Path(plan_reference).resolve()
                                     == Path(reference_run).resolve())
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


def verify_prior_bounds(thetas, bounds, tolerance=0.0):
    """Verifica che ogni theta stia nei bounds del prior verificato."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise SourceGuardError("bounds del prior con forma inattesa")
    report, outside_total = [], 0
    for identifier, theta in thetas:
        values = np.asarray(theta, dtype=float)
        if values.shape[0] != bounds.shape[0]:
            raise SourceGuardError("theta e bounds con dimensioni diverse")
        inside = ((values >= bounds[:, 0] - tolerance)
                  & (values <= bounds[:, 1] + tolerance))
        outside = np.flatnonzero(~inside)
        outside_total += int(outside.size)
        report.append({"task": identifier, "n_outside": int(outside.size),
                       "outside_indices": outside[:20].tolist()})
    return {"n_theta": len(thetas), "n_outside": outside_total,
            "all_inside": outside_total == 0, "tolerance": float(tolerance),
            "per_theta": report}


def theta_fingerprint(thetas, identifiers=None):
    """Digest di una lista di theta (con ID opzionali), ordine preservato."""
    identifiers = identifiers or ["theta_%02d" % (index + 1)
                                  for index in range(len(thetas))]
    payload = [{"id": identifier,
                "theta_sha256": theta_sha256(theta)}
               for identifier, theta in zip(identifiers, thetas)]
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Contratto documentato del prior e disgiunzione dei percorsi
# --------------------------------------------------------------------------- #
def contract_bounds(contract_path):
    """Nomi e bounds dal contratto DOCUMENTATO (nessun unpickle del prior).

    E' il percorso leggero usato sul nodo di login: serve solo a pianificare e a
    verificare che la theta del centro stia nei bounds dichiarati. La verifica
    autorevole del pickle del prior resta sul nodo di calcolo.
    """
    import prior_guard
    contract = read_json(contract_path)
    if not isinstance(contract, dict):
        raise SourceGuardError("contratto del prior assente o illeggibile: "
                               + str(contract_path))
    names, bounds = prior_guard.parse_contract(contract)
    if list(names) != list(fc.THETA_NAMES):
        raise SourceGuardError("il contratto del prior non elenca i 28 parametri "
                               "nell'ordine congelato")
    return names, np.asarray([bounds[name] for name in names], dtype=float)


def contract_fingerprint(contract_path):
    names, bounds = contract_bounds(contract_path)
    return {"path": str(Path(contract_path).resolve()),
            "names": list(names), "bounds": bounds.tolist(),
            "sha256": hashlib.sha256(canonical({
                "names": list(names), "bounds": bounds.tolist()}
            ).encode("utf-8")).hexdigest()}


def assert_contract_match(prior_object, contract_path):
    """Il pickle del prior deve combaciare ESATTAMENTE col contratto documentato.

    Verifica nomi/ordine (`prior_guard.validate_prior`) e bounds per dimensione
    (`prior_guard.compare_with_contract`). Un mismatch e' un errore esplicito:
    nessuna simulazione parte con bounds diversi da quelli dichiarati.
    """
    import prior_guard
    validation = prior_guard.validate_prior(prior_object)
    contract = read_json(contract_path)
    if not isinstance(contract, dict):
        raise SourceGuardError("contratto del prior assente o illeggibile: "
                               + str(contract_path))
    comparison = prior_guard.compare_with_contract(prior_object, contract)
    report = {
        "names_match": bool(comparison.get("names_match")),
        "matches_contract": bool(comparison.get("matches_contract")),
        "n_differences": comparison.get("n_differences"),
        "differences": comparison.get("differences"),
        "bounds_sha256": hashlib.sha256(canonical(
            np.asarray(validation["minmax"], dtype=float).tolist()
        ).encode("utf-8")).hexdigest(),
    }
    if not report["matches_contract"]:
        raise SourceGuardError(
            "il prior caricato NON corrisponde al contratto documentato "
            "(nomi/ordine/bounds): " + canonical(report["differences"])[:500])
    return report


def _real(path):
    """Percorso reale: risolve symlink anche nei genitori (nessuna scrittura)."""
    return Path(os.path.realpath(str(path)))


def assert_paths_disjoint(run, read_only_paths, also_dirs=()):
    """Il run non puo' intersecare alcun input di sola lettura.

    Confronto sui percorsi REALI (`os.path.realpath`), quindi anche un genitore
    che e' un symlink viene risolto. Semantica:

    - per una DIRECTORY di input: il run non puo' essere la directory, non puo'
      starci dentro e non puo' contenerla (una scrittura dentro l'input sarebbe
      un'alterazione);
    - per un FILE di input: il run non puo' essere il file e il file non puo'
      stare dentro il run. Essere "fratelli" nella stessa cartella e' ammesso
      (il job scrive una cartella NUOVA accanto all'input, senza toccarlo).

    Nessuna directory viene creata qui: e' un controllo in sola lettura da
    eseguire PRIMA di qualunque mutazione dell'output.
    """
    run_real = _real(run)
    entries = []
    for path in list(read_only_paths or []) + list(also_dirs or []):
        if path in (None, ""):
            continue
        raw = Path(path)
        is_dir = raw.is_dir() or (not raw.exists() and not raw.suffix)
        entries.append({"path": str(raw), "real": _real(raw), "is_dir": bool(is_dir)})
    problems = []
    for entry in entries:
        other = entry["real"]
        if run_real == other:
            problems.append("run %s coincide con l'input %s" % (run_real, other))
        elif entry["is_dir"]:
            if run_real in other.parents:
                problems.append("run %s e' DENTRO la directory di input %s"
                                % (run_real, other))
            elif other in run_real.parents:
                problems.append("run %s CONTIENE la directory di input %s"
                                % (run_real, other))
        elif other in run_real.parents:
            problems.append("run %s CONTIENE il file di input %s"
                            % (run_real, other))
    if problems:
        raise DisjointnessError("; ".join(problems))
    return {"run": str(run_real),
            "read_only": [{"path": entry["path"], "real": str(entry["real"]),
                           "is_dir": entry["is_dir"]} for entry in entries]}


def _main(argv=None):
    parser = argparse.ArgumentParser(
        description="Guardia in sola lettura: run disgiunto dagli input.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--read-only", action="append", default=[],
                        help="percorso di input di sola lettura (ripetibile)")
    args = parser.parse_args(argv)
    report = assert_paths_disjoint(args.run, [Path(item) for item in args.read_only])
    print("run disgiunto dagli input di sola lettura: " + report["run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
