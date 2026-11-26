#!/usr/bin/env python3
"""Piano dose-risposta attorno alla theta 0018 e piani dei semi.

Il piano e' DETERMINISTICO e viene risolto PRIMA di qualunque simulazione:

- varianti: le configurazioni dichiarate in `locale_protocol.DOSE_CONFIGS`, ognuna
  con uno o piu' passi espressi come frazione della larghezza ORIGINALE del prior;
  nessun clamp, i valori oltre il prior sono ammessi solo se dichiarati e marcati;
  una theta duplicata viene OMESSA con motivo esplicito;
- fase A ("screening" nel codice): tutte le configurazioni (centro + varianti) x 7
  coppie di semi appaiate (generatore `locale_protocol.SCREEN_DESIGN`), le stesse
  della validazione del round locale, disgiunte dal piano sorgente e dal run
  multi-seme precedente;
- validazione: il centro + i candidati selezionati x 7 coppie di semi NUOVE
  appaiate (generatore `locale_protocol.VALIDATION_DESIGN`), disgiunte dallo
  screening e da ogni coppia precedente. La lista dei semi di validazione e'
  congelata nel piano PRIMA che lo screening parta.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import feature_contract as fc
import locale_protocol as lp


class OatPlanError(ValueError):
    """Vincoli OAT o del piano dei semi non rispettati."""


# Configurazioni del run multi-seme precedente (ID ESATTI, sola lettura): servono
# solo a ricostruire la lista dei semi da cui le coppie nuove devono restare
# disgiunte, non a selezionare nulla di questo round.
PREVIOUS_MULTISEED_CONFIG_IDS = ("pert_c05_s005_0013", "pert_c06_s010_0018",
                                 "tr_row0887497")


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      default=str)


def config_id_for(index, direction):
    return "oat_d%02d_%s" % (int(index), direction)


def _center_record(center_config, center_theta):
    return {
        "config_id": "center_0018", "kind": "center",
        "role": lp.CENTER["role"], "source_task": center_config["task"],
        "theta": [float(value) for value in center_theta],
        "theta_sha256": center_config["theta_sha256"],
        "dimension_index": None, "dimension_name": None, "direction": None,
        "requested_delta": None, "actual_delta": None, "clamped": False,
        "family": None, "label": "centro 0018", "steps": [],
        "outside_prior": False,
        "group": center_config.get("group"), "stratum": center_config.get("stratum"),
        "sigma": center_config.get("sigma"),
        "center_rank": center_config.get("center_rank"),
        "center_row_id": center_config.get("center_row_id"),
        "split_group_key": center_config.get("split_group_key"),
        "circuit": center_config.get("circuit"),
        "replicate": center_config.get("replicate"),
        "features_csv": center_config.get("features_csv"),
    }


def build_configs(center_config, bounds, dose_configs=None, theta_names=None):
    """Centro + configurazioni dose-risposta dichiarate in `lp.DOSE_CONFIGS`.

    Ogni passo e' `frazione x larghezza ORIGINALE del prior` sulla dimensione
    indicata. Nessun clamp: un passo dichiarato dentro il prior che ne esce e'
    un errore del piano (OatPlanError); un passo oltre il prior e' ammesso solo
    se la configurazione dichiara `outside_prior` e viene marcato per dimensione.
    `dimension_index`/`direction` riportano la PRIMA dimensione del passo e la
    sua etichetta, per compatibilita' con tabelle e CSV del round locale.
    """
    dose_configs = list(lp.DOSE_CONFIGS if dose_configs is None else dose_configs)
    theta_names = list(theta_names or fc.THETA_NAMES)
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (len(theta_names), 2):
        raise OatPlanError("bounds del prior con forma inattesa: %r" % (bounds.shape,))
    center_theta = np.asarray(center_config["theta"], dtype=float)
    if center_theta.shape[0] != len(theta_names):
        raise OatPlanError("theta del centro con dimensione inattesa")
    width = bounds[:, 1] - bounds[:, 0]
    if not np.all(width > 0):
        raise OatPlanError("larghezza del prior non positiva su qualche dimensione")
    center = _center_record(center_config, center_theta)
    variants, shortfalls = [], []
    seen_ids = {"center_0018"}
    for spec in dose_configs:
        config_id = str(spec["config_id"])
        if config_id in seen_ids:
            raise OatPlanError("config_id duplicato nel piano: " + config_id)
        seen_ids.add(config_id)
        if not spec.get("steps"):
            raise OatPlanError("configurazione senza passi: " + config_id)
        theta = center_theta.copy()
        steps, any_outside = [], False
        for dimension, fraction in spec["steps"]:
            index = int(dimension) - 1
            if not 0 <= index < len(theta_names):
                raise OatPlanError("dimensione fuori intervallo in %s: %r"
                                   % (config_id, dimension))
            delta = float(fraction) * float(width[index])
            value = float(center_theta[index]) + delta
            outside = bool(value < bounds[index, 0] or value > bounds[index, 1])
            if outside and not spec.get("outside_prior"):
                raise OatPlanError(
                    "%s: %s = %.6g esce dal prior [%g, %g] ma la configurazione non "
                    "dichiara outside_prior" % (config_id, theta_names[index], value,
                                               bounds[index, 0], bounds[index, 1]))
            any_outside = any_outside or outside
            theta[index] = value
            steps.append({"dimension_index": index + 1,
                          "dimension_name": theta_names[index],
                          "fraction_of_prior_width": float(fraction),
                          "delta": delta, "center_value": float(center_theta[index]),
                          "new_value": value, "outside_prior": outside,
                          "prior_bounds": [float(bounds[index, 0]),
                                           float(bounds[index, 1])]})
        first = steps[0]
        variants.append({
            "config_id": config_id, "kind": "variant",
            "role": "dose_" + str(spec.get("family")),
            "source_task": center_config["task"],
            "dimension_index": first["dimension_index"],
            "dimension_name": first["dimension_name"],
            "direction": str(spec.get("label")),
            "requested_delta": first["delta"], "actual_delta": first["delta"],
            "clamped": False, "family": spec.get("family"),
            "label": spec.get("label"), "steps": steps,
            "outside_prior": any_outside,
            "declared_outside_prior": bool(spec.get("outside_prior")),
            "theta": [float(value) for value in theta],
            "theta_sha256": hashlib.sha256(
                np.asarray(theta, dtype=np.float64).tobytes()).hexdigest(),
            "group": center_config.get("group"),
            "stratum": center_config.get("stratum"),
            "sigma": center_config.get("sigma"),
            "center_rank": center_config.get("center_rank"),
            "center_row_id": center_config.get("center_row_id"),
            "split_group_key": center_config.get("split_group_key"),
            "circuit": center_config.get("circuit"),
            "replicate": center_config.get("replicate"),
            "features_csv": center_config.get("features_csv"),
        })
    seen = {tuple(center["theta"]): "center_0018"}
    kept = []
    for candidate in variants:
        key = tuple(candidate["theta"])
        if key in seen:
            shortfalls.append({
                "config_id": candidate["config_id"],
                "dimension_index": candidate["dimension_index"],
                "dimension_name": candidate["dimension_name"],
                "direction": candidate["direction"],
                "requested_delta": candidate["requested_delta"],
                "actual_delta": candidate["actual_delta"],
                "reason": "theta duplicata di " + seen[key]})
            continue
        seen[key] = candidate["config_id"]
        kept.append(candidate)
    configs = [center] + kept
    return {"center": center, "variants": kept, "configs": configs,
            "shortfalls": shortfalls,
            "counts": {"dimensions": len(theta_names),
                       "requested_variants": len(dose_configs),
                       "kept_variants": len(kept), "omitted": len(shortfalls),
                       "configs": len(configs),
                       "outside_prior": sum(1 for item in kept
                                            if item["outside_prior"]),
                       "expected_configs": 1 + len(dose_configs)}}


def choose_seed_pairs(generator_seed, n_pairs, forbidden_pairs=None,
                      bounds=None):
    """Coppie di semi nuove, deterministiche, senza collisioni.

    La sequenza di consumo del generatore e' la STESSA di
    `verifica_multiseed_v1/seed_plan.choose_seed_pairs`: due `integers` per
    iterazione, con ri-estrazione in caso di collisione. Serve a poter
    ricostruire e verificare le coppie del run multi-seme precedente.
    """
    low, high = int((bounds or [1, 2 ** 31 - 1])[0]), int((bounds or [1, 2 ** 31 - 1])[1])
    if not (0 < low < high):
        raise OatPlanError("intervallo dei semi non valido: %r" % (bounds,))
    forbidden_pairs = set(forbidden_pairs or set())
    rng = np.random.default_rng(int(generator_seed))
    pairs, seen, guard = [], set(), 0
    while len(pairs) < int(n_pairs):
        guard += 1
        if guard > 100000:
            raise OatPlanError("impossibile trovare %d coppie senza collisioni"
                               % int(n_pairs))
        random_seed = int(rng.integers(low, high + 1))
        batch_seed = int(rng.integers(low, high + 1))
        pair = (random_seed, batch_seed)
        if pair in forbidden_pairs or pair in seen:
            continue
        seen.add(pair)
        pairs.append({"index": len(pairs) + 1, "random_seed": random_seed,
                      "batch_seed": batch_seed})
    return pairs


def original_pairs_from_plan(plan, identifiers):
    """Coppie originali delle configurazioni indicate (errore se assenti)."""
    index = {item.get("task"): item for item in plan.get("tasks") or []}
    pairs = {}
    for identifier in identifiers:
        item = index.get(identifier)
        if item is None:
            raise OatPlanError("configurazione del run precedente assente dal piano: "
                               + str(identifier))
        pairs[identifier] = (int(item["random_seed"]), int(item["batch_seed"]))
    return pairs


def previous_multiseed_pairs(multiseed_run, source_plan):
    """Coppie del run multi-seme precedente, lette e RICOSTRUITE per verifica.

    Non ci si fida della lista memorizzata: le coppie vengono ricostruite con il
    generatore congelato del round precedente (20261005, 10 coppie) e confrontate
    con il file `seed_pairs.json` del run. Una divergenza e' un errore esplicito.
    """
    if multiseed_run is None:
        return {"available": False, "pairs": set(),
                "reason": "run multi-seme precedente non fornito"}
    run = Path(multiseed_run)
    recorded = None
    for name in ("seed_pairs.json", "plan.json"):
        payload = read_json(run / name)
        if not isinstance(payload, dict):
            continue
        candidate = payload.get("pairs") or payload.get("seed_pairs")
        if isinstance(candidate, list) and candidate:
            recorded = candidate
            break
    if recorded is None:
        raise OatPlanError("coppie del run multi-seme non trovabili in "
                           + str(run / "seed_pairs.json"))
    originals = original_pairs_from_plan(source_plan, PREVIOUS_MULTISEED_CONFIG_IDS)
    expected = choose_seed_pairs(20261005, 10, forbidden_pairs=set(originals.values()))
    observed = [(int(pair["random_seed"]), int(pair["batch_seed"]))
                for pair in recorded]
    expected_pairs = [(pair["random_seed"], pair["batch_seed"]) for pair in expected]
    if observed != expected_pairs:
        raise OatPlanError(
            "le coppie del run multi-seme non corrispondono alla ricostruzione "
            "deterministica del protocollo 20261005: provenance non verificata")
    return {"available": True, "pairs": set(observed),
            "source": str(run / "seed_pairs.json"),
            "reconstructed_matches_recorded": True}


def build_task(config, index, pair, label, suffix):
    return {
        "task": "%s__%s%02d" % (config["config_id"], suffix, int(index)),
        "config_id": config["config_id"], "source_task": config["source_task"],
        "kind": config["kind"], "role": config.get("role"),
        "label": label, "seed_index": int(index),
        "dimension_index": config.get("dimension_index"),
        "dimension_name": config.get("dimension_name"),
        "direction": config.get("direction"),
        "requested_delta": config.get("requested_delta"),
        "actual_delta": config.get("actual_delta"),
        "clamped": config.get("clamped"),
        "group": config.get("group"), "stratum": config.get("stratum"),
        "sigma": config.get("sigma"), "center_rank": config.get("center_rank"),
        "center_row_id": config.get("center_row_id"),
        "split_group_key": config.get("split_group_key"),
        "circuit": config.get("circuit"), "replicate": config.get("replicate"),
        "theta": list(config["theta"]), "theta_sha256": config["theta_sha256"],
        "random_seed": int(pair["random_seed"]),
        "batch_seed": (int(pair["batch_seed"])
                       if pair.get("batch_seed") is not None else None),
        "features_csv": config.get("features_csv"),
    }


def build_screening_tasks(configs, pairs):
    tasks = []
    for config in configs:
        for pair in pairs:
            tasks.append(build_task(config, pair["index"], pair, "screen", "s"))
    return tasks


def build_validation_tasks(selected_configs, pairs):
    """Centro + candidati selezionati (l'ordine e' quello ricevuto)."""
    tasks = []
    for config in selected_configs:
        for pair in pairs:
            tasks.append(build_task(config, pair["index"], pair, "valid", "v"))
    return tasks


def _check_unique_ids(tasks, problems):
    identifiers = [item["task"] for item in tasks]
    if len(set(identifiers)) != len(identifiers):
        duplicates = sorted({value for value in identifiers
                             if identifiers.count(value) > 1})
        problems.append("task duplicati: " + ", ".join(duplicates))


def validate_screening(tasks, configs, pairs):
    problems = []
    _check_unique_ids(tasks, problems)
    expected_pairs = {(int(pair["random_seed"]), int(pair["batch_seed"]))
                      for pair in pairs}
    counts = {"total": len(tasks), "per_config": {}}
    expected_total = len(configs) * len(pairs)
    if len(tasks) != expected_total:
        problems.append("task di screening %d invece di %d"
                        % (len(tasks), expected_total))
    observed_pairs = set()
    for item in tasks:
        bucket = counts["per_config"].setdefault(item["config_id"], 0)
        counts["per_config"][item["config_id"]] = bucket + 1
        observed_pairs.add((int(item["random_seed"]), int(item["batch_seed"])))
    if observed_pairs != expected_pairs:
        problems.append("coppie di screening diverse da quelle pianificate")
    for config in configs:
        observed = counts["per_config"].get(config["config_id"], 0)
        if observed != len(pairs):
            problems.append("configurazione %s con %d task invece di %d"
                            % (config["config_id"], observed, len(pairs)))
    if problems:
        raise OatPlanError("; ".join(problems))
    counts["pairs"] = len(pairs)
    return counts


def validate_validation(tasks, configs, pairs):
    problems = []
    _check_unique_ids(tasks, problems)
    ids = [config["config_id"] for config in configs]
    if "center_0018" not in ids:
        problems.append("il centro non e' fra le configurazioni di validazione")
    if len(ids) > 1 + int(lp.SELECTION["max_selected"]):
        problems.append("troppe configurazioni di validazione: %d" % len(ids))
    expected_pairs = {(int(pair["random_seed"]), int(pair["batch_seed"]))
                      for pair in pairs}
    counts = {"total": len(tasks), "per_config": {}}
    expected_total = len(configs) * len(pairs)
    if len(tasks) != expected_total:
        problems.append("task di validazione %d invece di %d"
                        % (len(tasks), expected_total))
    for item in tasks:
        bucket = counts["per_config"].setdefault(item["config_id"], 0)
        counts["per_config"][item["config_id"]] = bucket + 1
    for config in configs:
        observed = counts["per_config"].get(config["config_id"], 0)
        if observed != len(pairs):
            problems.append("configurazione %s con %d task invece di %d"
                            % (config["config_id"], observed, len(pairs)))
    if problems:
        raise OatPlanError("; ".join(problems))
    counts["pairs"] = len(pairs)
    return counts


def plan_hash(payload):
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
