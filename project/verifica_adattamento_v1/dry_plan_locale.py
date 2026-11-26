#!/usr/bin/env python3
"""Dry-plan in SOLA LETTURA sul piano reale del round mirato.

Costruisce il centro 0018 per ID esatto, le configurazioni dose-risposta, i piani dei semi
(screening e validazione) e conta i task; stampa (o scrive in JSON) il risultato.
Da eseguire sul nodo di login o in locale: legge solo il `plan.json` (e, se
fornito, il run multi-seme precedente) e non tocca nessun input.

PERCORSO LEGGERO (predefinito, nodo di login): i bounds vengono dal contratto
DOCUMENTATO `PRIOR_CONTRACT.json`. Nessun pickle del prior viene aperto qui,
quindi non serve il bootstrap di AutoMIND/Brian e non si rischia l'import
circolare noto (`ModuleNotFoundError` all'unpickle del prior fuori dall'ambiente
HPC).

PERCORSO AUTOREVOLE (opzionale): con `--prior` + `--prior-sha256` +
`--allow-prior-pickle` il pickle del prior viene caricato e DEVE combaciare col
contratto (nomi, ordine, bounds). Senza `--allow-prior-pickle` il pickle non
viene mai aperto. La verifica autorevole del prior resta comunque quella del job
di calcolo (`run_locale.py`), che la esegue prima di qualunque simulazione.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import locale_protocol as lp
import oat_plan as op
import source_guard as sg


def load_prior_pickle(prior, prior_sha256, contract, require_match=True):
    """Percorso esplicito: unpickle del prior + verifica CONTRO IL CONTRATTO.

    L'import di `prior_guard` (e quindi del modulo che unpickla il prior) avviene
    solo qui, quando l'operatore lo chiede esplicitamente: cosi' il percorso
    leggero del login node non dipende dal bootstrap di AutoMIND.
    """
    import prior_guard
    prior_object, observed, matched = prior_guard.load_prior(
        prior, prior_sha256, require_match=require_match)
    if require_match and not matched:
        raise SystemExit("SHA256 del prior diverso dall'atteso: " + observed)
    contract_check = sg.assert_contract_match(prior_object, contract)
    validation = prior_guard.validate_prior(prior_object)
    return validation["minmax"], {"source": "pickle verificato", "path": str(prior),
                                  "sha256": observed,
                                  "contract_match": contract_check["matches_contract"],
                                  "contract": contract_check}


def build(source_plan, prior=None, prior_sha256=None, multiseed_run=None,
          contract=None, allow_prior_pickle=False):
    plan = sg.load_plan(source_plan)
    center, provenance = sg.select_center(plan)
    contract = contract or Path(__file__).parent / "PRIOR_CONTRACT.json"
    if prior is not None and allow_prior_pickle:
        bounds, bounds_source = load_prior_pickle(prior, prior_sha256, contract)
    elif prior is not None:
        raise SystemExit(
            "--prior richiede --allow-prior-pickle: il percorso leggero del login "
            "node non apre mai il pickle del prior (bootstrap AutoMIND/Brian). "
            "Usa il contratto documentato oppure passa --allow-prior-pickle sul "
            "nodo di calcolo.")
    else:
        names, bounds = sg.contract_bounds(contract)
        bounds_source = {
            "source": "contratto documentato (percorso leggero, nessun pickle)",
            "path": str(contract),
            "names": list(names),
            "bounds_sha256": sg.contract_fingerprint(contract)["sha256"],
            "note": ("i bounds vengono dal contratto PRIOR_CONTRACT.json; il "
                     "job di calcolo verifica l'hash del pickle, i nomi/ordine e i "
                     "bounds contro lo stesso contratto prima di ogni simulazione")}
    bounds_check = sg.verify_prior_bounds([(center["task"], center["theta"])], bounds)
    oat = op.build_configs(center, bounds)
    source_pairs = sg.source_seed_pairs(plan)
    previous = op.previous_multiseed_pairs(multiseed_run, plan)
    forbidden = set(source_pairs) | set(previous["pairs"])
    screening_pairs = op.choose_seed_pairs(lp.SCREEN_DESIGN["generator_seed"],
                                           lp.SCREEN_DESIGN["n_pairs"],
                                           forbidden_pairs=forbidden)
    observed_pairs = [[pair["random_seed"], pair["batch_seed"]]
                      for pair in screening_pairs]
    if observed_pairs != [list(pair) for pair in lp.SCREEN_DESIGN["expected_pairs"]]:
        raise SystemExit("PREREQUISITO FALLITO: le coppie della fase A non coincidono "
                         "con quelle della validazione del round locale")
    validation_forbidden = forbidden | {
        (pair["random_seed"], pair["batch_seed"]) for pair in screening_pairs}
    validation_pairs = op.choose_seed_pairs(lp.VALIDATION_DESIGN["generator_seed"],
                                            lp.VALIDATION_DESIGN["n_pairs"],
                                            forbidden_pairs=validation_forbidden)
    screening_tasks = op.build_screening_tasks(oat["configs"], screening_pairs)
    screening_counts = op.validate_screening(screening_tasks, oat["configs"],
                                             screening_pairs)
    max_validation_tasks = (1 + int(lp.SELECTION["max_selected"])) * \
        len(validation_pairs)
    seeds_present = all(task.get("random_seed") is not None
                        and task.get("batch_seed") is not None
                        for task in screening_tasks)
    return {
        "source_plan": str(Path(source_plan).resolve()),
        "source_plan_sha256": sg.sha256_file(source_plan),
        "source_plan_protocol": plan.get("protocol"),
        "selection": provenance,
        "center": {"task": center["task"], "role": center["role"],
                   "theta_dim": len(center["theta"]),
                   "theta_sha256": center["theta_sha256"],
                   "random_seed": center["random_seed"],
                   "batch_seed": center["batch_seed"]},
        "bounds_source": bounds_source, "bounds_check": bounds_check,
        "oat_counts": oat["counts"], "shortfalls": oat["shortfalls"],
        "dose_configs": [{"config_id": item["config_id"], "label": item["label"],
                          "outside_prior": item["outside_prior"],
                          "steps": [[step["dimension_name"], step["center_value"],
                                     step["new_value"]] for step in item["steps"]]}
                         for item in oat["variants"]],
        "screening_seed_pairs": screening_pairs,
        "validation_seed_pairs": validation_pairs,
        "screening_counts": screening_counts,
        "screening_task_ids": [task["task"] for task in screening_tasks],
        "max_validation_tasks": max_validation_tasks,
        "tasks_max": len(screening_tasks) + max_validation_tasks,
        "both_seeds_in_task_metadata": seeds_present,
        "previous_multiseed": {
            "available": previous.get("available"),
            "source": previous.get("source"),
            "reconstructed_matches_recorded":
                previous.get("reconstructed_matches_recorded"),
            "n_pairs": len(previous.get("pairs") or set())},
        "protocol_sha256": hashlib.sha256(json.dumps(
            lp.as_dict(), sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", required=True, type=Path)
    parser.add_argument("--prior", type=Path, default=None)
    parser.add_argument("--prior-sha256", default=None)
    parser.add_argument("--allow-prior-pickle", action="store_true",
                        help=("apre il pickle del prior e lo verifica contro il "
                              "contratto (richiede l'ambiente AutoMIND)"))
    parser.add_argument("--multiseed-run", type=Path, default=None)
    parser.add_argument("--contract", type=Path,
                        default=Path(__file__).parent / "PRIOR_CONTRACT.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = build(args.source_plan, args.prior, args.prior_sha256,
                    args.multiseed_run, args.contract, args.allow_prior_pickle)
    text = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    print("bounds: %s" % payload["bounds_source"]["source"])
    print("OK centro %s theta=%d seed=%s/%s" % (
        payload["center"]["task"], payload["center"]["theta_dim"],
        payload["center"]["random_seed"], payload["center"]["batch_seed"]))
    print("Dose: %d configurazioni (%d varianti, %d omesse, %d oltre il prior)" % (
        payload["oat_counts"]["configs"], payload["oat_counts"]["kept_variants"],
        payload["oat_counts"]["omitted"], payload["oat_counts"]["outside_prior"]))
    for item in payload["dose_configs"]:
        print("  %-16s %s%s" % (item["config_id"], "; ".join(
            "%s %.4g -> %.4g" % (name.split(".")[-1], old, new)
            for name, old, new in item["steps"]),
            "  [OLTRE IL PRIOR]" if item["outside_prior"] else ""))
    print("task: screening=%d, validazione max=%d, totale max=%d (limite %d)" % (
        payload["screening_counts"]["total"], payload["max_validation_tasks"],
        payload["tasks_max"], lp.as_dict()["n_tasks_max"]))
    print("entrambi i semi nei metadati del task: %s"
          % payload["both_seeds_in_task_metadata"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
