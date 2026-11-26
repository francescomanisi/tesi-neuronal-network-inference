#!/usr/bin/env python3
"""Dry-plan in SOLA LETTURA sul piano reale (nessun pickle, nessuna simulazione).

Verifica che le 3 configurazioni esistano per ID esatto con theta (28), semi e
provenance, costruisce il piano dei 33 task e lo stampa (o lo scrive in JSON).
Da eseguire sul nodo di login o in locale: legge solo il `plan.json` e non tocca
nessun input.
"""
import argparse
import hashlib
import json
from pathlib import Path

import config_selection as cs
import multiseed_protocol as mp
import seed_plan as sp


def build(source_plan):
    plan = cs.load_plan(source_plan)
    configs, provenance = cs.select_configurations(plan)
    pairs = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs),
                                 forbidden_ids={config["task"] for config in configs})
    tasks = sp.build_tasks(configs, pairs)
    counts = sp.validate_tasks(tasks, configs, pairs)
    return {
        "source_plan": str(Path(source_plan).resolve()),
        "source_plan_sha256": cs.sha256_file(source_plan),
        "source_plan_protocol": plan.get("protocol"),
        "selection": provenance,
        "configurations": [{"task": config["task"], "role": config["role"],
                            "theta_dim": len(config["theta"]),
                            "theta_sha256": config["theta_sha256"],
                            "random_seed": config["random_seed"],
                            "batch_seed": config["batch_seed"],
                            "group": config["group"], "stratum": config["stratum"]}
                           for config in configs],
        "seed_pairs": pairs,
        "task_ids": [item["task"] for item in tasks],
        "counts": counts,
        "protocol_sha256": hashlib.sha256(json.dumps(
            mp.as_dict(), sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = build(args.source_plan)
    text = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    for config in payload["configurations"]:
        print("OK %-22s %s theta=%d seed=%s/%s" % (
            config["task"], config["role"], config["theta_dim"],
            config["random_seed"], config["batch_seed"]))
    print("task totali: %d (nuovi=%d, replay=%d)" % (
        payload["counts"]["total"], payload["counts"]["new"],
        payload["counts"]["replay"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
