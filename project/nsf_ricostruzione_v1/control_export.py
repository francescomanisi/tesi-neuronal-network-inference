#!/usr/bin/env python3
"""Braccio di controllo: 20 circuiti dal posterior ufficiale, senza addestrare nulla.

Il modulo non importa SNPE, non costruisce reti e non tocca pesi: carica il pickle
ufficiale (hash obbligatorio), condiziona il riferimento con il PROPRIO
`x_bounds_and_transforms` + `x_standardizing_func` e campiona 20 circuiti
nell'ordine di estrazione (`oversample_factor` = 1: la densita non viene usata per
scegliere). I campioni sono riportati ai 28 parametri fisici con i limiti del prior
originale salvato nel pickle.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import feature_contract as fc
import official_control
import sample_export


class ControlExportError(RuntimeError):
    pass


def export(posterior_path, posterior_sha256, target_row, out, n_samples=20,
           seed=2026093002):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sample_export.progress(out, "start", posterior=str(posterior_path),
                           n_samples=int(n_samples), seed=int(seed))
    posterior, observed_sha = official_control.load_official(posterior_path,
                                                             posterior_sha256)
    checks = official_control.validate_official(posterior)
    sample_export.progress(out, "posterior_loaded", sha256=observed_sha)

    conditioned = official_control.condition_official(posterior, target_row)
    sample_export.progress(out, "conditioned",
                           transformed=conditioned["transformed"].tolist())
    started = time.monotonic()
    physical, sampling_api = official_control.sample_official(
        posterior, conditioned["tensor"], n_samples, seed)
    seconds = time.monotonic() - started
    sample_export.progress(out, "sampling_finished", sampling_seconds=seconds)

    frame = pd.DataFrame(physical, columns=fc.THETA_NAMES)
    frame.insert(0, "infer.log_prob", np.nan)
    frame.insert(0, "sample_index", np.arange(int(n_samples)))
    frame.insert(0, "inference.type", "posterior_ufficiale_5065886_samples")
    frame.insert(0, "arm", "controllo_ufficiale")
    frame.insert(0, "x_o", "demo2_reference_200.1s")
    frame = frame[["x_o", "arm", "inference.type", "sample_index", "infer.log_prob"] +
                  fc.THETA_NAMES]
    csv_path = out / "controllo_ufficiale_samples_physical.csv"
    frame.to_csv(csv_path, index=False)

    report = {
        "arm": "controllo_ufficiale",
        "posterior_path": str(Path(posterior_path).resolve()),
        "posterior_sha256": observed_sha,
        "posterior_sha256_matched_expected": True,
        "posterior_immutable_inputs": {
            "trained_here": False, "weights_touched": False, "SNPE_constructed": False,
        },
        "ownership": {
            "x_bounds_and_transforms": "PROPRI del pickle ufficiale",
            "x_standardizing_func": "PROPRIO del pickle ufficiale (nessuno standardizzatore nuovo)",
            "unit_cube_transformation": "limiti del prior ORIGINALE del pickle",
        },
        "official_checks": checks,
        "n_samples": int(n_samples), "seed": int(seed),
        "sampling_seconds": seconds, "sampling_api": sampling_api,
        "no_posterior_density_ranking": True,
        "departure_from_notebook": (
            "Il notebook usa oversample_factor 200 con selezione per densita; qui "
            "l'estrazione e senza ranking (fattore 1) e i campioni restano nell'ordine "
            "di estrazione."),
        "conditioning": {"raw": conditioned["raw"].tolist(),
                         "transformed": conditioned["transformed"].tolist(),
                         "standardized": conditioned["standardized"].tolist()},
        "infer_log_prob_note": (
            "Il pickle ufficiale non salva un conditional density estimator separato: "
            "la colonna `infer.log_prob` resta NaN e NON viene inventata."),
        "csv": csv_path.name,
    }
    sample_export._json(out / "controllo_ufficiale_sampling_report.json", report)
    sample_export.progress(out, "csv_written", csv=csv_path.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="20 circuiti dal posterior ufficiale (nessun addestramento).")
    parser.add_argument("--posterior", required=True, type=Path)
    parser.add_argument("--posterior-sha256", required=True)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026093002)
    args = parser.parse_args(argv)
    target = json.loads(Path(args.target).read_text(encoding="utf-8"))["target"]
    report = export(args.posterior, args.posterior_sha256, target, args.out,
                    args.n_samples, args.seed)
    print(json.dumps({key: value for key, value in report.items()
                      if not isinstance(value, (list, dict))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
