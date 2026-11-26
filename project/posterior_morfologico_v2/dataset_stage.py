#!/usr/bin/env python3
"""Preparazione dataset in streaming: CSV nello ZIP -> subset QC -> split per gruppo.

Non carica l'intera tabella: legge a blocchi di 10000 righe selezionando solo le
colonne necessarie e conserva esclusivamente le righe che superano il gate QC
stretto. Non legge il target e non filtra/ordina in base ad esso.

Gate QC (stesso significato del progetto originale, senza indebolimenti):
- params_analysis.early_stopped esplicitamente falso;
- params_settings.sim_time uguale a 200.1 s (atol 1e-6);
- burst_num >= 3;
- 28 parametri fisici finiti;
- 6 feature finite e dentro il dominio biologico del contratto.

Split deterministico per hash di theta: lo stesso circuito fisico non puo
comparire in due split diversi.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_contract as fc
import table_io

REASONS = [
    "early_stopped_true",
    "early_stop_unknown",
    "duration_not_exact",
    "bursts_below_min",
    "theta_nonfinite",
    "feature_nonfinite",
    "feature_out_of_domain",
]


class StageError(ValueError):
    pass


def _json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def stage(zip_path, member, out_dir, progress=None, expected_csv_bytes=None):
    zip_path = Path(zip_path).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise StageError("Directory di staging gia popolata: " + str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    header, sep = table_io.read_header(zip_path, member)
    missing = [c for c in fc.REQUIRED_COLUMNS if c not in header]
    if missing:
        raise StageError("Colonne richieste assenti: " + ", ".join(missing))
    _json(out_dir / "header.json", {"member": member, "delimiter": sep, "n_columns": len(header),
                                    "columns_used": fc.REQUIRED_COLUMNS})
    if expected_csv_bytes is not None:
        import zipfile
        with zipfile.ZipFile(zip_path) as z:
            info = z.getinfo(member)
            if info.file_size != expected_csv_bytes:
                raise StageError("Dimensione CSV nello ZIP diversa dall'atteso")

    buckets = {name: {"theta": [], "features": [], "row_id": [], "batch_seed": [],
                      "random_seed": [], "group_id": []} for name in ("train", "validation", "test")}
    counts = {"rows_total": 0, "rows_accepted": 0}
    counts.update({reason: 0 for reason in REASONS})
    feature_min = {name: None for name in fc.FEATURES_6}
    feature_max = {name: None for name in fc.FEATURES_6}
    group_digests = {"train": set(), "validation": set(), "test": set()}

    with table_io.table_stream(zip_path, member) as stream:
        reader = pd.read_csv(stream, sep=sep, usecols=fc.REQUIRED_COLUMNS,
                             chunksize=table_io.CHUNK, low_memory=False)
        for chunk in reader:
            size = len(chunk)
            start = counts["rows_total"]
            row_id = np.arange(start, start + size, dtype=np.int64) + 1
            counts["rows_total"] += size
            numeric = [c for c in fc.REQUIRED_COLUMNS if c != "params_analysis.early_stopped"]
            for column in numeric:
                chunk[column] = pd.to_numeric(chunk[column], errors="coerce")

            early, not_early = table_io.bool_state(chunk["params_analysis.early_stopped"])
            duration = chunk["params_settings.sim_time"].to_numpy(float)
            duration_ok = np.isfinite(duration) & np.isclose(duration, fc.DURATION_S,
                                                            rtol=0, atol=fc.DURATION_ATOL)
            bursts = chunk["burst_num"].to_numpy(float)
            theta = chunk[fc.THETA_NAMES].to_numpy(float)
            features = chunk[fc.FEATURES_6].to_numpy(float)

            theta_finite = np.isfinite(theta).all(axis=1)
            feature_finite = np.isfinite(features).all(axis=1)
            # Le righe con feature non finite restano contate una sola volta, come
            # "feature_nonfinite": il valore sostitutivo 1.0 e dentro il dominio di
            # tutte e sei le feature, quindi non genera un secondo motivo fittizio.
            safe_features = np.where(np.isfinite(features), features, 1.0)
            domain_ok = fc.valid_mask(safe_features, fc.FEATURES_6) | ~feature_finite

            fails = {
                "early_stopped_true": early,
                "early_stop_unknown": ~(early | not_early),
                "duration_not_exact": ~duration_ok,
                "bursts_below_min": ~(np.isfinite(bursts) & (bursts >= fc.MIN_BURSTS)),
                "theta_nonfinite": ~theta_finite,
                "feature_nonfinite": ~feature_finite,
                "feature_out_of_domain": ~domain_ok,
            }
            for reason, mask in fails.items():
                counts[reason] += int(mask.sum())

            accepted = not_early & duration_ok & theta_finite & feature_finite & domain_ok
            accepted &= np.isfinite(bursts) & (bursts >= fc.MIN_BURSTS)
            index = np.flatnonzero(accepted)
            counts["rows_accepted"] += int(index.size)
            if index.size:
                for name in fc.FEATURES_6:
                    column = features[index, fc.FEATURES_6.index(name)]
                    feature_min[name] = float(column.min()) if feature_min[name] is None else min(
                        feature_min[name], float(column.min()))
                    feature_max[name] = float(column.max()) if feature_max[name] is None else max(
                        feature_max[name], float(column.max()))
                for row in index:
                    digest = fc.group_key(theta[row])
                    split = fc.split_of(theta[row])
                    bucket = buckets[split]
                    bucket["theta"].append(theta[row].astype(np.float64))
                    bucket["features"].append(features[row].astype(np.float64))
                    bucket["row_id"].append(int(row_id[row]))
                    bucket["batch_seed"].append(float(chunk["params_settings.batch_seed"].iloc[row])
                                                if np.isfinite(
                                                    chunk["params_settings.batch_seed"].to_numpy(float)[row])
                                                else np.nan)
                    bucket["random_seed"].append(
                        float(chunk["params_settings.random_seed"].iloc[row])
                        if np.isfinite(
                            chunk["params_settings.random_seed"].to_numpy(float)[row])
                        else np.nan)
                    bucket["group_id"].append(int.from_bytes(digest[:8], "big"))
                    group_digests[split].add(digest)
            if progress is not None:
                progress(counts["rows_total"], counts["rows_accepted"])

    overlap = (group_digests["train"] & group_digests["validation"]) | (
        group_digests["train"] & group_digests["test"]) | (
        group_digests["validation"] & group_digests["test"])
    if overlap:
        raise StageError("Gruppi di theta presenti in piu split: " + str(len(overlap)))

    splits = {}
    for name, bucket in buckets.items():
        # Gli split vuoti vengono comunque scritti: cosi "assente" non e mai
        # confuso con "vuoto", e il gating a valle resta esplicito.
        theta = np.vstack(bucket["theta"]) if bucket["theta"] else np.zeros(
            (0, fc.THETA_DIM), dtype=np.float64)
        payload = {
            "theta": theta,
            "features": np.vstack(bucket["features"]) if bucket["features"] else np.zeros(
                (0, len(fc.FEATURES_6)), dtype=np.float64),
            "row_id": np.asarray(bucket["row_id"], dtype=np.int64),
            "batch_seed": np.asarray(bucket["batch_seed"], dtype=np.float64),
            "random_seed": np.asarray(bucket["random_seed"], dtype=np.float64),
            "group_id": np.asarray(bucket["group_id"], dtype=np.uint64),
        }
        np.savez_compressed(out_dir / (name + ".npz"), **payload)
        splits[name] = {"rows": int(theta.shape[0]),
                        "groups": len(set(bucket["group_id"])),
                        "theta_sha256": hashlib.sha256(
                            np.ascontiguousarray(theta).tobytes()).hexdigest(),
                        "feature_order": fc.FEATURES_6, "theta_order": fc.THETA_NAMES}

    report = {
        "source_zip": str(zip_path),
        "member": member,
        "chunk_rows": table_io.CHUNK,
        "qc": {
            "early_stopped": "explicitly false",
            "duration_s": fc.DURATION_S,
            "duration_atol": fc.DURATION_ATOL,
            "min_bursts": fc.MIN_BURSTS,
            "feature_domain": {name: {"kind": fc.TRANSFORMS[name]["kind"],
                                      "lower": fc.TRANSFORMS[name]["lower"],
                                      "upper": fc.TRANSFORMS[name]["upper"]}
                               for name in fc.FEATURES_6},
        },
        "counts": counts,
        "acceptance_fraction": (counts["rows_accepted"] / counts["rows_total"]
                                if counts["rows_total"] else 0.0),
        "splits": splits,
        "split_rule": {"method": "sha256 of float64 theta bytes, first 8 bytes as uniform",
                       "thresholds": [fc.SPLIT_TRAIN_LIMIT, fc.SPLIT_VALIDATION_LIMIT],
                       "same_circuit_same_split": True, "group_overlap": 0},
        "feature_ranges_accepted": {name: {"min": feature_min[name], "max": feature_max[name]}
                                    for name in fc.FEATURES_6},
        "target_used": False,
        "heldout_used": False,
        "selection_limitation": (
            "Il posterior addestrato e condizionato al sottoinsieme che supera il QC "
            "(posterior condizionata al simulatore valido): il significato e la "
            "selezione vanno dichiarati, non trattati come campionamento uniforme."),
    }
    _json(out_dir / "stage_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Staging del dataset AutoMIND in streaming.")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--member", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-csv-bytes", type=int, default=None)
    args = parser.parse_args(argv)

    def progress(rows, accepted):
        if rows % 100000 == 0:
            print("Righe lette: " + str(rows) + " | accettate: " + str(accepted), flush=True)

    report = stage(args.zip, args.member, args.out, progress, args.expected_csv_bytes)
    print(json.dumps(report["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
