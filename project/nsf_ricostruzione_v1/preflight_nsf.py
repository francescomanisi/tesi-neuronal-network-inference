#!/usr/bin/env python3
"""Preflight leggero sul nodo di login: nessun CSV completo, nessun addestramento.

Verifica prima di consumare ore di coda:

- integrita del pacchetto (SHA256 + terminatori LF);
- presenza, dimensione e SHA256 degli archivi; header del CSV di training letto
  dalla PRIMA riga (mai il CSV da 7.8 GB);
- hash del prior, del posterior ufficiale e del dizionario di analisi originale;
- presenza degli spike del riferimento Demo 2 e dell'environment del benchmark
  che fissa l'hash di `automind.utils.analysis_utils`;
- import reali di AutoMIND, Brian2, torch, sbi e matplotlib.

Qualunque controllo mancante e un errore esplicito: nessun percorso "best effort".
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import feature_contract as fc
import official_control
import prior_guard
import table_io
import target_recompute
import verifica_pacchetto


def check(base, package, prior, prior_sha256, official_posterior,
          official_posterior_sha256, params, check_imports=True, reference=None):
    base = Path(base).resolve()
    package = Path(package).resolve()
    report = {"base": str(base), "package": str(package), "checks": {}, "ok": False}
    verifica_pacchetto.verify(package)
    report["checks"]["package_sha256"] = "verificato"

    manifest = json.loads((package / "ARCHIVES.json").read_text(encoding="utf-8"))
    for name, entry in manifest.items():
        path = base / name
        if not path.is_file():
            raise FileNotFoundError("Archivio assente: " + str(path))
        observed = path.stat().st_size
        if observed != entry["bytes"]:
            raise ValueError("Dimensione diversa dall'atteso per " + name + ": " +
                             str(observed))
        header, delimiter = table_io.read_header(path, entry["csv"])
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(entry["csv"])
            if info.file_size != entry["csv_bytes"]:
                raise ValueError("Dimensione del CSV nello ZIP diversa per " + name)
        missing = [column for column in fc.REQUIRED_COLUMNS if column not in header]
        if missing:
            raise ValueError("Schema sorgente incompleto in " + name + ": " +
                             ", ".join(missing[:8]))
        report["checks"][name] = {"bytes": observed, "csv_bytes": entry["csv_bytes"],
                                  "delimiter": delimiter, "columns": len(header),
                                  "schema_ok": True}

    for label, path, expected in (
            ("prior", Path(prior), prior_sha256),
            ("official_posterior", Path(official_posterior), official_posterior_sha256),
            ("analysis_params", Path(params), target_recompute.PARAMS_SHA256)):
        if not path.is_file():
            raise FileNotFoundError(label + " assente: " + str(path))
        if not expected:
            raise ValueError("Hash obbligatorio assente per " + label)
        observed = prior_guard.sha256(path)
        if observed != expected:
            raise ValueError("SHA256 di " + label + " diverso dall'atteso: " + observed)
        report["checks"][label] = {"path": str(path), "sha256": observed,
                                   "matches_expected": True}

    spikes = Path(reference) if reference else (
        base / target_recompute.BENCHMARK / "target" / "spikes_seconds.pickle")
    environment = base / target_recompute.BENCHMARK / "provenance" / "environment.json"
    if not spikes.is_file():
        fallback = base / target_recompute.NATIVE_RECORDING
        if not fallback.is_file():
            raise FileNotFoundError("Spike del riferimento Demo 2 assenti: " + str(spikes))
        spikes = fallback
    if not environment.is_file():
        raise FileNotFoundError("Environment del benchmark assente: " + str(environment))
    recorded = json.loads(environment.read_text(encoding="utf-8"))
    analysis_hash = recorded.get("modules", {}).get(
        "automind.utils.analysis_utils", {}).get("sha256")
    if not analysis_hash:
        raise ValueError("Hash di automind.utils.analysis_utils assente dal benchmark")
    report["checks"]["reference"] = {
        "spikes": str(spikes), "benchmark_environment": str(environment),
        "recorded_analysis_utils_sha256": analysis_hash,
        "expected_official_posterior_sha256": official_control.OFFICIAL_POSTERIOR_SHA256}

    if check_imports:
        import brian2  # noqa: F401
        import automind  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils  # noqa: F401
        from automind.analysis import spikes_summary  # noqa: F401
        import torch  # noqa: F401
        import sbi  # noqa: F401
        from sbi.inference import SNPE  # noqa: F401
        import matplotlib  # noqa: F401
        report["checks"]["imports"] = "AutoMIND, Brian2, torch, sbi e matplotlib importabili"
    else:
        report["checks"]["imports"] = "saltati (--no-imports)"
    report["ok"] = True
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preflight del pacchetto NSF.")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--official-posterior", required=True, type=Path)
    parser.add_argument("--official-posterior-sha256", required=True)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--no-imports", action="store_true")
    args = parser.parse_args(argv)
    report = check(args.base, args.package, args.prior, args.prior_sha256,
                   args.official_posterior, args.official_posterior_sha256, args.params,
                   check_imports=not args.no_imports, reference=args.reference)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
