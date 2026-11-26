#!/usr/bin/env python3
"""Preflight leggero sul nodo di login: nessun addestramento, nessun CSV completo.

Verifica prima di consumare ore di coda:
- integrita del pacchetto (SHA256SUMS);
- presenza e dimensione degli archivi e del membro CSV dentro gli ZIP;
- **schema sorgente**: l'header del CSV di training e di heldout contiene le colonne
  richieste dal contratto (si legge solo la prima riga, non il CSV da 7.8 GB);
- membri attesi nel pacchetto heldout;
- percorsi del target: spike del riferimento Demo 2 e environment del benchmark
  riuscito (usato per verificare l'hash di automind.utils.analysis_utils nel job);
- hash del prior fornito;
- import reali di AutoMIND, Brian2, torch e sbi.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import feature_contract as fc
import prior_guard
import table_io
import target_recompute
import verifica_pacchetto

HELDOUT_MEMBERS = (
    "heldout/3285553_MK1_params_dict_analysis_updated.pickle",
    "heldout/3285553_prior.pickle",
    "heldout/3285553_params_dict_default.pickle",
)


def check(base, package, prior, prior_sha256, check_imports=True, check_target=True):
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
            raise ValueError("Dimensione diversa dall'atteso per " + name + ": " + str(observed))
        member = entry["csv"]
        header, delimiter = table_io.read_header(path, member)
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member)
            if info.file_size != entry["csv_bytes"]:
                raise ValueError("Dimensione del CSV nello ZIP diversa per " + name)
        missing = [column for column in fc.REQUIRED_COLUMNS if column not in header]
        if missing:
            raise ValueError("Schema sorgente incompleto in " + name + ": " +
                             ", ".join(missing[:8]))
        report["checks"][name] = {"bytes": observed, "csv_bytes": entry["csv_bytes"],
                                  "delimiter": delimiter, "columns": len(header),
                                  "schema_ok": True}

    heldout = base / "heldout.zip"
    with zipfile.ZipFile(heldout) as archive:
        names = set(archive.namelist())
    missing_members = [member for member in HELDOUT_MEMBERS if member not in names]
    if missing_members:
        raise ValueError("Membri heldout mancanti: " + ", ".join(missing_members))
    report["checks"]["heldout_members"] = sorted(HELDOUT_MEMBERS)

    if check_target:
        spikes = base / target_recompute.BENCH / "target" / "spikes_seconds.pickle"
        environment = base / target_recompute.BENCH / "provenance" / "environment.json"
        if not spikes.is_file():
            raise FileNotFoundError("Spike del riferimento Demo 2 assenti: " + str(spikes))
        if not environment.is_file():
            raise FileNotFoundError("Environment del benchmark assente: " + str(environment))
        recorded = json.loads(environment.read_text(encoding="utf-8"))
        hashed = recorded.get("modules", {}).get("automind.utils.analysis_utils", {}).get("sha256")
        if not hashed:
            raise ValueError("Hash di automind.utils.analysis_utils assente dal benchmark")
        report["checks"]["target_paths"] = {"spikes": str(spikes),
                                           "benchmark_environment": str(environment),
                                           "recorded_analysis_utils_sha256": hashed}

    prior = Path(prior).resolve()
    if not prior.is_file():
        raise FileNotFoundError("Prior fornito assente: " + str(prior))
    observed = prior_guard.sha256(prior)
    if not prior_sha256:
        raise ValueError("Hash del prior obbligatorio: nessun pickle fidato senza hash noto")
    if observed != prior_sha256:
        raise ValueError("SHA256 del prior diverso dall'atteso: " + observed)
    report["checks"]["prior"] = {"path": str(prior), "sha256": observed,
                                 "matches_expected": True}

    if check_imports:
        import brian2  # noqa: F401
        import automind  # noqa: F401
        from automind.sim import b2_interface, runners  # noqa: F401
        from automind.utils import analysis_utils, data_utils, dist_utils  # noqa: F401
        from automind.analysis import spikes_summary  # noqa: F401
        import torch  # noqa: F401
        import sbi  # noqa: F401
        from sbi.inference import SNPE  # noqa: F401
        report["checks"]["imports"] = "AutoMIND, Brian2, torch e sbi importabili"
    else:
        report["checks"]["imports"] = "saltati (--no-imports)"
    report["ok"] = True
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preflight del pacchetto morfologico.")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--no-imports", action="store_true")
    parser.add_argument("--no-target", action="store_true")
    args = parser.parse_args(argv)
    report = check(args.base, args.package, args.prior, args.prior_sha256,
                   check_imports=not args.no_imports, check_target=not args.no_target)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
