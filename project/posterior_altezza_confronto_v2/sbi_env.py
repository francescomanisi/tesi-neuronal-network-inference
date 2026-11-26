#!/usr/bin/env python3
"""Accesso a sbi/torch: import reali, nessun import finto, nessun ripiego muto.

La versione di sbi attesa e 0.22.0 (quella dell'ambiente HPC dichiarato nel
brief). Le funzioni qui non costruiscono reti e non addestrano nulla: servono solo
a fallire con un messaggio esplicito quando l'ambiente non e quello giusto.
"""
import inspect
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

SBI_VERSION_EXPECTED = "0.22.0"


class SbiUnavailable(RuntimeError):
    pass


def require_sbi():
    """Import reali di torch/sbi; errore esplicito se mancano."""
    try:
        import torch
        import sbi
        from sbi.inference import SNPE
    except ImportError as exc:
        raise SbiUnavailable(
            "sbi/torch non disponibili in questo ambiente: " + str(exc) +
            ". L'addestramento e il campionamento reali avvengono solo "
            "nell'ambiente HPC esistente.") from exc
    return {"torch": torch, "sbi": sbi, "SNPE": SNPE,
            "sbi_version": getattr(sbi, "__version__", "sconosciuta"),
            "snpe_init_signature": str(inspect.signature(SNPE.__init__))}


def environment_report():
    report = {"python": sys.version, "executable": sys.executable,
              "platform": platform.platform(), "packages": {}}
    for package in ("numpy", "pandas", "scipy", "torch", "sbi", "automind", "brian2",
                    "matplotlib"):
        try:
            report["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            report["packages"][package] = "non installato"
    try:
        modules = require_sbi()
        report["sbi_import_ok"] = True
        report["sbi_version"] = modules["sbi_version"]
        report["sbi_version_expected"] = SBI_VERSION_EXPECTED
        report["snpe_init_signature"] = modules["snpe_init_signature"]
    except SbiUnavailable as exc:
        report["sbi_import_ok"] = False
        report["sbi_error"] = str(exc)
    report["slurm"] = {key: value for key, value in os.environ.items()
                       if key.startswith("SLURM_")}
    return report


def write_environment(directory):
    report = environment_report()
    path = Path(directory) / "environment.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
    return report
