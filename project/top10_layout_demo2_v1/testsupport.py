#!/usr/bin/env python3
"""Cartelle temporanee per i test, con un ripiego dichiarato.

`tempfile.mkdtemp()` funziona ovunque, ma in alcuni ambienti sandbox la creazione
di SOTTOCARTELLE dentro la directory di sistema temporanea viene rifiutata. Qui si
prova la directory di sistema e, se le sottocartelle non sono creabili, si usa una
cartella `tmp/pilota_v42_posterior_tests` accanto al progetto (o `PILOTA_TEST_TMP`
se definita dal launcher). Nessun test usa il proprio spazio di lavoro per dati
reali: sono solo fixture sintetiche.
"""
import os
from pathlib import Path
import shutil
import tempfile

OVERRIDE_ENV = "PILOTA_TEST_TMP"
FALLBACK_DIRNAME = "pilota_v42_tests"


def _nested_writable(root):
    probe = Path(root) / "_write_probe" / "nested"
    try:
        probe.mkdir(parents=True, exist_ok=True)
        probe.rmdir()
        probe.parent.rmdir()
        return True
    except OSError:
        return False


def base_directory():
    """Directory base per le fixture dei test (sistema, override o accanto al progetto)."""
    override = os.environ.get(OVERRIDE_ENV)
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path
    candidate = tempfile.mkdtemp(prefix="pilota_probe_")
    if _nested_writable(candidate):
        shutil.rmtree(candidate, ignore_errors=True)
        return Path(tempfile.gettempdir())
    shutil.rmtree(candidate, ignore_errors=True)
    fallback = Path(__file__).resolve().parent.parent.parent / "tmp" / FALLBACK_DIRNAME
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def temporary_directory(prefix="pilota_test_"):
    """Nuova cartella temporanea in cui le sottocartelle sono creabili."""
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base_directory())))


def cleanup(path):
    shutil.rmtree(path, ignore_errors=True)
