#!/usr/bin/env python3
"""Verifica SHA256 dei file del pacchetto prima della sottomissione.

Copia congelata di project/controllo_training_originale/verifica_pacchetto.py
(hash in FROZEN_SOURCES.json). Il file SHA256SUMS non elenca SHA256SUMS stesso.

v2: oltre all'hash viene verificato che ogni file elencato sia testo UTF-8 con
terminatori LF e con newline finale. Lo ZIP viene preparato con LF: un CRLF
accidentale (copia da ambiente Windows) viene rifiutato qui, non scoperto
sull'HPC.
"""
import hashlib
from pathlib import Path
import sys

TEXT_SUFFIXES = (".py", ".sh", ".slurm", ".json", ".md", ".txt", ".csv")


def check_text_file(path):
    """Rifiuta CRLF/CR e file senza newline finale; decodifica UTF-8."""
    data = path.read_bytes()
    index = data.find(b"\r\n")
    if index >= 0:
        raise ValueError("Terminatori CRLF nel file " + path.name + " all'offset " +
                         str(index) + ": il pacchetto deve usare LF.")
    if b"\r" in data:
        raise ValueError("Carattere CR isolato nel file " + path.name)
    if data and not data.endswith(b"\n"):
        raise ValueError("File senza newline finale: " + path.name)
    data.decode("utf-8")
    return len(data)


def verify(root):
    root = Path(root).resolve()
    lines = (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    checked = 0
    for line in lines:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        expected, name = line.split('  ', 1)
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError('File mancante o percorso inatteso: ' + name)
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != observed:
            raise ValueError('File modificato o danneggiato: ' + name)
        if path.suffix.lower() in TEXT_SUFFIXES or path.suffix == '':
            check_text_file(path)
        checked += 1
    print(f'Pacchetto integro: {checked} file verificati (SHA256 + terminatori LF).')
    return checked


if __name__ == '__main__':
    verify(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
