#!/usr/bin/env python3
"""Verifica SHA256 dei file del pacchetto prima della sottomissione.

Copia congelata di project/controllo_training_originale/verifica_pacchetto.py
(hash in FROZEN_SOURCES.json). Il file SHA256SUMS non elenca SHA256SUMS stesso.
"""
import hashlib
from pathlib import Path
import sys


def verify(root):
    root = Path(root).resolve()
    lines = (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in lines:
        expected, name = line.split('  ', 1)
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError('File mancante o percorso inatteso: ' + name)
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != observed:
            raise ValueError('File modificato o danneggiato: ' + name)
    print(f'Pacchetto integro: {len(lines)} file verificati.')


if __name__ == '__main__':
    verify(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
