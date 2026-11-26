"""Verify every delivered source before snapshot/submission and inside the job."""
from pathlib import Path
import hashlib
import json


def verify(root=None):
    root=Path(root or Path(__file__).resolve().parent).resolve()
    manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())
    for name,sha in manifest['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError('File mancante o modificato: '+name)
    print(f"Pacchetto verificato: {len(manifest['files'])} file")


if __name__=='__main__':verify()
