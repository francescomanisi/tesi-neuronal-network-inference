"""Package integrity, including unchanged original engine."""
import hashlib,json
from pathlib import Path


def verify():
    root=Path(__file__).resolve().parent
    m=json.loads((root/'MANIFEST_SHA256.json').read_text())
    for name,h in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('Missing/modified file: '+name)
    print(f'Package verified: {len(m["files"])} files')


if __name__=='__main__':verify()
