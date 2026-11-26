"""Standard-library integrity check, excludes generated environments and runs."""
import hashlib,json
from pathlib import Path

def verify():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())
    for name,expected in manifest['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError('Missing/invalid path: '+name)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('Modified file: '+name)
    print(f'Package verified: {len(manifest["files"])} files')

if __name__=='__main__':verify()
