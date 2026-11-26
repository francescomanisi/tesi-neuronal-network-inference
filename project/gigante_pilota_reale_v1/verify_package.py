"""Read-only integrity checks. No downloads, installs or model execution."""
import hashlib,json
from pathlib import Path

def verify(root=None):
    root=Path(root or __file__).resolve()
    if root.is_file():root=root.parent
    data=json.loads((root/'MANIFEST_SHA256.json').read_text(encoding='utf-8'))
    for rel,sha in data['files'].items():
        f=(root/rel).resolve()
        if not f.is_relative_to(root) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=sha:raise ValueError('Pacchetto alterato: '+rel)
        if rel.endswith('.sh') and b'\r' in f.read_bytes():raise ValueError('Script non LF: '+rel)
    print(f"Pacchetto verificato: {len(data['files'])} file SHA256 + script LF",flush=True)
    return len(data['files'])

if __name__=='__main__':verify()
