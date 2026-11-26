"""Standard-library-only integrity check, including frozen scientific sources."""
import ast
import hashlib
import json
from pathlib import Path
import sys


def verify(folder):
    folder = Path(folder).resolve()
    manifest = folder/'SHA256SUMS'
    entries = {}
    for line in manifest.read_text(encoding='ascii').splitlines():
        digest, name = line.split('  ', 1)
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or rel.name != name:
            raise ValueError('Nome non valido nel manifest: '+name)
        if name in entries: raise ValueError('Voce duplicata nel manifest')
        entries[name] = digest
    actual = {p.name for p in folder.iterdir() if p.is_file() and p.name != manifest.name}
    if actual != set(entries): raise ValueError('Elenco file diverso dal manifest')
    for name, digest in entries.items():
        data = (folder/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest: raise ValueError('SHA256 diverso: '+name)
        if name.endswith(('.py', '.sh', '.slurm')):
            if b'\r' in data: raise ValueError('Terminatori non LF: '+name)
            if name.endswith('.py'): ast.parse(data.decode('utf8'), filename=name)
    spec = json.loads((folder/'PROTOCOLLO.json').read_text(encoding='utf8'))
    for name, digest in dict(spec['frozen_sha256'],**spec['new_rule_source_sha256']).items():
        if entries.get(name) != digest: raise ValueError('Modulo congelato diverso: '+name)
    all_tasks=spec['tasks']+spec['calibration_tasks']
    if len(spec['tasks']) != 165 or len(spec['calibration_tasks'])!=48 or len({t['task'] for t in all_tasks})!=213:
        raise ValueError('Protocollo: task duplicati o numero inatteso')
    if len({t['seed'] for t in all_tasks if t.get('evaluation_set') in ('calibration','validation_new','unlabelled_challenge')})!=115:
        raise ValueError('Sovrapposizione semi di calibrazione e verifica')
    return len(entries)


if __name__ == '__main__':
    print('Pacchetto integro: %d file, SHA256/AST/LF e moduli congelati verificati.' % verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent))
