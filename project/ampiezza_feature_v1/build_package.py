"""Pacchetto locale: rilevatori copiati con hash verificato, script LF, SHA256SUMS, ZIP."""
import hashlib
import json
import zipfile
from pathlib import Path

package = Path(__file__).resolve().parent
root = package.parents[1]
sources = {name: f'project/pilota_v42_posterior_v1/{name}'
           for name in ('detector_v2.py', 'detector_v4.py', 'detector_v41.py', 'detector_v42.py', 'procedura.py')}
provenance = {}
for name, source in sources.items():
    a = (root / source).read_bytes()
    if a != (package / name).read_bytes():
        raise ValueError('Sorgente copiato diverso: ' + name)
    provenance[name] = dict(source=source, sha256=hashlib.sha256(a).hexdigest())
(package / 'FROZEN_SOURCES.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
for path in package.iterdir():
    if path.is_file() and path.name not in sources and path.name != 'SHA256SUMS' and path.suffix != '.pyc':
        text = path.read_text(encoding='utf-8').replace('\r\n', '\n')
        path.write_bytes((text.rstrip('\n') + '\n').encode('utf-8'))
files = sorted(p for p in package.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
(package / 'SHA256SUMS').write_bytes(('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.name
                                                for p in files) + '\n').encode())
target = root / 'outputs' / f'{package.name}.zip'
with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(package.iterdir()):
        if p.is_file():
            z.write(p, arcname=package.name + '/' + p.name)
print(target)
print('SHA256', hashlib.sha256(target.read_bytes()).hexdigest())
