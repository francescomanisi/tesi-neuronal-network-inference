"""Build deterministic manifest, preserving every frozen source byte."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

p=Path(__file__).resolve().parent;root=p.parents[1]
frozen=json.loads((p/'FROZEN_SOURCES.json').read_text())
for name,info in frozen.items():
    if hashlib.sha256((p/name).read_bytes()).hexdigest()!=info['sha256']:raise ValueError('Frozen hash: '+name)
    if (root/info['source']).read_bytes()!=(p/name).read_bytes():raise ValueError('Frozen source changed: '+name)
for f in p.iterdir():
    if f.is_file() and f.name not in frozen and f.name!='SHA256SUMS':
        txt=f.read_text(encoding='utf-8').replace('\r\n','\n')
        f.write_bytes((txt.rstrip('\n')+'\n').encode('utf-8'))
for f in p.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=f.name)
files=sorted(f for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS')
(p/'SHA256SUMS').write_bytes(('\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in files)+'\n').encode())
target=root/'outputs'/(p.name+'.zip')
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.iterdir()):
        if f.is_file():z.write(f,p.name+'/'+f.name)
print(target);print('SHA256',hashlib.sha256(target.read_bytes()).hexdigest())
