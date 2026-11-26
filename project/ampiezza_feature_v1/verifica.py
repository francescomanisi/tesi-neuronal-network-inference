import hashlib
from pathlib import Path
import sys

p=Path(__file__).resolve().parent
listed=set()
for line in (p/'SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    target=p/name
    if target.parent!=p:raise ValueError('Unsafe manifest path')
    if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('Hash mismatch '+name)
    listed.add(name)
actual={f.name for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS'}
if actual!=listed:raise ValueError('Manifest file list mismatch')
print('Manifest OK:',len(listed),'files')
