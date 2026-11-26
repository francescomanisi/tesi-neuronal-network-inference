"""Local packaging, LF scripts, exact vendored hashes and safe ZIP layout."""
import hashlib
import json
from pathlib import Path
import zipfile

package=Path(__file__).resolve().parent
root=package.parents[1]
sources={
    'detector_v4.py':'project/rilevatore_rete_utsa_v4/detector_v4.py',
    'detector_v2.py':'project/rilevatore_rete_utsa_v4/detector_v2.py',
    'detector_v41.py':'project/rilevatore_v41_v1/detector_v41.py',
    'detector_v42.py':'project/rilevatore_v42_dev/detector_v42.py',
    'spikes_summary_official.py':'work/automind_official_alignment/automind/analysis/spikes_summary.py',
    'analysis_utils_official.py':'work/automind_official_alignment/automind/utils/analysis_utils.py',
    'LICENSE_AUTOMIND.txt':'work/automind_official_alignment/LICENSE'}
provenance={}
for name,source in sources.items():
    a=(root/source).read_bytes();b=(package/name).read_bytes()
    if a!=b:raise ValueError('Vendored source mismatch '+name)
    provenance[name]=dict(source=source,sha256=hashlib.sha256(a).hexdigest())
(package/'FROZEN_SOURCES.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
for path in package.iterdir():
    if path.is_file() and path.name not in sources and path.name!='SHA256SUMS':
        text=path.read_text(encoding='utf-8').replace('\r\n','\n')
        path.write_bytes((text.rstrip('\n')+'\n').encode('utf-8'))
files=sorted(p for p in package.iterdir() if p.is_file() and p.name!='SHA256SUMS')
(package/'SHA256SUMS').write_bytes(('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name
                                          for p in files)+'\n').encode())
target=root/'outputs'/f'{package.name}.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(package.iterdir()):
        if p.is_file():z.write(p,arcname=package.name+'/'+p.name)
print(target)
print('SHA256',hashlib.sha256(target.read_bytes()).hexdigest())
