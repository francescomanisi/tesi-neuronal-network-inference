from pathlib import Path
import hashlib,zipfile,ast
ROOT=Path(__file__).resolve().parent
for p in ROOT.iterdir():
    if p.is_file() and p.name!='SHA256SUMS':
        text=p.read_text(encoding='utf-8').replace('\r\n','\n')
        p.write_bytes((text.rstrip('\n')+'\n').encode('utf-8'))
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'))
files=sorted(p for p in ROOT.iterdir() if p.is_file() and p.name!='SHA256SUMS')
(ROOT/'SHA256SUMS').write_bytes(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files).encode())
target=ROOT.parents[1]/'outputs/automind80_i23252_v1.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.iterdir()):
        if p.is_file():
            info=zipfile.ZipInfo(ROOT.name+'/'+p.name,date_time=(2026,10,14,0,0,0))
            info.external_attr=(0o100755 if p.suffix in ['.sh','.slurm'] else 0o100644)<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
print(target,hashlib.sha256(target.read_bytes()).hexdigest())
