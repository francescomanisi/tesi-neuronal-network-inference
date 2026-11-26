"""Freeze verified engine, input weights/data and evaluation options before Slurm."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze(source,out,op):
    source=Path(source).resolve();out=Path(out).resolve()
    if not out.is_relative_to(ROOT/'runs') or out.exists():raise ValueError('Choose a new run inside this package/runs')
    if (source/'STATUS.txt').read_text().strip()!='complete':raise ValueError('Source run is not complete')
    needed={'dataset.npz':'data/dataset.npz','data_manifest.json':'data/manifest.json','posterior.pt':'model/posterior.pt','training.json':'model/training.json'}
    for name in needed.values():
        if not (source/name).is_file():raise FileNotFoundError(name)
    files=json.loads((ROOT/'MANIFEST_SHA256.json').read_text())['files']
    for name,h in files.items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=h:raise ValueError('Package file missing/modified: '+name)
    print(f'Package verified: {len(files)} files')
    out.mkdir(parents=True)
    code=out/'code';code.mkdir()
    for name in files:
        q=code/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,q)
    shutil.copy2(ROOT/'MANIFEST_SHA256.json',code/'MANIFEST_SHA256.json')
    inputs=out/'inputs';inputs.mkdir()
    for dest,src in needed.items():shutil.copy2(source/src,inputs/dest)
    (inputs/'options.json').write_text(json.dumps(op,indent=2)+'\n',encoding='utf-8')
    m=dict(source_run=str(source),files={p.name:sha(p) for p in inputs.iterdir() if p.is_file()})
    (inputs/'INPUT_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    (out/'STATUS.txt').write_text('prepared\n',encoding='utf-8')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-run',required=True);p.add_argument('--out',required=True)
    for name,value in [('targets',16),('draws',8),('repeats',4),('oracle',16),('calibration-cases',0),('calibration-draws',512)]:p.add_argument('--'+name,type=int,default=value)
    a=p.parse_args()
    from experiment import options
    op=options(a.targets,a.draws,a.repeats,a.oracle,a.calibration_cases,a.calibration_draws)
    print(freeze(a.source_run,a.out,op))
