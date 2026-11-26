"""Contracts shared by preparation, simulation, fitting and reporting."""
import os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(1,str(ROOT/'engine'))
from pilot_core import read,hash_value,save_npz,lock,wilson
from core import canonical,digest,identity,physical,prior_unit,write_json,simulate,build,defaults,binary
from shape_summary import NAMES,BASE_NAMES,PHASE,extract37,plotted,transform

def verify_package(root=ROOT):
    mf=read(root/'MANIFEST_SHA256.json')
    for rel,sha in mf['files'].items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or digest(p)!=sha:raise ValueError('Package changed: '+rel)
        if rel.endswith('.sh') and b'\r' in p.read_bytes():raise ValueError('Script must have LF endings: '+rel)
    return digest(root/'MANIFEST_SHA256.json')

def bundle(out):
    out=Path(out).resolve();inp=out/'inputs';mf=read(inp/'INPUT_MANIFEST.json')
    for rel,sha in mf['files'].items():
        p=(inp/rel).resolve()
        if not p.is_relative_to(inp) or digest(p)!=sha:raise ValueError('Frozen input changed: '+rel)
    contract=read(inp/'contract.json');plan=read(inp/'plan.json')
    if mf['signature']!=hash_value(dict(files=mf['files'],package_sha256=verify_package())):raise ValueError('Frozen signature mismatch')
    return contract,plan,mf['signature']

def compiler(out):
    if not (ROOT/'engine/bin'/('aggregate.exe' if os.name=='nt' else 'aggregate')).exists():build()
    evidence=read(ROOT/'engine/bin/build.json')
    if evidence['source_hashes']!={f.name:digest(f) for f in (ROOT/'engine/source').glob('*.c')}:raise ValueError('Compiler source mismatch')
    for row in evidence['commands']:
        name=Path(row['command'][row['command'].index('-o')+1]).stem
        if digest(binary(name))!=row['sha256']:raise ValueError('Binary modified')
    write_json(Path(out)/'compiler_build.json',evidence);defaults()

def indices(arm):
    if arm in ['base18','legacy4']:return np.arange(18)
    if arm=='forma37':return np.arange(37)
    raise ValueError('Unknown arm')

def distances(features,observed,std):
    z=(transform(features)-transform(observed))/np.asarray(std)
    return {name:np.sqrt(np.mean(z[...,jj]**2,axis=-1)) for name,jj in [('all37',np.arange(37)),('base18',np.arange(18)),('profile19',np.arange(18,37))]}

def selected_test_ids(features,test_ids,n_iid,n_burst):
    iid=list(map(int,test_ids[:n_iid]));burst=[int(i) for i in test_ids if int(i) not in iid and features[i,16]>0 and features[i,17]>0][:n_burst]
    return [dict(id=i,group='iid') for i in iid]+[dict(id=i,group='burst_cv_subset') for i in burst]
