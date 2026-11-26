"""Frozen source contracts, safe artifacts and no-gradient ensemble sampling."""
from __future__ import annotations
import hashlib,json,os,sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
# Keep pilot modules ahead of same-named utility scripts in the frozen engine.
sys.path.insert(1,str(ROOT/'engine'))
from core import canonical,digest,identity,physical,prior_unit,simulate,write_json
from features import NAMES,extract,transform

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def hash_value(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def save_npz(p,**values):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(p)

@contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if f.seek(0,os.SEEK_END)==0:f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as ex:raise RuntimeError('Run gia attivo; nessun risultato modificato') from ex
        try:yield
        finally:
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

def load_scaling(source,expected_signature):
    import torch
    from posterior import flow_for
    source=Path(source).resolve();m=read(source/'experiment_manifest.json')
    if (source/'STATUS.txt').read_text().strip()!='complete' or m['status']!='complete' or m['smoke']:
        raise ValueError('Serve il run scientifico scaling completo, non uno smoke')
    if m['signature']!=expected_signature or m['completed_simulation_rows']!=7520 or m['n_models']!=9:
        raise ValueError('Run scaling diverso da quello revisionato')
    with np.load(source/'data/dataset.npz',allow_pickle=False) as z:
        d={k:z[k].copy() for k in ['theta','unit','features','split','seed']}
    if d['unit'].shape!=(4096,4) or d['features'].shape!=(4096,18):raise ValueError('Dataset scaling inatteso')
    if not all(np.isfinite(d[k]).all() for k in ['theta','unit','features']):raise ValueError('Dataset non finito')
    ids=np.flatnonzero(d['split']=='train');iv=np.flatnonzero(d['split']=='validation')
    if len(ids)!=3785 or len(iv)!=163 or sum(d['split']=='test')!=148:raise ValueError('Split alterati')
    models=[];c=None;files=[]
    for name in ['n4096_s194','n4096_s4194','n4096_s8194']:
        folder=source/'models'/name;fit=read(folder/'FIT_MANIFEST.json');p=folder/'posterior.pt'
        if digest(p)!=fit['model_sha256']:raise ValueError('Checkpoint alterato: '+name)
        ck=torch.load(p,weights_only=True,map_location='cpu')
        if c is None:c=ck['config']
        if ck['identity']!=identity(c) or canonical(ck['config'])!=canonical(c) or ck['feature_names']!=NAMES:
            raise ValueError('Engine/config/feature incompatibili')
        if ck['training_ids']!=ids.tolist() or ck['validation_ids']!=iv.tolist():raise ValueError('ID del fit incompatibili')
        sourcehash=hash_value(dict(unit=d['unit'][ids].tolist(),features=d['features'][ids].tolist(),valunit=d['unit'][iv].tolist(),valfeatures=d['features'][iv].tolist()))
        if fit['contract']['data_hash']!=sourcehash:raise ValueError('Etichette sorgenti non corrispondono al fit')
        x=transform(d['features'][ids]);sd=x.std(0);sd[sd<1e-5]=1
        np.testing.assert_allclose(ck['mean'],x.mean(0),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(ck['std'],sd,rtol=1e-12,atol=1e-12)
        net=flow_for(c);net.load_state_dict(ck['state']);net.eval()
        if not all(torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Pesi non finiti')
        models.append((name,net,ck));files.append(p)
    np.testing.assert_allclose(physical(c,d['unit']),d['theta'],rtol=1e-13,atol=1e-13)
    if list(c['free'])!=['w_exc','w_inh','tau_STD','g_SFA'] or c['duration_s']!=200.:raise ValueError('Contratto inatteso')
    return c,d,models,files

def load_frozen_models(inp):
    import torch
    from posterior import flow_for
    inp=Path(inp);spec=read(inp/'contract.json');result=[]
    for name in spec['models']:
        ck=torch.load(inp/'models'/name/'posterior.pt',weights_only=True,map_location='cpu')
        if ck['identity']!=identity(spec['config']) or ck['feature_names']!=NAMES:raise ValueError('Checkpoint incompatibile')
        net=flow_for(spec['config']);net.load_state_dict(ck['state']);net.eval();result.append((name,net,ck))
    torch.set_num_threads(2)
    return result

def ensemble(models,features,per_component,seed):
    from posterior import sample
    arrays=[sample(net,ck,features,per_component,seed+17*i) for i,(_,net,ck) in enumerate(models)]
    # First six draws contain two from each of the three components.
    u=np.stack(arrays,axis=1).reshape(-1,4)
    components=np.tile(np.arange(len(models)),per_component)
    if not np.isfinite(u).all() or np.any(u<=0) or np.any(u>=1):raise ValueError('Campioni invalidi')
    return u,components

def check_bundle(inp):
    inp=Path(inp).resolve();manifest=read(inp/'INPUT_MANIFEST.json')
    for rel,sha in manifest['files'].items():
        p=(inp/rel).resolve()
        if not p.is_relative_to(inp) or not p.is_file() or digest(p)!=sha:raise ValueError('Input congelato alterato: '+rel)
    plan=read(inp/'plan.json');spec=read(inp/'contract.json')
    if manifest['signature']!=hash_value({'files':manifest['files'],'engine_identity':identity(spec['config'])}):
        raise ValueError('Firma input incompatibile')
    return spec,plan,manifest

def wilson(k,n):
    if n<=0:return [None,None]
    p=k/n;den=1+1.96**2/n;center=(p+1.96**2/(2*n))/den
    half=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/den
    return [max(0.,float(center-half)),min(1.,float(center+half))]

def distance(a,b,sd):return np.sqrt(np.mean(((transform(a)-transform(b))/np.asarray(sd))**2,axis=-1))

def trace_artifact(a,c):
    v,info,(t,y,x)=extract(a,c);n=5
    trace=np.column_stack([t.reshape(-1,n).mean(1),y.reshape(-1,n).mean(1),x.reshape(-1,n).mean(1)])
    good=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    if good:
        med=np.median([e['duration_s'] for e in good]);ev=min(good,key=lambda e:abs(e['duration_s']-med));anchor=ev['peak_s'];lo=ev['onset_s']-.25;hi=ev['end_s']+.5
    else:
        anchor=float(t[np.argmax(x)]);lo=anchor-.3;hi=anchor+1.5
    mask=(t>=lo)&(t<=hi)
    shape=np.column_stack([t[mask]-anchor,y[mask],x[mask]])
    return v,info,trace,shape
