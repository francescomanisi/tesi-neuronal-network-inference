"""IID prior predictive pairs with permanent circuit IDs and resumable per-row output."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,json,time
import numpy as np
from core import identity,physical,prior_unit,simulate,write_json
from features import extract,NAMES

def generate(c,out,n,workers=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    signature=identity(c);rng=np.random.default_rng(c['dataset_seed'])
    u=prior_unit(c,n,rng);theta=physical(c,u)
    seeds=np.random.default_rng(c['dataset_seed']+2).integers(1,2**31,size=n)
    if len(np.unique(seeds))!=n:raise ValueError('Seed collision: change dataset_seed explicitly')
    # Deterministic split by circuit ID, independent of n, so learning curves share test.
    split_rng=np.random.default_rng(c['dataset_seed']+1)
    splits=split_rng.choice(['train','validation','test'],n,p=[.7,.15,.15])
    manifest={'identity':signature,'config':c,'n':n,'schema':1,'prior':'IID uniform in declared linear/log coordinates','feature_names':NAMES,'seed_policy':'unique independent simulation seeds; circuit-level split','status':'started'}
    mf=out/'manifest.json'
    if mf.exists():
        old=json.loads(mf.read_text())
        if old['identity']!=signature or old['n']!=n:raise ValueError('Cannot resume with changed config/code/N: use a new output folder')
    write_json(mf,manifest)
    started=time.perf_counter()
    rows=out/'rows';rows.mkdir(exist_ok=True)
    def task(j):
        f=rows/f'{j:06d}.json'
        if f.exists():
            r=json.loads(f.read_text())
            if r['identity']!=signature or r['seed']!=int(seeds[j]) or not np.allclose(r['theta'],theta[j],rtol=0,atol=0):raise ValueError('row mismatch')
            return r
        a,meta=simulate(c,theta[j],int(seeds[j]));s,info,_=extract(a,c)
        if meta['params']['seed']!=int(seeds[j]) or any(meta['params'][k]!=theta[j,k_index] for k_index,k in enumerate(c['free'])):raise ValueError('Simulation parameter identity mismatch')
        r={'id':j,'identity':signature,'seed':int(seeds[j]),'split':str(splits[j]),'theta':theta[j].tolist(),'unit':u[j].tolist(),'features':s.tolist(),'seconds':meta['seconds'],'n_intervals':info['n_intervals'],'simulated_params':meta['params']}
        write_json(f,r)
        if j<8 or j%128==0:np.savez_compressed(out/f'trace_{j:06d}.npz',a=a)
        return r
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(task,range(n)))
    except Exception as e:
        write_json(out/'failure.json',{'error':str(e),'policy':'not a silent simulation; training prohibited until all planned rows complete'})
        raise
    np.savez_compressed(out/'dataset.npz',theta=theta,unit=u,features=np.array([r['features'] for r in results]),split=splits,seed=seeds)
    with (out/'dataset.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['id','seed','split']+list(c['free'])+NAMES)
        for r in results:w.writerow([r['id'],r['seed'],r['split']]+r['theta']+r['features'])
    manifest.update(status='complete',generation_wall_s=time.perf_counter()-started,sum_simulation_wall_s=sum(r['seconds'] for r in results),workers=workers,split_counts={k:int(sum(splits==k)) for k in ['train','validation','test']})
    write_json(mf,manifest);return manifest
