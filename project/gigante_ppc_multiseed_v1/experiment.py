"""Predeclared synthetic PPC: known theta, posterior and prior, with nested seeds."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'engine'))
from core import base_params, build, canonical, digest, identity, physical, prior_unit, simulate, to_unit, write_json
from features import extract, transform, NAMES


class AlreadyRunningError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def options(targets=16, draws=8, repeats=4, oracle=16, calibration_cases=0, calibration_draws=512):
    vals = [targets, draws, repeats, oracle, calibration_cases, calibration_draws]
    if any(type(x) is not int for x in vals):
        raise ValueError('Integer budgets required')
    if not (1<=targets<=32 and 2<=draws<=32 and 2<=repeats<=16 and 2<=oracle<=64 and 0<=calibration_cases<=1024 and 64<=calibration_draws<=4096):
        raise ValueError('Budget outside explicit supported bounds')
    return dict(targets=targets,draws=draws,repeats=repeats,oracle=oracle,calibration_cases=calibration_cases,calibration_draws=calibration_draws,
                protocol='first heldout IDs, plus separately reported exact base point; no fit-based selection',schema=1)


@contextmanager
def lock(path):
    """OS-held lock releases on process death; stale files do not block resuming."""
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as f:
        f.seek(0,os.SEEK_END)
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:raise AlreadyRunningError('Experiment already running') from exc
        else:
            import fcntl
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:raise AlreadyRunningError('Experiment already running') from exc
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


def inputs(folder):
    import torch
    torch.set_num_threads(2)
    folder=Path(folder)
    m=read(folder/'INPUT_MANIFEST.json')
    for name,h in m['files'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or digest(p)!=h:raise ValueError('Input changed: '+name)
    d=np.load(folder/'dataset.npz',allow_pickle=False)
    dm=read(folder/'data_manifest.json')
    ck=torch.load(folder/'posterior.pt',weights_only=True,map_location='cpu')
    c=ck['config']
    if dm['status']!='complete' or dm['identity']!=identity(c) or ck['identity']!=identity(c) or canonical(dm['config'])!=canonical(c):raise ValueError('Dataset/model/engine identity mismatch')
    if ck['feature_names']!=NAMES or dm['feature_names']!=NAMES:raise ValueError('Feature contract changed')
    if len(d['seed'])!=dm['n'] or len(np.unique(d['seed']))!=len(d['seed']):raise ValueError('Invalid dataset seed identities')
    if d['features'].shape!=(dm['n'],len(NAMES)) or d['unit'].shape!=(dm['n'],len(c['free'])) or np.any(d['unit']<=0) or np.any(d['unit']>=1):raise ValueError('Invalid dataset shape/support')
    if not np.isfinite(d['features']).all() or not np.isfinite(d['theta']).all():raise ValueError('Nonfinite dataset')
    for split,key in [('train','training_ids'),('validation','validation_ids'),('test','test_ids')]:
        ids=np.asarray(ck[key],dtype=int)
        if len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=len(d['seed'])) or np.any(d['split'][ids]!=split):raise ValueError('Invalid circuit split: '+split)
    if set(ck['test_ids'])!=set(np.flatnonzero(d['split']=='test')):raise ValueError('Incomplete test identity')
    np.testing.assert_allclose(physical(c,d['unit']),d['theta'],rtol=1e-12,atol=1e-12)
    op=read(folder/'options.json');options(**{k:op[k] for k in ['targets','draws','repeats','oracle','calibration_cases','calibration_draws']})
    if op['targets']>len(ck['test_ids']):raise ValueError('Not enough heldout targets')
    return c,d,ck,op,m


def make_targets(c,d,op):
    ids=np.flatnonzero(d['split']=='test')[:op['targets']]
    targets=[dict(key=f'test_{int(i):06d}',dataset_id=int(i),kind='heldout',theta=d['theta'][i].tolist(),observed_seed=int(d['seed'][i]),expected_features=d['features'][i].tolist()) for i in ids]
    p=base_params(c)
    targets.append(dict(key='reference',dataset_id=None,kind='reference',theta=[p[k] for k in c['free']],observed_seed=600022,expected_features=None))
    return targets


def seed_stream(excluded,start=90_000_000):
    used=set(map(int,excluded));next_seed=start
    while True:
        while next_seed in used:next_seed+=1
        if next_seed>=2**31:raise ValueError('Safe C seed range exhausted')
        s=next_seed;used.add(s);next_seed+=1;yield s


def plan(c,d,ck,op,folder):
    from posterior import flow_for, sample
    net=flow_for(c);net.load_state_dict(ck['state']);net.eval()
    targets=make_targets(c,d,op)
    tasks=[];seeds=seed_stream(set(map(int,d['seed']))|{t['observed_seed'] for t in targets})
    # Reproduce observations first. Their full duration/config/seed match the source.
    for t in targets:
        a,meta=simulate(c,t['theta'],t['observed_seed'])
        s,inf,_=extract(a,c)
        if t['expected_features'] is not None:np.testing.assert_allclose(s,t['expected_features'],rtol=1e-10,atol=1e-10,err_msg='Observation not reproducible from labelled theta/seed')
        t.update(observed_features=s.tolist(),observed_info=inf,observation_seconds=meta['seconds'])
        target_dir=Path(folder)/'targets'/t['key'];target_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target_dir/'observation.npz',a=a)
        u=sample(net,ck,s,op['draws'],81_000_000+int(t['dataset_id'] if t['dataset_id'] is not None else 1_000_000))
        pu=prior_unit(c,op['draws'],np.random.default_rng(82_000_000+int(t['dataset_id'] if t['dataset_id'] is not None else 1_000_000)))
        t['posterior_theta']=physical(c,u).tolist();t['prior_theta']=physical(c,pu).tolist()
        for arm,thetas,reps in [('oracle',[t['theta']],op['oracle']),('posterior',t['posterior_theta'],op['repeats']),('prior',t['prior_theta'],op['repeats'])]:
            for draw,theta in enumerate(thetas):
                for rep in range(reps):
                    task=dict(target=t['key'],arm=arm,draw=draw,repeat=rep,theta=theta,seed=next(seeds),save_full=(rep==0 and draw<2) or (arm=='oracle' and rep<2))
                    task['key']=f'{t["key"]}_{arm}_d{draw:02d}_r{rep:02d}'
                    tasks.append(task)
    return targets,tasks


def available_summary(rows,j):
    flags={6:15,7:16,**{i:17 for i in range(8,15)}}
    values=[r['features'][j] for r in rows if j not in flags or r['features'][flags[j]]>0]
    return dict(n_total=len(rows),n_available=len(values),q05_q50_q95=np.quantile(values,[.05,.5,.95]).tolist() if values else None)


def variance_parts(rows,j):
    """Balanced nested seeds; missing features require whole valid groups."""
    groups={}
    flags={6:15,7:16,**{i:17 for i in range(8,15)}}
    for r in rows:groups.setdefault(r['draw'],[]).append(r)
    good=[rr for rr in groups.values() if all(j not in flags or x['features'][flags[j]]>0 for x in rr)]
    if len(good)<2 or len({len(g) for g in good})!=1:return dict(n_groups=len(good),within=None,between_corrected=None,note='Insufficient balanced fully available parameter groups')
    a=np.log1p([[r['features'][j] for r in rr] for rr in good]);R=a.shape[1]
    within=float(np.var(a,axis=1,ddof=1).mean())
    between=float(np.var(a.mean(axis=1),ddof=1)-within/R)
    return dict(n_groups=len(good),repeats=R,within=within,between_corrected=between,scale='log1p feature',negative_component_unresolved=between<0,note='Between-group mean variance minus within/R. Negative estimates retained; no proof that parameter variance is zero. For missing features, conditional on fully available groups only.')


def summarize(targets,rows,ck):
    summary=[]
    for t in targets:
        tr=[r for r in rows if r['target']==t['key']]
        arms={}
        for arm in ['oracle','posterior','prior']:
            rr=[r for r in tr if r['arm']==arm]
            arms[arm]=dict(n=len(rr),mean_distance=float(np.mean([r['distance'] for r in rr])),median_distance=float(np.median([r['distance'] for r in rr])),features={NAMES[j]:available_summary(rr,j) for j in range(len(NAMES))})
            if arm!='oracle':arms[arm]['variance_parts']={NAMES[j]:variance_parts(rr,j) for j in [0,3,6,7,8]}
        summary.append(dict(target=t['key'],kind=t['kind'],observed_features=t['observed_features'],arms=arms))
    test=[s for s in summary if s['kind']=='heldout']
    diff=np.array([s['arms']['posterior']['mean_distance']-s['arms']['prior']['mean_distance'] for s in test])
    rng=np.random.default_rng(20261022);boot=diff[rng.integers(len(diff),size=(10000,len(diff)))].mean(1)
    return dict(targets=summary,aggregate_heldout=dict(n_targets=len(test),posterior_lower_mean_distance_than_prior=int((diff<0).sum()),mean_posterior_minus_prior=float(diff.mean()),case_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),median_target_mean_distance={arm:float(np.median([s['arms'][arm]['mean_distance'] for s in test])) for arm in ['oracle','posterior','prior']},note='Descriptive paired bootstrap over targets, not over repeated seeds. Reference excluded. Single trained network; training variability not assessed.'),distance='RMS of original 18 log1p features, standardized with frozen training scaler; missing-feature indicators retained. Not accuracy or morphology-specific distance.')


def calibrate(c,d,ck,op):
    from posterior import flow_for, sample
    net=flow_for(c);net.load_state_dict(ck['state']);net.eval()
    ids=np.flatnonzero(d['split']=='test')
    if op['calibration_cases']:ids=ids[:op['calibration_cases']]
    cover={str(x):[] for x in [.5,.8,.9]};err=[];prior=[];width=[];ranks=[]
    for i in ids:
        u=sample(net,ck,d['features'][i],op['calibration_draws'],83_000_000+int(i));truth=d['unit'][i]
        err.append(abs(np.median(u,axis=0)-truth));prior.append(abs(.5-truth))
        width.append(np.quantile(u,.95,axis=0)-np.quantile(u,.05,axis=0));ranks.append((u<truth).sum(0))
        for level in [.5,.8,.9]:
            lo,hi=np.quantile(u,[(1-level)/2,1-(1-level)/2],axis=0);cover[str(level)].append((truth>=lo)&(truth<=hi))
    return dict(n_cases=len(ids),draws_per_case=op['calibration_draws'],test_ids=ids.tolist(),names=list(c['free']),coverage={k:np.mean(v,axis=0).tolist() for k,v in cover.items()},mean_abs_error_median_prior_units=np.mean(err,axis=0).tolist(),prior_mean_abs_error_median_prior_units=np.mean(prior,axis=0).tolist(),mean90_width_prior_units=np.mean(width,axis=0).tolist(),ranks=np.array(ranks).tolist(),note='Marginal synthetic calibration only; prior-like posteriors can cover well without learning. Same fixed trained network.')


def execute(input_dir,out,workers=4):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if not 1<=workers<=16:raise ValueError('Workers 1..16')
    with lock(out/'execution.lock'):
        start=time.perf_counter()
        c,d,ck,op,im=inputs(input_dir)
        signature=hashlib.sha256(canonical(dict(inputs=im,options=op,code={p.name:digest(p) for p in [ROOT/'experiment.py',ROOT/'render.py']})).encode()).hexdigest()
        mf=out/'experiment_manifest.json'
        previous=read(mf) if mf.exists() else None
        if previous and previous['signature']!=signature:raise ValueError('Resume refused: model/data/options/code changed')
        (out/'STATUS.txt').write_text('running\n',encoding='utf-8')
        try:
            if not (ROOT/'engine/bin'/('aggregate.exe' if os.name=='nt' else 'aggregate')).exists():build()
            planned=out/'plan.json'
            if planned.exists():
                p=read(planned)
                if p['signature']!=signature:raise ValueError('Plan identity mismatch')
                targets,tasks=p['targets'],p['tasks']
            else:
                targets,tasks=plan(c,d,ck,op,out)
                write_json(planned,dict(signature=signature,targets=targets,tasks=tasks))
            manifest=dict(signature=signature,status='running',options=op,n_targets=len(targets),n_new_replications=len(tasks),n_observation_reproductions=len(targets),total_planned_simulations=len(tasks)+len(targets),identity=identity(c),source=im['source_run'],workers=workers)
            write_json(mf,manifest)
            print(f'Planned {len(targets)} targets; {len(tasks)} new seed replications; no training',flush=True)
            row_dir=out/'rows';row_dir.mkdir(exist_ok=True)
            def run(task):
                rowfile=row_dir/(task['key']+'.json');target=next(t for t in targets if t['key']==task['target'])
                if rowfile.exists():
                    r=read(rowfile)
                    if r['signature']!=signature or any(r[k]!=task[k] for k in ['seed','theta','target','arm','draw','repeat']):raise ValueError('Cached result identity mismatch')
                    for field in ['shape_file','full_trace']:
                        if r.get(field) and not (out/r[field]).is_file():raise ValueError('Missing cached trace: '+r[field])
                    return r
                a,meta=simulate(c,task['theta'],task['seed']);v,inf,(tt,_,xx)=extract(a,c)
                if any(meta['params'][k]!=task['theta'][j] for j,k in enumerate(c['free'])):raise ValueError('Simulator parameter mismatch')
                r=dict(task,signature=signature,features=v.tolist(),seconds=meta['seconds'],n_intervals=inf['n_intervals'],few_intervals=inf['cv_few_intervals'],distance=float(np.sqrt(np.mean(((transform(v)-transform(target['observed_features']))/ck['std'])**2))),shape_file=None,full_trace=None)
                td=out/'targets'/task['target'];td.mkdir(parents=True,exist_ok=True)
                events=[e for e in inf['events'] if not e['left_censored'] and not e['right_censored']]
                if events:
                    e=sorted(events,key=lambda e:e['duration_s'])[len(events)//2];keep=(tt>=e['peak_s']-.5)&(tt<=e['peak_s']+2.5)
                    shape_path=td/(task['key']+'_shape.npz');np.savez_compressed(shape_path,t=tt[keep]-e['peak_s'],rate=xx[keep],base=inf['baseline_hz'],height=e['height_hz'])
                    r['shape_file']=str(shape_path.relative_to(out)).replace('\\','/')
                if task['save_full']:
                    trace=td/(task['key']+'_full.npz');np.savez_compressed(trace,a=a);r['full_trace']=str(trace.relative_to(out)).replace('\\','/')
                write_json(rowfile,r);return r
            completed=0;results=[]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs=[pool.submit(run,t) for t in tasks]
                for fut in as_completed(jobs):
                    results.append(fut.result());completed+=1
                    if completed%20==0 or completed==len(tasks):
                        write_json(out/'progress.json',dict(completed=completed,total=len(tasks),elapsed_session_s=time.perf_counter()-start))
                        print(f'{completed}/{len(tasks)} replications complete',flush=True)
            results=sorted(results,key=lambda r:r['key'])
            if len({r['key'] for r in results})!=len(tasks):raise ValueError('Duplicate task result')
            write_json(out/'summary.json',summarize(targets,results,ck))
            cal=out/'calibration.json'
            if not cal.exists():write_json(cal,calibrate(c,d,ck,op))
            with (out/'replications.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['target','arm','draw','repeat','seed','distance','n_intervals','few_intervals']+list(c['free'])+NAMES)
                for r in results:w.writerow([r[k] for k in ['target','arm','draw','repeat','seed','distance','n_intervals','few_intervals']]+r['theta']+r['features'])
            from render import render
            render(out,c,targets,results)
            manifest.update(status='complete',wall_this_session_s=time.perf_counter()-start,sum_replication_subprocess_wall_s=sum(r['seconds'] for r in results),sum_observation_subprocess_wall_s=sum(t['observation_seconds'] for t in targets))
            write_json(mf,manifest);(out/'STATUS.txt').write_text('complete\n',encoding='utf-8')
            print(json.dumps(manifest,indent=2),flush=True)
            return manifest
        except BaseException as exc:
            (out/'STATUS.txt').write_text(f'failed: {type(exc).__name__}: {exc}\n',encoding='utf-8')
            write_json(out/'failure.json',dict(type=type(exc).__name__,error=str(exc),policy='Failure is not silent activity; cached complete rows may be resumed unchanged.'))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    try:execute(args.inputs,args.out,args.workers)
    except AlreadyRunningError as exc:
        print(str(exc),file=sys.stderr);raise SystemExit(73)
