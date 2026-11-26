"""Strict parameter-labelled rows, technical errors never relabelled as silence."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import time
import numpy as np
import common as c

def task_result(task,config,out,signature):
    out=Path(out);folder=out/'rows'/task['key'];record=folder/'row.json';tracefile=folder/'trace.npz';stamp=c.hash_value(dict(task=task,signature=signature))
    if record.exists():
        row=c.read(record)
        if row['stamp']!=stamp or row['task']!=task:raise ValueError('Cache contract changed: '+task['key'])
        if row.get('trace_sha256') and (not tracefile.exists() or c.digest(tracefile)!=row['trace_sha256']):raise ValueError('Trace changed: '+task['key'])
        v=np.asarray(row['features'])
        if v.shape!=(37,) or not np.isfinite(v).all() or np.any(v<0):raise ValueError('Invalid cached features')
        return row,True
    a,meta=c.simulate(config,task['theta'],task['seed'],dt_ms=task.get('dt_ms'),fast=task.get('fast'))
    if meta['seed']!=task['seed'] or any(meta['params'][k]!=task['theta'][j] for j,k in enumerate(config['free'])):raise ValueError('Simulated labels differ from plan')
    v,info,(t,y,x)=c.extract37(a,config)
    save=bool(task.get('save_trace') or task.get('phase')=='ppc' or (task.get('split')=='test' and (task['test_index']<8 or v[16]>0)))
    row=dict(stamp=stamp,task=task,features=v.tolist(),seconds=meta['seconds'],simulated_params=meta['params'],n_intervals=info['n_intervals'],trace_sha256=None)
    if save:
        trace,shape=c.plotted(t,y,x,info);c.save_npz(tracefile,features=v,trace=trace,shape=shape)
        row.update(trace_sha256=c.digest(tracefile),detector=info)
    else:row['detector_summary']={k:info[k] for k in ['threshold_hz','baseline_hz','noise_hz','n_intervals','n_profiles']}
    c.write_json(record,row);return row,False

def run_tasks(tasks,config,out,signature,workers,phase):
    rows={};cached=0;started=time.perf_counter();c.defaults()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(task_result,t,config,out,signature) for t in tasks]
        for future in as_completed(futures):
            row,hit=future.result();rows[row['task']['key']]=row;cached+=hit
            if len(rows)%64==0 or len(rows)==len(tasks):
                progress=dict(phase=phase,completed=len(rows),total=len(tasks),cached=cached,wall_s=time.perf_counter()-started);c.write_json(Path(out)/'progress.json',progress);print(progress,flush=True)
    return [rows[t['key']] for t in tasks],dict(phase=phase,n=len(tasks),cached=cached,new=len(tasks)-cached,wall_s=time.perf_counter()-started)

def numerics(rows,rules):
    comparisons=[];flags=[]
    for point in sorted(set(r['task']['point'] for r in rows)):
        def stats(mode):
            group=[r for r in rows if r['task']['point']==point and r['task']['mode']==mode];rate=[r['features'][0] for r in group];duration=[r['features'][8] for r in group if r['features'][17]>0]
            n=len(group);k=sum(r['features'][3]==0 for r in group)
            return dict(mean_rate=float(np.mean(rate)),rate_se=float(np.std(rate,ddof=1)/np.sqrt(len(rate))) if len(rate)>1 else None,mean_duration=float(np.mean(duration)) if duration else None,duration_se=float(np.std(duration,ddof=1)/np.sqrt(len(duration))) if len(duration)>1 else None,p_no_event=k/n,p_no_event_wilson95=c.wilson(k,n))
        current=stats('current')
        for mode in ['half_step','exact']:
            other=stats(mode);why=[]
            for field,se,relative in [('mean_rate','rate_se',rules['relative_mean_rate']),('mean_duration','duration_se',rules['relative_duration'])]:
                if any(current[k] is None or other[k] is None for k in [field,se]):continue
                delta=abs(current[field]-other[field])
                if delta>relative*max(abs(current[field]),1e-6) and delta>rules['standard_errors']*np.hypot(current[se],other[se]):why.append(field)
            a=current['p_no_event_wilson95'];b=other['p_no_event_wilson95']
            if abs(current['p_no_event']-other['p_no_event'])>rules['absolute_p_no_event'] and (a[0]>b[1] or b[0]>a[1]):why.append('no_event')
            row=dict(point=point,mode=mode,current=current,alternative=other,review_reasons=why);comparisons.append(row)
            if why:flags.append(row)
    return dict(review_required=bool(flags),flags=flags,comparisons=comparisons,rules=rules,note='Conservative review filter with few seeds, not a proof of convergence or equality of distributions.')
