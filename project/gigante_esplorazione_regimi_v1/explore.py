"""Exploratory prior predictive screening. No posterior evaluation or training."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,shutil,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(1,str(ROOT/'engine'))
import core
from features import extract,transform,NAMES

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def hvalue(value):return hashlib.sha256(core.canonical(value).encode()).hexdigest()
def save_npz(path,**values):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)

def score(features,target):
    f=np.asarray(features);t=np.asarray(target)
    if f.shape!=(18,) or t.shape!=(18,) or not np.isfinite(f).all() or not np.isfinite(t).all():raise ValueError('Invalid feature vector')
    if not all(f[j]>0 and t[j]>0 for j in [15,16,17]):return None,'shape/IBI/CV unavailable'
    if f[5]>=.8:return None,'duty >= 0.8'
    indices=[3,6,7,8,10,11];floor=np.array([1.,.1,.05,.01,.01,.01])
    residual=np.log((f[indices]+floor)/(t[indices]+floor))
    background=np.arcsinh((f[2]/max(f[9],1e-12))/.05)-np.arcsinh((t[2]/max(t[9],1e-12))/.05)
    return float(np.sqrt(np.mean(np.r_[residual,background]**2))),None

def artifacts(a,c):
    f,info,(t,y,x)=extract(a,c);good=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    if good:
        med=np.median([e['duration_s'] for e in good]);ev=min(good,key=lambda e:abs(e['duration_s']-med));anchor=ev['peak_s'];lo=ev['onset_s']-.25;hi=ev['end_s']+.5
    else:anchor=float(t[np.argmax(x)]);lo=anchor-.3;hi=anchor+1.5
    use=(t>=lo)&(t<=hi);n=5
    trace=np.column_stack([t.reshape(-1,n).mean(1),y.reshape(-1,n).mean(1),x.reshape(-1,n).mean(1)])
    shape=np.column_stack([t[use]-anchor,y[use],x[use]])
    alt=dict(c,detector=dict(c['detector'],min_peak_hz=0.))
    alternative,altinfo,_=extract(a,alt)
    return f,info,alternative,altinfo,trace,shape

def verify(root=ROOT):
    manifest=read(root/'MANIFEST_SHA256.json')
    for rel,sha in manifest['files'].items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or core.digest(p)!=sha:raise ValueError('Package changed: '+rel)
    return core.digest(root/'MANIFEST_SHA256.json')

def freeze(out):
    verify();out=Path(out).resolve()
    if out.exists():raise FileExistsError('Use a fresh run directory')
    out.mkdir(parents=True)
    shutil.copytree(ROOT,out/'code',ignore=shutil.ignore_patterns('bin','__pycache__','runs'))
    core.write_json(out/'FROZEN.json',dict(package_manifest_sha256=core.digest(ROOT/'MANIFEST_SHA256.json'),input_signature=hvalue(dict(settings=read(ROOT/'SETTINGS.json'),plan=read(ROOT/'SCREEN_PLAN.json')))))
    (out/'STATUS.txt').write_text('prepared\n',encoding='utf-8');print('PREPARED',out,flush=True)

def simulate_task(task,c,out,signature):
    folder=out/'results'/task['key'];record=folder/'row.json';blob=folder/'trace.npz'
    stamp=hvalue(dict(task=task,config=c,signature=signature,engine=core.identity(c)))
    if record.exists():
        row=read(record)
        if row['stamp']!=stamp:raise ValueError('Incompatible cache: '+task['key'])
        if row['status']=='ok' and (not blob.exists() or core.digest(blob)!=row['trace_sha256']):raise ValueError('Changed trace: '+task['key'])
        return row,True
    folder.mkdir(exist_ok=True,parents=True)
    try:
        cfg=dict(c,dt_ms=task.get('dt_ms',c['dt_ms']))
        a,meta=core.simulate(cfg,task['theta'],task['seed'])
        f,info,alt,altinfo,trace,shape=artifacts(a,cfg)
        save_npz(blob,features=f,relative_threshold_features=alt,trace=trace,shape=shape)
        row=dict(task,status='ok',stamp=stamp,features=f.tolist(),detector=info,relative_threshold_features=alt.tolist(),relative_threshold_detector=altinfo,trace_sha256=core.digest(blob),seconds=meta['seconds'],simulator=meta)
    except Exception as error:
        row=dict(task,status='technical_error',stamp=stamp,error=str(error),traceback=traceback.format_exc())
    core.write_json(record,row);return row,False

def batch(tasks,c,out,signature,workers):
    rows={};hits=0;started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(simulate_task,t,c,out,signature) for t in tasks]
        for future in as_completed(futures):
            row,hit=future.result();rows[row['key']]=row;hits+=hit
            if len(rows)%32==0 or len(rows)==len(tasks):print(f"{len(rows)}/{len(tasks)} tasks; cache={hits}; errors={sum(r['status']!='ok' for r in rows.values())}",flush=True)
    return [rows[t['key']] for t in tasks],dict(tasks=len(tasks),cached=hits,new=len(tasks)-hits,wall_seconds=time.perf_counter()-started)

def decorate(rows,settings):
    sd=np.asarray(settings['old_training_std'])
    for row in rows:
        if row['status']!='ok':continue
        f=np.asarray(row['features']);row['scores']={};row['full_D']={};row['score_unavailable']={}
        for target in settings['targets']:
            value,reason=score(f,target['features']);row['scores'][target['id']]=value;row['score_unavailable'][target['id']]=reason
            row['full_D'][target['id']]=float(np.sqrt(np.mean(((transform(f)-transform(target['features']))/sd)**2)))
    return rows

def select(rows,settings):
    chosen=[];best={};lists={}
    for target in settings['targets']:
        candidates=sorted([r for r in rows if r['status']=='ok' and r['scores'][target['id']] is not None],key=lambda r:(r['scores'][target['id']],r['key']))
        top=candidates[:3];lists[target['id']]=[r['key'] for r in top];best[target['id']]=top[0]['key'] if top else None
        chosen.extend(r['key'] for r in top)
    chosen.extend(r['key'] for r in rows if r['group']=='control')
    return dict(top3_by_target=lists,best_by_target=best,confirmation_ids=sorted(set(chosen)),numerical_ids=sorted(set([r for r in best.values() if r]+['control_reference'])),
                note='Selected on two experimental targets: confirmation uses new simulator seeds, not held-out experimental recordings.')

def run(out,workers):
    out=Path(out).resolve();start=time.perf_counter();package_sha=verify();settings=read(ROOT/'SETTINGS.json');screen=read(ROOT/'SCREEN_PLAN.json')['tasks'];frozen=read(out/'FROZEN.json')
    if frozen['package_manifest_sha256']!=package_sha:raise ValueError('Frozen code mismatch')
    signature=hvalue(dict(settings=settings,plan=read(ROOT/'SCREEN_PLAN.json')))
    if signature!=frozen['input_signature']:raise ValueError('Frozen input mismatch')
    c=settings['config']
    if not (ROOT/'engine/bin'/('aggregate.exe' if os.name=='nt' else 'aggregate')).exists():core.build()
    build=read(ROOT/'engine/bin/build.json')
    if build['source_hashes']!={f.name:core.digest(f) for f in (ROOT/'engine/source').glob('*.c')}:raise ValueError('Binary source mismatch')
    for item in build['commands']:
        name=Path(item['command'][item['command'].index('-o')+1]).stem
        if core.digest(core.binary(name))!=item['sha256']:raise ValueError('Binary changed')
    core.defaults();core.write_json(out/'compiler_build.json',build)
    (out/'STATUS.txt').write_text('screening\n',encoding='utf-8')
    rows,st=batch(screen,c,out,signature,workers);decorate(rows,settings);stages=[st]
    core.write_json(out/'SCREEN_RESULTS.json',rows)
    selection=select(rows,settings)
    selection_file=out/'SELECTION.json'
    if selection_file.exists() and hvalue(read(selection_file))!=hvalue(selection):raise ValueError('Selection changed on resume')
    core.write_json(selection_file,selection);byid={r['key']:r for r in screen};confirmation=[];numeric=[]
    for key in selection['confirmation_ids']:
        original=byid[key]
        for repeat,seed in enumerate(original['confirmation_seeds']):confirmation.append(dict(key=f'confirm__{key}__{repeat}',parent=key,group='confirmation',theta=original['theta'],seed=seed,repeat=repeat,dt_ms=.05))
    for key in selection['numerical_ids']:
        original=byid[key]
        for dt,seeds in original['numerical_seeds'].items():
            for repeat,seed in enumerate(seeds):numeric.append(dict(key=f'numeric__{key}__dt{dt}__{repeat}',parent=key,group='numerical',theta=original['theta'],seed=seed,repeat=repeat,dt_ms=float(dt)))
    (out/'STATUS.txt').write_text('confirming new seeds and dt sensitivity\n',encoding='utf-8')
    confirmed,st=batch(confirmation,c,out,signature,workers);decorate(confirmed,settings);stages.append(st)
    numerical,st=batch(numeric,c,out,signature,workers);decorate(numerical,settings);stages.append(st)
    core.write_json(out/'CONFIRMATION.json',confirmed);core.write_json(out/'NUMERICAL.json',numerical)
    allrows=rows+confirmed+numerical
    if len(allrows)>377:raise ValueError('Budget exceeded')
    errors=[dict(key=r['key'],error=r['error']) for r in allrows if r['status']!='ok']
    core.write_json(out/'RESULT.json',dict(status='complete' if not errors else 'completed_with_technical_errors',simulations=len(allrows),screening=len(rows),confirmation=len(confirmed),numerical=len(numerical),errors=errors,phases=stages,core_wall_seconds=time.perf_counter()-start,
                                         input_signature=signature,note='Exploratory screen, not training, posterior inference or biological validation. New seeds confirm simulated variability, not experimental generalization.'))
    from report import render
    render(out,settings,rows,confirmed,numerical,selection)
    summary=read(out/'RESULT.json');summary['total_wall_seconds']=time.perf_counter()-start;core.write_json(out/'RESULT.json',summary)
    (out/'STATUS.txt').write_text(summary['status']+'\n',encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)
    return not errors

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['freeze','run']);ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    if args.command=='freeze':freeze(args.out);return
    if not 1<=args.workers<=4:raise ValueError('workers 1..4')
    # Independent lock helper; no engine mutation or shared default dictionary.
    out=Path(args.out).resolve();lockfile=(out/'execution.lock').open('a+b')
    if lockfile.seek(0,2)==0:lockfile.write(b'0');lockfile.flush()
    lockfile.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if not run(out,args.workers):raise SystemExit(1)
    except Exception as error:
        core.write_json(out/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));(out/'STATUS.txt').write_text('failed\n',encoding='utf-8');raise
    finally:lockfile.close()

if __name__=='__main__':main()
