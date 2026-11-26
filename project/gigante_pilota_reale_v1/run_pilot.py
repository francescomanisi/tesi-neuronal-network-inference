"""No training: synthetic calibration/audit, then fresh posterior predictive simulations."""
from __future__ import annotations
import argparse,csv,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pilot_core as p
import calibration as cal

def cached_simulation(task,c,out,signature):
    folder=Path(out)/'simulations'/task['key'];record=folder/'result.json';blob=folder/'trace.npz'
    fingerprint=p.hash_value(dict(task=task,input_signature=signature,engine=p.identity(c)))
    if record.exists():
        r=p.read(record)
        if r['fingerprint']!=fingerprint or not blob.is_file() or p.digest(blob)!=r['trace_sha256']:raise ValueError('Cache alterata: '+task['key'])
        with np.load(blob,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['features'],r['features'])
            if not all(np.isfinite(z[k]).all() for k in z.files):raise ValueError('Cache non finita')
        return r,True
    a,meta=p.simulate(c,task['theta'],task['seed']);v,info,trace,shape=p.trace_artifact(a,c)
    folder.mkdir(parents=True,exist_ok=True);p.save_npz(blob,features=v,trace=trace,shape=shape)
    r=dict(task,fingerprint=fingerprint,features=v.tolist(),detector=info,trace_sha256=p.digest(blob),seconds=meta['seconds'],simulator=meta)
    p.write_json(record,r);return r,False

def simulations(tasks,c,out,signature,workers):
    result={};cached=0;new=0;start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(cached_simulation,t,c,out,signature):t['key'] for t in tasks}
        for fut in as_completed(futures):
            r,hit=fut.result();result[r['key']]=r;cached+=hit;new+=not hit
            if (cached+new)%16==0 or cached+new==len(tasks):
                print(f"{cached+new}/{len(tasks)} simulazioni, {new} nuove, {cached} cache",flush=True)
    return [result[t['key']] for t in tasks],dict(new=new,cached=cached,wall_seconds=time.perf_counter()-start)

def save_cloud(path,features,models,per_component,seed,signature):
    stamp=p.hash_value(dict(features=np.asarray(features).tolist(),per_component=per_component,seed=seed,signature=signature))
    path=Path(path);meta=path.with_suffix('.json')
    if meta.exists():
        m=p.read(meta)
        if m['stamp']!=stamp or p.digest(path)!=m['sha256']:raise ValueError('Campioni alterati: '+str(path))
        with np.load(path,allow_pickle=False) as z:return z['unit'],z['components']
    u,components=p.ensemble(models,features,per_component,seed);p.save_npz(path,unit=u,components=components)
    p.write_json(meta,dict(stamp=stamp,sha256=p.digest(path)));return u,components

def execute(out,workers):
    out=Path(out).resolve();inp=out/'inputs';started=time.perf_counter();spec,plan,manifest=p.check_bundle(inp)
    prepared=p.read(out/'PREPARED.json')
    if prepared['signature']!=manifest['signature'] or p.digest(p.ROOT/'MANIFEST_SHA256.json')!=prepared['code_manifest_sha256']:raise ValueError('Snapshot codice/input modificato')
    from verify_package import verify
    verify(p.ROOT)
    c=spec['config'];pr=spec['protocol'];signature=manifest['signature'];stats=[]
    from core import binary,build,defaults
    if not (p.ROOT/'engine/bin'/('aggregate.exe' if __import__('os').name=='nt' else 'aggregate')).exists():build()
    build_info=p.read(p.ROOT/'engine/bin/build.json')
    expected_sources={f.name:p.digest(f) for f in (p.ROOT/'engine/source').glob('*.c')}
    if build_info['source_hashes']!=expected_sources:raise ValueError('Binari compilati da sorgenti diversi')
    for r in build_info['commands']:
        f=binary(Path(r['command'][r['command'].index('-o')+1]).stem)
        if p.digest(f)!=r['sha256']:raise ValueError('Binario alterato')
    p.write_json(out/'compiler_build.json',build_info);defaults()
    models=p.load_frozen_models(inp);sd=np.asarray(models[0][2]['std'])
    (out/'STATUS.txt').write_text('running synthetic calibration and audit\n',encoding='utf-8')
    rows,st=simulations(plan['cases'],c,out,signature,workers);stats.append(st)
    clouds=[]
    for row in rows:
        u,comp=save_cloud(out/'clouds'/(row['key']+'.npz'),row['features'],models,pr['draws_per_component'],row['sample_seed'],signature);clouds.append(u)
    clouds=np.stack(clouds);truth=np.array([r['unit'] for r in rows]);n=pr['n_calibration']
    correction=cal.fit_expansion(clouds[:n],truth[:n],pr['nominal_coverage'])
    correction.update(calibration_ids=[r['key'] for r in rows[:n]],audit_ids_excluded=[r['key'] for r in rows[n:]],input_signature=signature)
    p.write_json(out/'correction.json',correction)
    corrected,saturation=cal.expand(clouds[n:],correction)
    metrics=dict(raw=cal.metrics(clouds[n:],truth[n:]),corrected=cal.metrics(corrected,truth[n:]),saturation_per_parameter=saturation,
                 n_calibration=n,n_audit=len(rows)-n,parameter_names=list(c['free']),smoke=spec['smoke'])
    p.write_json(out/'audit_metrics.json',metrics)
    contexts=[];sample_csv=[]
    for i,row in enumerate(rows[n:n+pr['n_audit_ppc']],start=n):
        contexts.append(dict(id=row['key'],kind='synthetic_audit',label='Audit '+row['key'],features=row['features'],raw_cloud=clouds[i],components=np.tile(np.arange(3),pr['draws_per_component']),observed_key=row['key']))
    for target in spec['targets']:
        for scene in target['scenarios']:
            key=target['id']+'__'+scene['id']
            u,comp=save_cloud(out/'clouds'/(key+'.npz'),scene['features'],models,pr['draws_per_component'],plan['real_sample_seeds'][key],signature)
            contexts.append(dict(id=key,kind='real',label=target['label']+' | '+scene['id'],features=scene['features'],raw_cloud=u,components=comp,target=target['id'],scene=scene))
    tasks=[];context_records=[]
    for context in contexts:
        corrected,sat=cal.expand(context['raw_cloud'],correction)
        u_by_arm={'raw':context['raw_cloud'],'corrected':corrected}
        cr={k:v for k,v in context.items() if k not in ['raw_cloud','components']};cr['corrected_saturation_per_parameter']=sat
        context_records.append(cr)
        for arm,u in u_by_arm.items():
            theta=p.physical(c,u)
            for j,(unit,phys,component) in enumerate(zip(u,theta,context['components'])):
                sample_csv.append(dict(context=context['id'],arm=arm,draw=j,component=spec['models'][int(component)],selected_for_ppc=j<pr['ppc_draws'],**{k:float(v) for k,v in zip(c['free'],phys)},**{'unit_'+k:float(v) for k,v in zip(c['free'],unit)}))
            for j in range(pr['ppc_draws']):
                for repeat in range(pr['ppc_repeats']):
                    tasks.append(dict(key=f"ppc_{context['id']}_{arm}_d{j:02d}_r{repeat:02d}",context=context['id'],arm=arm,draw=j,repeat=repeat,component=spec['models'][int(context['components'][j])],theta=theta[j].tolist(),unit=u[j].tolist(),seed=plan['ppc_seeds'][context['id']][j][repeat]))
    # Freeze posterior draw choice before PPC. A changed plan cannot reuse caches.
    chosen=dict(signature=signature,correction=correction,tasks=tasks,contexts=context_records)
    chosen_file=out/'PPC_PLAN.json'
    if chosen_file.exists() and p.hash_value(p.read(chosen_file))!=p.hash_value(chosen):raise ValueError('Piano PPC incompatibile con ripresa')
    p.write_json(chosen_file,chosen)
    with (out/'posterior_samples.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sample_csv[0]));w.writeheader();w.writerows(sample_csv)
    (out/'STATUS.txt').write_text('running PPC\n',encoding='utf-8')
    results,st=simulations(tasks,c,out,signature,workers);stats.append(st)
    bycontext={x['id']:x for x in contexts};summary=[]
    for row in results:
        target=bycontext[row['context']];features=np.asarray(row['features']);obs=np.asarray(target['features'])
        summary.append(dict(key=row['key'],context=row['context'],arm=row['arm'],draw=row['draw'],repeat=row['repeat'],seed=row['seed'],component=row['component'],distance=float(p.distance(features,obs,sd)),
                            has_shape=bool(features[17]),has_ibi=bool(features[15]),has_cv=bool(features[16]),n_complete=float(features[3]),height_hz=float(features[9]) if features[17] else None,ibi_mean_s=float(features[6]) if features[15] else None,ibi_cv=float(features[7]) if features[16] else None,duration_s=float(features[8]) if features[17] else None))
    p.write_json(out/'ppc_results.json',summary)
    with (out/'ppc_results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    actual=len(rows)+len(results)
    if actual>plan['budget_max']:raise ValueError('Budget superato')
    result=dict(status='complete',signature=signature,smoke=spec['smoke'],simulations=actual,budget_max=plan['budget_max'],new_simulations=sum(s['new'] for s in stats),cached_simulations=sum(s['cached'] for s in stats),core_seconds_this_invocation=time.perf_counter()-started,phases=stats,
                note='Nessun training o optimizer. Correzione empirica marginale e PPC esplorativi reali, non stima biologica validata.')
    p.write_json(out/'RESULT.json',result)
    from report_pilot import render
    render(out)
    result['total_seconds_this_invocation']=time.perf_counter()-started
    result['render_seconds']=result['total_seconds_this_invocation']-result['core_seconds_this_invocation']
    p.write_json(out/'RESULT.json',result)
    (out/'STATUS.txt').write_text('complete\n',encoding='utf-8');print('COMPLETE',result,flush=True)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();out=Path(a.out).resolve()
    if not 1<=a.workers<=4:raise ValueError('Da uno a quattro worker')
    with p.lock(out/'execution.lock'):
        try:execute(out,a.workers)
        except BaseException as ex:
            p.write_json(out/'failure.json',dict(type=type(ex).__name__,error=str(ex),traceback=traceback.format_exc()))
            (out/'STATUS.txt').write_text('failed\n',encoding='utf-8')
            try:
                from report_pilot import render
                render(out,failed=True)
            except Exception as report_error:print('Report fallback:',report_error,flush=True)
            raise

if __name__=='__main__':main()
