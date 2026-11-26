"""Controlled data scaling, new heldout calibration and nested predictive checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from common import (ROOT, AlreadyRunningError, canonical, check_features, code_signature, digest,
                    hash_value, identity, input_bundle, lock, physical, prior_unit, read, compiler_evidence,
                    save_npz, transform, valid, write_json, NAMES)
from core import base_params, build, simulate
from features import extract
from design import seeds
from fit import calibrated, fit_one, model_key


def representative(t,x,info):
    events=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    if not events:return np.array([]),np.array([])
    event=sorted(events,key=lambda e:e['duration_s'])[len(events)//2]
    keep=(t>=event['peak_s']-.5)&(t<=event['end_s']+.8)
    return t[keep]-event['peak_s'],x[keep]


def task_result(c,task,out,signature):
    out=Path(out);cache=out/'rows'/task['phase']/(task['key']+'.json');task_hash=hash_value(task)
    if cache.exists():
        result=read(cache)
        if result['signature']!=signature or result['task_hash']!=task_hash or result['task']!=task:
            raise ValueError('Cache incompatibile: '+task['key'])
        check_features(np.array([result['features']]))
        for name,sha in result.get('artifacts',{}).items():
            p=(out/name).resolve()
            if not p.is_relative_to(out.resolve()) or not p.is_file() or digest(p)!=sha:
                raise ValueError('Traccia in cache modificata: '+name)
        return result
    a,meta=simulate(c,task['theta'],task['seed'],dt_ms=task.get('dt_ms'),fast=task.get('fast'))
    if meta['seed']!=task['seed'] or any(meta['params'][k]!=task['theta'][j] for j,k in enumerate(c['free'])):
        raise ValueError('Parametri effettivamente simulati diversi dal piano')
    v,info,(t,y,x)=extract(a,c);check_features(v[None,:]);artifacts={};trace=None
    if task.get('save_trace'):
        path=out/'traces'/task['phase']/(task['key']+'.npz')
        # Plot-only means of five 2 ms bins; all summaries use full 2 ms data.
        step=5;n=len(t)//step;st,sx=representative(t,x,info)
        save_npz(path,t_plot=t[:n*step].reshape(n,step).mean(1).astype('float32'),
                 rate_plot=x[:n*step].reshape(n,step).mean(1).astype('float32'),
                 t_shape=st.astype('float32'),rate_shape=sx.astype('float32'))
        trace=path.relative_to(out).as_posix();artifacts[trace]=digest(path)
    result=dict(signature=signature,task_hash=task_hash,task=task,features=v.tolist(),
                n_intervals=info['n_intervals'],few_intervals=info['cv_few_intervals'],
                seconds=meta['seconds'],simulated_params=meta['params'],trace_file=trace,artifacts=artifacts)
    write_json(cache,result);return result


def run_tasks(c,tasks,out,signature,workers,phase):
    start=time.perf_counter();records={};base_params(c)  # initialize immutable C defaults before threads
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(task_result,c,task,out,signature):task['key'] for task in tasks}
        for future in as_completed(futures):
            rec=future.result();records[rec['task']['key']]=rec;n=len(records)
            if n%25==0 or n==len(tasks):
                write_json(Path(out)/'progress.json',dict(phase=phase,completed=n,total=len(tasks),wall_s=time.perf_counter()-start))
                print(f'{phase}: {n}/{len(tasks)} ({time.perf_counter()-start:.1f} s)',flush=True)
    return [records[t['key']] for t in tasks]


def numerical_summary(rows,rules):
    points=sorted({r['task']['point'] for r in rows});comparisons=[];flags=[]
    for point in points:
        groups={mode:[r for r in rows if r['task']['point']==point and r['task']['mode']==mode] for mode in ['current','half_step','exact']}
        def values(rr):
            duration=[r['features'][8] for r in rr if valid(r['features'],8)]
            rates=[r['features'][0] for r in rr];p=float(np.mean([r['features'][3]==0 for r in rr]));n=len(rr)
            center=(p+1.96**2/(2*n))/(1+1.96**2/n);half=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/(1+1.96**2/n)
            return dict(mean_rate=float(np.mean(rates)),rate_se=float(np.std(rates,ddof=1)/np.sqrt(n)) if n>1 else None,
                        p_no_event=p,p_no_event_wilson95=[float(center-half),float(center+half)],
                        mean_duration=float(np.mean(duration)) if duration else None,
                        duration_se=float(np.std(duration,ddof=1)/np.sqrt(len(duration))) if len(duration)>1 else None,
                        median_duration=float(np.median(duration)) if duration else None,n_duration=len(duration))
        metrics={mode:values(rr) for mode,rr in groups.items()};base=metrics['current']
        for mode in ['half_step','exact']:
            other=metrics[mode];reasons=[]
            def shifted(field,se,relative):
                if base[field] is None or other[field] is None or base[se] is None or other[se] is None:return False
                delta=abs(other[field]-base[field]);uncertainty=rules['standard_errors']*np.hypot(base[se],other[se])
                return delta>relative*max(abs(base[field]),1e-6) and delta>uncertainty
            if shifted('mean_rate','rate_se',rules['relative_mean_rate']):reasons.append('rate medio')
            b=base['p_no_event_wilson95'];a=other['p_no_event_wilson95']
            if abs(other['p_no_event']-base['p_no_event'])>rules['absolute_p_no_event'] and (a[0]>b[1] or b[0]>a[1]):reasons.append('probabilita assenza episodi')
            if shifted('mean_duration','duration_se',rules['relative_duration']):reasons.append('durata')
            row=dict(point=point,mode=mode,current=base,alternative=other,review_reasons=reasons);comparisons.append(row)
            if reasons:flags.append(row)
    return dict(comparisons=comparisons,review_required=bool(flags),flags=flags,rules=rules,
                note='Filtro conservativo di revisione, non test statistico calibrato. Pochi semi non certificano convergenza o equivalenza delle distribuzioni.')


def dataset_csv(path,c,d):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','split','seed']+list(c['free'])+NAMES)
        for i in range(len(d['seed'])):writer.writerow([i,d['split'][i],int(d['seed'][i])]+d['theta'][i].tolist()+d['features'][i].tolist())


def development(c,original,rows,out,signature):
    new=dict(theta=np.array([r['task']['theta'] for r in rows]),unit=np.array([r['task']['unit'] for r in rows]),
             features=np.array([r['features'] for r in rows]),seed=np.array([r['task']['seed'] for r in rows]),split=np.array(['train']*len(rows)))
    d={key:np.concatenate([original[key],new[key]]) for key in new}
    out=Path(out);out.mkdir(exist_ok=True);save_npz(out/'dataset.npz',**d);dataset_csv(out/'dataset.csv',c,d)
    write_json(out/'manifest.json',dict(signature=signature,identity=identity(c),n=len(d['seed']),original_reused=1024,
               split_counts={s:int(sum(d['split']==s)) for s in ['train','validation','test']},feature_names=NAMES,
               note='Tutti i nuovi circuiti assegnati al train; validation originale fissa e vecchio test escluso.'))
    return d


def ppc_plan(c,original,design,test_rows,calibrations,models,out):
    excluded=set(map(int,original['seed']))|{r['seed'] for phase in ['numerical','extra_train','new_test'] for r in design[phase]}
    stream=seeds(excluded,design['next_ppc_seed']);tasks=[];op=design['ppc']
    extremes=[design['sizes'][0],design['sizes'][-1]]
    relevant=[model_key(size,seed) for size in extremes for seed in design['train_seeds']]
    samples={key:np.load(Path(out)/'models'/key/'test_samples.npz',allow_pickle=False)['unit_samples'] for key in relevant}
    for i in design['target_ids']:
        obs=test_rows[i]
        prior=physical(c,prior_unit(c,op['draws'],np.random.default_rng(180_000_000+i)))
        arms=[('oracle',[obs['task']['theta']],op['oracle']),('prior',prior.tolist(),op['repeats'])]
        arms += [(key,physical(c,samples[key][i,:op['draws']]).tolist(),op['repeats']) for key in relevant]
        for arm,theta_list,reps in arms:
            for draw,theta in enumerate(theta_list):
                for rep in range(reps):
                    task=dict(key=f'ppc_t{i:04d}_{arm}_d{draw:02d}_r{rep:02d}',phase='ppc',target=i,arm=arm,draw=draw,repeat=rep,
                              theta=theta,seed=next(stream),save_trace=True)
                    if arm not in ['oracle','prior']:task['model_sha256']=models[arm]['model_sha256']
                    tasks.append(task)
    if len(tasks)!=design['budget']['ppc'] or len({t['seed'] for t in tasks})!=len(tasks) or any(t['seed'] in excluded for t in tasks):
        raise ValueError('Budget/semi PPC non coerenti')
    return tasks


def distribution_metrics(rows,oracle,observed,scale):
    v=np.array([r['features'] for r in rows]);o=np.array([r['features'] for r in oracle])
    distances=np.sqrt(np.mean(((transform(v)-transform(observed))/scale)**2,axis=1))
    features={}
    for j in [3,6,7,8,9]:
        a=v[:,j][[valid(x,j) for x in v]];b=o[:,j][[valid(x,j) for x in o]]
        features[NAMES[j]]=dict(n_available=len(a),n_total=len(v),median=float(np.median(a)) if len(a) else None,
                               wasserstein_to_true_params=float(wasserstein_distance(a,b)) if len(a) and len(b) else None,
                               median_minus_true_params=float(np.median(a)-np.median(b)) if len(a) and len(b) else None)
    return dict(n=len(v),mean_distance=float(distances.mean()),median_distance=float(np.median(distances)),
                p_no_event=float(np.mean(v[:,3]==0)),p_no_event_absolute_error=float(abs(np.mean(v[:,3]==0)-np.mean(o[:,3]==0))),
                p_cv_available=float(v[:,16].mean()),p_shape_available=float(v[:,17].mean()),
                p_cv_available_absolute_error=float(abs(v[:,16].mean()-o[:,16].mean())),features=features)


def summarize(rows,test_rows,design,scale,calibrations):
    targets=[]
    for i in design['target_ids']:
        rr=[r for r in rows if r['task']['target']==i];oracle=[r for r in rr if r['task']['arm']=='oracle'];arms={}
        for arm in sorted({r['task']['arm'] for r in rr}):
            arms[arm]=distribution_metrics([r for r in rr if r['task']['arm']==arm],oracle,test_rows[i]['features'],scale)
        targets.append(dict(target=i,observed_features=test_rows[i]['features'],arms=arms))
    aggregates={}
    for arm in targets[0]['arms']:
        vals=[t['arms'][arm] for t in targets]
        duration=[v['features']['duration_s']['wasserstein_to_true_params'] for v in vals if v['features']['duration_s']['wasserstein_to_true_params'] is not None]
        aggregates[arm]=dict(median_target_mean_distance=float(np.median([v['mean_distance'] for v in vals])),
                              mean_abs_p_no_event_error=float(np.mean([v['p_no_event_absolute_error'] for v in vals])),
                              median_duration_wasserstein_s=float(np.median(duration)) if duration else None,n_targets_duration_available=len(duration))
    changes=[]
    for seed in design['train_seeds']:
        small=model_key(design['sizes'][0],seed);large=model_key(design['sizes'][-1],seed)
        changes.append([t['arms'][large]['mean_distance']-t['arms'][small]['mean_distance'] for t in targets])
    per_target=np.mean(changes,axis=0);rng=np.random.default_rng(2026102310)
    boot=per_target[rng.integers(len(targets),size=(5000,len(targets)))].mean(1)
    return dict(smoke=design['smoke'],n_targets=len(targets),targets=targets,aggregate=aggregates,
                paired_large_minus_small=dict(mean=float(per_target.mean()),case_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                                             per_target=per_target.tolist(),by_initializer=np.array(changes).tolist(),
                                             note='Bootstrap descrittivo per bersaglio dopo media sui 3 fit; repliche e fit non sono bersagli indipendenti.'),
                calibration={key:{k:v for k,v in result.items() if k not in ['ranks','nll_logit_per_case']} for key,result in calibrations.items()},
                limits=['Sintetico, prior locale 4D; nessun dato Sara/iPSC o rilevatore v4.3.',
                        'Distanze standardizzate comuni, non accuratezza percentuale o sola morfologia.',
                        'CV e durata condizionati alla disponibilita: leggere anche probabilita di disponibilita e assenza episodi.',
                        'Controllo ai parametri veri con campione finito, non posterior esatto o minimo teorico della distanza.'])


def record_session(manifest,status,started):
    elapsed=time.perf_counter()-started
    manifest.setdefault('sessions',[]).append(dict(status=status,wall_s=elapsed))
    manifest.update(status=status,wall_this_session_s=elapsed,wall_completed_sessions_s=sum(s['wall_s'] for s in manifest['sessions']))


def execute(inputs,out,workers=8):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if type(workers) is not int or not 1<=workers<=16:raise ValueError('workers 1..16')
    with lock(out/'execution.lock'):
        started=time.perf_counter()
        has_started=False
        try:
            c,original,source_ck,design,im=input_bundle(inputs);signature=code_signature(im)
            mf=out/'experiment_manifest.json'
            previous=read(mf) if mf.exists() else {}
            if previous and previous['signature']!=signature:raise ValueError('Ripresa con codice/input diversi rifiutata')
            (out/'STATUS.txt').write_text('running\n',encoding='utf-8')
            has_started=True
            manifest=dict(signature=signature,status='running',smoke=design['smoke'],budget=design['budget'],workers=workers,
                          source_run=im['source_run'],engine_identity=identity(c),reused_original=1024,sessions=previous.get('sessions',[]))
            write_json(mf,manifest)
            if not (ROOT/'engine/bin'/('aggregate.exe' if sys.platform=='win32' else 'aggregate')).exists():build()
            compiler_evidence(out)
            numerical=run_tasks(c,design['numerical'],out,signature,workers,'numerics')
            report=numerical_summary(numerical,design['numerical_rules']);write_json(out/'numerics.json',report)
            if report['review_required']:
                record_session(manifest,'needs_numerical_review',started)
                write_json(mf,manifest);(out/'STATUS.txt').write_text('needs_numerical_review\n',encoding='utf-8')
                from render import numerical_page
                numerical_page(out,report)
                print('Controllo numerico da esaminare: aprire APRI_QUI.html. Training non avviato.',flush=True)
                return 2
            extra=run_tasks(c,design['extra_train'],out,signature,workers,'new_train')
            d=development(c,original,extra,out/'data',signature);iv=np.flatnonzero(original['split']=='validation');initial=np.flatnonzero(original['split']=='train')
            models={}
            for size in design['sizes']:
                ids=np.r_[initial,np.arange(1024,size)]
                if set(ids)&set(np.flatnonzero(original['split']!='train')):raise ValueError('Leakage negli split')
                for seed in design['train_seeds']:
                    key=model_key(size,seed);print('Fit '+key+f': {len(ids)} train, {len(iv)} validation fissi',flush=True)
                    models[key]=fit_one(c,d,ids,iv,size,seed,out/'models'/key,signature,inputs,design['epochs_override'])
            # The new test observations are generated only after every fit is fixed.
            test_rows=run_tasks(c,design['new_test'],out,signature,workers,'independent_test')
            test=dict(theta=np.array([r['task']['theta'] for r in test_rows]),unit=np.array([r['task']['unit'] for r in test_rows]),
                      features=np.array([r['features'] for r in test_rows]),seed=np.array([r['task']['seed'] for r in test_rows]),split=np.array(['independent_test']*len(test_rows)))
            save_npz(out/'independent_test.npz',**test);dataset_csv(out/'independent_test.csv',c,test)
            calibrations={}
            for key,result in models.items():
                ck=torch.load(out/'models'/key/'posterior.pt',weights_only=True,map_location='cpu')
                calibrations[key]=calibrated(c,ck,test,design['ppc']['calibration_draws'],out/'models'/key,signature,result['model_sha256'])
            tasks=ppc_plan(c,original,design,test_rows,calibrations,models,out)
            plan=dict(signature=signature,model_hashes={k:v['model_sha256'] for k,v in models.items()},tasks=tasks)
            planfile=out/'ppc_plan.json'
            if planfile.exists() and canonical(read(planfile))!=canonical(plan):raise ValueError('Piano PPC modificato')
            write_json(planfile,plan)
            rows=run_tasks(c,tasks,out,signature,workers,'predictive_checks')
            summary=summarize(rows,test_rows,design,np.array(source_ck['std']),calibrations);write_json(out/'summary.json',summary)
            from render import render
            render(out,c,design,test_rows,rows,calibrations,models)
            record_session(manifest,'complete',started)
            manifest.update(total_planned_simulations=design['budget']['total'],
                            completed_simulation_rows=len(numerical)+len(extra)+len(test_rows)+len(rows),n_models=len(models),n_test=len(test_rows))
            write_json(mf,manifest);(out/'STATUS.txt').write_text('complete\n',encoding='utf-8')
            print(f"Completato: {manifest['completed_simulation_rows']} simulazioni; {len(models)} modelli; {manifest['wall_this_session_s']:.1f} s",flush=True)
            return 0
        except Exception as exc:
            if has_started:
                write_json(out/'failure.json',dict(error_type=type(exc).__name__,message=str(exc),note='Cache conservata. Non rilanciare come nuovo dataset; usare riprendi_scaling.sh dopo aver letto il log.'))
                record_session(manifest,'failed',started)
                manifest.update(error_type=type(exc).__name__,message=str(exc));write_json(mf,manifest)
                (out/'STATUS.txt').write_text('failed\n',encoding='utf-8')
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',required=True);parser.add_argument('--out',required=True);parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    try:sys.exit(execute(args.inputs,args.out,args.workers))
    except AlreadyRunningError as error:
        print(str(error),file=sys.stderr);sys.exit(73)
