"""Fresh 5D IID training, controlled context ablation and common predictive checks."""
import argparse,csv,os,time,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import common as c
from simulation import run_tasks,numerics
import training

def dataset(rows,out,signature):
    data=dict(id=np.array([r['task']['id'] for r in rows]),theta=np.array([r['task']['theta'] for r in rows]),unit=np.array([r['task']['unit'] for r in rows]),features=np.array([r['features'] for r in rows]),split=np.array([r['task']['split'] for r in rows]),seed=np.array([r['task']['seed'] for r in rows]))
    if len(np.unique(data['unit'],axis=0))!=len(rows) or not np.isfinite(data['features']).all():raise ValueError('Invalid labelled dataset')
    if data['features'].shape!=(len(rows),37) or data['unit'].shape!=(len(rows),5):raise ValueError('Dataset schema')
    folder=Path(out)/'data';folder.mkdir(exist_ok=True)
    if (folder/'manifest.json').exists():
        mf=c.read(folder/'manifest.json')
        if mf['signature']!=signature or c.digest(folder/'dataset.npz')!=mf['sha256']:raise ValueError('Dataset cache changed')
        with np.load(folder/'dataset.npz',allow_pickle=False) as z:
            if set(z.files)!=set(data):raise ValueError('Dataset cache schema')
            for name,value in data.items():np.testing.assert_array_equal(z[name],value)
        return data
    c.save_npz(folder/'dataset.npz',**data)
    with (folder/'dataset.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['id','split','seed']+list(c.read(Path(out)/'inputs/contract.json')['config']['free'])+c.NAMES)
        for r in rows:writer.writerow([r['task']['id'],r['task']['split'],r['task']['seed']]+r['task']['theta']+r['features'])
    c.write_json(folder/'manifest.json',dict(signature=signature,n=len(rows),status='complete',feature_names=c.NAMES,split_counts={s:int(sum(data['split']==s)) for s in ['train','validation','test']},sha256=c.digest(folder/'dataset.npz'),
                shape_available_by_split={s:int(sum(data['features'][data['split']==s,17]>0)) for s in ['train','validation','test']},note='Fresh IID 5D pairs, no filtering of silent/tonic traces. Old 4D dataset is baseline only.'))
    return data

def nearest(query,train):
    return np.concatenate([cdist(query[i:i+64],train).min(1) for i in range(0,len(query),64)])

def real_ood(models,data,contract,out):
    result={}
    for arm,mm in models.items():
        jj=c.indices(arm);ck=mm[0][1];mean=np.asarray(ck['mean']);std=np.asarray(ck['std'])
        if arm=='legacy4':
            with np.load(Path(out)/'inputs/legacy_reference.npz',allow_pickle=False) as z:train=z['train'];val=z['validation']
        else:train=data['features'][data['split']=='train'][:,jj];val=data['features'][data['split']=='validation'][:,jj]
        xt=(c.transform(train)-mean)/std;xv=(c.transform(val)-mean)/std;cut=float(np.quantile(nearest(xv,xt),.95));targetstats={}
        for target in contract['targets']:
            for scene in target['scenarios']:
                f=np.asarray(scene['features'])[jj];dist=float(nearest(((c.transform(f)-mean)/std)[None],xt)[0])
                outside=np.flatnonzero((f<train.min(0))|(f>train.max(0))).tolist()
                targetstats[target['id']+'__'+scene['id']]=dict(distance=dist,validation95=cut,warning=dist>cut,outside_feature_names=[c.NAMES[jj[j]] for j in outside],
                                     note='Validation-derived support diagnostic, not certification of MEA observation model or conditional calibration.')
        result[arm]=dict(reference='validation nearest training distance',n_train=len(train),n_validation=len(val),targets=targetstats)
    c.write_json(Path(out)/'REAL_OOD.json',result);return result

def posterior_theta(config,model,unit):
    if model[1]['arm']=='legacy4':
        theta=c.physical(model[1]['config'],unit)
        return np.column_stack([theta,np.full(len(theta),c.read(c.ROOT/'PROTOCOLLO.json')['reference_tau_E'])])
    return c.physical(config,unit)

def predictive_plan(config,data,data_rows,models,contract,plan,out,signature):
    options=plan['ppc'];testids=np.flatnonzero(data['split']=='test');selected=c.selected_test_ids(data['features'],testids,options['n_iid'],options['n_burst']);seedstream=iter(plan['ppc_seed_pool']);tasks=[];contexts=[];csvsamples=[]
    seed_by_test={int(j):plan['sample_seed_pool'][i] for i,j in enumerate(testids)}
    for position,target in enumerate(selected):
        j=target['id'];key=f'synthetic_{j:06d}';obs=data_rows[j];contexts.append(dict(id=key,kind='synthetic',test_id=j,subset=target['group'],features=data['features'][j].tolist(),observed_row=obs['task']['key'],true_theta=data['theta'][j].tolist()))
        prior=c.prior_unit(config,options['synthetic_draws'],np.random.default_rng(plan['prior_seed_pool'][position]));arms=[('oracle',data['theta'][j][None],options['oracle']),('prior',c.physical(config,prior),options['repeats'])]
        for arm in ['base18','forma37']:
            u,_=training.draws_cached(Path(out)/'predictive_draws'/f'{key}_{arm}.npz',models[arm],data['features'][j],options['draws_per_fit'],seed_by_test[j]+(0 if arm=='base18' else 1),signature)
            arms.append((arm,c.physical(config,u[:options['synthetic_draws']]),options['repeats']))
        for arm,thetas,repeats in arms:
            for draw,theta in enumerate(thetas):
                for repeat in range(repeats):tasks.append(dict(key=f'ppc_{key}_{arm}_d{draw:02d}_r{repeat:02d}',phase='ppc',context=key,arm=arm,draw=draw,repeat=repeat,theta=theta.tolist(),seed=next(seedstream),save_trace=True))
    offset=2*len(data['seed'])
    for itarget,target in enumerate(contract['targets']):
        for iscene,scene in enumerate(target['scenarios']):
            key=target['id']+'__'+scene['id'];contexts.append(dict(id=key,kind='real',target=target['id'],label=target['label'],scene=scene,features=scene['features']))
            for iarm,arm in enumerate(['legacy4','base18','forma37']):
                # Fixed pool entry before sampling, never select a good seed or draw.
                seed=plan['sample_seed_pool'][offset+12*itarget+3*iscene+iarm]
                u,components=training.draws_cached(Path(out)/'predictive_draws'/f'{key}_{arm}.npz',models[arm],scene['features'],options['draws_per_fit'],seed,signature)
                theta=posterior_theta(config,models[arm][0],u)
                for draw,(unit,physical,component) in enumerate(zip(u,theta,components)):
                    sample=dict(context=key,arm=arm,draw=draw,component=int(component),selected_for_ppc=draw<options['real_draws'],**dict(zip(config['free'],map(float,physical))))
                    sample.update({'posterior_unit_'+name:float(value) for name,value in zip(models[arm][0][1]['config']['free'],unit)});csvsamples.append(sample)
                for draw,physical in enumerate(theta[:options['real_draws']]):
                    for repeat in range(options['repeats']):tasks.append(dict(key=f'ppc_{key}_{arm}_d{draw:02d}_r{repeat:02d}',phase='ppc',context=key,arm=arm,draw=draw,repeat=repeat,component=int(components[draw]),theta=physical.tolist(),seed=next(seedstream),save_trace=True))
    result=dict(signature=signature,selected_synthetic=selected,contexts=contexts,tasks=tasks,n_synthetic=sum(t['context'].startswith('synthetic') for t in tasks),n_real=sum(not t['context'].startswith('synthetic') for t in tasks))
    mf=Path(out)/'PPC_PLAN.json'
    if mf.exists() and c.hash_value(c.read(mf))!=c.hash_value(result):raise ValueError('PPC plan changed after freeze')
    c.write_json(mf,result)
    fields=['context','arm','draw','component','selected_for_ppc']+list(config['free'])+['posterior_unit_'+name for name in config['free']]
    with (Path(out)/'posterior_samples_real.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(csvsamples)
    return result

def summarize(rows,ppc,data,out):
    train=c.transform(data['features'][data['split']=='train']);sd=train.std(0);sd[sd<1e-5]=1
    contexts={r['id']:r for r in ppc['contexts']};results=[]
    for r in rows:
        task=r['task'];obs=np.asarray(contexts[task['context']]['features']);v=np.asarray(r['features']);distance=c.distances(v,obs,sd)
        results.append(dict(key=task['key'],context=task['context'],arm=task['arm'],draw=task['draw'],repeat=task['repeat'],seed=task['seed'],D37=float(distance['all37']),D18=float(distance['base18']),Dprofile=float(distance['profile19']) if v[17]>0 and obs[17]>0 else None,
                            n_complete=float(v[3]),has_shape=bool(v[17]),has_cv=bool(v[16]),ibi=float(v[6]) if v[15] else None,cv=float(v[7]) if v[16] else None,duration=float(v[8]) if v[17] else None,height=float(v[9]) if v[17] else None))
    c.write_json(Path(out)/'PPC_RESULTS.json',results)
    with (Path(out)/'PPC_RESULTS.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    return results

def execute(out,workers):
    out=Path(out).resolve();started=time.perf_counter();contract,plan,signature=c.bundle(out);config=contract['config'];phases=[]
    c.compiler(out);(out/'STATUS.txt').write_text('numerical preflight\n',encoding='utf-8')
    numerical,stats=run_tasks(plan['numerical'],config,out,signature,workers,'numerics');phases.append(stats)
    numeric=numerics(numerical,plan['numerical_rules']);c.write_json(out/'NUMERICS.json',numeric)
    if numeric['review_required'] and not plan['smoke']:
        c.write_json(out/'RESULT.json',dict(status='needs_numerical_review',smoke=False,n_simulations=len(numerical),budget=plan['budget'],phases=phases))
        (out/'STATUS.txt').write_text('needs_numerical_review\n',encoding='utf-8')
        from report import fallback
        fallback(out,'Controllo numerico da esaminare; training non avviato.',numeric);return
    (out/'STATUS.txt').write_text('generating fresh 5D dataset\n',encoding='utf-8')
    rows,stats=run_tasks(plan['dataset'],config,out,signature,workers,'dataset');phases.append(stats);data=dataset(rows,out,signature)
    np.testing.assert_allclose(c.physical(config,data['unit']),data['theta'],rtol=0,atol=0)
    models={};fits={};audits={}
    for arm in ['base18','forma37']:
        models[arm]=[];fits[arm]=[];(out/'STATUS.txt').write_text('training '+arm+'\n',encoding='utf-8')
        for seed in plan['train_seeds']:
            model,fit=training.fit(config,data,arm,seed,out,signature,plan['epochs']);models[arm].append(model);fits[arm].append(fit)
        audits[arm]=training.audit(models[arm],data,arm,out,plan,signature)
    models['legacy4']=training.legacy(out/'inputs',contract)
    real_ood(models,data,contract,out)
    (out/'STATUS.txt').write_text('posterior predictive simulations\n',encoding='utf-8')
    ppc=predictive_plan(config,data,rows,models,contract,plan,out,signature)
    predictive,stats=run_tasks(ppc['tasks'],config,out,signature,workers,'ppc');phases.append(stats);summarize(predictive,ppc,data,out)
    count=len(numerical)+len(rows)+len(predictive)
    if count>plan['budget']['total']:raise ValueError('Simulation budget exceeded')
    result=dict(status='complete',smoke=plan['smoke'],n_simulations=count,budget=plan['budget'],n_models=6,split_counts=plan['split_counts'],phases=phases,core_wall_seconds=time.perf_counter()-started,signature=signature,
                note='Fresh 5D inference; morphology improvement is tested, not assumed. Experimental recordings are development cases, gain-normalized amplitude is not independently validated.')
    c.write_json(out/'RESULT.json',result)
    from report import render
    render(out)
    result['total_wall_seconds']=time.perf_counter()-started;c.write_json(out/'RESULT.json',result);(out/'STATUS.txt').write_text('complete\n',encoding='utf-8');print(result,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args();out=Path(a.out).resolve()
    if not 1<=a.workers<=8:raise ValueError('Workers 1..8')
    with c.lock(out/'execution.lock'):
        try:execute(out,a.workers)
        except BaseException as error:
            c.write_json(out/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));(out/'STATUS.txt').write_text('failed\n',encoding='utf-8')
            try:
                from report import fallback
                fallback(out,'Errore tecnico: leggere failure.json. Nessun errore viene contato come assenza di burst.',c.read(out/'failure.json'))
            except Exception as secondary:print('Fallback report failed:',secondary,flush=True)
            raise

if __name__=='__main__':main()
