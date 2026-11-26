"""New posterior predictive simulations, with all draws retained in denominators."""
from concurrent.futures import ThreadPoolExecutor
import pickle
import subprocess
import copy
import signal
import common
from common import *
import prior_guard
import shape_features as sf

PARAMS_SHA='fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f'

def ppc_plan(out):
    rng=np.random.default_rng(202610059)
    tasks=[]
    for seed in TRAIN_SEEDS:
        sample={dim:read(out/'models'/f'x{dim}_s{seed}'/'samples.json')['theta'] for dim in (4,7)}
        for circuit in range(PROTOCOL['ppc']['circuits_per_fit']):
            for rep in range(2):
                simseed,batchseed=[int(v) for v in rng.integers(1,2**31-1,2)]
                for dim in (4,7):
                    tasks.append({'task':f'x{dim}_s{seed}_c{circuit:02d}_r{rep}',
                                  'dim':dim,'train_seed':seed,'circuit':circuit,'replicate':rep,
                                  'random_seed':simseed,'batch_seed':batchseed,'theta':sample[dim][circuit]})
    return tasks

def prepare_params(out,tasks,params,prior):
    # Imported in the order already validated for AutoMIND.
    import brian2 as b2
    from automind.sim import b2_interface,runners
    from automind.utils import data_utils
    import pandas as pd
    contract=read(HERE/'PRIOR_CONTRACT.json')
    loaded,_,_=prior_guard.load_prior(prior,contract['sha256'])
    if not prior_guard.compare_with_contract(loaded,contract)['matches_contract']: raise ValueError('prior contract mismatch')
    if sha(params)!=PARAMS_SHA: raise ValueError('params hash mismatch before pickle load')
    base=pickle.loads(Path(params).read_bytes());prior_dict=loaded.as_dict
    for t in tasks:
        folder=out/'ppc'/t['task'];folder.mkdir(parents=True,exist_ok=True)
        frame=pd.DataFrame([t['theta']],columns=fc.THETA_NAMES)
        p=data_utils.fill_params_dict(copy.deepcopy(base),frame,prior_dict,1)
        if isinstance(p,list):p=p[0]
        if abs(float(p['params_settings']['sim_time']/b2.second)-200.1)>1e-6: raise ValueError('PPC duration')
        p['params_settings']['random_seed']=t['random_seed'];p['params_settings']['batch_seed']=t['batch_seed']
        stored=folder/'task_contract.json'
        if stored.exists() and read(stored)!=t: raise ValueError('PPC task changed on resume')
        write(stored,t)
        # Rebuild the exact parameters, rather than trusting a stale cached pickle.
        (folder/'params_input.pickle').write_bytes(pickle.dumps(p,protocol=pickle.HIGHEST_PROTOCOL))

def execute(out,reference,params,prior,deadline,workers=4):
    out,reference=Path(out),Path(reference)
    tasks=ppc_plan(out);planfile=out/'ppc_plan.json'
    if planfile.exists() and read(planfile)!=tasks: raise ValueError('PPC plan mismatch')
    write(planfile,tasks);prepare_params(out,tasks,params,prior)
    def one(t):
        folder=out/'ppc'/t['task'];done=folder/'completion.json'
        if done.exists():return read(done)
        left=deadline-time.time()-60
        if left<30 or common.STOP:return {'task':t['task'],'state':'not_attempted_deadline'}
        cmd=[sys.executable,'-B',str(HERE/'vendor/ppc_worker.py'),'--folder',str(folder),
             '--target-dir',str(reference/'target'),'--params',str(params),'--seed',str(t['random_seed']),
             '--arm','x'+str(t['dim']),'--circuit',str(t['circuit']),'--replicate',str(t['replicate']),
             '--cache',str(folder/'cython_cache')]
        # A killed process is not silently relaunched during resume.
        attempts=folder/'attempt.json'
        if attempts.exists():return {'task':t['task'],'state':'interrupted_requires_review'}
        write(attempts,{'start':time.time(),'task':t['task']})
        try:
            with (folder/'launcher.log').open('w') as log:
                process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                limit=time.time()+min(3000,left)
                while process.poll() is None:
                    if common.STOP or time.time()>limit:
                        if os.name=='posix':os.killpg(process.pid,signal.SIGTERM)
                        else:process.terminate()
                        try:process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
                            else:process.kill()
                            process.wait()
                        raise subprocess.TimeoutExpired(cmd,0)
                    try:process.wait(timeout=2)
                    except subprocess.TimeoutExpired:pass
            state=read(folder/'status.json').get('state','unknown')
            r={'task':t['task'],'state':state,'returncode':process.returncode}
        except subprocess.TimeoutExpired:
            r={'task':t['task'],'state':'timeout'}
        write(done,r);return r
    with ThreadPoolExecutor(max_workers=workers) as pool:results=list(pool.map(one,tasks))
    write(out/'ppc_execution.json',results)
    return tasks,results

def summarize(out,reference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import quality_core,legacy_core
    out,reference=Path(out),Path(reference);fig=out/'figure';fig.mkdir(exist_ok=True)
    with np.load(reference/'target/reference_trace.npz') as a:
        rt,ry,rp,rh=[a[k] for k in ('t','rate','burst_times','burst_heights')]
    rshape,rprofiles,rqc=sf.shape_from_quality(rt,ry,rp,rh,'reference')
    target=read(reference/'target/target.json')['target'];records=[];profiles={4:[],7:[]}
    for t in read(out/'ppc_plan.json'):
        folder=out/'ppc'/t['task'];record={**t,'state':read(folder/'completion.json')['state'] if (folder/'completion.json').exists() else 'incomplete'}
        try:
            ts,rate,peaks,heights=sf.load_rate_trace(folder)
            shape,prof,qc=sf.shape_from_quality(ts,rate,peaks,heights,t['task'])
            a=read(folder/'analysis.json');record['qc_epochs']=qc.get('qc_accepted_epochs',0)
            record['official']=a.get('features',{});record['shape']=shape
            if qc.get('state')=='qc_comparable':
                record['profile_rmse']=float(np.sqrt(np.mean((prof['normalized_median']-rprofiles['normalized_median'])**2)))
                profiles[t['dim']].append(prof['normalized_median'])
            if all(v is not None for v in [record['official'].get(k) for k in fc.FEATURES_4]):
                values=np.asarray([[record['official'][k] for k in fc.FEATURES_4]],float)
                if fc.valid_mask(values,fc.FEATURES_4)[0]:
                    record['temporal_error']=float(fc.screening_error(values,fc.FEATURES_4,np.asarray([target[k] for k in fc.FEATURES_4]))[0].max())
            for name in EXTRA:
                if shape[name] is not None:record['abs_'+name]=abs(shape[name]-rshape[name])
            # Every planned task gets a figure: full trace, own amplitude scales, normalized median.
            f,ax=plt.subplots(3,1,figsize=(11,8),constrained_layout=True)
            ax[0].plot(rt[::20],ry[::20],color='black');ax[0].set_title('Riferimento: traccia completa, unita native')
            ax[1].plot(ts[::20],rate[::20]);ax[1].set_title(t['task']+' | '+record['state'])
            ax[2].plot(legacy_core.GRID,rprofiles['normalized_median'],color='black',label='Riferimento')
            if 'normalized_median' in prof:
                ax[2].plot(legacy_core.GRID,prof['normalized_median'],label=f"Simulazione ({record['qc_epochs']} epoche QC)")
            ax[2].set_title('Profilo mediano normalizzato; basso QC non implica confrontabilita')
            ax[2].legend();ax[2].set_xlabel('Tempo dal picco (s)')
            f.savefig(fig/(t['task']+'.png'),dpi=120);plt.close(f)
        except (OSError,ValueError,KeyError,TypeError) as e:
            record['analysis_error']=str(e)
            f,ax=plt.subplots(figsize=(9,2));ax.axis('off');ax.text(.02,.5,t['task']+'\nNON CONFRONTABILE: '+str(e),wrap=True)
            f.savefig(fig/(t['task']+'.png'));plt.close(f)
        records.append(record)
    summary={}
    for dim in (4,7):
        rows=[r for r in records if r['dim']==dim]
        summary['x'+str(dim)]={'planned':len(rows),'analyzed':sum(r['state']=='analyzed' for r in rows),
            'qc_comparable':sum(r.get('qc_epochs',0)>=3 for r in rows),
            'temporal_compatible':sum(r.get('temporal_error',float('inf'))<1 for r in rows),
            'metrics':{k:stats([r.get(k) for r in rows]) for k in ['temporal_error','profile_rmse']+['abs_'+k for k in EXTRA]},
            'official_features':{k:stats([r.get('official',{}).get(k) for r in rows]) for k in fc.FEATURES_6},
            'shape_features':{k:stats([r.get('shape',{}).get(k) for r in rows]) for k in rshape},
            'per_training_seed':{str(seed):{k:stats([r.get(k) for r in rows if r['train_seed']==seed]) for k in ['temporal_error','profile_rmse']} for seed in TRAIN_SEEDS},
            'per_circuit':{f'{seed}_{circuit}':{k:stats([r.get(k) for r in rows if r['train_seed']==seed and r['circuit']==circuit]) for k in ['temporal_error','profile_rmse']} for seed in TRAIN_SEEDS for circuit in range(PROTOCOL['ppc']['circuits_per_fit'])}}
    write(out/'ppc_metrics.json',records);write(out/'ppc_summary.json',summary)
    f,ax=plt.subplots(1,2,figsize=(13,4),constrained_layout=True)
    for a,dim in zip(ax,(4,7)):
        a.plot(legacy_core.GRID,rprofiles['normalized_median'],'k',label='Riferimento')
        if profiles[dim]:
            values=np.asarray(profiles[dim]);a.plot(legacy_core.GRID,np.median(values,axis=0),label='Mediana simulazioni QC')
            a.fill_between(legacy_core.GRID,*np.percentile(values,[25,75],axis=0),alpha=.2)
        planned=sum(t['dim']==dim for t in records)
        a.set_title(f'x{dim}: {len(profiles[dim])}/{planned} profili QC');a.set_xlabel('Tempo dal picco (s)');a.legend()
    f.savefig(fig/'confronto_profili.png',dpi=150);plt.close(f)
    return summary
