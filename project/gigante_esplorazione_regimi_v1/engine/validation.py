"""Synthetic calibration, paired prior-vs-posterior PPC and numerical sensitivity."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import copy,csv,json,time
import numpy as np
from scipy.stats import kstest
from core import physical,prior_unit,to_unit,simulate,base_params,write_json,identity
from features import extract,transform,NAMES

def numerics(c,out,workers=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    p=base_params(c);theta=np.array([p[k] for k in c['free']]);tasks=[]
    for dt in [.1,.05,.025]:
        for fast in [True,False]:
            for deterministic,seed in [(True,1),(False,102),(False,103)]:tasks.append((dt,fast,deterministic,seed))
    def run(task):
        dt,fast,deterministic,seed=task
        a,m=simulate(c,theta,seed,dt_ms=dt,fast=fast,deterministic=deterministic)
        s,info,_=extract(a,c)
        # Same full trace, second burn-in as stationarity diagnostic, not relabelled training data.
        c40=copy.deepcopy(c);c40['burn_s']=40.;s40,_,_=extract(a,c40)
        c0=copy.deepcopy(c);c0['burn_s']=0.;s0,_,_=extract(a[a[:,0]<=5000],c0)
        key=f'dt{dt}_fast{int(fast)}_D{int(deterministic)}_seed{seed}'
        np.savez_compressed(out/(key+'.npz'),a=a)
        row={'dt_ms':dt,'fast':fast,'deterministic':deterministic,'seed':seed,'seconds':m['seconds'],'features':s.tolist(),'after40_features':s40.tolist(),'initial5s_features':s0.tolist(),'events':info['events'],'trace':key+'.npz'}
        write_json(out/(key+'.json'),row);return row
    with ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(run,tasks))
    report={'identity':identity(c),'theta':theta.tolist(),'parameter_names':list(c['free']),'rows':rows,'feature_names':NAMES,'conclusion':'Sensitivity experiment, not automatic certification. Two noise seeds do not establish equivalence of waiting-time distributions. Read dt/exact and 20/40s tables before large runs.','euler_correction':'alpha_eff = alpha + (omega^2-alpha^2)*dt/2 + O(dt^2)'}
    write_json(out/'numerics.json',report)
    with (out/'numerics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['dt_ms','fast','deterministic','seed','seconds']+NAMES)
        for r in rows:w.writerow([r[k] for k in ['dt_ms','fast','deterministic','seed','seconds']]+r['features'])
    return report

def evaluate(c,data,model,out,n_cases=32,n_draws=256,n_ppc=12):
    from posterior import load,sample
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    net,ck=load(c,model);d=np.load(Path(data)/'dataset.npz')
    test=np.flatnonzero(d['split']=='test')[:n_cases]
    ranks=[];coverage={str(level):[] for level in [.5,.8,.9]};width=[];errors=[];prior_errors=[];draw_store=[]
    for j in test:
        u=sample(net,ck,d['features'][j],n_draws,99100+int(j));truth=d['unit'][j]
        ranks.append((u<truth).sum(0).tolist());draw_store.append(u)
        width.append((np.quantile(u,.95,axis=0)-np.quantile(u,.05,axis=0)).tolist())
        errors.append(abs(np.median(u,axis=0)-truth).tolist());prior_errors.append(abs(.5-truth).tolist())
        for level in [.5,.8,.9]:
            lo,hi=np.quantile(u,[(1-level)/2,1-(1-level)/2],axis=0)
            coverage[str(level)].append(((truth>=lo)&(truth<=hi)).tolist())
    if not len(test):raise ValueError('No held-out cases')
    ranks=np.array(ranks);rng=np.random.default_rng(82997)
    # Randomization removes discreteness of finite sample rank bins.
    randomized=(ranks+rng.uniform(size=ranks.shape))/(n_draws+1)
    target_pos=next((j for j,i in enumerate(test) if d['features'][i,3]>=3),0)
    ckstd=np.array(ck['std']);target=int(test[target_pos]);observed=d['features'][target]
    ppc=[];traces=[];prior_u=prior_unit(c,n_ppc,rng)
    for arm,units in [('posterior',draw_store[target_pos][:n_ppc]),('prior',prior_u)]:
        for i,u in enumerate(units):
            theta=physical(c,u);seed=170000+i+(10000 if arm=='prior' else 0)
            a,m=simulate(c,theta,seed);s,info,_=extract(a,c)
            delta=(transform(s)-transform(observed))/ckstd
            dist=float(np.sqrt(np.mean(delta**2)))
            name=f'{arm}_{i:03d}.npz';np.savez_compressed(out/name,a=a)
            ppc.append({'arm':arm,'index':i,'seed':seed,'theta':theta.tolist(),'features':s.tolist(),'distance_standardized_features':dist,'seconds':m['seconds'],'trace':name});traces.append(name)
    a,m=simulate(c,d['theta'][target],int(d['seed'][target]));s_reproduced,_,_=extract(a,c)
    np.testing.assert_array_equal(s_reproduced,observed,err_msg='Stored observation not reproducible from labelled theta/seed')
    np.savez_compressed(out/'synthetic_observation.npz',a=a)
    np.savez_compressed(out/'posterior_samples.npz',test_ids=test,unit_samples=np.array(draw_store),ranks=ranks)
    np.savetxt(out/'posterior_theta_target.csv',physical(c,draw_store[target_pos]),delimiter=',',header=','.join(c['free']),comments='')
    r={'identity':identity(c),'n_cases':len(test),'n_posterior_draws':n_draws,'names':list(c['free']),'marginal_coverage':{k:np.mean(v,axis=0).tolist() for k,v in coverage.items()},'rank_ks_p_exploratory':[float(kstest(randomized[:,j],'uniform').pvalue) for j in range(ranks.shape[1])],'mean_90pct_width_prior_units':np.mean(width,axis=0).tolist(),'median_point_abs_error_prior_units':np.mean(errors,axis=0).tolist(),'prior_median_abs_error_prior_units':np.mean(prior_errors,axis=0).tolist(),'ppc_target_id':target,'ppc_target_position':target_pos,'target_selection':'First heldout case with at least 3 complete episodes, otherwise first; calibration still uses all selected heldout cases.','true_theta':d['theta'][target].tolist(),'observation_features':observed.tolist(),'ppc':ppc,'limitations':['Marginal ranks alone do not validate joint posterior or biological realism.','Small test count: coverage uncertainty is large. A prior-like posterior can pass SBC; assess contraction and prior PPC baseline.','PPC traces are new independent random seeds; no phase matching required.','Single fixed population observation, not a validated MEA electrode model.','Few-interval CV and detector-dependent morphology remain uncertain.','No real experimental comparison has been performed by this command.']}
    write_json(out/'validation.json',r);return r
