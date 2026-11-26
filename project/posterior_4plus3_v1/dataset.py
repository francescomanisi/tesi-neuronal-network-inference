"""Recompute x7 from saved traces, one at a time. Never execute simulations here."""
from collections import Counter
from pathlib import Path
import numpy as np
from common import *
import shape_features as sf
import prior_guard

def feature_row(folder, task):
    a=read(folder/'analysis.json'); status=read(folder/'status.json')
    if a.get('state')!='analyzed' or status.get('state')!='analyzed': raise ValueError('not analyzed')
    if not np.isclose(a.get('actual_sim_time_s',0),200.1,rtol=0,atol=1e-6): raise ValueError('duration')
    if a.get('random_seed')!=task['random_seed']: raise ValueError('seed mismatch')
    prepared=read(folder/'task.json').get('seeds',{})
    for k in ('random_seed','batch_seed'):
        if task.get(k) is not None and prepared.get(k)!=task[k]:raise ValueError('prepared '+k+' mismatch')
    shape,profiles,qc=sf.shape_from_quality(*sf.load_rate_trace(folder),task['task'])
    if qc.get('state')!='qc_comparable' or (qc.get('qc_accepted_epochs') or 0)<3:
        raise ValueError('fewer than 3 QC epochs')
    row=[a['features'][k] for k in fc.FEATURES_4]+[shape[k] for k in EXTRA]
    transform([row])
    return row

def validate_sampling(tasks):
    """Inclusion probabilities must be constant per declared original stratum."""
    seen=set(); theta_splits={}; strata={}
    for t in tasks:
        if t['task'] in seen: raise ValueError('duplicate task')
        seen.add(t['task'])
        if t.get('group')!='training': continue
        if t.get('split') not in ('train','validation','test'): raise ValueError('unknown source split')
        p=float(t['selection_probability'])
        if not 0<p<=1: raise ValueError('invalid inclusion probability')
        st=t['stratum']
        if st not in ('with_subpeaks','without_subpeaks'): raise ValueError('unknown stratum')
        if st in strata and not np.isclose(strata[st],p,rtol=1e-12): raise ValueError('inconsistent stratum probability')
        strata[st]=p
        key=tuple(t['theta'])
        if key in theta_splits: raise ValueError('duplicate theta or cross-split theta leakage')
        theta_splits[key]=t['split']
    if set(strata)!={'with_subpeaks','without_subpeaks'}: raise ValueError('missing sampling stratum')
    return strata

def prepare(source,reference,out,deadline):
    source,reference,out=map(Path,(source,reference,out))
    plan=read(source/'plan.json'); tasks=plan['tasks']
    probs=validate_sampling(tasks)
    contract=read(HERE/'PRIOR_CONTRACT.json');names,b=prior_guard.parse_contract(contract)
    if names!=fc.THETA_NAMES: raise ValueError('theta order mismatch')
    bounds=np.asarray([b[n] for n in names]); low,high=bounds.T
    targetold=read(reference/'target/target.json')['target']
    with np.load(reference/'target/reference_trace.npz') as arr:
        tf,profiles,qc=sf.shape_from_quality(*(arr[k] for k in ('t','rate','burst_times','burst_heights')),'reference')
    targetnew={'shape':tf,'qc':qc}
    if qc.get('state')!='qc_comparable' or (qc.get('qc_accepted_epochs') or 0)<3:
        raise ValueError('target QC failed')
    target=np.asarray([targetold[n] for n in fc.FEATURES_4]+[tf[n] for n in EXTRA],float)
    transform([target])
    accepted=[]; rejected=[]; hashes={}; excluded=Counter()
    for t in tasks:
        check_deadline(deadline)
        if t['group']!='training': excluded[t['group']]+=1; continue
        folder=source/'tasks'/t['task']
        try:
            theta=np.asarray(t['theta'],float)
            if theta.shape!=(28,) or not np.isfinite(theta).all() or ((theta<low)|(theta>high)).any():
                raise ValueError('theta outside prior')
            paths=[folder/n for n in ('analysis.json','status.json','rate_trace.npz','task.json')]
            digest={p.name:sha(p) for p in paths}; hashes[t['task']]=digest
            cache=out/'features'/ (t['task']+'.json')
            previous=read(cache) if cache.is_file() else {}
            identity=fingerprint({'files':digest,'task':t,'protocol':PROTOCOL})
            if previous.get('identity')==identity:
                x=previous['x']
            else:
                x=feature_row(folder,t)
                write(cache,{'identity':identity,'x':x,'task':t['task']})
            accepted.append({'task':t['task'],'theta':theta.tolist(),'x':x,'split':t['split'],
                             'weight':1/float(t['selection_probability']),'stratum':t['stratum']})
        except (ValueError,KeyError,OSError,TypeError) as e:
            rejected.append({'task':t['task'],'reason':str(e)})
    audit={'sampling_probabilities':probs,'excluded_groups':dict(excluded),'accepted':len(accepted),
           'rejected':rejected,'target':dict(zip(FEATURES,target)),
           'estimand':PROTOCOL['estimand'],'gates':{},'gate_errors':[],'inputs':hashes}
    for split in ('train','validation','test'):
        rows=[r for r in accepted if r['split']==split]; weights=[r['weight'] for r in rows]
        audit['gates'][split]={'n':len(rows),'ess':ess(weights)}
        if len(rows)<PROTOCOL['minimum_rows'][split] or ess(weights)<PROTOCOL['minimum_ess'][split]:
            audit['gate_errors'].append('insufficient rows/ESS: '+split)
    if accepted:
        allx=np.asarray([r['x'] for r in accepted]); trainx=allx[[r['split']=='train' for r in accepted]]
        if len(trainx): audit['target_outside_train_range']=[FEATURES[i] for i in range(7) if not trainx[:,i].min()<=target[i]<=trainx[:,i].max()]
    write(out/'dataset_audit.json',audit)
    write(out/'dataset_rows.json',accepted)
    if accepted:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,3,figsize=(13,10),constrained_layout=True)
        tr=[r for r in accepted if r['split']=='train']
        for i,ax in enumerate(axes.flat):
            if i>=7:ax.axis('off');continue
            if tr:ax.hist([r['x'][i] for r in tr],weights=[r['weight'] for r in tr],bins=35,density=True,alpha=.6)
            ax.axvline(target[i],color='black',label='Riferimento');ax.set_title(FEATURES[i]);ax.legend()
        fig.suptitle('Supporto marginale nel train pesato: non dimostra supporto congiunto')
        (out/'figure').mkdir(exist_ok=True);fig.savefig(out/'figure/supporto_target.png',dpi=130);plt.close(fig)
    if audit['gate_errors']: raise ValueError('; '.join(audit['gate_errors']))
    # Same accepted rows for both arms. Test never enters scaler, training or early stop.
    x=np.asarray([r['x'] for r in accepted]);theta=np.asarray([r['theta'] for r in accepted])
    weights=np.asarray([r['weight'] for r in accepted]);split=np.asarray([r['split'] for r in accepted])
    z=transform(x); m,s=weighted_scaler(z[split=='train'],weights[split=='train'])
    data={'theta':(theta-low)/(high-low),'x':(z-m)/s,'raw_x':x,'weight':weights,'split':split,
          'target':(transform([target])[0]-m)/s,'raw_target':target,'mean':m,'std':s,'bounds':bounds}
    existing=out/'dataset.npz'
    if existing.exists():
        with np.load(existing) as old:
            if set(old.files)!=set(data) or any(not np.array_equal(old[k],v) for k,v in data.items()):
                raise ValueError('dataset changed on resume; use a new run')
    else:
        tmp=out/'dataset.tmp.npz';np.savez_compressed(tmp,**data);tmp.replace(existing)
    write(out/'dataset_meta.json',{'sha256':sha(out/'dataset.npz'),'features':FEATURES,'mean':m,'std':s,
                                 'protocol':PROTOCOL,'target_new':targetnew})
    return data
