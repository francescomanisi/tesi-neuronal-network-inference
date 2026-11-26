"""Same NSF/optimizer as the original; split IDs and initializer are explicit."""
import copy
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from common import digest, hash_value, identity, NAMES, read, save_npz, transform, write_json
from posterior import flow_for


def model_key(size, seed):return f'n{size}_s{seed}'


def fit_one(c,d,ids,iv,size,seed,out,signature,source,epochs_override=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    contract=dict(signature=signature,size=int(size),training_ids=list(map(int,ids)),validation_ids=list(map(int,iv)),seed=seed,epochs_override=epochs_override,
                  data_hash=hash_value(dict(unit=d['unit'][ids].tolist(),features=d['features'][ids].tolist(),valunit=d['unit'][iv].tolist(),valfeatures=d['features'][iv].tolist())))
    mf=out/'FIT_MANIFEST.json'
    if mf.exists():
        cached=read(mf)
        if cached['contract']!=contract or digest(out/'posterior.pt')!=cached['model_sha256'] or digest(out/'training.json')!=cached['training_sha256']:
            raise ValueError('Fit in cache modificato/incompatibile')
        return cached
    source=Path(source);start=time.perf_counter()
    reuse=size==1024 and seed==c['training']['seed'] and epochs_override is None
    if reuse:
        original=torch.load(source/'posterior.pt',weights_only=True,map_location='cpu')
        if original['training_ids']!=list(map(int,ids)) or original['validation_ids']!=list(map(int,iv)):
            raise ValueError('Riutilizzo baseline con split diverso')
        shutil.copy2(source/'posterior.pt',out/'posterior.pt')
        stats=read(source/'training.json');stats.update(reused_original=True,training_seed=seed)
    else:
        torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
        x=transform(d['features']);u=d['unit'];mean=x[ids].mean(0);std=x[ids].std(0);std[std<1e-5]=1
        xx=torch.tensor((x-mean)/std,dtype=torch.float32);z=torch.tensor(np.log(u)-np.log1p(-u),dtype=torch.float32)
        net=flow_for(c);t=c['training'];opt=torch.optim.Adam(net.parameters(),lr=t['lr'])
        best=float('inf');best_epoch=-1;state=None;history=[]
        for epoch in range(epochs_override or t['epochs']):
            net.train();order=torch.tensor(ids)[torch.randperm(len(ids))];losses=[]
            for batch in order.split(t['batch']):
                opt.zero_grad();loss=-net(xx[batch]).log_prob(z[batch]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Loss non finita')
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.no_grad():vl=float(-net(xx[iv]).log_prob(z[iv]).mean())
            history.append(dict(epoch=epoch,train_nll_logit=float(np.mean(losses)),validation_nll_logit=vl))
            if vl<best-1e-4:best=vl;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
            if epoch-best_epoch>=t['patience']:break
        if state is None:raise FloatingPointError('Nessun checkpoint finito')
        ck=dict(state=state,config=c,identity=identity(c),mean=mean.tolist(),std=std.tolist(),feature_names=NAMES,
                training_ids=list(map(int,ids)),validation_ids=list(map(int,iv)),test_ids=np.flatnonzero(d['split']=='test').tolist(),
                training_seed=seed,versions=dict(torch=str(torch.__version__)),coordinate='z=logit(unit theta)')
        tmp=out/'posterior.pt.tmp';torch.save(ck,tmp);tmp.replace(out/'posterior.pt')
        stats=dict(n_train=len(ids),n_validation=len(iv),training_seed=seed,best_epoch=best_epoch,best_validation_nll_logit=best,
                   training_wall_s=time.perf_counter()-start,history=history,reused_original=False,smoke=epochs_override is not None,
                   note='Checkpoint scelto solo dalla validation fissa; nuovo test non ancora generato.')
    write_json(out/'training.json',stats)
    result=dict(contract=contract,model_sha256=digest(out/'posterior.pt'),training_sha256=digest(out/'training.json'),reused_original=reuse,wall_s=time.perf_counter()-start)
    write_json(mf,result);return result


def calibrated(c,ck,test,n_draws,out,signature,model_sha):
    out=Path(out);mf=out/'calibration.json';samplefile=out/'test_samples.npz'
    contract=dict(signature=signature,model_sha256=model_sha,n_draws=n_draws,test_hash=hash_value({k:test[k].tolist() for k in ['unit','features','seed']}))
    if mf.exists():
        cached=read(mf)
        if cached['contract']!=contract or digest(samplefile)!=cached['samples_sha256']:raise ValueError('Calibrazione in cache cambiata')
        return cached
    from posterior import sample
    net=flow_for(c);net.load_state_dict(ck['state']);net.eval();torch.set_num_threads(2)
    x=torch.tensor((transform(test['features'])-np.array(ck['mean']))/ck['std'],dtype=torch.float32)
    z=torch.tensor(np.log(test['unit'])-np.log1p(-test['unit']),dtype=torch.float32)
    with torch.no_grad():nll=-net(x).log_prob(z).numpy()
    cover={str(v):[] for v in [.5,.8,.9]};width=[];errors=[];ranks=[];store=[]
    for i,s in enumerate(test['features']):
        u=sample(net,ck,s,n_draws,170_000_000+i);truth=test['unit'][i];store.append(u)
        width.append(np.quantile(u,.95,axis=0)-np.quantile(u,.05,axis=0));errors.append(abs(np.median(u,axis=0)-truth));ranks.append((u<truth).sum(0))
        for level in [.5,.8,.9]:
            lo,hi=np.quantile(u,[(1-level)/2,1-(1-level)/2],axis=0);cover[str(level)].append((truth>=lo)&(truth<=hi))
    coverage={k:np.mean(v,axis=0).tolist() for k,v in cover.items()}
    n=len(nll);ci={}
    for k,vals in coverage.items():
        a=np.array(vals);center=(a+1.96**2/(2*n))/(1+1.96**2/n);half=1.96*np.sqrt(a*(1-a)/n+1.96**2/(4*n*n))/(1+1.96**2/n)
        ci[k]=np.stack([center-half,center+half],axis=-1).tolist()
    save_npz(samplefile,unit_samples=np.array(store),ranks=np.array(ranks),test_seeds=test['seed'])
    r=dict(contract=contract,n_cases=n,draws_per_case=n_draws,nll_logit_mean=float(nll.mean()),nll_logit_per_case=nll.tolist(),
           prior_nll_logit_mean=float(-np.log(test['unit']*(1-test['unit'])).sum(1).mean()),coverage=coverage,coverage_wilson95=ci,
           mean90_width_prior_units=np.mean(width,axis=0).tolist(),mean_abs_error_median_prior_units=np.mean(errors,axis=0).tolist(),
           prior_mean_abs_error_median_prior_units=np.abs(.5-test['unit']).mean(0).tolist(),ranks=np.array(ranks).tolist(),
           samples_sha256=digest(samplefile),note='Calibrazione marginale sintetica, non calibrazione congiunta o validazione biologica.')
    write_json(mf,r);return r
