"""Two controlled 5D NSF arms; each fits its own training-only context scaler."""
import copy,time
from pathlib import Path
import numpy as np
import torch,zuko
from scipy.special import logsumexp
import common as c

def flow(config,context_dim,theta_dim=None):
    p=config['training']
    return zuko.flows.NSF(features=theta_dim or len(config['free']),context=context_dim,transforms=p['transforms'],bins=p['bins'],hidden_features=[p['hidden']]*2)

def context_scaler(features,training_ids):
    x=c.transform(features);mean=x[training_ids].mean(0);std=x[training_ids].std(0);std[std<1e-5]=1
    return mean,std

def fit(config,data,arm,seed,out,signature,epochs):
    folder=Path(out)/'models'/f'{arm}_s{seed}';folder.mkdir(parents=True,exist_ok=True);mf=folder/'FIT_MANIFEST.json'
    jj=c.indices(arm);ids=np.flatnonzero(data['split']=='train');iv=np.flatnonzero(data['split']=='validation')
    contract=dict(signature=signature,arm=arm,seed=seed,epochs=epochs,training_ids=ids.tolist(),validation_ids=iv.tolist(),
                  feature_names=[c.NAMES[j] for j in jj],data_sha256=c.digest(Path(out)/'data/dataset.npz'))
    if mf.exists():
        old=c.read(mf)
        if old['contract']!=contract or c.digest(folder/'posterior.pt')!=old['checkpoint_sha256'] or c.digest(folder/'training.json')!=old['statistics_sha256']:raise ValueError('Modified/incompatible fit cache')
        return load_new(folder,signature),old
    started=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(seed)
    features=c.transform(data['features'][:,jj]);mean,std=context_scaler(data['features'][:,jj],ids)
    x=torch.tensor((features-mean)/std,dtype=torch.float32);u=data['unit'];z=torch.tensor(np.log(u)-np.log1p(-u),dtype=torch.float32)
    net=flow(config,len(jj));optimizer=torch.optim.Adam(net.parameters(),lr=config['training']['lr']);best=float('inf');best_epoch=-1;state=None;history=[]
    for epoch in range(epochs):
        net.train();order=torch.tensor(ids)[torch.randperm(len(ids))];losses=[]
        for batch in order.split(config['training']['batch']):
            optimizer.zero_grad();loss=-net(x[batch]).log_prob(z[batch]).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():validation=float(-net(x[iv]).log_prob(z[iv]).mean())
        if not np.isfinite(validation):raise FloatingPointError('Nonfinite validation loss')
        history.append(dict(epoch=epoch,train_nll_logit=float(np.mean(losses)),validation_nll_logit=validation))
        if validation<best-1e-4:best=validation;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        if epoch-best_epoch>=config['training']['patience']:break
    if state is None:raise RuntimeError('No finite checkpoint')
    ck=dict(state=state,config=config,engine_identity=c.identity(config),pipeline_signature=signature,feature_names=contract['feature_names'],arm=arm,mean=mean.tolist(),std=std.tolist(),training_ids=ids.tolist(),validation_ids=iv.tolist(),
            coordinate='z=logit(unit-prior theta); log1p context standardized only on training',theta_names=list(config['free']),seed=seed,versions=dict(torch=str(torch.__version__),zuko=str(zuko.__version__)))
    tmp=folder/'posterior.pt.tmp';torch.save(ck,tmp);tmp.replace(folder/'posterior.pt')
    statistics=dict(n_train=len(ids),n_validation=len(iv),epochs=len(history),best_epoch=best_epoch,best_validation_nll_logit=best,wall_s=time.perf_counter()-started,history=history,arm=arm,seed=seed)
    c.write_json(folder/'training.json',statistics)
    manifest=dict(contract=contract,checkpoint_sha256=c.digest(folder/'posterior.pt'),statistics_sha256=c.digest(folder/'training.json'))
    c.write_json(mf,manifest);print(f'FIT {arm} seed {seed}: {len(history)} epochs, {statistics["wall_s"]:.1f}s',flush=True)
    return load_new(folder,signature),manifest

def load_new(folder,signature):
    folder=Path(folder);mf=c.read(folder/'FIT_MANIFEST.json')
    if c.digest(folder/'posterior.pt')!=mf['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    ck=torch.load(folder/'posterior.pt',weights_only=True,map_location='cpu');jj=c.indices(ck['arm'])
    if ck['pipeline_signature']!=signature or ck['engine_identity']!=c.identity(ck['config']) or ck['feature_names']!=[c.NAMES[j] for j in jj] or ck['theta_names']!=list(ck['config']['free']):raise ValueError('Checkpoint schema mismatch')
    net=flow(ck['config'],len(jj));net.load_state_dict(ck['state']);net.eval()
    if not all(torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Nonfinite weights')
    return net,ck

def legacy(inp,spec):
    models=[]
    for name in spec['legacy_models']:
        path=Path(inp)/'legacy_models'/name/'posterior.pt'
        if c.digest(path)!=spec['legacy_model_hashes'][name]:raise ValueError('Legacy checkpoint changed')
        ck=torch.load(path,weights_only=True,map_location='cpu')
        if ck['identity']!=c.identity(spec['legacy_config']) or ck['feature_names']!=c.BASE_NAMES or len(ck['config']['free'])!=4:raise ValueError('Legacy schema mismatch')
        net=flow(ck['config'],18,4);net.load_state_dict(ck['state']);net.eval();models.append((net,dict(ck,arm='legacy4')))
    return models

def draw(models,features,n_per_fit,seed):
    samples=[]
    for i,(net,ck) in enumerate(models):
        torch.manual_seed(int(seed)+17*i);jj=c.indices(ck['arm']);ctx=torch.tensor((c.transform(np.asarray(features)[jj])-np.asarray(ck['mean']))/np.asarray(ck['std']),dtype=torch.float32)
        with torch.no_grad():u=torch.sigmoid(net(ctx).sample((n_per_fit,))).numpy()
        samples.append(np.clip(u,1e-7,1-1e-7))
    return np.stack(samples,axis=1).reshape(-1,samples[0].shape[-1]),np.tile(np.arange(len(models)),n_per_fit)

def draws_cached(path,models,features,n,seed,signature):
    path=Path(path);mf=path.with_suffix('.json');stamp=c.hash_value(dict(features=list(map(float,features)),n=n,seed=seed,signature=signature,arm=models[0][1]['arm']))
    if mf.exists():
        info=c.read(mf)
        if info['stamp']!=stamp or c.digest(path)!=info['sha256']:raise ValueError('Posterior draw cache changed')
        with np.load(path,allow_pickle=False) as z:return z['unit'],z['component']
    u,component=draw(models,features,n,seed);c.save_npz(path,unit=u,component=component);c.write_json(mf,dict(stamp=stamp,sha256=c.digest(path)));return u,component

def metrics(samples,truth):
    samples=np.asarray(samples);truth=np.asarray(truth);n=len(truth);coverage={};ci={}
    for level in [.5,.8,.9]:
        lo,hi=np.quantile(samples,[(1-level)/2,1-(1-level)/2],axis=1);count=((truth>=lo)&(truth<=hi)).sum(0)
        coverage[str(level)]=(count/n).tolist();ci[str(level)]=[c.wilson(int(k),n) for k in count]
    width=np.quantile(samples,.95,axis=1)-np.quantile(samples,.05,axis=1)
    return dict(n_cases=n,draws_per_case=samples.shape[1],coverage=coverage,coverage_wilson95=ci,mean90_width_prior_units=width.mean(0).tolist(),mean_abs_median_error_prior_units=np.mean(abs(np.median(samples,axis=1)-truth),axis=0).tolist(),
                prior_median_mae_prior_units=np.mean(abs(.5-truth),axis=0).tolist(),ranks=(samples<truth[:,None,:]).sum(1).tolist(),
                near_prior_boundary_fraction=np.mean((samples<.001)|(samples>.999),axis=(0,1)).tolist(),warning='Marginal calibration and contraction, not accuracy, conditional/joint calibration or biological validation.')

def audit(models,data,arm,out,plan,signature):
    ids=np.flatnonzero(data['split']=='test');truth=data['unit'][ids];folder=Path(out)/'audit'/arm;folder.mkdir(parents=True,exist_ok=True);mf=folder/'metrics.json'
    contract=dict(signature=signature,arm=arm,test_ids=ids.tolist(),n_per_fit=plan['ppc']['draws_per_fit'],models=[c.digest(Path(out)/'models'/f'{arm}_s{s}'/'posterior.pt') for s in plan['train_seeds']])
    if mf.exists():
        old=c.read(mf)
        if old['contract']!=contract or c.digest(folder/'samples.npz')!=old['samples_sha256']:raise ValueError('Audit cache changed')
        return old
    component_samples=[]
    for position,j in enumerate(ids):
        u,_=draws_cached(folder/'draws'/f'{j:06d}.npz',models,data['features'][j],plan['ppc']['draws_per_fit'],plan['sample_seed_pool'][position+(0 if arm=='base18' else len(data['seed']))],signature)
        component_samples.append(u)
    samples=np.stack(component_samples);details=metrics(samples,truth);nll=[]
    z=torch.tensor(np.log(truth)-np.log1p(-truth),dtype=torch.float32)
    for net,ck in models:
        jj=c.indices(arm);x=torch.tensor((c.transform(data['features'][ids][:,jj])-np.asarray(ck['mean']))/np.asarray(ck['std']),dtype=torch.float32)
        with torch.no_grad():nll.append(-net(x).log_prob(z).numpy())
    nll=np.asarray(nll);details.update(mean_nll_logit_per_fit=nll.mean(1).tolist(),mixture_mean_nll_logit=float(np.mean(-logsumexp(-nll,axis=0)+np.log(len(models)))),prior_mean_nll_logit=float(-np.mean(np.sum(np.log(truth)+np.log1p(-truth),axis=1))),
                                      per_fit_coverage=[metrics(samples[:,i::len(models)],truth)['coverage'] for i in range(len(models))])
    c.save_npz(folder/'samples.npz',samples=samples,test_ids=ids,truth=truth,nll_per_fit=nll)
    result=dict(contract=contract,metrics=details,samples_sha256=c.digest(folder/'samples.npz'));c.write_json(mf,result);return result
