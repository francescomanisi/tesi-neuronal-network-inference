"""Amortized NPE: conditional neural spline flow on bounded prior coordinates.

No AutoMIND checkpoint; maximum conditional log likelihood under IID prior pairs.
Logit is bijective; samples map back inside the declared prior support.
"""
import copy,json,time
from pathlib import Path
import numpy as np
import torch,zuko
from core import identity,write_json
from features import transform,NAMES

def flow_for(c):
    t=c['training']
    return zuko.flows.NSF(features=len(c['free']),context=len(NAMES),transforms=t['transforms'],bins=t['bins'],hidden_features=[t['hidden']]*2)

def train(c,data,out,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);data=Path(data)
    m=json.loads((data/'manifest.json').read_text())
    if m['identity']!=identity(c) or m['status']!='complete':raise ValueError('Incomplete/incompatible dataset')
    d=np.load(data/'dataset.npz');x=transform(d['features']);u=d['unit']
    it=np.flatnonzero(d['split']=='train');iv=np.flatnonzero(d['split']=='validation');itest=np.flatnonzero(d['split']=='test')
    if limit:it=it[:limit]
    if min(len(it),len(iv),len(itest))<8:raise ValueError('Insufficient independent split sizes')
    torch.set_num_threads(2);torch.manual_seed(c['training']['seed']);np.random.seed(c['training']['seed'])
    mean=x[it].mean(0);std=x[it].std(0);std[std<1e-5]=1
    xx=torch.tensor((x-mean)/std,dtype=torch.float32)
    z=torch.tensor(np.log(u)-np.log1p(-u),dtype=torch.float32)
    net=flow_for(c);opt=torch.optim.Adam(net.parameters(),lr=c['training']['lr']);history=[]
    best=float('inf');best_epoch=-1;state=None;start=time.perf_counter()
    for epoch in range(c['training']['epochs']):
        net.train();order=torch.tensor(it)[torch.randperm(len(it))];losses=[]
        for batch in order.split(c['training']['batch']):
            opt.zero_grad();loss=-net(xx[batch]).log_prob(z[batch]).mean()
            if not torch.isfinite(loss):raise FloatingPointError('NPE nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():vl=float(-net(xx[iv]).log_prob(z[iv]).mean())
        history.append({'epoch':epoch,'train_nll_logit':float(np.mean(losses)),'validation_nll_logit':vl})
        if vl<best-1e-4:best=vl;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        if epoch-best_epoch>=c['training']['patience']:break
    net.load_state_dict(state);net.eval()
    with torch.no_grad():test_nll=float(-net(xx[itest]).log_prob(z[itest]).mean())
    checkpoint={'state':state,'config':c,'identity':identity(c),'mean':mean.tolist(),'std':std.tolist(),'feature_names':NAMES,'training_ids':it.tolist(),'validation_ids':iv.tolist(),'test_ids':itest.tolist(),'versions':{'torch':str(torch.__version__),'zuko':str(zuko.__version__)},'coordinate':'z=logit(unit theta); density diagnostics in z coordinates'}
    torch.save(checkpoint,out/'posterior.pt')
    prior_nll=float(-np.mean(np.sum(np.log(u[itest])+np.log1p(-u[itest]),axis=1)))
    stats={'n_train':len(it),'n_validation':len(iv),'n_test':len(itest),'best_epoch':best_epoch,'best_validation_nll_logit':best,'test_nll_logit':test_nll,'prior_test_nll_logit':prior_nll,'training_wall_s':time.perf_counter()-start,'history':history,'note':'Heldout likelihood is not calibration or evidence of biological fit.'}
    write_json(out/'training.json',stats);return stats

def load(c,folder):
    # Only load this pipeline's locally generated checkpoint, never an untrusted pickle.
    ck=torch.load(Path(folder)/'posterior.pt',map_location='cpu',weights_only=True)
    if ck['identity']!=identity(c) or ck['feature_names']!=NAMES:raise ValueError('posterior incompatible with config/code')
    net=flow_for(c);net.load_state_dict(ck['state']);net.eval()
    return net,ck

def sample(net,ck,features,n,seed):
    torch.manual_seed(seed)
    ctx=torch.tensor((transform(features)-np.array(ck['mean']))/np.array(ck['std']),dtype=torch.float32)
    with torch.no_grad():u=torch.sigmoid(net(ctx).sample((n,))).numpy()
    return np.clip(u,1e-7,1-1e-7)
