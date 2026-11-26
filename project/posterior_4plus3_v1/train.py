"""Weighted conditional NSF likelihood; NOT uncorrected round-zero SNPE.

Inverse-inclusion weights reconstruct the selected finite QC population.
All weights (including validation/test) are used without clipping. Further QC
changes the estimand and is explicitly declared in the shared protocol.
"""
import copy
import random
from common import *
import nsf_builder

def weighted_nll(log_prob,weights):
    return -(log_prob*weights).sum()/weights.sum()

def check_environment():
    import torch,sbi
    if sbi.__version__!='0.22.0': raise RuntimeError('Expected verified sbi 0.22.0, got '+sbi.__version__)
    return torch,{'torch':torch.__version__,'sbi':sbi.__version__,'numpy':np.__version__}

def make_net(torch,dim,theta,x):
    builder,record=nsf_builder.build_posterior_nn(nsf_builder.architecture_plan(dim))
    net=builder(theta[:min(128,len(theta))],x[:min(128,len(x))])
    # Runtime shape semantics checked independently of argument names.
    lp=net.log_prob(theta[:2],context=x[:2])
    if lp.shape!=(2,) or not torch.isfinite(lp).all(): raise RuntimeError('NSF log_prob contract')
    with torch.no_grad():
        a=net.sample(2,context=x[:1])
    if tuple(a.shape)!=(1,2,28): raise RuntimeError('NSF sample contract: '+str(a.shape))
    return net,record

def save_checkpoint(torch,path,payload):
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);os.replace(tmp,path)

def train_fit(data,out,dim,seed,deadline):
    torch,versions=check_environment();torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    theta=torch.tensor(data['theta'],dtype=torch.float32)
    x=torch.tensor(data['x'][:,:dim],dtype=torch.float32)
    w=torch.tensor(data['weight'],dtype=torch.float32)
    idx={k:np.flatnonzero(data['split']==k) for k in ('train','validation','test')}
    net,architecture=make_net(torch,dim,theta[idx['train']],x[idx['train']])
    cfg=PROTOCOL['training'];optimizer=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    identity=fingerprint({'dataset':sha(out.parent.parent/'dataset.npz'),'dim':dim,'seed':seed,'protocol':PROTOCOL})
    ck=out/'checkpoint.pt';history=[];start=0;best=float('inf');beststate=None;bad=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=False)
        if state['identity']!=identity: raise ValueError('checkpoint/input mismatch')
        net.load_state_dict(state['net']);optimizer.load_state_dict(state['optimizer'])
        beststate=state['beststate'];best=state['best'];bad=state['bad'];history=state['history'];start=state['epoch']+1
        torch.set_rng_state(state['rng'])
    def evaluate(which):
        net.eval();terms=[];ws=[]
        with torch.no_grad():
            for chunk in np.array_split(idx[which],max(1,(len(idx[which])+127)//128)):
                lp=net.log_prob(theta[chunk],context=x[chunk])
                if not torch.isfinite(lp).all(): raise ValueError('non-finite heldout likelihood')
                terms.append(lp);ws.append(w[chunk])
        return float(weighted_nll(torch.cat(terms),torch.cat(ws)))
    for epoch in range(start,cfg['max_epochs']):
        check_deadline(deadline)
        if bad>=cfg['patience']: break
        net.train();order=torch.randperm(len(idx['train'])).numpy();total=0.
        for offset in range(0,len(order),cfg['batch']):
            check_deadline(deadline)
            ii=idx['train'][order[offset:offset+cfg['batch']]]
            optimizer.zero_grad();lp=net.log_prob(theta[ii],context=x[ii])
            # Uniform minibatch, globally normalized weights (not per-batch renormalization).
            loss=-(lp*w[ii]/w[idx['train']].mean()).mean()
            if not torch.isfinite(loss): raise ValueError('non-finite weighted loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step()
            total+=float(loss.detach())*len(ii)
        val=evaluate('validation')
        history.append({'epoch':epoch,'train_nll':total/len(order),'validation_nll':val})
        if val<best:
            best=val;beststate=copy.deepcopy(net.state_dict());bad=0
        else:bad+=1
        save_checkpoint(torch,ck,{'identity':identity,'net':net.state_dict(),'optimizer':optimizer.state_dict(),
                         'beststate':beststate,'best':best,'bad':bad,'epoch':epoch,'history':history,'rng':torch.get_rng_state()})
        write(out/'progress.json',{'epoch':epoch,'best_validation_nll':best,'bad_epochs':bad})
    if beststate is None: raise ValueError('no completed training epoch')
    net.load_state_dict(beststate);net.eval()
    result={'features':FEATURES[:dim],'dim':dim,'seed':seed,'epochs':len(history),
            'best_validation_nll':best,'diagnostic_test_nll':evaluate('test'),
            'architecture':architecture,'versions':versions,'history':history,'identity':identity,
            'objective':'inverse-inclusion weighted conditional log likelihood',
            'density':'learned continuous conditional theta density; samples rejected outside original box'}
    save_checkpoint(torch,out/'model.pt',{'state_dict':beststate,'metadata':result})
    write(out/'training.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for key in ('train_nll','validation_nll'):ax.plot([h['epoch'] for h in history],[h[key] for h in history],label=key)
    ax.set_title(f'x{dim}, training seed {seed}: NLL pesata');ax.set_xlabel('Epoca');ax.legend()
    fig.savefig(out/'learning_curve.png',dpi=130);plt.close(fig)
    # A separate deterministic RNG keeps sampling reproducible across resume.
    torch.manual_seed(seed+1000);target=torch.tensor(data['target'][:dim][None,:],dtype=torch.float32)
    selected=[];drawn=0
    with torch.no_grad():
        while len(selected)<PROTOCOL['ppc']['circuits_per_fit'] and drawn<100000:
            check_deadline(deadline)
            raw=net.sample(256,context=target).reshape(-1,28).cpu().numpy();drawn+=len(raw)
            selected.extend(raw[np.isfinite(raw).all(1)&(raw>=0).all(1)&(raw<=1).all(1)].tolist())
    n=PROTOCOL['ppc']['circuits_per_fit']
    if len(selected)<n: raise RuntimeError('insufficient in-box posterior samples; no fallback')
    unit=np.asarray(selected[:n]);low,high=data['bounds'].T
    write(out/'samples.json',{'theta':unit*(high-low)+low,'unit_theta':unit,'drawn':drawn,
          'n_inside_draws':len(selected),'sampling_seed':seed+1000,'order':'first in-box draws, no ranking'})
    return result
