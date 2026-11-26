"""Explicit exploratory bridge from MEA channel rates to a declared model-rate scale."""
from pathlib import Path
import csv,json,copy
import numpy as np
from scipy.spatial.distance import cdist
from core import write_json,identity,physical,simulate
from features import extract,transform,NAMES

def observe(c,input_csv,out,kind,gain,n_channels=None):
    if not np.isfinite(gain) or gain<=0:raise ValueError('Positive declared gain required; no automatic neuron/electrode equivalence')
    duration=c['duration_s'];h=c['bin_ms']/1000.;edges=np.arange(round(duration/h)+1)*h
    a=np.genfromtxt(input_csv,delimiter=',',names=True,encoding='utf-8',dtype=None);a=np.atleast_1d(a)
    if kind=='spikes':
        if not {'time_s','channel'}.issubset(a.dtype.names):raise ValueError('CSV columns: time_s,channel; start time 0, analysed window only')
        if not n_channels or n_channels<1:raise ValueError('Number of recorded channels including silent required')
        t=a['time_s']
        if not np.isfinite(t).all() or (t<0).any() or (t>=duration).any():raise ValueError('Invalid spike time/outside declared window')
        if len(np.unique(a['channel']))>n_channels:raise ValueError('More channel labels than declared recorded channels')
        # Channel labels are not neuron identities. Include all channels in denominator.
        y=np.histogram(t,bins=edges)[0]/(n_channels*h)
    else:
        if not {'time_s','rate_hz'}.issubset(a.dtype.names):raise ValueError('CSV columns: time_s,rate_hz; bin-center timestamps')
        if len(a)!=len(edges)-1 or not np.allclose(a['time_s'],edges[:-1]+h/2,atol=1e-8,rtol=0):raise ValueError('Rate input must be full bin MEANS on declared grid, not sparse samples; do not interpolate')
        y=a['rate_hz']
    y=np.asarray(y)*gain
    if not np.isfinite(y).all() or (y<0).any():raise ValueError('Invalid rate')
    # Reuse exact extractor; data supplied are already post-burn window.
    model_a=np.column_stack([1000*(edges[1:]+c['burn_s']),y,y])
    features,info,_=extract(model_a,c)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'observation.npz',a=model_a)
    r={'identity':identity(c),'feature_names':NAMES,'features':features.tolist(),'type':'experimental_exploratory','input':str(Path(input_csv).resolve()),'declared_gain':gain,'n_channels_including_silent':n_channels,'detector':info,'assumptions':['Per-channel firing rate multiplied by user-declared gain into model units.','No electrode = neuron identity and no identification of E/I fraction from this input.','No independent Poisson spikes added: simulator already samples finite-size noise.','Same rate extractor as training; this is not v4.3 raster synchrony detection.','Unvalidated observation model: posterior is exploratory even when features lie in simulated support.']}
    write_json(out/'observation.json',r);return r

def infer(c,observation,data,model,out,draws=1000,ppc=12):
    from posterior import load,sample
    obs=json.loads(Path(observation).read_text())
    if obs['identity']!=identity(c) or obs['feature_names']!=NAMES:raise ValueError('Observation/extractor mismatch')
    net,ck=load(c,model);u=sample(net,ck,obs['features'],draws,927741);theta=physical(c,u)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savetxt(out/'posterior_theta.csv',theta,delimiter=',',header=','.join(c['free']),comments='')
    manifest=json.loads((Path(data)/'manifest.json').read_text())
    if manifest['identity']!=identity(c) or manifest['status']!='complete':raise ValueError('OOD reference dataset incompatible/incomplete')
    d=np.load(Path(data)/'dataset.npz');x=(transform(d['features'])-np.array(ck['mean']))/np.array(ck['std'])
    q=(transform(obs['features'])-np.array(ck['mean']))/np.array(ck['std'])
    train=x[d['split']=='train'];test=x[d['split']=='test']
    reference=cdist(test,train).min(axis=1);distance=float(cdist(q[None,:],train).min());threshold=float(np.quantile(reference,.95))
    sims=[]
    for i in range(min(ppc,draws)):
        a,m=simulate(c,theta[i],880000+i);s,info,_=extract(a,c);np.savez_compressed(out/f'ppc_{i:03d}.npz',a=a)
        sims.append({'draw':i,'seed':880000+i,'features':s.tolist(),'theta':theta[i].tolist()})
    r={'identity':identity(c),'observation':obs,'n_draws':draws,'nearest_train_distance':distance,'heldout_95pct_reference_distance':threshold,'ood_warning':distance>threshold,'ppc':sims,'conclusion':'Exploratory under declared observation assumptions. In-support is not evidence that the MEA observation model is correct.'}
    write_json(out/'inference.json',r);return r
