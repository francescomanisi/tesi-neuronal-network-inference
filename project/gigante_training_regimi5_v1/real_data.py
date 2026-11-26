"""Use the verified per-channel spike windows, never equate electrodes and neurons."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from pilot_core import extract,transform

def channels(path,spec):
    with np.load(path,allow_pickle=False) as z:
        keys=[f'channel_{i:03d}' for i in range(spec['n_channels'])]
        if set(z.files)!=set(keys):raise ValueError('Numero/identita canali alterati')
        out=[]
        for k in keys:
            a=np.asarray(z[k],float)
            if a.ndim!=1 or not np.isfinite(a).all() or np.any(a<0) or np.any(a>=spec['original_window_s']):raise ValueError('Timestamp non validi')
            if np.any(np.diff(a)<0):raise ValueError('Spike non ordinati')
            out.append(a[a<spec['duration_s']])
    return out

def measurement(path,target,c):
    ch=channels(path,target);h=c['bin_ms']/1000.;nb=round(c['duration_s']/h)
    if target['duration_s']!=c['duration_s']:raise ValueError('Durata reale incompatibile')
    counts=np.zeros(nb,dtype=np.int64)
    for a in ch:counts+=np.histogram(a,bins=np.arange(nb+1)*h)[0]
    y=counts/(target['n_channels']*h)
    x=gaussian_filter1d(y,c['detector']['smooth_ms']/c['bin_ms'],mode='nearest')
    # Silent channels remain in denominator and in the occupancy summary.
    occ=np.zeros(round(c['duration_s']/.1),dtype=np.int64)
    for a in ch:occ+=(np.histogram(a,bins=np.arange(len(occ)+1)*.1)[0]>0)
    return y,x,occ

def amplitude_reference(train_features):
    f=np.asarray(train_features)
    if f.ndim!=2 or f.shape[1]!=18:raise ValueError('Training features')
    valid=f[:,17]>0
    if not np.any(valid):raise ValueError('Training senza forme disponibili')
    return float(np.median(f[valid,9]))

def observed_array(y,gain,c):
    if not np.isfinite(gain) or gain<=0:raise ValueError('Gain positivo obbligatorio')
    h=c['bin_ms']/1000.;edges=(np.arange(len(y))+1)*h+c['burn_s'];v=np.asarray(y)*gain
    return np.column_stack([1000*edges,v,v])

def scenarios(y,x,reference,c,multipliers):
    peak=float(np.max(x)-np.median(x));result=[{'id':'raw_gain1','gain':1.,'type':'per_channel_raw','height_information_used_for_normalization':False}]
    if peak>0:
        g0=reference/peak
        for factor in multipliers:
            result.append({'id':'peak_%03d'%round(100*factor),'gain':float(g0*factor),'type':'imposed_peak_scale_shape_diagnostic','height_information_used_for_normalization':True,'gain0':float(g0),'gain_multiplier':factor})
    for item in result:
        v,info,_=extract(observed_array(y,item['gain'],c),c)
        item.update(features=v.tolist(),detector=info,amplitude_reference_hz=reference,real_smoothed_max_minus_median_hz=peak,
                    warning='Unvalidated MEA observation. Peak-normalized scenarios impose height and cannot validate biological amplitude; rate extractor is not v4.3.')
    return result

def ood_reference(train,oldtest,mean,std):
    train=(transform(train)-mean)/std;oldtest=(transform(oldtest)-mean)/std
    nearest=cdist(oldtest,train).min(axis=1)
    return {'q95':float(np.quantile(nearest,.95)),'n_reference':len(oldtest),'nearest':nearest.tolist()}

def ood(features,train,mean,std,reference):
    v=np.asarray(features);q=(transform(v)-mean)/std;t=(transform(train)-mean)/std
    nearest=float(cdist(q[None],t).min());lo=np.min(train,axis=0);hi=np.max(train,axis=0)
    return {'nearest_train_distance':nearest,'reference95':reference['q95'],'warning':bool(nearest>reference['q95']),
            'features_outside_train_marginal_range':np.flatnonzero((v<lo)|(v>hi)).tolist(),
            'note':'An in-support feature vector does not validate the MEA gain or observation model.'}
