"""Operational rate-episode detector, not MEA synchrony/v4.3 or the paper HMM."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks,periodogram

NAMES=['mean_hz','rate_cv','baseline_hz','n_complete','n_censored','duty','ibi_mean_s','ibi_cv','duration_s','height_hz','rise_s','decay_s','secondary_maxima','area_over_height_s','osc_power_fraction','has_ibi','has_cv','has_shape']

def extract(a,c):
    h=c['bin_ms']/1000.;d=c['detector']
    post=a[:,0]>1000*c['burn_s']+1e-7
    t=a[post,0]/1000.-c['burn_s']-h/2
    y=c['e_fraction']*a[post,1]+(1-c['e_fraction'])*a[post,2]
    if len(y)<10 or not np.isfinite(y).all() or (y<0).any():raise ValueError('trace too short/invalid')
    x=gaussian_filter1d(y,d['smooth_ms']/c['bin_ms'],mode='nearest')
    base=float(np.median(x));noise=1.4826*float(np.median(np.abs(x-base)))
    # Known population observation: variance of independent weighted counts per bin,
    # used as a conservative floor. Not inferred from minimum nonzero observed rate.
    w=c['e_fraction'];n_eff=1/(w*w/c['n_e']+(1-w)**2/c['n_i'])
    sig=max(d['smooth_ms']/1000.,h)
    floor=np.sqrt(max(base,1e-10)/(n_eff*2*np.sqrt(np.pi)*sig))
    threshold=max(base+d['k_noise']*max(noise,floor),d['min_peak_hz'])
    idx=np.flatnonzero(x>threshold);bounds=[]
    if len(idx):
        cut=np.flatnonzero(np.diff(idx)>max(1,round(d['merge_ms']/c['bin_ms'])))
        for lo,hi in zip(idx[np.r_[0,cut+1]],idx[np.r_[cut,len(idx)-1]]):
            peak=lo+int(np.argmax(x[lo:hi+1]));level=base+d['end_fraction']*(x[peak]-base)
            while lo>0 and x[lo-1]>level:lo-=1
            while hi<len(x)-1 and x[hi+1]>level:hi+=1
            if (hi-lo+1)*h<d['min_duration_ms']/1000.:continue
            if bounds and lo<=bounds[-1][1]:bounds[-1]=(bounds[-1][0],max(hi,bounds[-1][1]))
            else:bounds.append((lo,hi))
    events=[];shape=[]
    for lo,hi in bounds:
        pk=lo+int(np.argmax(x[lo:hi+1]));height=float(x[pk]-base)
        ev={'onset_s':float(t[lo]-h/2),'end_s':float(t[hi]+h/2),'peak_s':float(t[pk]),'left_censored':bool(lo==0),'right_censored':bool(hi==len(x)-1),'height_hz':height}
        ev['duration_s']=float((hi-lo+1)*h);events.append(ev)
        if ev['left_censored'] or ev['right_censored']:continue
        residual=np.maximum(x[lo:hi+1]-base,0)
        peaks,_=find_peaks(x[pk:hi+1],prominence=max(.1*height,3*floor),distance=max(1,round(.02/h)))
        # Broadband descriptor only. Detrended residual still contains envelope leakage.
        power=0.
        if len(residual)>=32:
            detr=residual-gaussian_filter1d(residual,.05/h)
            f,p=periodogram(detr,fs=1/h,window='hann',detrend='linear')
            denom=p[(f>=1)&(f<=100)].sum()
            if denom>0:power=float(p[(f>=2)&(f<=40)].sum()/denom)
        shape.append([ev['duration_s'],height,(pk-lo)*h,(hi-pk)*h,len(peaks),residual.sum()*h/max(height,1e-12),power])
    good=[e for e in events if not e['left_censored'] and not e['right_censored']]
    intervals=np.diff([e['onset_s'] for e in good]);v=np.zeros(len(NAMES))
    v[:6]=[y.mean(),y.std()/max(y.mean(),1e-12),base,len(good),len(events)-len(good),sum((hi-lo+1)*h for lo,hi in bounds)/(len(y)*h)]
    if len(intervals):v[6]=intervals.mean();v[15]=1
    if len(intervals)>=2:v[7]=intervals.std(ddof=0)/max(intervals.mean(),1e-12);v[16]=1
    if shape:v[8:15]=np.median(np.array(shape),axis=0);v[17]=1
    if not np.isfinite(v).all() or (v<0).any():raise ValueError('invalid summaries')
    return v,{'events':events,'threshold_hz':threshold,'baseline_hz':base,'noise_hz':noise,'poisson_floor_hz':floor,'n_intervals':len(intervals),'cv_few_intervals':len(intervals)<10},(t,y,x)

def transform(v):return np.log1p(np.asarray(v))
