"""A separate feature schema; the original C and 18-feature extractor stay intact."""
import numpy as np
from features import extract,NAMES as BASE_NAMES,transform
PHASE=np.arange(1,20)/20.
NAMES=BASE_NAMES+[f'shape_phase_{int(round(x*100)):02d}' for x in PHASE]

def extract37(a,c):
    base,info,(t,y,x)=extract(a,c);profiles=[]
    for event in info['events']:
        if event['left_censored'] or event['right_censored']:continue
        if event['height_hz']<=0:raise ValueError('Nonpositive height of a complete episode')
        sample_at=event['onset_s']+PHASE*event['duration_s']
        profiles.append(np.clip((np.interp(sample_at,t,x)-info['baseline_hz'])/event['height_hz'],0,1))
    profile=np.median(profiles,axis=0) if profiles else np.zeros(len(PHASE))
    if bool(profiles)!=bool(base[17]):raise ValueError('Shape flag and profile disagree')
    v=np.r_[base,profile]
    if v.shape!=(37,) or not np.isfinite(v).all() or np.any(v<0):raise ValueError('Invalid shape37 summary')
    info=dict(info,n_profiles=len(profiles),profile_phase=PHASE.tolist(),profile_note='Median amplitude-normalized envelope in relative episode phase; physical time unchanged in trace plots.')
    return v,info,(t,y,x)

def plotted(t,y,x,info):
    step=5
    trace=np.column_stack([t.reshape(-1,step).mean(1),y.reshape(-1,step).mean(1),x.reshape(-1,step).mean(1)]).astype('float32')
    good=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    if good:
        duration=np.median([e['duration_s'] for e in good]);event=min(good,key=lambda e:abs(e['duration_s']-duration));anchor=event['peak_s'];lo=event['onset_s']-.25;hi=event['end_s']+.5
    else:anchor=float(t[np.argmax(x)]);lo=anchor-.3;hi=anchor+1.5
    keep=(t>=lo)&(t<=hi)
    shape=np.column_stack([t[keep]-anchor,y[keep],x[keep]]).astype('float32')
    return trace,shape
