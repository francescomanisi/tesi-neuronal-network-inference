"""Exploratory population-event segmentation; NOT AutoMIND burst widths."""
import numpy as np

CONFIG = dict(bin_s=0.1, background_s=60., mad_scale=1.4826,
              onset_mad=3., offset_mad=1.5, excess_channels=2.,
              minimum_channels=3, active_fraction=0.2, merge_gap_s=0.2)


def segment(trains, duration, config=None):
    c = dict(CONFIG if config is None else config)
    dt = c['bin_s']
    if duration <= 0 or dt <= 0:
        raise ValueError('duration and bin must be positive')
    n = int(np.ceil(duration / dt))
    occupancy = np.zeros(n, dtype=int)
    active = 0
    for train in trains:
        a = np.asarray(train, float)
        if not np.isfinite(a).all() or (a < 0).any() or (a >= duration).any():
            raise ValueError('invalid spike time')
        if len(a):
            active += 1
            occupancy[np.unique(np.minimum((a / dt).astype(int), n-1))] += 1
    centers = np.minimum((np.arange(n)+.5)*dt, duration)
    high, low = np.zeros(n), np.zeros(n)
    width = max(1, int(round(c['background_s']/dt)))
    floor = max(c['minimum_channels'], int(np.ceil(active*c['active_fraction'])))
    # Offline centered window per 1 s anchor, linear interpolation avoids jumps
    # at adjacent 60 s blocks. Includes events: dense bursting can bias background.
    anchors = np.unique(np.r_[np.arange(0,n,max(1,int(round(1/dt)))),n-1])
    hs, ls = [], []
    for k in anchors:
        a, b = max(0,k-width//2), min(n,k+width//2+1)
        x = occupancy[a:b]
        med = float(np.median(x)); mad = float(np.median(abs(x-med)))*c['mad_scale']
        hs.append(max(floor, med+max(c['excess_channels'],c['onset_mad']*mad)))
        ls.append(max(floor, med+max(1.,c['offset_mad']*mad)))
    high[:] = np.interp(np.arange(n),anchors,hs)
    low[:] = np.interp(np.arange(n),anchors,ls)
    mask = occupancy >= low
    starts = np.flatnonzero(np.diff(np.r_[False,mask].astype(int))==1)
    ends = np.flatnonzero(np.diff(np.r_[mask,False].astype(int))==-1)+1
    runs = list(zip(starts,ends))
    merged = []
    for a,b in runs:
        if merged and (a-merged[-1][1])*dt <= c['merge_gap_s']+1e-9:
            merged[-1] = (merged[-1][0],b)
        else:
            merged.append((a,b))
    events = []
    for a,b in merged:
        if not (occupancy[a:b]>=high[a:b]).any():
            continue
        peak = a+int(np.argmax(occupancy[a:b]))
        events.append(dict(start_s=float(a*dt),end_s=float(min(b*dt,duration)),
                           peak_s=float(centers[peak]),peak_channels=int(occupancy[peak]),
                           left_censored=bool(a==0),right_censored=bool(b==n)))
    return dict(t=centers,occupancy=occupancy,onset=high,offset=low,
                active_channels=active,total_channels=len(trains),events=events,config=c)


def heldout_windows(duration, excluded, count=2):
    chosen=[]
    for start in [300.,1200.]+list(np.arange(100.,duration-20,100.)):
        end=start+20
        if end>duration or any(start<b and end>a for a,b in excluded+chosen):
            continue
        chosen.append((start,end))
        if len(chosen)==count:break
    if len(chosen)!=count:raise ValueError('insufficient unseen windows')
    return chosen
