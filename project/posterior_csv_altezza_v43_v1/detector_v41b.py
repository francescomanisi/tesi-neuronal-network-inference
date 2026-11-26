"""v4.1 candidate: physical activity gates and episode refractory, frozen v4 base.

Noise floor = one active channel (regularization, not biological threshold).
Reject envelope maxima <=0 and peaks without >=2 active channels within .3s.
Merge overlapping half-prominence supports only if the envelope never returns
below 80% of the smaller peak (and zero) between maxima. A measured return
re-arms the detector; no additional fixed multi-second refractory is imposed.
Calibrate AND check surrogates through exactly these same gates and grouping.
This is an exploratory new detector, not a validated successor.

detector_v41b = copia di detector_v41 (SHA 48b5c79b...) con UNA sola modifica in episodes():
pavimento del rumore max(noise_floor_channels, sqrt(max(gauss(occ, slow_sigma_s), 0))) invece di
noise_floor_channels. Regola dichiarata prima di questo job (outputs/analisi_eventi_asincroni/
prova_pavimento.py, episodes_floor); usata da detector_v43 per entrambe le scale e per le surrogate.
"""
import numpy as np
import detector_v4 as frozen
import detector_v2

CONFIG = dict(frozen.CONFIG, noise_floor_channels=1., minimum_support_channels=2,
              activity_halfwindow_s=.3, reset_fraction=.8, activity_reset_fraction=.6,
              activity_reset_duration_s=.2, version='4.1b-pavimento-sqrt-fondo')


def group(rows, z, config, occ=None):
    if not rows:return []
    groups=[]
    current=[rows[0]]
    right=rows[0]['end_idx']
    for row in rows[1:]:
        prev=current[-1]
        valley=float(np.min(z[prev['idx']:row['idx']+1]))
        reset=max(0.,config['reset_fraction']*min(z[prev['idx']],z[row['idx']]))
        activity_return=False
        if occ is not None:
            # Smoothing can conceal a short genuine drop between two bursts.
            # Require a sustained raw occupancy drop, not one noisy bin.
            level=config['activity_reset_fraction']*min(occ[prev['idx']],occ[row['idx']])
            below=occ[prev['idx']:row['idx']+1] < level
            bins=max(1,int(np.ceil(config['activity_reset_duration_s']/config['bin_s'])))
            if len(below)>=bins:
                activity_return=bool(np.any(np.convolve(below.astype(int),np.ones(bins,int),'valid')==bins))
        if row['start_idx'] < right and valley > reset and not activity_return:
            current.append(row);right=max(right,row['end_idx'])
        else:
            groups.append(current);current=[row];right=row['end_idx']
    groups.append(current)
    return groups


def episodes(occ, config):
    cand=frozen.peaks(occ,config,None)
    dt=config['bin_s']
    # v4.3 (unica modifica rispetto a detector_v41): pavimento del rumore = max(1 canale, sqrt(fondo lento)).
    bg=np.maximum(frozen.gauss(occ,config['slow_sigma_s'],config['bin_s']),0.)
    noise=np.maximum(cand['noise'],np.maximum(config['noise_floor_channels'],np.sqrt(bg)))
    scores=cand['prom']/noise[cand['idx']]
    half=int(round(config['activity_halfwindow_s']/dt));n=len(occ)
    rows=[];rejected=[]
    for j,k in enumerate(cand['idx']):
        support=int(np.max(occ[max(0,k-half):min(n,k+half+1)]))
        reason=None
        if cand['z'][k]<=0:reason='nonpositive_envelope'
        elif support<config['minimum_support_channels']:reason='insufficient_channel_activity'
        if reason:
            rejected.append(dict(peak_s=float((k+.5)*dt),reason=reason,
                                 envelope=float(cand['z'][k]),support_channels=support))
            continue
        a,b=frozen.half_width(cand['z'],k,cand['prom'][j],n)
        rows.append(dict(idx=int(k),start_idx=a,end_idx=b,P=float(scores[j]),
                         prominence=float(cand['prom'][j]),noise=float(noise[k])))
    grouped=group(rows,cand['z'],config,occ)
    result=[]
    for members in grouped:
        # Label event by highest envelope maximum; significance by max member P.
        rep=max(members,key=lambda r:(cand['z'][r['idx']],-r['idx']))
        result.append(dict(representative=rep,start_idx=min(r['start_idx'] for r in members),
                           end_idx=max(r['end_idx'] for r in members),
                           P=max(r['P'] for r in members),members=members))
    return result,cand,noise,rejected


def detect_counts(counts,duration,config=None):
    c=dict(CONFIG if config is None else config)
    if c['shape_min_corr'] is not None:raise ValueError('Shape option not supported in v4.1 pilot')
    if c['noise_floor_channels']<=0 or not 0<c['reset_fraction']<1:raise ValueError('Invalid regularization/reset')
    if counts.ndim!=2 or not np.isfinite(counts).all() or (counts<0).any():raise ValueError('Invalid counts')
    if counts.shape[1]!=int(np.ceil(duration/c['bin_s']-1e-9)):raise ValueError('Duration/bin mismatch')
    fired=counts>0;occ=fired.sum(axis=0).astype(float);dt=c['bin_s'];n=len(occ)
    candidates,cand,noise,rejected=episodes(occ,c)
    null=frozen.surrogate_occupancy(fired,c,c['seed'],c['surrogates'])
    null_scores=[]
    for s in null:
        grouped,_,_,_=episodes(s.astype(float),c);null_scores.extend(r['P'] for r in grouped)
    minutes=len(null)*duration/60
    threshold=frozen.p_threshold(null_scores,minutes,c['false_peak_rate_per_min'])
    events=[]
    for row in candidates:
        rep=row['representative'];k=rep['idx'];a,b=row['start_idx'],row['end_idx']
        info=dict(start_s=float(a*dt),end_s=float(min(b*dt,duration)),peak_s=float((k+.5)*dt),
                  P=row['P'],representative_P=rep['P'],envelope=float(cand['z'][k]),
                  noise=rep['noise'],peak_active_channels=int(occ[k]),
                  member_peaks_s=[float((m['idx']+.5)*dt) for m in row['members']],
                  merged_maxima=len(row['members'])-1,left_censored=a==0,right_censored=b>=n)
        if row['P']>threshold:events.append(info)
        else:rejected.append(dict(**info,reason='below_episode_threshold'))
    check=frozen.surrogate_occupancy(fired,c,c['check_seed'],c['check_surrogates'])
    false=0
    for s in check:
        grouped,_,_,_=episodes(s.astype(float),c)
        false+=sum(r['P']>threshold for r in grouped)
    summary=dict(P_threshold=threshold,events=len(events),candidates=len(candidates),
                 merged_maxima=sum(e['merged_maxima'] for e in events),
                 activity_gate_rejections=sum(r['reason']!='below_episode_threshold' for r in rejected),
                 check_false_rate_per_min=false/(len(check)*duration/60),
                 active_channels=int(fired.any(axis=1).sum()),total_channels=len(fired))
    return dict(t=(np.arange(n)+.5)*dt,occ=occ,z=cand['z'],noise=noise,events=events,
                rejected=rejected,summary=summary,config=c)


def detect(trains,duration,config=None):
    c=dict(CONFIG if config is None else config)
    return detect_counts(detector_v2.bin_counts(trains,duration,c['bin_s']),duration,c)
