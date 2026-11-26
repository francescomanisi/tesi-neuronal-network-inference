"""Exploratory global/local CFAR on occupancy, with independent null calibration.

No CV, IBI, target distance, truth labels, or per-record threshold fitting enter
the decision. The standardized cutoff is fitted once on separate null records.
This is not a validated biological definition of a network burst.
"""
from copy import deepcopy
import numpy as np
import detector_v4 as frozen
import detector_v41
import detector_v42

CONFIG = dict(bin_s=.1, short_durations_s=[.2,.4,.8,1.6], long_durations_s=[1.6,3.2,6.4],
              reference_min_s=6., reference_factor=4., guard_s=.3, minimum_reference_s=1.,
              global_slow_sigma_s=10., global_regimes=5, global_min_cells=30,
              network_neff_min=2., minimum_separation_s=.4, core_overlap_fraction=.5,
              short_center_search_s=.3, long_center_search_s=1.,
              target_null_events_per_min=.1, version='contesto_v1_exploratory')


def mad(x):
    x=np.asarray(x,float)
    return float(1.4826*np.median(np.abs(x-np.median(x)))) if len(x) else 0.


def proposal_geometry(occ,duration):
    result=[]
    for scale,name in (('breve','short'),('lunga','long')):
        c=detector_v42.CONFIG[name]
        groups,cand,_,_=detector_v41.episodes(occ,c)
        for group in groups:
            rep=group['representative'];k=rep['idx']
            result.append(dict(scale=scale,peak_s=(k+.5)*c['bin_s'],
                               start_s=group['start_idx']*c['bin_s'],
                               end_s=min(group['end_idx']*c['bin_s'],duration),
                               envelope=float(cand['z'][k]),peak_active_channels=int(occ[k]),
                               member_peaks_s=[(m['idx']+.5)*c['bin_s'] for m in group['members']],
                               merged_maxima=len(group['members'])-1,
                               left_censored=bool(group['start_idx']==0),
                               right_censored=bool(group['end_idx']>=len(occ))))
    return result


def window_means(prefix,n,m):
    a=np.arange(n)-m//2;b=a+m
    valid=(a>=0)&(b<=n)
    values=np.zeros(n,float)
    values[valid]=(prefix[b[valid]]-prefix[a[valid]])/m
    return values,valid


def reference_means(prefix,a,b,m):
    starts=np.arange(a,b-m+1,max(1,m//2),dtype=int)
    return (prefix[starts+m]-prefix[starts])/m if len(starts) else np.array([],float)


def effective_contributors(unit_prefix,a,b,left,right):
    central=(unit_prefix[:,b]-unit_prefix[:,a])/(b-a)
    la,lb=left;ra,rb=right
    expected=np.maximum((unit_prefix[:,lb]-unit_prefix[:,la])/(lb-la),
                         (unit_prefix[:,rb]-unit_prefix[:,ra])/(rb-ra))
    positive=np.maximum(central-expected,0.)
    sq=float(np.square(positive).sum())
    return float(positive.sum()**2/sq) if sq>0 else 0.


def inspect(counts,duration,config=None,proposals=None):
    c=deepcopy(CONFIG if config is None else config)
    if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid duration')
    counts=np.asarray(counts)
    if counts.ndim!=2 or not np.isfinite(counts).all() or (counts<0).any():
        raise ValueError('Invalid count matrix')
    fired=counts>0;units,n=fired.shape;dt=c['bin_s']
    if not units or n!=int(np.ceil(duration/dt-1e-9)): raise ValueError('Duration/bin mismatch')
    occ=fired.sum(axis=0).astype(float)
    prefix=np.r_[0.,np.cumsum(occ)]
    unit_prefix=np.c_[np.zeros(units),np.cumsum(fired,axis=1,dtype=float)]
    slow=frozen.gauss(occ,c['global_slow_sigma_s'],dt)
    edges=np.unique(np.quantile(slow,np.linspace(0,1,c['global_regimes']+1)[1:-1]))
    regimes=np.searchsorted(edges,slow,side='right')
    durations=sorted(set(c['short_durations_s']+c['long_durations_s']))
    means={d:window_means(prefix,n,max(1,int(round(d/dt)))) for d in durations}
    proposals=proposal_geometry(occ,duration) if proposals is None else deepcopy(proposals)
    candidates=[]
    for proposal in proposals:
        scale=proposal['scale'];long_=scale=='lunga'
        ds=c['long_durations_s'] if long_ else c['short_durations_s']
        native=int(round(proposal['peak_s']/dt-.5))
        search=int(round(c['long_center_search_s' if long_ else 'short_center_search_s']/dt))
        tests=[]
        for d in ds:
            m=max(1,int(round(d/dt)));u,valid=means[d]
            choices=np.arange(max(0,native-search),min(n,native+search+1))
            choices=choices[valid[choices]]
            if not len(choices):
                tests.append(dict(duration_s=d,testable=False,reason='central_window_censored'));continue
            k=int(choices[np.argmax(u[choices])]);a=k-m//2;b=a+m
            guard=max(1,int(round(c['guard_s']/dt)))
            ref=int(round(max(c['reference_min_s'],c['reference_factor']*d)/dt))
            l1=max(0,a-guard);l0=max(0,l1-ref)
            r0=min(n,b+guard);r1=min(n,r0+ref)
            minimum=max(m,int(round(c['minimum_reference_s']/dt)))
            if min(l1-l0,r1-r0)<minimum:
                tests.append(dict(duration_s=d,testable=False,reason='insufficient_two_sided_context'));continue
            left,right=reference_means(prefix,l0,l1,m),reference_means(prefix,r0,r1,m)
            if min(len(left),len(right))<2:
                tests.append(dict(duration_s=d,testable=False,reason='too_few_reference_windows'));continue
            bleft,bright=float(np.median(left)),float(np.median(right))
            background=max(bleft,bright)
            local_noise=max(mad(left),mad(right))
            regime=int(np.searchsorted(edges,background,side='right'))
            indices=np.arange(n)
            excluded=(indices>=a-guard-m)&(indices<=b+guard+m)
            pool=valid&~excluded&(regimes==regime)
            fallback=int(pool.sum())<c['global_min_cells']
            if fallback:pool=valid&~excluded
            if int(pool.sum())<c['global_min_cells']:
                tests.append(dict(duration_s=d,testable=False,reason='insufficient_global_context'));continue
            global_noise=mad((u-slow)[pool])
            # Equal-probability independent Bernoulli variance is an upper bound
            # for heterogeneity at fixed mean. Correlations are not bounded by
            # this term: empirical local/global variability is retained too.
            independent_noise=float(np.sqrt(max(background*(1-background/units),1.)/m))
            noise=max(local_noise,global_noise,independent_noise)
            observed=float(u[k]);score=(observed-background)/noise
            neff=effective_contributors(unit_prefix,a,b,(l0,l1),(r0,r1))
            network=neff>=c['network_neff_min']
            tests.append(dict(duration_s=d,testable=True,center_s=(k+.5)*dt,
                              core_start_s=a*dt,core_end_s=min(b*dt,duration),
                              observed=observed,background=background,b_left=bleft,b_right=bright,
                              noise=noise,local_noise=local_noise,global_noise=global_noise,
                              independent_noise=independent_noise,score=float(score),neff=neff,
                              network_support=bool(network),regime=regime,
                              global_fallback=bool(fallback),global_cells=int(pool.sum()),
                              left_cells=len(left),right_cells=len(right),
                              left_reference_s=[l0*dt,l1*dt],right_reference_s=[r0*dt,r1*dt]))
        eligible=[t for t in tests if t.get('testable') and t['network_support'] and t['score']>0]
        measured=[t for t in tests if t.get('testable')]
        best=max(eligible or measured,key=lambda t:(t['score'],-t['duration_s'])) if measured else None
        candidates.append(dict(proposal=proposal,tests=tests,best=best,
                               eligible=bool(eligible),preselected=False,
                               reason=None if eligible else 'no_positive_network_excess' if measured else 'not_testable'))
    # NMS happens before cutoff selection, so outputs are nested in kappa.
    order=sorted([i for i,r in enumerate(candidates) if r['eligible']],
                 key=lambda i:(-candidates[i]['best']['score'],candidates[i]['proposal']['scale']=='lunga',
                               candidates[i]['proposal']['peak_s']))
    selected=[]
    for i in order:
        x=candidates[i]['best'];conflict=None
        for j in selected:
            y=candidates[j]['best']
            overlap=max(0.,min(x['core_end_s'],y['core_end_s'])-max(x['core_start_s'],y['core_start_s']))
            frac=overlap/min(x['duration_s'],y['duration_s'])
            if abs(x['center_s']-y['center_s'])<=c['minimum_separation_s']+1e-12 or frac>c['core_overlap_fraction']:
                conflict=j;break
        if conflict is None:
            candidates[i]['preselected']=True;selected.append(i)
        else:candidates[i]['suppressed_by']=conflict
    late=occ[(np.arange(n)+.5)*dt>=20]
    glob=dict(units=units,occupancy_q05_q50_q95=np.quantile(late,[.05,.5,.95]).tolist() if len(late) else None,
              zero_bin_fraction=float(np.mean(late==0)) if len(late) else None,slow_regime_edges=edges.tolist(),
              note='Descriptive after20 context, not a whole-record burst/no-burst label')
    return dict(candidates=candidates,preselected=selected,duration_s=float(duration),
                global_context=glob,active_channels=int(fired.any(axis=1).sum()),
                config=c,arrays=dict(context_t=(np.arange(n)+.5)*dt,context_slow=slow,context_regime=regimes))


def calibrate(records,target_rate=CONFIG['target_null_events_per_min']):
    if not np.isfinite(target_rate) or target_rate<0:raise ValueError('Invalid calibration rate')
    if not records:raise ValueError('No calibration records')
    config=records[0]['config']
    scores=[];minutes=0.
    for record in records:
        if record['config']!=config:raise ValueError('Mixed calibration rules')
        minutes+=record['duration_s']/60.
        scores.extend(record['candidates'][i]['best']['score'] for i in record['preselected'])
    if not np.isfinite(scores).all():raise ValueError('Nonfinite calibration score')
    if minutes<=0:raise ValueError('No calibration exposure')
    allowed=int(np.floor(target_rate*minutes+1e-9))
    ordered=np.sort(np.asarray(scores,float))[::-1]
    kappa=float(ordered[allowed]) if len(ordered)>allowed else 0.
    kappa=max(kappa,0.)
    observed=int(np.sum(ordered>kappa))
    return dict(kappa=kappa,target_events_per_min=float(target_rate),exposure_min=minutes,
                allowed=allowed,observed_calibration_events=observed,
                observed_calibration_rate=observed/minutes,calibration_records=len(records),
                candidate_scores=len(scores),config=deepcopy(config),rule='strict score > kappa after duration/support/NMS',
                note='Empirical calibration on operational nulls, not a uniform future FPR guarantee')


def apply(record,model):
    if model.get('config') is not None and model['config']!=record['config']:raise ValueError('Calibration rule mismatch')
    cutoff=float(model['kappa']);events=[]
    if not np.isfinite(cutoff) or cutoff<0:raise ValueError('Invalid cutoff')
    for i in record['preselected']:
        r=record['candidates'][i];b=r['best']
        if b['score']<=cutoff:continue
        e=deepcopy(r['proposal'])
        e.update(P=b['score'],representative_P=b['score'],noise=b['noise'],
                 context=deepcopy(b),context_candidate_index=i,
                 absolute_threshold=b['background']+cutoff*b['noise'])
        events.append(e)
    events.sort(key=lambda e:e['peak_s'])
    summary=dict(events=len(events),short_events=sum(e['scale']=='breve' for e in events),
                  long_added=sum(e['scale']=='lunga' for e in events),
                  active_channels=record['active_channels'],total_channels=record['global_context']['units'],
                  P_threshold_short=cutoff,P_threshold_long=cutoff,
                  score_definition='context excess / empirical local-global variation',
                  calibration='independent pooled nulls; no per-record threshold refit')
    return dict(events=events,summary=summary,config=record['config'])
