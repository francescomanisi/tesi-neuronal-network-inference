"""Marginal empirical expansion. No density/NLL claim for corrected sample clouds."""
import math
import numpy as np
from scipy.special import expit
from pilot_core import wilson

def logit(u):
    u=np.asarray(u,dtype=float)
    if not np.isfinite(u).all() or np.any(u<=0) or np.any(u>=1):raise ValueError('Coordinate prior non interne')
    return np.log(u)-np.log1p(-u)

def fit_expansion(samples,truth,level=.9):
    z=logit(samples);true=logit(truth)
    if z.ndim!=3 or z.shape[0]!=len(true) or z.shape[2]!=4 or true.shape!=(len(z),4):raise ValueError('Forma calibrazione')
    n=len(z);order=math.ceil((n+1)*level)
    if not 0<level<1 or order>n:raise ValueError('Campione insufficiente per il rango richiesto')
    low,med,high=np.quantile(z,[(1-level)/2,.5,1-(1-level)/2],axis=1)
    den=np.where(true>=med,high-med,med-low)
    if np.any(den<=0) or not np.isfinite(den).all():raise ValueError('Intervalli degeneri')
    score=np.abs(true-med)/den
    factors=np.maximum(1.,np.sort(score,axis=0)[order-1])
    if not np.isfinite(factors).all():raise ValueError('Fattori non finiti')
    return {'method':'coordinatewise logit expansion; empirical marginal 90% correction',
            'n_calibration':n,'nominal':level,'order_statistic_1_based':order,
            'factors':factors.tolist(),'max_calibration_score':score.max(0).tolist(),
            'warning':'No exact Bayesian posterior, joint/conditional calibration or MEA/OOD coverage certificate. Factors learned only on calibration cases; audit excluded.'}

def expand(samples,correction):
    u=np.asarray(samples);z=logit(u);med=np.median(z,axis=-2,keepdims=True)
    factor=np.asarray(correction['factors'])
    if factor.shape!=(4,) or not np.isfinite(factor).all() or np.any(factor<1):raise ValueError('Espansione invalida')
    raw=expit(med+(z-med)*factor);clipped=np.clip(raw,1e-7,1-1e-7)
    rate=np.mean((raw<=1e-7)|(raw>=1-1e-7),axis=tuple(range(raw.ndim-1)))
    return clipped,rate.tolist()

def metrics(samples,truth):
    u=np.asarray(samples);truth=np.asarray(truth);n=len(truth)
    if u.ndim!=3 or truth.shape!=(n,4) or len(u)!=n:raise ValueError('Forma audit')
    result={'n_cases':n,'draws_per_case':u.shape[1],'coverage':{},'coverage_wilson95':{}}
    for level in [.5,.8,.9]:
        lo,hi=np.quantile(u,[(1-level)/2,1-(1-level)/2],axis=1);k=((truth>=lo)&(truth<=hi)).sum(0)
        result['coverage'][str(level)]=(k/n).tolist();result['coverage_wilson95'][str(level)]=[wilson(int(x),n) for x in k]
    result.update(mean90_width_prior_units=np.mean(np.quantile(u,.95,axis=1)-np.quantile(u,.05,axis=1),axis=0).tolist(),
                  mean_abs_median_error_prior_units=np.mean(abs(np.median(u,axis=1)-truth),axis=0).tolist(),
                  note='Audit marginale su nuovi circuiti; 64 casi non certificano accuratezza condizionale o congiunta.')
    return result
