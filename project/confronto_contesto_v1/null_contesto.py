"""Independent calibration/verification generators; operational labels explicit."""
import numpy as np


def generate(item):
    rng=np.random.default_rng(int(item['seed']))
    n=int(item['units']);duration=float(item.get('duration_s',200.1));dt=.1
    t=(np.arange(int(np.ceil(duration/dt)))+.5)*dt
    rate=float(item.get('rate',1.75));family=item['family']
    heterogeneity=rng.lognormal(-.125,.5,n)
    drive=np.ones(len(t),float)
    if family=='drift':
        drive=1+.75*np.sin(2*np.pi*t/rng.uniform(45,85)+rng.uniform(0,2*np.pi))
    elif family=='blocks':
        drive[:]=0.;a=7.
        while a<duration:
            a+=rng.uniform(4,10);b=min(a+rng.uniform(6,24),duration)
            drive[(t>=a)&(t<b)]=1.;a=b
    elif family=='single_channel':rate=.01
    elif family=='colored_challenge':
        x=np.zeros(len(t));phi=np.exp(-dt/.5)
        eps=rng.normal(0,np.sqrt(1-phi*phi),len(t))
        for k in range(1,len(t)):x[k]=phi*x[k-1]+eps[k]
        drive=np.exp(.8*x-.32)
    elif family!='tonic':raise ValueError('Unknown null family')
    counts=rng.poisson(heterogeneity[:,None]*rate*drive[None,:]*dt)
    if family=='single_channel':
        for center in (20.,50.,80.,110.,140.,170.):
            mask=abs(t-center)<rng.choice([.2,.5,1.5])
            counts[0,mask]+=rng.poisson(12,size=int(mask.sum()))
    truth=None if family=='colored_challenge' else []
    return counts,truth,dict(tolerance_s=.5,
                             note='Shared fast drive is unlabelled; slow/state changes are operational nulls, not a universal biological definition.',
                             units=n,mean_background_rate=rate,family=family)
