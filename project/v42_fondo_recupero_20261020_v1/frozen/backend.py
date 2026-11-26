"""Frozen author's numerical functions and original MK1 rate configuration."""
import importlib.util,pickle
from pathlib import Path
import numpy as np
from core import digest

SEED=20241121
AUTHOR_SHA='fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f'

def module():
    spec=importlib.util.spec_from_file_location('frozen_author_spikes',Path(__file__).parent/'spikes_summary_official.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def convert(trains,fs):
    # Same sample rounding and seconds conversion as prior UTSA author controls.
    return {'exc_spikes':{str(i):np.round(np.asarray(t)*fs)/fs for i,t in enumerate(trains)}}

def events(burst,duration):
    ips=np.asarray(burst['burst_width_ips'])
    return [dict(peak_s=float(t),start_s=float(ips[i,0]),end_s=float(ips[i,1]),
        left_censored=bool(ips[i,0]<=0),right_censored=bool(ips[i,1]>=duration),
        height=float(burst['burst_heights'][i])) for i,t in enumerate(burst['burst_times'])]

def count(events,a,b):
    return dict(peaks=sum(a<=e['peak_s']<b for e in events),
        support=sum(e['start_s']<b and e['end_s']>a for e in events))

class Backend:
    def __init__(self,options,expected_sha=AUTHOR_SHA):
        import brian2 as b2
        if digest(options)!=expected_sha:raise ValueError('Author MK1 artifact changed: unexpected SHA256')
        self.ss=module()
        with Path(options).open('rb') as f:self.options=pickle.load(f)
        self.settings=self.options['params_analysis']
        p=self.settings
        if set(p['pop_sampler'])!={'exc'} or p['pop_sampler']['exc'] is not None:
            raise ValueError('Expected MK1 full exc sampler; do not silently resample channels')
        self.dt=float(p['dt_poprate']/b2.second)
        self.dt_bin=float(self.options['params_settings']['dt']/b2.second)
        if not 0<self.dt_bin<=self.dt:raise ValueError('Invalid author rate time steps')
        self.kwargs={k:v for k,v in p.items() if 'burst_' in k}
        self.original_ratio=float(self.kwargs['min_burst_height_ratio'])
        self.kwargs['min_burst_height_ratio']=.8
        self.kwargs['verbose']=False
        self.provenance=dict(options_sha256=digest(options),source_sha256=digest(Path(__file__).parent/'spikes_summary_official.py'),
            params_repr={k:repr(v) for k,v in p.items()},effective_detection_repr={k:repr(v) for k,v in self.kwargs.items()},
            dt=self.dt,dt_bin=self.dt_bin,seed=SEED,ratio_requested=.8,ratio_in_author_artifact=self.original_ratio,
            threshold_scope='author burst_max_window on full recording; not re-estimated in 20s windows')
    def analyze(self,trains,fs,duration):
        np.random.seed(SEED)
        p=self.settings
        rates=self.ss.compute_poprate_from_spikes(convert(trains,fs),t_collect=(0,duration),dt=self.dt,
            dt_bin=self.dt_bin,pop_sampler=p['pop_sampler'],smooth_std=p['smooth_std'])
        rate=self.ss.compute_average_pop_rates(rates,p['pop_sampler'])
        np.random.seed(SEED)
        burst=self.ss.get_popburst_peaks(rate,fs=1/self.dt,**self.kwargs)
        return np.asarray(rates['t_ds']),np.asarray(rate),events(burst,duration)
