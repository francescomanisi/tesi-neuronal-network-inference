"""Operational Python port of selected published criteria, not a validated v5.

Paper 80% and repository script 75% are distinct controls. Kernel windows are
analysis windows, not measured event supports. No valley/drop rule is imported.
"""
import numpy as np

DT=.001
VARIANTS={
    'ratio80_codefloor': dict(ratio=.8,native_floor=1.,interpretation='80% text, floor1 on script numeric scale'),
    'ratio75_codefloor': dict(ratio=.75,native_floor=1.,interpretation='75% and floor1 from published script'),
    'ratio80_total1hz': dict(ratio=.8,native_floor=.001,interpretation='absolute-scale sensitivity: 1 spike/s TOTAL = .001 native'),
}
SUB=dict(before_s=.5,after_s=2.5,height_ratio=.25,width_s=.05,distance_s=.2,max_peaks=10)


def binary_population(trains,duration,dt=DT):
    if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid duration')
    n=int(np.ceil(duration/dt-1e-9));x=np.zeros(n,float);spikes=0;occupied=0
    for tr in trains:
        a=np.asarray(tr,float)
        if a.ndim!=1 or not np.isfinite(a).all() or (a<0).any() or (a>=duration).any():
            raise ValueError('Invalid raw spike train')
        idx=np.unique(np.minimum((a/dt).astype(int),n-1));x[idx]+=1
        spikes+=len(a);occupied+=len(idx)
    return x,dict(raw_spikes=spikes,occupied_channel_bins=occupied,
                  collisions_within_channel_bin=spikes-occupied,channels=len(trains),bin_s=dt)


def gaussian100():
    k=np.arange(100)-49.5;w=np.exp(-.5*(2.5*k/49.5)**2)
    return w/w.sum()


def population_trace(trains,duration):
    x,info=binary_population(trains,duration);g=gaussian100()
    # Explicit even-window crop: MATLAB conv(x,g,'same') starts at floor(M/2).
    full=np.convolve(x,g,'full');y=full[len(g)//2:len(g)//2+len(x)]
    info.update(scale='smoothed occupied-channel count per 1ms bin; not mean Hz/channel',
                gaussian_length_samples=100,gaussian_alpha=2.5,gaussian_sigma_s=.0198,
                boundary='zero extension, explicit even-window central crop',
                conversion_to_total_hz='divide by .001; binary collisions remain lost')
    return y,info


def choose_separated(indices,heights,min_distance):
    """Highest first, exclude closer peaks; deterministic earlier-index tie break."""
    chosen=[]
    for i,h in sorted(zip(indices,heights),key=lambda q:(-float(q[1]),int(q[0]))):
        if all(abs(int(i)-j)>=min_distance for j in chosen):chosen.append(int(i))
    return sorted(chosen)


def primary_indices(y,ratio,native_floor):
    from scipy.signal import find_peaks
    x=np.asarray(y,float)
    if not len(x) or not np.isfinite(x).all() or (x<0).any():raise ValueError('Invalid paper trace')
    threshold=max(native_floor,ratio*float(x.max()))
    # MATLAB returns first plateau sample, SciPy normally returns its center.
    _,props=find_peaks(x,height=threshold,plateau_size=True)
    idx=props['left_edges']
    return choose_separated(idx,x[idx],1000),threshold


def subpeaks(y,main_indices):
    from scipy.signal import find_peaks
    x=np.asarray(y);rows=[];mains=np.asarray(main_indices,int)
    for peak in mains:
        lo=int(peak-500);hi=int(peak+2500)
        row=dict(primary_index=int(peak),primary_s=float(peak*DT),window_start_s=lo*DT,window_end_s=hi*DT)
        if lo<0 or hi>=len(x):
            rows.append(dict(**row,state='incomplete_window',peaks=[],secondary_count=None));continue
        kernel=x[lo:hi+1];A=float(kernel.max())
        if A<=0:raise ValueError('Nonpositive accepted kernel')
        p,props=find_peaks(kernel/A,height=SUB['height_ratio'],width=SUB['width_s']/DT,
                           distance=SUB['distance_s']/DT,prominence=1/A,plateau_size=True)
        p=props['left_edges'][:SUB['max_peaks']];details=[]
        for j,k in enumerate(p):
            absolute=int(lo+k)
            # These flags describe exact seed identity; no arbitrary 50ms exclusion.
            identity='primary' if absolute==peak else ('other_primary' if absolute in mains else
                     ('preceding_peak' if absolute<peak else 'secondary_candidate'))
            details.append(dict(index=absolute,peak_s=absolute*DT,height_ratio=float(kernel[k]/A),
                width_halfprom_s=float(props['widths'][j]*DT),prominence_normalized=float(props['prominences'][j]),identity=identity))
        others=[int(v) for v in mains if v!=peak and lo<=v<=hi]
        rows.append(dict(**row,state='analyzed',kernel_maximum=A,normalization='maximum of 3s kernel, not guaranteed first peak',
            main_equals_kernel_max=bool(np.isclose(x[peak],A)),peaks=details,
            all_peaks_including_primary=len(details),primary_was_found=any(d['identity']=='primary' for d in details),
            secondary_count=sum(d['identity']=='secondary_candidate' for d in details),
            other_main_indices_in_window=others,
            caveat='Window may overlap other events; secondary counts are candidates, not unique episode assignments'))
    return rows


def detect(y):
    out={}
    for name,cfg in VARIANTS.items():
        idx,threshold=primary_indices(y,cfg['ratio'],cfg['native_floor'])
        out[name]=dict(indices=idx,peak_times_s=[i*DT for i in idx],n_peaks=len(idx),threshold_native=threshold,
                       configuration=cfg,subpeaks=subpeaks(y,idx))
    return out
