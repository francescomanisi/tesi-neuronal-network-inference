import numpy as np
def prepare(spikes, requested=250.):
    if not isinstance(spikes,dict) or 'exc_spikes' not in spikes:
        raise ValueError('Reference must be seconds-based spike dictionary with exc_spikes')
    declared=spikes.get('t_end')
    duration=min(requested,float(declared)) if declared is not None else requested
    if duration<=30:raise ValueError('Reference too short for frozen surrogate shifts')
    units=spikes['exc_spikes']
    if not isinstance(units,dict) or not units:raise ValueError('No reference channels')
    trains=[];removed=0
    for unit in sorted(units,key=str):
        a=np.asarray(units[unit],float)
        if a.ndim!=1 or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid reference spike seconds')
        removed+=int((a>=duration).sum())
        trains.append(np.sort(a[a<duration]))
    return {'exc_spikes':dict(enumerate(trains)),'t_end':duration},trains,dict(
        requested_duration_s=requested,declared_duration_s=declared,actual_duration_s=duration,
        removed_after_window=removed,channels=len(trains),total_spikes=sum(map(len,trains)),
        crop_policy='First min(requested,declared) seconds; absent declared uses explicit 250s window, not last spike')
