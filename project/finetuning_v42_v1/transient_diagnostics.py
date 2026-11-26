"""Controllo predichiarato dopo20s; non modifica training, detection o ranking D4."""
from pathlib import Path
import numpy as np


def summarize(path, cutoff=20.0, duration=200.1):
    if not Path(path).is_file():
        return {'state':'not_measured','n_after20':None,'CV_after20':None,'IBI_after20':None}
    with np.load(path,allow_pickle=False) as z:
        times=np.asarray(z['burst_times'],float)
    if not np.isfinite(times).all() or (np.diff(times)<0).any():
        raise ValueError('Tempi non validi nella diagnostica dopo transitorio')
    selected=times[(times>=cutoff)&(times<duration)]
    ibi=np.diff(selected)
    mean=float(ibi.mean()) if len(ibi) else None
    cv=float(ibi.std(ddof=0)/mean) if len(ibi)>=2 and mean>0 else None
    return {'state':'measured' if cv is not None else 'insufficient_intervals',
            'n_after20':int(len(selected)),'CV_after20':cv,'IBI_after20':mean,
            'cutoff_s':cutoff,'used_for_training_or_ranking':False}
