"""Fixed descriptive checks; never modify conditioning, training or D5 ranking."""
from pathlib import Path
import csv
import numpy as np
import native_core as core


def summarize(path, cutoff=20., duration=200.1):
    if not Path(path).is_file():
        return dict(state='not_measured', n=None, intervals=None, CV=None,
                    IBI_s=None, height_mean=None, height_median=None)
    with np.load(path, allow_pickle=False) as data:
        times = np.asarray(data['burst_times'], float)
        heights = np.asarray(data['burst_heights'], float)
    if (times.ndim != 1 or times.shape != heights.shape
            or not np.isfinite(times).all() or not np.isfinite(heights).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Invalid saved peak times/heights for diagnostics')
    mask = (times >= cutoff) & (times < duration)
    selected, h = times[mask], heights[mask]
    ibi = np.diff(selected)
    mean = float(ibi.mean()) if len(ibi) else None
    cv = float(ibi.std(ddof=0) / mean) if len(ibi) >= 2 and mean > 0 else None
    return dict(state='measured' if cv is not None else 'insufficient_intervals',
                n=len(selected), intervals=len(ibi), CV=cv, IBI_s=mean,
                height_mean=float(h.mean()) if len(h) else None,
                height_median=float(np.median(h)) if len(h) else None,
                cutoff_s=cutoff, used_for_training_or_ranking=False)


def collect(output, spec, cfg):
    output = Path(output)
    rows = []
    for target in spec['targets']:
        for arm in cfg['arms']:
            folder = output / 'targets' / target['id'] / 'arms' / arm
            plan = core.read(folder / 'plan.json')
            if plan is None:
                plan = [dict(task='circuito%02d_seme1' % (i+1), sample_row=i)
                        for i in range(cfg['sampling']['keep'])]
            for cutoff in (0., 20.):
                real = summarize(folder / 'target/rate_trace.npz', cutoff,
                                 target['duration_s'])
                rows.append(dict(real, target=target['id'], arm=arm, role='real',
                                 candidate=None, cutoff_s=cutoff))
                for item in plan:
                    sim = summarize(folder / 'tasks' / item['task'] / 'native_rate_trace.npz',
                                    cutoff, target['duration_s'])
                    values = dict(sim, target=target['id'], arm=arm, role='simulated',
                                  candidate=item['sample_row']+1, cutoff_s=cutoff)
                    a, b = sim.get('height_mean'), real.get('height_mean')
                    values['height_ratio_same_cutoff'] = a / b if (
                        a is not None and b is not None and b > 0) else None
                    rows.append(values)
    path = output / 'TRANSITORIO.csv'
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows
