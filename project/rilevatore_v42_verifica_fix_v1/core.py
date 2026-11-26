"""Compatibility audit only: no posterior, training, or new simulation."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

FEATURES = ['burst_interval_mean', 'burst_interval_cv', 'burst_width_mean', 'burst_offset_time_mean']


def safe(obj):
    if isinstance(obj, dict): return {str(k): safe(v) for k,v in obj.items()}
    if isinstance(obj, np.ndarray) and obj.ndim == 0: return safe(obj.item())
    if isinstance(obj, (list, tuple, np.ndarray)): return [safe(v) for v in obj]
    if isinstance(obj, (np.integer, np.bool_)): return obj.item()
    if isinstance(obj, (float, np.floating)): return float(obj) if math.isfinite(obj) else None
    return obj


def write(path, obj):
    Path(path).write_text(json.dumps(safe(obj), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def stats(times, widths, offsets):
    times = np.asarray(times, float)
    ibi = np.diff(times)
    return dict(burst_interval_mean=float(ibi.mean()) if len(ibi) else None,
                burst_interval_cv=float(ibi.std(ddof=0)/ibi.mean()) if len(ibi) and ibi.mean()>0 else None,
                burst_width_mean=float(np.mean(widths)) if len(widths) else None,
                burst_offset_time_mean=float(np.mean(offsets)) if len(offsets) else None)


def select(paths, limit):
    """Deterministic round-robin over source run, never by result/feature value."""
    groups = {}
    for p in sorted(set(map(Path, paths))):
        # A task folder is under tasks; group by run before that component.
        parts = p.parts
        key = str(Path(*parts[:parts.index('tasks')])) if 'tasks' in parts else str(p.parent.parent)
        groups.setdefault(key, []).append(p)
    groups = {k: sorted(v, key=lambda p: hashlib.sha256(str(p).encode()).hexdigest()) for k,v in groups.items()}
    result = []
    while groups and len(result) < limit:
        for key in sorted(list(groups)):
            result.append(groups[key].pop(0))
            if not groups[key]: del groups[key]
            if len(result) == limit: break
    return result


def classify(a, b):
    out = {}
    for k in FEATURES:
        x,y=a.get(k),b.get(k)
        if x is None or y is None or not np.isfinite([x,y]).all():
            out[k] = dict(state='unavailable', difference=None, log10_ratio=None)
        else:
            out[k] = dict(state='compared', difference=y-x,
                          log10_ratio=float(np.log10(y/x)) if x>0 and y>0 else None)
    return out
