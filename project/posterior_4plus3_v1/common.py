"""Shared scientific contract. This is a pilot on a reconstructed QC pool."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
STOP = False

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vendor'))
import feature_contract as fc

EXTRA = ['rise_10_90_s', 'decay_90_10_s', 'late_area_fraction']
FEATURES = list(fc.FEATURES_4) + EXTRA
TRAIN_SEEDS = [202610051, 202610052, 202610053]
PROTOCOL = {
    'version': 'posterior_4plus3_pilot_v1', 'features': FEATURES,
    'theta_order': list(fc.THETA_NAMES), 'train_seeds': TRAIN_SEEDS,
    'estimand': 'conditional theta density of the reconstructed original QC pool, further restricted to valid x7 and >=3 accepted epochs',
    'selection': 'only group=training; inverse original inclusion probability; no clipped proposals, OAT or chosen circuits',
    'shape_aggregation': 'existing quality_core summary *_median; same extractor for reference and simulation',
    'transforms': 'official log10 for x4; log1p seconds for rise/decay; identity late_area_fraction; weighted train-only standardization',
    'split': 'preserve source split; reject theta groups crossing splits; both arms same rows',
    'test_limit': 'source test has previously been inspected; diagnostic only, not untouched confirmatory data',
    'minimum_rows': {'train': 300, 'validation': 50, 'test': 50},
    'minimum_ess': {'train': 100, 'validation': 20, 'test': 20},
    'training': {'max_epochs': 300, 'patience': 30, 'batch': 128, 'lr': 0.0005},
    'ppc': {'circuits_per_fit': 8, 'seeds_per_circuit': 2, 'duration_s': 200.1,
            'selection': 'first samples, no fit ranking; fresh common random/batch seeds across arms'},
    'claims': 'exploratory reconstruction, not the published posterior or a guarantee of improved morphology',
}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    # All non-finite values remain visibly missing in reports.
    def clean(x):
        if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)): return [clean(v) for v in x]
        if isinstance(x, np.generic): return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x): return None
        return x
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    os.replace(tmp, path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def ess(w):
    w=np.asarray(w,float)
    return float(w.sum()**2 / (w@w)) if len(w) else 0.

def transform(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=7 or not np.isfinite(x).all(): raise ValueError('invalid x7')
    if (x[:,4:6]<0).any() or (x[:,6]<0).any() or (x[:,6]>1).any(): raise ValueError('shape feature out of domain')
    return np.column_stack([fc.transform(x[:,:4],fc.FEATURES_4),np.log1p(x[:,4:6]),x[:,6]])

def weighted_scaler(x,w):
    w=np.asarray(w,float); w=w/w.sum()
    m=(x*w[:,None]).sum(0); s=np.sqrt(((x-m)**2*w[:,None]).sum(0))
    if not np.isfinite(s).all() or (s<1e-10).any(): raise ValueError('constant/invalid training feature')
    return m,s

def check_deadline(deadline):
    if STOP or time.time()>deadline: raise TimeoutError('soft deadline or signal; resume same run')

def stats(values):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    return {'n':len(a),'median':float(np.median(a)) if len(a) else None,
            'q25':float(np.percentile(a,25)) if len(a) else None,
            'q75':float(np.percentile(a,75)) if len(a) else None}
