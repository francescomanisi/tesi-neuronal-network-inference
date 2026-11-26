"""Regressione di sviluppo su UTSA (finestre gia viste: W, D, V, T, U). Non e una verifica indipendente."""
import json
import sys
from pathlib import Path
import numpy as np
import detector_v41, detector_v42, matching

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
HERE = Path(__file__).parent
config = dict(detector_v42.CONFIG)
for arg in sys.argv[1:]:
    k, v = arg.split('='); config[k] = float(v)

wins = json.loads((HERE / 'annotations_dev.json').read_text())['windows'] + json.loads((HERE / 'U_REVIEW.json').read_text())['windows']
res = {'v41': [], 'v42': []}
per_window = []
for folder in sorted(REC.iterdir()):
    with np.load(folder / 'v4_traces.npz') as z:
        counts = z['counts_uint8']; duration = counts.shape[1] * .1
    out = {'v41': detector_v41.detect_counts(counts, duration), 'v42': detector_v42.detect_counts(counts, duration, config)}
    print(folder.name[:60], {k: (len(v['events']), round(v['summary']['check_false_rate_per_min'], 3)) for k, v in out.items()}, flush=True)
    for w in wins:
        if w['recording'] != folder.name: continue
        row = dict(window=w['window_id'])
        for k, v in out.items():
            m = matching.match_window(w, v['events']); res[k].append(m)
            row[k] = (m.get('annotated'), m.get('detected'), m.get('categories'))
        per_window.append(row)
for k in res: print(k, matching.aggregate(res[k]))
for r in per_window:
    if r['v41'][1] != r['v42'][1]: print(r)
