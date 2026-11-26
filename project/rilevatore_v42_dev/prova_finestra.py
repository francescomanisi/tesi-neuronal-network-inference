"""v4.1 con finestra di prominenza piu ampia: sintetici + regressione UTSA (sviluppo)."""
import json
import sys
from pathlib import Path
import numpy as np
import detector_v41, matching, sintetici

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
HERE = Path(__file__).parent
windows_s = [float(x) for x in sys.argv[1:]] or [2., 5., 10.]
configs = {w: dict(detector_v41.CONFIG, prominence_window_s=w) for w in windows_s}

for name, (trains, expected) in sintetici.cases().items():
    out = {w: detector_v41.detect(trains, sintetici.T, c) for w, c in configs.items()}
    print(f"{name:24s} atteso {expected:3d} | " + ' | '.join(f"{w:g}s: {len(o['events'])} ({o['summary']['check_false_rate_per_min']:.3f})" for w, o in out.items()), flush=True)

wins = json.loads((HERE / 'annotations_dev.json').read_text())['windows'] + json.loads((HERE / 'U_REVIEW.json').read_text())['windows']
res = {w: [] for w in configs}; diffs = []
for folder in sorted(REC.iterdir()):
    with np.load(folder / 'v4_traces.npz') as z:
        counts = z['counts_uint8']; duration = counts.shape[1] * .1
    out = {w: detector_v41.detect_counts(counts, duration, c) for w, c in configs.items()}
    print(folder.name[25:60], {w: (len(o['events']), round(o['summary']['check_false_rate_per_min'], 3)) for w, o in out.items()}, flush=True)
    for win in wins:
        if win['recording'] != folder.name: continue
        row = {}
        for w, o in out.items():
            m = matching.match_window(win, o['events']); res[w].append(m); row[w] = (m.get('detected'), m.get('categories'))
        if len({v[0] for v in row.values()}) > 1: diffs.append((win['window_id'], win.get('count', len(win.get('events', []))), row))
for w in res: print(f'{w:g}s', matching.aggregate(res[w]))
for d in diffs: print(d)
