"""Modello a episodi: finestre U15, T09, U08, N13 + quadro per registrazione UTSA."""
import json
from pathlib import Path
import numpy as np
import detector_v41, episodi

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
HERE = Path(__file__).parent
wins = {w['window_id']: w for w in json.loads((HERE / 'annotations_dev.json').read_text())['windows'] +
        json.loads((HERE / 'U_REVIEW.json').read_text())['windows']}
results = {}
for folder in sorted(REC.iterdir()):
    with np.load(folder / 'v4_traces.npz') as z:
        counts = z['counts_uint8']; d = counts.shape[1] * .1
    r = detector_v41.detect_counts(counts, d)
    eps = episodi.group(r['events'], r['occ'], r['summary']['active_channels'])
    results[folder.name] = (r, eps)
    kinds = {k: sum(e['kind'] == k for e in eps) for k in ('burst', 'scarica_continua_modulata')}
    tr = [e['tonic_fraction'] for e in eps]
    print(f"{folder.name[19:62]:44s} gobbe {len(r['events']):4d} episodi {len(eps):4d} {kinds} "
          f"fondo/canali mediano {np.median(tr) if tr else float('nan'):.2f} sottopicchi medi "
          f"{np.mean([e['n_subpeaks'] for e in eps]) if eps else float('nan'):.2f}")
for wid in ('U15', 'T09', 'U08', 'U14', 'U16', 'U12', 'U07', 'U01', 'W06', 'V11', 'T14'):
    w = wins[wid]; r, eps = results[w['recording']]
    inside = [e for e in eps if e['start_s'] < w['end_s'] and e['end_s'] > w['start_s']]
    print(wid, 'tue annotazioni', len(w.get('events', [])), '| episodi', len(inside),
          [(round(e['peak_s'], 1), e['kind'][:8], e['n_subpeaks'], round(e['tonic_fraction'], 2)) for e in inside])
rat = ROOT / 'outputs' / 'review_i23252_v4_v41' / 'SIGILLATO_aprire_dopo_annotazione' / 'recordings' / 'R06'
z = np.load(rat / 'v41_traces.npz'); ev = json.loads((rat / 'v41_events.json').read_text())
g = [x for x in episodi.group(ev, z['occ'], 120) if x['start_s'] < 1450 and x['end_s'] > 1430]
print('N13 episodi', len(g), [(round(x['start_s'], 1), round(x['end_s'], 1), x['kind'][:8], x['n_subpeaks']) for x in g])
