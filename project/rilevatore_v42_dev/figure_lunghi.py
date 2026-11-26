"""Figure degli eventi aggiunti dalla scala lunga (sviluppo, per ispezione visiva)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import detector_v42

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
for key in sys.argv[2:]:
    folder = [f for f in REC.iterdir() if key in f.name][0]
    with np.load(folder / 'v4_traces.npz') as z:
        counts = z['counts_uint8']; duration = counts.shape[1] * .1
    r = detector_v42.detect_counts(counts, duration)
    longs = [e for e in r['events'] if e['scale'] == 'lunga']
    print(key, r['summary'], [round(e['peak_s'], 1) for e in longs])
    for i, e in enumerate(longs[:8]):
        a, b = max(0, e['peak_s'] - 15), min(duration, e['peak_s'] + 15)
        m = (r['t'] >= a) & (r['t'] < b)
        fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
        ax[0].plot(r['t'][m], r['occ'][m], lw=.6, color='gray', label='canali attivi')
        ax[0].plot(r['t'][m], r['z_long'][m] + np.median(r['occ']), color='green', lw=1, label='inviluppo lungo')
        for x in r['events']:
            if a <= x['peak_s'] < b:
                ax[0].axvline(x['peak_s'], color='crimson' if x['scale'] == 'lunga' else 'blue', lw=1)
        ax[0].axvspan(e['start_s'], e['end_s'], color='crimson', alpha=.1); ax[0].legend(fontsize=7)
        lo, hi = int(a / .1), int(np.ceil(b / .1))
        ax[1].imshow(counts[:, lo:hi] > 0, aspect='auto', origin='lower', cmap='Greys', extent=(a, b, 0, counts.shape[0]))
        ax[1].set_xlabel('tempo (s)'); fig.suptitle(f'{key} evento lungo {e["peak_s"]:.1f} s (rosso), brevi in blu')
        fig.tight_layout(); fig.savefig(OUT / f'{key}_{i}.png', dpi=80); plt.close(fig)
