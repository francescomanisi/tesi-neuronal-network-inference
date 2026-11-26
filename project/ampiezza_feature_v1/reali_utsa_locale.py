"""Valori reali UTSA (8 registrazioni, 30 min) delle misure di ampiezza, calcolati in locale.

Ingresso (sola lettura): outputs/review_rilevatore_rete_utsa_v4/recordings/*/v4_traces.npz
(conteggi per canale in bin da 100 ms, 'counts_uint8'). Eventi: rilevatore v4.2 rieseguito qui.
Uscita: reali_utsa.json nella cartella del pacchetto.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detector_v42  # noqa: E402
import features  # noqa: E402

ROOT = HERE.parents[1]
REC = ROOT / 'outputs' / 'review_rilevatore_rete_utsa_v4' / 'recordings'
SHORT = {'Bic': 'Bicuculline', 'AMPA+100uMAPV': 'AMPA+APV', 'NMDA': 'NMDA+CNQX', 'GABA': 'GABA',
         'Glutamate': 'Glutamate', 'Base': 'Base', 'CGP36216': 'CGP36216', 'Baclofen': 'Baclofen'}


def label(name):
    return next((v for k, v in SHORT.items() if k in name), name)


def main():
    out = {}
    for folder in sorted(p for p in REC.iterdir() if p.is_dir()):
        with np.load(folder / 'v4_traces.npz') as z:
            counts = z['counts_uint8'].astype(np.int64)
        duration = counts.shape[1] * features.BIN_S
        det = detector_v42.detect_counts(counts, duration)
        active = det['summary']['active_channels']
        res = features.summarize(counts, det['events'], active)
        name = label(folder.name)
        # Variabilita fra blocchi da 200 s (durata delle simulazioni): eventi della rilevazione
        # sui 30 min, riassunti blocco per blocco; blocchi con meno di 3 eventi esclusi.
        blocks = []
        nb = int(features.BLOCK_S / features.BIN_S)
        for i in range(counts.shape[1] // nb):
            t0 = i * features.BLOCK_S
            ev = [dict(e, peak_s=e['peak_s'] - t0, start_s=max(0., e['start_s'] - t0), end_s=e['end_s'] - t0)
                  for e in det['events'] if t0 <= e['peak_s'] < t0 + features.BLOCK_S]
            if len(ev) >= 3:
                r = features.summarize(counts[:, i * nb:(i + 1) * nb], ev, active)
                if r: blocks.append(dict(blocco=i, **r[0]))
        out[name] = dict(cartella=folder.name, durata_s=duration, eventi_v42=len(det['events']),
                         riassunto=res[0] if res else None, blocchi_200s=blocks)
        print(name, json.dumps(out[name]['riassunto']))
    (HERE / 'reali_utsa.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
