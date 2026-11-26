"""Misure di ampiezza adimensionali, identiche per dati reali e simulazioni (vista MEA a 60 canali).

Definite PRIMA di guardare le simulazioni (protocollo in PROTOCOL.json). Ingresso: conteggi di spike
per canale in bin da 100 ms ed eventi del rilevatore v4.2 (stesso codice per reali e simulati).
Ogni misura e' calcolata per evento e riassunta con la mediana per registrazione o simulazione.

- reclutamento:   canali con almeno uno spike nel bin del picco / canali attivi
                  (attivo = almeno uno spike nella registrazione; definizione di detector_v41).
- contrasto:      log10((N_picco + 1) / (N_fondo + 1)); N_picco = spike totali nel bin del picco,
                  N_fondo = media degli spike totali per bin in [picco - 5 s, picco - 1 s].
                  Il +1 evita il rapporto infinito quando il fondo e' nullo (dichiarato, non nascosto).
- frazione_in_burst: spike dentro [inizio, fine] degli eventi / spike totali.
- occupazione_fondo: mediana, sui bin fuori dagli eventi, dei canali con almeno uno spike / canali attivi.
"""
import numpy as np

BIN_S = 0.1
BLOCK_S = 200.0
BASE_WINDOW_S = (-5.0, -1.0)
FEATURES = ('reclutamento', 'contrasto', 'frazione_in_burst', 'occupazione_fondo')


def per_event(counts, events, active):
    total = counts.sum(axis=0).astype(float)
    fired = (counts > 0).sum(axis=0).astype(float)
    n = len(total)
    rows = []
    for e in events:
        k = min(n - 1, int(e['peak_s'] / BIN_S))
        a = max(0, k + int(round(BASE_WINDOW_S[0] / BIN_S)))
        b = max(0, k + int(round(BASE_WINDOW_S[1] / BIN_S)))
        base = float(total[a:b].mean()) if b > a else float('nan')
        rows.append(dict(peak_s=float(e['peak_s']), reclutamento=float(fired[k] / active),
                         contrasto=float(np.log10((total[k] + 1.0) / (base + 1.0))) if np.isfinite(base) else float('nan'),
                         picco_spike=float(total[k]), fondo_spike_per_bin=base))
    return rows


def summarize(counts, events, active):
    """Mediane per registrazione/simulazione; None se non ci sono eventi."""
    if active <= 0 or not events:
        return None
    rows = per_event(counts, events, active)
    n = counts.shape[1]
    inside = np.zeros(n, bool)
    for e in events:
        inside[int(e['start_s'] / BIN_S):max(int(e['start_s'] / BIN_S) + 1, int(np.ceil(e['end_s'] / BIN_S)))] = True
    total = counts.sum(axis=0).astype(float)
    fired = (counts > 0).sum(axis=0).astype(float)
    out = dict(n_eventi=len(events), canali_attivi=int(active),
               reclutamento=float(np.nanmedian([r['reclutamento'] for r in rows])),
               contrasto=float(np.nanmedian([r['contrasto'] for r in rows])),
               frazione_in_burst=float(total[inside].sum() / total.sum()) if total.sum() > 0 else float('nan'),
               occupazione_fondo=float(np.median(fired[~inside]) / active) if (~inside).any() else float('nan'),
               picco_spike_mediano=float(np.median([r['picco_spike'] for r in rows])),
               fondo_spike_mediano=float(np.nanmedian([r['fondo_spike_per_bin'] for r in rows])))
    return out, rows
