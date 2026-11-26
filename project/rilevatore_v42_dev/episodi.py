"""Modello a EPISODI sopra gli eventi v4.x (sviluppo, definizione proposta dall'utente il 2026-10-15).

- Un episodio finisce solo quando la rete torna al fondo e ci resta almeno `min_silence_s` (0.6 s).
  Il test usa l'occupazione leggermente smussata (gauss 0.2 s), cosi i singoli bin rumorosi del fondo
  non "tengono acceso" l'episodio; soglia = fondo + `fraction` (0.25) * (picco minore - fondo).
  Cali brevi o parziali fra gobbe non separano: le gobbe interne diventano sottopicchi
  (come burst_numsubpeaks di AutoMIND).
- Fondo = quantile 20% dell'occupazione grezza (bin 100 ms) su +-30 s.
- Classe: se il fondo e almeno `tonic_fraction` (15%) dei canali attivi, la rete non si spegne mai:
  l'episodio e una MODULAZIONE DI SCARICA CONTINUA, non un burst.
Atteso dall'utente: U15 = 2 burst, T09 = 1, U08 = scarica continua, N13 = 2.
"""
import numpy as np

import detector_v4 as v4

PARAMS = dict(min_silence_s=.6, fraction=.25, smooth_s=.2, tonic_fraction=.15,
              baseline_window_s=60., baseline_quantile=.2, bin_s=.1)


def baseline(occ, p=PARAMS):
    dt = p['bin_s']; n = len(occ)
    half = max(1, int(round(p['baseline_window_s'] / dt)) // 2); step = max(1, int(round(1. / dt)))
    anchors = np.unique(np.r_[np.arange(0, n, step), n - 1])
    vals = [np.quantile(occ[max(0, k - half):min(n, k + half + 1)], p['baseline_quantile']) for k in anchors]
    return np.interp(np.arange(n), anchors, vals)


def group(events, occ, n_channels, p=PARAMS):
    if not events: return []
    dt = p['bin_s']; occ = np.asarray(occ, float); base = baseline(occ, p)
    s = v4.gauss(occ, p['smooth_s'], dt)
    need = max(1, int(round(p['min_silence_s'] / dt)))
    idx = lambda x: min(len(occ) - 1, int(x / dt))
    ev = sorted(events, key=lambda e: e['peak_s'])
    groups = [[ev[0]]]
    for e in ev[1:]:
        i, j = idx(groups[-1][-1]['peak_s']), idx(e['peak_s'])
        b = base[i:j + 1]
        low = min(s[i], s[j])
        quiet = s[i:j + 1] <= b + p['fraction'] * np.maximum(low - b, 0)
        run = np.convolve(quiet.astype(int), np.ones(need, int), 'valid').max() if len(quiet) >= need else 0
        (groups.append([e]) if run >= need else groups[-1].append(e))
    out = []
    tonic_min = p['tonic_fraction'] * n_channels
    merged = []
    for g in groups:
        # scarica continua: se anche nel tratto fra due gruppi il fondo resta tonico, la rete non
        # si e mai spenta -> un unico episodio di scarica continua (conferma utente su U08).
        if merged:
            i, j = idx(merged[-1][-1]['peak_s']), idx(g[0]['peak_s'])
            ends_tonic = base[idx(merged[-1][0]['peak_s'])] >= tonic_min and base[j] >= tonic_min
            if ends_tonic and base[i:j + 1].min() >= tonic_min:
                merged[-1] = merged[-1] + g; continue
        merged.append(g)
    groups = merged
    for g in groups:
        top = max(g, key=lambda e: occ[idx(e['peak_s'])])
        k = idx(top['peak_s']); tonic = float(base[k])
        out.append(dict(start_s=min(e['start_s'] for e in g), end_s=max(e['end_s'] for e in g), peak_s=top['peak_s'],
                        peak_channels=float(occ[k]), tonic_channels=tonic, tonic_fraction=tonic / n_channels,
                        kind='scarica_continua_modulata' if tonic / n_channels >= p['tonic_fraction'] else 'burst',
                        n_subpeaks=len(g) - 1, member_peaks_s=[e['peak_s'] for e in g]))
    return out
