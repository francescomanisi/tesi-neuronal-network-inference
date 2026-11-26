"""Procedura v4.1 per il riaddestramento del solo posterior (regole dichiarate prima dei risultati).

Stessa procedura per simulazioni e registrazioni MEA:
1. osservazione MEA: 60 canali; ogni canale unisce k neuroni distinti scelti a caso
   (k = numero di neuroni salvati // 60, seme fisso per simulazione). Per i dati reali
   i canali sono gli elettrodi;
2. rate AutoMIND dei canali (convenzione organoidi: canali come 'exc', bin 1 ms, gauss 5 ms);
3. eventi v4.1 congelati sull'occupazione dei canali (bin 100 ms);
4. ANCORAGGIO v2 (corregge job 145197): fra i massimi locali di rate+rumore (stesso rumore
   1e-7 di AutoMIND) dentro [start-0.3, end+0.3] s si prende quello con prominenza piu alta
   (wlen ufficiale). Il vecchio argmax del rate, a parita di valori, cadeva su un punto che
   non e un massimo locale: prominenza ~0 e larghezza ~0;
5. larghezza, offset, intervalli: formule ufficiali (coherence.burst_from_indices);
6. nessuna regola speciale per il burst iniziale nella procedura per il riaddestramento
   (non esiste nei dati reali); la variante con regola iniziale e solo diagnostica.
"""
import numpy as np

PAD_S = .3
N_CHANNELS = 60


def anchor_indices_v2(events, rate, fs, wlen_s, noise, pad_s=PAD_S):
    from scipy import signal
    x = np.asarray(rate, float) + noise
    n = len(x)
    wlen = int(wlen_s * fs)
    chosen, reasons = [], []
    for i, e in enumerate(events):
        lo = max(1, int(np.floor((e['start_s'] - pad_s) * fs)))
        hi = min(n - 1, int(np.ceil((e['end_s'] + pad_s) * fs)) + 1)
        if hi - lo < 1:
            reasons.append(dict(index=i, reason='empty_interval')); continue
        local = signal.find_peaks(x[lo - 1:hi + 1])[0] + lo - 1
        local = local[(local >= lo) & (local < hi)]
        if not len(local):
            reasons.append(dict(index=i, reason='no_local_maximum')); continue
        prom = signal.peak_prominences(x, local, wlen=wlen)[0]
        k = int(local[int(np.argmax(prom))])
        if k in chosen:
            reasons.append(dict(index=i, reason='duplicate_anchor', anchor_s=k / fs)); continue
        chosen.append(k)
    return sorted(chosen), reasons


def population_units(spikes):
    units = []
    for key in sorted(spikes):
        if key == 't_end' or not key.endswith('_spikes') or not isinstance(spikes[key], dict):
            continue
        for unit in sorted(spikes[key], key=str):
            units.append(np.asarray(spikes[key][unit], float))
    if not units:
        raise ValueError('Nessuna popolazione di spike')
    return units


def mea_view(spikes, seed, n_channels=N_CHANNELS):
    """Canali multi-unita nella convenzione dei dati reali (solo 'exc_spikes')."""
    units = population_units(spikes)
    k = max(1, len(units) // n_channels)
    used = min(len(units), n_channels * k)
    perm = np.random.default_rng(seed).permutation(len(units))[:used]
    channels = {c: np.sort(np.concatenate([units[j] for j in perm[c * k:(c + 1) * k]]))
                for c in range(int(np.ceil(used / k)))}
    return {'exc_spikes': channels, 't_end': spikes['t_end']}, dict(units=len(units), k=k, channels=len(channels))
