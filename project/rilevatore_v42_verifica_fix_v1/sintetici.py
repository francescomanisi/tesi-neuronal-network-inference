"""Casi sintetici (60 canali): v4.1 contro v4.2. Non sono dati biologici."""
import numpy as np
import detector_v41, detector_v42

T = 200.


def channels(rng, background_hz, blocks, n=60, p_join=.8):
    """blocks: lista di (inizio, durata, rate_hz) di attivita sincrona."""
    out = []
    for _ in range(n):
        sp = [rng.uniform(0, T, rng.poisson(background_hz * T))]
        for t0, dur, hz in blocks:
            if rng.random() < p_join:
                sp.append(t0 + rng.uniform(0, dur, rng.poisson(hz * dur)))
        a = np.sort(np.concatenate(sp)); out.append(a[(a >= 0) & (a < T)])
    return out


def cases(seed=3):
    rng = np.random.default_rng(seed)
    c = {}
    c['burst_lunghi_5s'] = (channels(rng, .3, [(t, 5., 8.) for t in (20, 70, 120, 170)]), 4)
    blocks = []
    for t in (30., 110.):     # stile N13: tre gobbe con cali al 30%, poi silenzio, poi un blocco
        blocks += [(t, 2.5, 10.), (t + 2.8, 1.2, 10.), (t + 4.3, 1.2, 10.), (t + 8.5, 3., 10.)]
    c['episodio_N13'] = (channels(rng, .2, blocks), 4)
    c['densi_su_fondo_tonico'] = (channels(rng, 3., [(t, .4, 25.) for t in np.arange(10, 190, 1.6)]), len(np.arange(10, 190, 1.6)))
    c['plateau_silenzio'] = (channels(rng, 0., [(t, 3., 6.) for t in range(5, 190, 30)], p_join=1.), 7)
    c['solo_rumore'] = (channels(rng, 1., []), 0)
    c['burst_brevi'] = (channels(rng, .5, [(t, .3, 30.) for t in np.arange(8, 195, 9.)]), len(np.arange(8, 195, 9.)))
    return c


if __name__ == '__main__':
    for name, (trains, expected) in cases().items():
        a = detector_v41.detect(trains, T); b = detector_v42.detect(trains, T)
        print(f"{name:24s} atteso {expected:3d} | v4.1 {len(a['events']):3d} | v4.2 {len(b['events']):3d} "
              f"(falsi/min {b['summary']['check_false_rate_per_min']:.3f}) scale {[e['scale'][0] for e in b['events']][:10]}",
              flush=True)
