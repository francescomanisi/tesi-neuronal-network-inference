"""Predeclared count generators; no AdEx simulation and no tuning to outcomes."""
import numpy as np
import detector_v2


def toy_blocks(seed, duration=200.1, n=200):
    """Exact previously tested generator: asynchronous blocks then known bursts."""
    rng = np.random.default_rng(seed)
    trains = [[] for _ in range(n)]
    t, truth, blocks = 2., [], []
    while t < duration-3:
        t += rng.uniform(6, 10)
        dur = rng.uniform(2, 22)
        if t >= duration-3: break
        a, b = t, min(t+dur, duration-1)
        blocks.append((a, b))
        for i in range(n):
            trains[i] += list(rng.uniform(a, b, rng.poisson(1.75*(b-a))))
        if b < duration-1:
            for i in range(n):
                trains[i] += list(b+rng.uniform(0, .05, rng.poisson(3)))
            truth.append(b)
        t = b
    trains = [np.sort(np.asarray([x for x in tr if 0 <= x < duration])) for tr in trains]
    return detector_v2.bin_counts(trains, duration, .1), truth, blocks


def generate(item):
    family, seed, duration = item['family'], int(item['seed']), float(item['duration_s'])
    if family == 'toy_blocks':
        counts, truth, blocks = toy_blocks(seed, duration)
        return counts, truth, dict(blocks=blocks, truth_type='inserted_burst_centres', tolerance_s=.5)
    rng = np.random.default_rng(seed)
    t = (np.arange(int(np.ceil(duration/.1)))+.5)*.1
    n, truth, blocks = 200, [], []
    background = np.full(len(t), 1.75)
    if family == 'null_single_channel': background[:] = .01
    elif family == 'null_drift': background = 1.75*(1+.65*np.sin(2*np.pi*t/65))
    elif family == 'null_blocks':
        background[:] = 0
        for a, b in ((12, 35), (48, 71), (89, 124), (139, 168), (183, 199)):
            background[(t >= a) & (t < b)] = 1.75
            blocks.append((a, b))
    elif family == 'burst_long': background[:] = .02
    elif family == 'burst_close': background[:] = .02
    elif family not in ('null_tonic', 'burst_short_tonic'):
        raise ValueError('Famiglia sconosciuta: '+family)
    counts = rng.poisson(np.broadcast_to(background*.1, (n, len(t))))
    if family == 'null_single_channel':
        for center in (20., 50., 80., 110., 140., 170.):
            mask = abs(t-center) < .25
            counts[0, mask] += rng.poisson(10, size=int(mask.sum()))
    elif family in ('burst_short_tonic', 'burst_long', 'burst_close'):
        truth = ([30., 70., 110., 150., 185.] if family != 'burst_close'
                 else [30., 31.2, 70., 71.2, 110., 111.2, 150., 151.2, 185., 186.2])
        width, peak = (1.4, 12.) if family == 'burst_long' else (.16, 70.)
        for center in truth:
            excess = peak*np.exp(-.5*((t-center)/width)**2)
            counts += rng.poisson(np.broadcast_to(excess*.1, counts.shape))
    null_note = ('Nessun transitorio inserito; variazione comune lenta/a gradini trattata come fondo per definizione operativa. '
                 'Non e una verita biologica universale.')
    return counts, truth, dict(blocks=blocks, truth_type='inserted_burst_centres',
                               tolerance_s=.8 if family == 'burst_long' else .5,
                               note=null_note if family in ('null_drift', 'null_blocks') else '')
