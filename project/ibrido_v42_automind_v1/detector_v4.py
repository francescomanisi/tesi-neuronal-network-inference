"""Rilevatore esplorativo v4 a inviluppo: IPOTESI DA VERIFICARE.

Idea (utente): un burst di rete, anche debole, e' una gobba in cui l'attivita' sale per
qualche centinaio di ms fino a un massimo e poi scende. Le fluttuazioni del fondo sono
brevi e non organizzate. Quindi:

1. occ(k): canali con almeno uno spike nel bin k (100 ms).
2. Inviluppo z = gauss(occ, sigma) - gauss(occ, 10 s): toglie il fondo lento.
3. Rumore veloce: residuo r = occ - gauss(occ, sigma); sigma_n = 1.4826 * MAD locale (+-30 s).
4. Massimi locali di z; prominenza = z(picco) - max(minimo a sinistra, minimo a destra)
   entro +-2 s; P = prominenza / sigma_n. Picchi entro 0.4 s: resta il P maggiore.
5. Nullo: righe canale spostate circolarmente di [2, 30] s (stesso schema di v2). Conserva
   per ogni canale attivita' e autocorrelazione, rompe l'allineamento fra canali alla scala
   dei burst. La soglia P* da' <= 0.1 picchi/min nelle surrogate (per registrazione).
6. Opzione forma: correlazione di z su +-1 s con una gobba gaussiana (sd 0.4 s) >= soglia.

Intervallo dell'evento = larghezza a meta' prominenza. Segmentazione operativa, NON
burst_width AutoMIND. Il Gaussiano e' un filtro, non un modello del burst.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CONFIG = dict(
    bin_s=0.1, sigma_s=0.3, slow_sigma_s=10.0, noise_window_s=60.0,
    prominence_window_s=2.0, min_separation_s=0.4,
    shape_min_corr=None, shape_halfwidth_s=1.0, shape_sd_s=0.4,
    surrogates=100, shift_min_s=2.0, shift_max_s=30.0,
    false_peak_rate_per_min=0.1, seed=20261011,
    check_surrogates=20, check_seed=20261012,
)


def gauss(x, sigma_s, dt):
    """Smussamento gaussiano con riflessione ai bordi (nessun calo artificiale)."""
    h = max(1, int(round(4 * sigma_s / dt)))
    k = np.arange(-h, h + 1) * dt
    g = np.exp(-k ** 2 / (2 * sigma_s ** 2))
    g /= g.sum()
    pad = np.pad(np.asarray(x, float), h, mode='reflect')
    return np.convolve(pad, g, 'valid')


def local_mad(r, dt, window_s):
    n = len(r)
    half = max(1, int(round(window_s / dt))) // 2
    step = max(1, int(round(1. / dt)))
    anchors = np.unique(np.r_[np.arange(0, n, step), n - 1])
    vals = []
    for k in anchors:
        seg = r[max(0, k - half):min(n, k + half + 1)]
        vals.append(1.4826 * np.median(np.abs(seg - np.median(seg))))
    out = np.interp(np.arange(n), anchors, vals)
    return np.maximum(out, 1e-6)


def peaks(occ, c, template=None):
    """Candidati con prominenza normalizzata P, larghezza a meta' prominenza e forma."""
    dt = c['bin_s']
    s = gauss(occ, c['sigma_s'], dt)
    z = s - gauss(occ, c['slow_sigma_s'], dt)
    noise = local_mad(occ - s, dt, c['noise_window_s'])
    n = len(z)
    w = max(1, int(round(c['prominence_window_s'] / dt)))
    pad = np.pad(z, w, mode='edge')
    win = sliding_window_view(pad, w + 1)
    left_min = win[:n].min(axis=1)
    right_min = win[w:w + n].min(axis=1)
    is_max = np.r_[False, (z[1:-1] >= z[:-2]) & (z[1:-1] > z[2:]), False]
    idx = np.flatnonzero(is_max)
    prom = z[idx] - np.maximum(left_min[idx], right_min[idx])
    P = prom / noise[idx]
    keep = prom > 0
    idx, prom, P = idx[keep], prom[keep], P[keep]
    # separazione minima: dal piu' forte al piu' debole
    sep = max(1, int(round(c['min_separation_s'] / dt)))
    order = np.argsort(-P, kind='stable')
    taken = np.zeros(n, bool)
    chosen = []
    for j in order:
        k = idx[j]
        if taken[max(0, k - sep):k + sep + 1].any():
            continue
        taken[k] = True
        chosen.append(j)
    chosen = np.sort(np.array(chosen, dtype=int))
    idx, prom, P = idx[chosen], prom[chosen], P[chosen]
    shape = np.full(len(idx), np.nan)
    if template is not None:
        h = len(template) // 2
        zp = np.pad(z, h, mode='edge')
        for i, k in enumerate(idx):
            seg = zp[k:k + 2 * h + 1]
            if seg.std() > 0:
                shape[i] = float(np.corrcoef(seg, template)[0, 1])
    return dict(z=z, noise=noise, idx=idx, prom=prom, P=P, shape=shape)


def template_for(c):
    dt = c['bin_s']
    h = int(round(c['shape_halfwidth_s'] / dt))
    t = np.arange(-h, h + 1) * dt
    return np.exp(-t ** 2 / (2 * c['shape_sd_s'] ** 2))


def passes_shape(cand, c):
    if c['shape_min_corr'] is None:
        return np.ones(len(cand['idx']), bool)
    return np.nan_to_num(cand['shape'], nan=-1.) >= c['shape_min_corr']


def surrogate_occupancy(fired, c, seed, count):
    dt = c['bin_s']
    rng = np.random.default_rng(seed)
    nch, n = fired.shape
    lo = max(1, int(round(c['shift_min_s'] / dt)))
    hi = max(lo, int(round(c['shift_max_s'] / dt)))
    if hi >= n:
        raise ValueError('recording shorter than surrogate shift range')
    out = np.zeros((count, n), dtype=np.int32)
    for s in range(count):
        for i in range(nch):
            sh = int(rng.integers(lo, hi + 1)) * (1 if rng.random() < .5 else -1)
            out[s] += np.roll(fired[i], sh)
    return out


def p_threshold(null_P, minutes, rate):
    allowed = int(np.floor(rate * minutes + 1e-9))
    ordered = np.sort(np.asarray(null_P, float))[::-1]
    if len(ordered) <= allowed:
        return 0.
    return float(ordered[allowed])


def half_width(z, k, prom, n):
    level = z[k] - prom / 2.
    a = k
    while a > 0 and z[a - 1] > level:
        a -= 1
    b = k
    while b < n - 1 and z[b + 1] > level:
        b += 1
    return a, b + 1


def detect_counts(counts, duration, config=None):
    c = dict(CONFIG if config is None else config)
    dt = c['bin_s']
    fired = counts > 0
    occ = fired.sum(axis=0).astype(float)
    n = len(occ)
    tpl = template_for(c) if c['shape_min_corr'] is not None else None
    cand = peaks(occ, c, tpl)
    null_occ = surrogate_occupancy(fired, c, c['seed'], c['surrogates'])
    null_P = []
    for s in range(len(null_occ)):
        nc = peaks(null_occ[s].astype(float), c, tpl)
        null_P.extend(nc['P'][passes_shape(nc, c)])
    minutes = len(null_occ) * n * dt / 60.
    p_star = p_threshold(null_P, minutes, c['false_peak_rate_per_min'])
    ok = passes_shape(cand, c) & (cand['P'] > p_star)
    centers = (np.arange(n) + .5) * dt
    null_P = np.asarray(null_P)
    events, rejected = [], []
    for i, k in enumerate(cand['idx']):
        a, b = half_width(cand['z'], k, cand['prom'][i], n)
        row = dict(start_s=float(a * dt), end_s=float(min(b * dt, duration)), peak_s=float(centers[k]),
                   prominence=float(cand['prom'][i]), P=float(cand['P'][i]),
                   shape_corr=None if np.isnan(cand['shape'][i]) else float(cand['shape'][i]),
                   peak_active_channels=int(occ[k]),
                   null_rate_per_min_at_P=float((null_P >= cand['P'][i]).sum() / minutes),
                   left_censored=bool(a == 0), right_censored=bool(b >= n))
        if ok[i]:
            events.append(row)
        elif cand['P'][i] > 1.0:
            rejected.append(row)
    check = surrogate_occupancy(fired, c, c['check_seed'], c['check_surrogates'])
    check_n = 0
    for s in range(len(check)):
        nc = peaks(check[s].astype(float), c, tpl)
        check_n += int((passes_shape(nc, c) & (nc['P'] > p_star)).sum())
    check_minutes = len(check) * n * dt / 60.
    summary = dict(P_threshold=p_star, null_peaks=int(len(null_P)), null_minutes=minutes,
                   check_false_rate_per_min=float(check_n / check_minutes),
                   candidates=int(len(cand['idx'])), events=len(events),
                   active_channels=int(fired.any(axis=1).sum()), total_channels=int(fired.shape[0]))
    return dict(t=centers, occ=occ, z=cand['z'], noise=cand['noise'], events=events, rejected=rejected,
                null_P=null_P, summary=summary, config=c)


def detect(trains, duration, config=None):
    import detector_v2
    c = dict(CONFIG if config is None else config)
    return detect_counts(detector_v2.bin_counts(trains, duration, c['bin_s']), duration, c)
