"""Rilevatore esplorativo v2 di episodi di rete: IPOTESI DA VERIFICARE.

Tre componenti, ognuna con parametri fissati prima di vedere i risultati v2:

1. Elevazione per canale. Ogni canale ha un fondo proprio: la sua frequenza
   media nei bin in cui il resto della popolazione e' nella meta' piu' quieta,
   entro una finestra centrata di 60 s (vedi channel_baseline). Un bin da
   100 ms e' "elevato" per quel canale se il conteggio raggiunge la coda
   superiore Poisson (alfa per canale) del suo fondo. Un canale tonico ad alta frequenza conta
   solo quando aumenta davvero; un canale quasi silente conta con uno spike.
   Il Poisson e' un riferimento operativo, non un modello dei neuroni.
2. Coinvolgimento congiunto. E(k) = canali elevati nel bin k. La soglia di
   prosecuzione e' il quantile 0.95 locale (60 s) di E sotto surrogate.
3. Persistenza/separazione. Gli episodi (bin consecutivi sopra soglia, pause
   <= 200 ms unite) sono accettati se l'area in eccesso rispetto alla mediana
   nulla supera quella che le surrogate producono al tasso prefissato di
   falsi episodi (0.1/min). Nessuna durata minima rigida: un episodio breve ma
   forte puo' passare, una fluttuazione di un bin moderata no.

Surrogate: ogni canale della matrice di elevazione e' spostato circolarmente in
blocco di un ritardo casuale indipendente in [2, 30] s (segno casuale). Conserva
per ogni canale numero di bin elevati, autocorrelazione (inclusi burst del
singolo canale) e lenta non stazionarieta' oltre ~30 s. Rompe l'allineamento
fra canali alla scala dei burst (0.1-2 s). Non conserva la co-modulazione lenta
comune fra 2 e 30 s; il giunto circolare unisce fine e inizio registrazione.
Assunzione: sotto l'ipotesi nulla i canali sono indipendenti a scala < 2 s.

Le durate sono segmentazioni operative a 100 ms, NON burst_width AutoMIND.
"""
import numpy as np

CONFIG = dict(
    bin_s=0.1,
    baseline_window_s=60.0,
    quiet_quantile=0.5,
    baseline_floor_hz=0.1,
    channel_alpha=0.05,
    surrogates=20,
    shift_min_s=2.0,
    shift_max_s=30.0,
    null_window_s=60.0,
    continuation_quantile=0.95,
    minimum_engaged=2,
    merge_gap_s=0.2,
    false_episode_rate_per_min=0.1,
    seed=20261011,
    check_surrogates=5,
    check_seed=20261012,
    sensitivity_rates_per_min=[0.05, 0.2],
)


def bin_counts(trains, duration, dt):
    """Conteggi spike per canale e bin (non occupazione binaria)."""
    if duration <= 0 or dt <= 0:
        raise ValueError('duration and bin must be positive')
    n = int(np.ceil(duration / dt - 1e-9))
    counts = np.zeros((len(trains), n), dtype=np.int32)
    for i, train in enumerate(trains):
        a = np.asarray(train, float)
        if not np.isfinite(a).all() or (a < 0).any() or (a >= duration).any():
            raise ValueError('invalid spike time')
        if len(a):
            np.add.at(counts[i], np.minimum((a / dt).astype(int), n - 1), 1)
    return counts


def channel_baseline(counts, dt, c):
    """Fondo di ogni canale nei momenti quieti del RESTO della popolazione.

    Per ogni ancora (ogni 1 s) e finestra centrata di 60 s: occupazione degli
    altri canali (canale escluso, per non selezionare contro i suoi spike);
    bin con occupazione <= quantile quiet_quantile (0.5) di quella serie;
    fondo = media dei conteggi del canale in quei bin. Con burst frequenti
    (es. ogni 1.5 s) una mediana su blocchi da 1 s includerebbe i burst; qui
    i burst coordinati cadono nella meta' attiva e non alzano il fondo.
    Senza struttura di popolazione si riduce a circa la media del canale.
    """
    nch, n = counts.shape
    fired = counts > 0
    occ = fired.sum(axis=0)
    half = max(1, int(round(c['baseline_window_s'] / dt))) // 2
    step = max(1, int(round(1. / dt)))
    anchors = np.unique(np.r_[np.arange(0, n, step), n - 1])
    rate = np.empty((nch, len(anchors)))
    for j, k in enumerate(anchors):
        lo, hi = max(0, k - half), min(n, k + half + 1)
        other = occ[None, lo:hi] - fired[:, lo:hi]
        cut = np.quantile(other, c['quiet_quantile'], axis=1)
        quiet = other <= cut[:, None]
        rate[:, j] = (counts[:, lo:hi] * quiet).sum(axis=1) / (quiet.sum(axis=1) * dt)
    rate = np.maximum(rate, c['baseline_floor_hz'])
    x = np.arange(n)
    mu = np.vstack([np.interp(x, anchors, r) for r in rate]) * dt
    return mu, rate


def critical_counts(mu, alpha, cmax=500):
    """Minimo c >= 1 con P(N >= c | Poisson(mu)) <= alpha."""
    mu = np.asarray(mu, float)
    crit = np.zeros(mu.shape, dtype=np.int32)
    pmf = np.exp(-mu)
    cdf = pmf.copy()
    for k in range(1, cmax + 1):
        hit = (crit == 0) & (1. - cdf <= alpha)
        crit[hit] = k
        if (crit > 0).all():
            break
        pmf = pmf * mu / k
        cdf = cdf + pmf
    crit[crit == 0] = cmax
    return crit


def surrogate_engagement(engaged, c, seed, count):
    """E sotto spostamenti circolari indipendenti per canale."""
    dt = c['bin_s']
    rng = np.random.default_rng(seed)
    nch, n = engaged.shape
    lo = max(1, int(round(c['shift_min_s'] / dt)))
    hi = max(lo, int(round(c['shift_max_s'] / dt)))
    if hi >= n:
        raise ValueError('recording shorter than surrogate shift range')
    out = np.zeros((count, n), dtype=np.int32)
    shifts = np.zeros((count, nch), dtype=np.int64)
    for s in range(count):
        for i in range(nch):
            sh = int(rng.integers(lo, hi + 1)) * (1 if rng.random() < .5 else -1)
            shifts[s, i] = sh
            out[s] += np.roll(engaged[i], sh)
    return out, shifts


def local_null(null, dt, c):
    """Quantile di prosecuzione e mediana nulla su finestra centrata di 60 s."""
    count, n = null.shape
    half = max(1, int(round(c['null_window_s'] / dt))) // 2
    step = max(1, int(round(1. / dt)))
    anchors = np.unique(np.r_[np.arange(0, n, step), n - 1])
    q, m = [], []
    for k in anchors:
        vals = null[:, max(0, k - half):min(n, k + half + 1)].ravel()
        q.append(float(np.quantile(vals, c['continuation_quantile'])))
        m.append(float(np.median(vals)))
    x = np.arange(n)
    return np.interp(x, anchors, q), np.interp(x, anchors, m)


def episodes(E, threshold, median, dt, c):
    """Episodi sopra soglia, pause brevi unite; area in eccesso in canali*s."""
    n = len(E)
    mask = (E > threshold) & (E >= c['minimum_engaged'])
    starts = np.flatnonzero(np.diff(np.r_[False, mask].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[mask, False].astype(int)) == -1) + 1
    merged = []
    for a, b in zip(starts, ends):
        if merged and (a - merged[-1][1]) * dt <= c['merge_gap_s'] + 1e-9:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    out = []
    for a, b in merged:
        seg = E[a:b]
        peak = a + int(np.argmax(seg))
        area = float(np.maximum(0., seg - median[a:b]).sum() * dt)
        out.append(dict(a=int(a), b=int(b), peak=int(peak), area=area,
                        peak_engaged=int(E[peak])))
    return out


def area_threshold(null_areas, minutes, rate):
    """Area oltre la quale le surrogate producono <= rate episodi al minuto."""
    allowed = int(np.floor(rate * minutes + 1e-9))
    ordered = np.sort(np.asarray(null_areas, float))[::-1]
    if len(ordered) <= allowed:
        return 0.
    return float(ordered[allowed])


def detect(trains, duration, config=None):
    c = dict(CONFIG if config is None else config)
    dt = c['bin_s']
    counts = bin_counts(trains, duration, dt)
    nch, n = counts.shape
    active = counts.sum(axis=1) > 0
    mu, rate = channel_baseline(counts, dt, c)
    crit = critical_counts(mu, c['channel_alpha'])
    engaged = (counts >= crit) & active[:, None]
    E = engaged.sum(axis=0).astype(np.int32)
    null, shifts = surrogate_engagement(engaged, c, c['seed'], c['surrogates'])
    threshold, median = local_null(null, dt, c)
    found = episodes(E, threshold, median, dt, c)
    null_eps = [e for s in range(len(null)) for e in episodes(null[s], threshold, median, dt, c)]
    null_areas = np.array([e['area'] for e in null_eps])
    minutes = len(null) * n * dt / 60.
    area_star = area_threshold(null_areas, minutes, c['false_episode_rate_per_min'])
    centers = (np.arange(n) + .5) * dt
    events, rejected = [], []
    for e in found:
        a, b = e['a'], e['b']
        recruited = int(engaged[:, a:b].any(axis=1).sum())
        row = dict(start_s=float(a * dt), end_s=float(min(b * dt, duration)),
                   peak_s=float(centers[e['peak']]), peak_engaged=e['peak_engaged'],
                   recruited_channels=recruited, excess_area=e['area'],
                   null_rate_per_min_at_area=float((null_areas >= e['area']).sum() / minutes),
                   duration_bins=int(b - a), left_censored=bool(a == 0),
                   right_censored=bool(b == n))
        (events if e['area'] > area_star else rejected).append(row)
    for prev, nxt in zip(events, events[1:]):
        i0, i1 = int(round(prev['peak_s'] / dt - .5)), int(round(nxt['peak_s'] / dt - .5))
        dip = int(E[i0:i1 + 1].min())
        nxt['gap_from_previous_s'] = float(nxt['start_s'] - prev['end_s'])
        nxt['dip_ratio_from_previous'] = float(dip / max(1, min(prev['peak_engaged'], nxt['peak_engaged'])))
    # Controllo di calibrazione con surrogate indipendenti e soglie gia' fissate.
    check, _ = surrogate_engagement(engaged, c, c['check_seed'], c['check_surrogates'])
    check_eps = [e for s in range(len(check)) for e in episodes(check[s], threshold, median, dt, c)]
    check_minutes = len(check) * n * dt / 60.
    sensitivity = {}
    for r in c['sensitivity_rates_per_min']:
        a_r = area_threshold(null_areas, minutes, r)
        sensitivity[str(r)] = dict(area_threshold=a_r, accepted=int(sum(e['area'] > a_r for e in found)))
    summary = dict(
        active_channels=int(active.sum()), total_channels=int(nch),
        area_threshold=area_star, null_episodes=int(len(null_areas)), null_minutes=minutes,
        null_accepted_rate_per_min=float((null_areas > area_star).sum() / minutes),
        check_accepted_rate_per_min=float(sum(e['area'] > area_star for e in check_eps) / check_minutes),
        episodes_total=len(found), episodes_accepted=len(events),
        engaged_fraction_per_channel=[float(x) for x in engaged.mean(axis=1)],
        baseline_rate_median_hz=[float(x) for x in np.median(rate, axis=1)],
        sensitivity=sensitivity)
    return dict(t=centers, counts=counts, engaged=engaged, E=E, threshold=threshold,
                null_median=median, baseline_rate_hz=rate, events=events, rejected=rejected,
                null_areas=null_areas, summary=summary, config=c)
