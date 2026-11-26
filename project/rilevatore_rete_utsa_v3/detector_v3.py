"""Rilevatore esplorativo v3: v2 con coincidenza alla scala del burst. IPOTESI DA VERIFICARE.

Riusa da detector_v2 (congelato, byte-identico) fondo per canale, elevazione
Poisson, surrogate a shift circolare e segmentazione. Due opzioni nuove:

recruit_window_s  R(k) = canali con almeno un bin elevato entro una finestra
                  centrata su k. Con 0.1 s (un bin) R = E e v3 coincide con v2.
                  Motivo (sviluppo v2): 31/35 eventi persi erano episodi trovati e
                  poi respinti; i canali si elevavano in bin diversi entro
                  0.3-0.7 s, quindi E per bin restava basso. Lo shift circolare
                  commuta con l'operazione per canale: il nullo si calcola
                  spostando le righe gia' trasformate.
local_area_s      se > 0, la soglia d'area usa solo gli episodi nulli entro
                  +-local_area_s dall'episodio (stesso tasso di falsi/min);
                  0 = soglia unica per registrazione, come v2.

Inizio e fine dell'episodio sono ristretti di meta' finestra, per non allargare
gli intervalli col filtro. Il picco e' il bin con E massimo nell'episodio.
Le durate restano segmentazioni operative, NON burst_width AutoMIND.
"""
import numpy as np
import detector_v2 as base

CONFIG = dict(base.CONFIG, recruit_window_s=0.5, local_area_s=0.0)


def recruit(engaged, bins):
    """Per canale: 1 se c'e' almeno un bin elevato nella finestra centrata (bins dispari)."""
    if bins <= 1:
        return engaged.astype(np.int32)
    h = bins // 2
    x = engaged.astype(np.int32)
    padded = np.pad(x, ((0, 0), (h, h)))
    cs = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
    window = cs[:, bins:] - cs[:, :-bins]
    return (window > 0).astype(np.int32)


def window_bins(c):
    b = int(round(c['recruit_window_s'] / c['bin_s']))
    return max(1, b if b % 2 else b + 1)


def local_thresholds(found, null_eps, dt, n_sur, rate, half_s, n):
    """Soglia d'area per ogni episodio da episodi nulli entro +-half_s."""
    peaks = np.array([e['peak'] for e in null_eps], dtype=float) * dt
    areas = np.array([e['area'] for e in null_eps], dtype=float)
    out = []
    for e in found:
        t = e['peak'] * dt
        lo, hi = max(0., t - half_s), min(n * dt, t + half_s)
        sel = areas[(peaks >= lo) & (peaks < hi)]
        out.append(base.area_threshold(sel, n_sur * (hi - lo) / 60., rate))
    return out


def detect_counts(counts, duration, config=None):
    c = dict(CONFIG if config is None else config)
    dt = c['bin_s']
    nch, n = counts.shape
    active = counts.sum(axis=1) > 0
    mu, rate = base.channel_baseline(counts, dt, c)
    crit = base.critical_counts(mu, c['channel_alpha'])
    engaged = (counts >= crit) & active[:, None]
    E = engaged.sum(axis=0).astype(np.int32)
    w = window_bins(c)
    h = w // 2
    rec_rows = recruit(engaged, w)
    R = rec_rows.sum(axis=0).astype(np.int32)
    null, _ = base.surrogate_engagement(rec_rows, c, c['seed'], c['surrogates'])
    threshold, median = base.local_null(null, dt, c)
    found = base.episodes(R, threshold, median, dt, c)
    null_eps = [e for s in range(len(null)) for e in base.episodes(null[s], threshold, median, dt, c)]
    null_areas = np.array([e['area'] for e in null_eps])
    minutes = len(null) * n * dt / 60.
    rate_max = c['false_episode_rate_per_min']
    area_star = base.area_threshold(null_areas, minutes, rate_max)
    if c['local_area_s'] > 0:
        per_episode = local_thresholds(found, null_eps, dt, len(null), rate_max, c['local_area_s'], n)
    else:
        per_episode = [area_star] * len(found)
    centers = (np.arange(n) + .5) * dt
    events, rejected = [], []
    for e, thr in zip(found, per_episode):
        a, b = e['a'], e['b']
        ta, tb = min(a + h, b - 1), max(b - h, a + 1)
        if ta >= tb:
            ta, tb = a, b
        peak = a + int(np.argmax(E[a:b]))
        row = dict(start_s=float(ta * dt), end_s=float(min(tb * dt, duration)),
                   peak_s=float(centers[peak]), peak_engaged=int(E[peak]), peak_recruited=e['peak_engaged'],
                   recruited_channels=int(engaged[:, a:b].any(axis=1).sum()), excess_area=e['area'],
                   area_threshold=float(thr),
                   null_rate_per_min_at_area=float((null_areas >= e['area']).sum() / minutes),
                   duration_bins=int(tb - ta), left_censored=bool(a == 0), right_censored=bool(b == n))
        (events if e['area'] > thr else rejected).append(row)
    for prev, nxt in zip(events, events[1:]):
        i0, i1 = int(round(prev['peak_s'] / dt - .5)), int(round(nxt['peak_s'] / dt - .5))
        dip = int(R[i0:i1 + 1].min())
        nxt['gap_from_previous_s'] = float(nxt['start_s'] - prev['end_s'])
        nxt['dip_ratio_from_previous'] = float(dip / max(1, min(prev['peak_recruited'], nxt['peak_recruited'])))
    check, _ = base.surrogate_engagement(rec_rows, c, c['check_seed'], c['check_surrogates'])
    check_eps = [dict(e, s=s) for s in range(len(check)) for e in base.episodes(check[s], threshold, median, dt, c)]
    check_minutes = len(check) * n * dt / 60.
    if c['local_area_s'] > 0:
        check_thr = local_thresholds(check_eps, null_eps, dt, len(null), rate_max, c['local_area_s'], n)
    else:
        check_thr = [area_star] * len(check_eps)
    accepted_check = [e for e, t in zip(check_eps, check_thr) if e['area'] > t]
    check_peaks = [float(centers[e['peak']]) for e in accepted_check]
    # (surrogata, inizio, fine) in secondi, ristretti come gli eventi reali
    check_intervals = [(int(e['s']), float(min(e['a'] + h, e['b'] - 1) * dt), float(max(e['b'] - h, e['a'] + 1) * dt))
                       for e in accepted_check]
    sensitivity = {}
    for r in c['sensitivity_rates_per_min']:
        a_r = base.area_threshold(null_areas, minutes, r)
        sensitivity[str(r)] = dict(area_threshold=a_r, accepted=int(sum(e['area'] > a_r for e in found)))
    summary = dict(
        active_channels=int(active.sum()), total_channels=int(nch), recruit_window_bins=w,
        area_threshold=area_star, local_area_s=c['local_area_s'],
        null_episodes=int(len(null_areas)), null_minutes=minutes,
        null_accepted_rate_per_min=float((null_areas > area_star).sum() / minutes),
        check_accepted_rate_per_min=float(len(check_peaks) / check_minutes),
        check_accepted_peaks_s=check_peaks, check_accepted_intervals=check_intervals,
        check_minutes=check_minutes,
        episodes_total=len(found), episodes_accepted=len(events),
        engaged_fraction_per_channel=[float(x) for x in engaged.mean(axis=1)],
        baseline_rate_median_hz=[float(x) for x in np.median(rate, axis=1)],
        sensitivity=sensitivity)
    return dict(t=centers, counts=counts, engaged=engaged, E=E, R=R, threshold=threshold,
                null_median=median, baseline_rate_hz=rate, events=events, rejected=rejected,
                null_areas=null_areas, summary=summary, config=c)


HYBRID = dict(strict_window_s=0.1, sensitive_window_s=0.3, regime_half_s=60.0, regime_min_events=2,
              mode='replace')
# Variante secondaria, dichiarata prima della verifica cieca: unione monotona con budget
# di falsi diviso (0.05 + 0.05 /min). Riportata, non usata per decidere.
SECONDARY = dict(hybrid=dict(HYBRID, mode='union'), false_episode_rate_per_min=0.05)


def regime_mask(times, strict_peaks, half, k):
    """True dove l'evento rigoroso ha almeno k picchi entro +-half secondi."""
    p = np.sort(np.asarray(strict_peaks, float))
    t = np.asarray(times, float)
    return (np.searchsorted(p, t + half, side='right') - np.searchsorted(p, t - half, side='left')) >= k


def detect_hybrid(counts, duration, config=None, hybrid=None):
    """Variante H: eventi sensibili (300 ms) solo nel regime di burst segnalato da v2.

    Il regime e' calcolato dagli eventi v2 accettati sui dati reali e applicato anche
    alle surrogate di controllo per stimare i falsi episodi della combinazione.
    """
    c = dict(CONFIG if config is None else config)
    hy = dict(HYBRID if hybrid is None else hybrid)
    strict = detect_counts(counts, duration, dict(c, recruit_window_s=hy['strict_window_s'], local_area_s=0.0))
    sensitive = detect_counts(counts, duration, dict(c, recruit_window_s=hy['sensitive_window_s'], local_area_s=0.0))
    peaks = [e['peak_s'] for e in strict['events']]

    def regime(times):
        return regime_mask(times, peaks, hy['regime_half_s'], hy['regime_min_events'])

    in_s = regime([e['peak_s'] for e in strict['events']]) if strict['events'] else np.zeros(0, bool)
    in_x = regime([e['peak_s'] for e in sensitive['events']]) if sensitive['events'] else np.zeros(0, bool)
    cs, cx = strict['summary'], sensitive['summary']
    if hy['mode'] == 'union':
        # Monotono: nessun evento v2 viene tolto; nel regime di burst si aggiungono
        # gli eventi sensibili che non si sovrappongono a eventi v2.
        def overlaps(e):
            return any(e['start_s'] < s['end_s'] and e['end_s'] > s['start_s'] for s in strict['events'])
        events = [dict(e, source='v2') for e in strict['events']] + \
                 [dict(e, source='sensitive_300ms') for e, g in zip(sensitive['events'], in_x) if g and not overlaps(e)]
        # Calibrazione esatta: le surrogate di controllo dei due rilevatori sono le stesse
        # (stesso seme e stessi spostamenti per canale). Falsi dell'unione = falsi v2 +
        # falsi sensibili nel regime che non si sovrappongono a un falso v2 della stessa surrogata.
        false_s = list(cs['check_accepted_peaks_s'])
        strict_iv = cs['check_accepted_intervals']
        false_x = [p for p, g, (s, a, b) in zip(cx['check_accepted_peaks_s'], regime(cx['check_accepted_peaks_s']),
                                               cx['check_accepted_intervals'])
                   if g and not any(s == s2 and a < b2 and b > a2 for s2, a2, b2 in strict_iv)]
    else:
        events = [dict(e, source='v2') for e, g in zip(strict['events'], in_s) if not g] + \
                 [dict(e, source='sensitive_300ms') for e, g in zip(sensitive['events'], in_x) if g]
        false_s = [p for p, g in zip(cs['check_accepted_peaks_s'], regime(cs['check_accepted_peaks_s'])) if not g]
        false_x = [p for p, g in zip(cx['check_accepted_peaks_s'], regime(cx['check_accepted_peaks_s'])) if g]
    events.sort(key=lambda e: e['peak_s'])
    grid = np.arange(0, duration, 1.)
    summary = dict(hybrid=hy, burst_regime_fraction=float(regime(grid).mean()),
                   strict_events=len(strict['events']), sensitive_events=len(sensitive['events']),
                   events=len(events), events_from_sensitive=sum(e['source'] != 'v2' for e in events),
                   check_accepted_rate_per_min=float((len(false_s) + len(false_x)) / cs['check_minutes']),
                   strict_summary=cs, sensitive_summary=cx)
    return dict(events=events, strict=strict, sensitive=sensitive, summary=summary,
                regime=regime, config=c)


def detect(trains, duration, config=None):
    c = dict(CONFIG if config is None else config)
    return detect_counts(base.bin_counts(trains, duration, c['bin_s']), duration, c)
