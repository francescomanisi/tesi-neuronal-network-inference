"""Experimental union of frozen proposals, followed by baseline-relative rearming.

The 80% DROP below is a new operational hypothesis, not Trujillo's 80%-MAX rule.
No inherited claim about false positives, biological truth, or posterior validity.
"""
import numpy as np

CONFIG = dict(bin_s=.1, smoothing_sigma_s=.05, baseline_window_s=60.,
              baseline_percentile=20., drop_fraction=.8, dwell_s=.2,
              support_window_s=.15, minimum_active_channels=2,
              sensitivity_drop_fractions=[.6, .9])


def longest_run(mask):
    a = np.asarray(mask, bool)
    edges = np.diff(np.r_[False, a, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(max(ends - starts, default=0))


def group_candidates(candidates, envelope, baseline, dt=.1, drop=.8, dwell=.2):
    """Compare consecutive original proposals, then form connected groups.

    The smaller peak determines the threshold, using the smaller of the two
    local backgrounds. A sustained valley below B+(1-drop)*(Psmall-B) rearms.
    Representative = highest official prominence, then earliest time on ties.
    A bin containing either peak cannot count as part of the intervening valley.
    """
    if not 0 < drop < 1 or dwell <= 0 or dt <= 0:
        raise ValueError('Invalid separation configuration')
    x, b = np.asarray(envelope, float), np.asarray(baseline, float)
    if x.ndim != 1 or x.shape != b.shape or not np.isfinite(x).all() or not np.isfinite(b).all():
        raise ValueError('Invalid envelope/background')
    rows = sorted(candidates, key=lambda c: c['index'])
    if len({r['index'] for r in rows}) != len(rows):
        raise ValueError('Deduplicate anchors before grouping')
    groups, decisions = [], []
    need = int(np.ceil(dwell / dt - 1e-9))
    for row in rows:
        if not np.isfinite(row['peak_s']) or row['peak_s'] < 0 or row['peak_s'] >= len(x)*dt:
            raise ValueError('Candidate outside envelope')
        if not groups:
            groups.append([row]); continue
        prev = groups[-1][-1]
        i, j = min(len(x)-1, int(prev['peak_s']/dt)), min(len(x)-1, int(row['peak_s']/dt))
        B = float(min(b[i], b[j])); P = float(min(x[i], x[j]))
        threshold = B + (1-drop)*max(0., P-B)
        tolerance = 8*np.finfo(float).eps*max(1.,abs(threshold))
        run = longest_run(x[i+1:j] <= threshold+tolerance) if j > i+1 and P > B else 0
        separate = run >= need
        decisions.append(dict(left_s=prev['peak_s'], right_s=row['peak_s'], baseline=B,
                              smaller_peak=P, threshold=threshold, low_duration_s=run*dt,
                              separated=separate, reason='sustained_drop' if separate else 'no_sustained_drop'))
        if separate: groups.append([row])
        else: groups[-1].append(row)
    events = []
    for g in groups:
        rep = max(g, key=lambda r: (r['prominence'], -r['index']))
        events.append(dict(index=rep['index'], peak_s=rep['peak_s'],
                           member_indices=[r['index'] for r in g],
                           member_peaks_s=[r['peak_s'] for r in g],
                           origins=sorted({s for r in g for s in r['origins']})))
    return events, decisions


def rate_diagnostics(rate, fs, allow_signed_rate=False):
    """Signed values may result from the original backend's IIR decimation.

    Preserve every value; permit them only at an explicit filtered-rate boundary.
    Counts/spike timestamps remain subject to the original nonnegative checks.
    """
    x = np.asarray(rate, float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not np.isfinite(fs) or fs <= 0:
        raise ValueError('Rate and fs must be finite, nonempty and valid')
    neg=x<0
    if neg.any() and not allow_signed_rate:
        raise ValueError('Negative rate requires explicit signed-filtered-rate policy')
    return dict(samples=len(x),negative_samples=int(neg.sum()),minimum=float(x.min()),maximum=float(x.max()),
                negative_absolute_mass=float(-x[neg].sum()),positive_mass=float(x[x>0].sum()),
                signed_filtered_rate_allowed=allow_signed_rate,clipped_samples=0,
                policy='Preserve signed filtered samples; no clipping or modification of official rate/features')


def envelope_from_rate(rate, fs, config=CONFIG, allow_signed_rate=False):
    rate_diagnostics(rate,fs,allow_signed_rate)
    from scipy.ndimage import gaussian_filter1d, percentile_filter
    x = np.asarray(rate, float)
    step = int(round(config['bin_s']*fs))
    if step < 1 or not np.isclose(step/fs, config['bin_s']):
        raise ValueError('Rate time step does not divide hybrid bin')
    starts = np.arange(0, len(x), step)
    values = np.add.reduceat(x, starts)/np.minimum(step, len(x)-starts)
    env = gaussian_filter1d(values, config['smoothing_sigma_s']/config['bin_s'], mode='nearest')
    size = max(1, int(round(config['baseline_window_s']/config['bin_s']))) | 1
    bg = percentile_filter(env, config['baseline_percentile'], size=size, mode='nearest')
    return env, bg


def proposals(v42_indices, official_indices, rate, fs, counts, wlen_s, noise, config=CONFIG):
    from scipy.signal import peak_prominences
    union = sorted(set(map(int, v42_indices)) | set(map(int, official_indices)))
    if not union: return [], []
    prom = peak_prominences(np.asarray(rate)+noise, union, wlen=int(wlen_s*fs))[0]
    vset, oset = set(v42_indices), set(official_indices)
    accepted, rejected = [], []
    for k, p in zip(union, prom):
        t = k/fs
        lo = max(0, int(np.floor((t-config['support_window_s'])/config['bin_s'])))
        hi = min(counts.shape[1], int(np.ceil((t+config['support_window_s'])/config['bin_s'])))
        n = int(np.count_nonzero(np.any(counts[:,lo:hi] > 0, axis=1)))
        row = dict(index=k, peak_s=t, prominence=float(p), active_channels=n,
                   origins=([ 'v42' ] if k in vset else [])+([ 'official80' ] if k in oset else []))
        # Apply the same minimal multichannel check to every proposal. This is
        # activity support, NOT a test of synchrony beyond a tonic background.
        if n >= config['minimum_active_channels']: accepted.append(row)
        else: rejected.append(dict(**row, reason='less_than_two_active_channels'))
    return accepted, rejected


def detect(v42_indices, official_indices, rate, fs, counts, wlen_s, noise, allow_signed_rate=False):
    env, bg = envelope_from_rate(rate, fs, allow_signed_rate=allow_signed_rate)
    rows, rejected = proposals(v42_indices, official_indices, rate, fs, counts, wlen_s, noise)
    variants = {}; decisions = {}
    for drop in [CONFIG['drop_fraction']]+CONFIG['sensitivity_drop_fractions']:
        key = 'hybrid_drop%d' % round(100*drop)
        events, why = group_candidates(rows, env, bg, CONFIG['bin_s'], drop, CONFIG['dwell_s'])
        variants[key] = events; decisions[key] = why
    return dict(proposals=rows, rejected=rejected, variants=variants, decisions=decisions,
                envelope=env, baseline=bg, config=CONFIG)
