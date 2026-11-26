"""Exploratory veto: exact native-event intersection; frozen detectors untouched."""
from copy import deepcopy
import numpy as np
import detector_v2
import detector_v4
import detector_v41
import detector_v41b
import detector_v42
import detector_v43

VERSIONS = ('v42', 'v43', 'v43_filtro')


def event_key(event, dt=.1):
    """No nearest-time or overlap matching, including across different scales."""
    if event.get('scale') not in ('breve', 'lunga'):
        raise ValueError('Scala evento assente o sconosciuta')
    times = (event['peak_s']/dt-.5, event['start_s']/dt, event['end_s']/dt)
    # A right-censored end may equal a non-grid duration. Keep its exact value.
    return (event['scale'], round(times[0], 8), round(times[1], 8), round(times[2], 8))


def index_events(events):
    keys = [event_key(e) for e in events]
    if len(keys) != len(set(keys)):
        raise ValueError('Identita nativa duplicata')
    return dict(zip(keys, events))


def veto(base, revised):
    a, b = index_events(base['events']), index_events(revised['events'])
    kept = [deepcopy(e) for e in base['events'] if event_key(e) in b]
    removed = [deepcopy(e) for e in base['events'] if event_key(e) not in b]
    ignored = [deepcopy(e) for e in revised['events'] if event_key(e) not in a]
    assert set(index_events(kept)).issubset(a)
    out = dict(base)
    out['events'] = kept
    out['summary'] = dict(events=len(kept),
                          short_events=sum(e['scale'] == 'breve' for e in kept),
                          long_added=sum(e['scale'] == 'lunga' for e in kept),
                          calibration='No third calibration or new surrogate false-rate estimate; see both parent summaries in veto',
                          **{k: base['summary'][k] for k in ('active_channels', 'total_channels') if k in base['summary']})
    out['veto'] = dict(rule='exact native intersection; preserve full v42 records',
                       removed=removed, new_v43_ignored=ignored,
                       n_removed=len(removed), n_new_ignored=len(ignored),
                       native_subset_verified=True,
                       thresholds_v42=deepcopy(base['summary']),
                       thresholds_v43=deepcopy(revised['summary']))
    return out


def detect_counts(counts, duration, diagnostics=True):
    a = detector_v42.detect_counts(counts, duration)
    b = detector_v43.detect_counts(counts, duration)
    if not np.array_equal(a['occ'], b['occ']) or not np.array_equal(a['z'], b['z']):
        raise ValueError('Occupazione/inviluppo diverso fra i bracci')
    results = dict(v42=a, v43=b, v43_filtro=veto(a, b))
    candidates, arrays = candidate_diagnostics(a, b, duration) if diagnostics else ([], {})
    return results, candidates, arrays


def candidate_diagnostics(a, b, duration):
    """Scores for EVERY candidate/member, not just the selected events."""
    rows, arrays = [], dict(t=a['t'], occ=a['occ'], z_short=a['z'], z_long=a['z_long'])
    fired_sets = {v: set(index_events(r['events'])) for v, r in (('v42', a), ('v43', b))}
    occ = np.asarray(a['occ'], float)
    for scale, name in (('breve', 'short'), ('lunga', 'long')):
        c = detector_v42.CONFIG[name]
        ga, _, na, _ = detector_v41.episodes(occ, c)
        gb, _, nb, _ = detector_v41b.episodes(occ, detector_v43.CONFIG[name])
        arrays['noise42_'+name], arrays['noise43_'+name] = na, nb
        arrays['background_'+name] = detector_v4.gauss(occ, c['slow_sigma_s'], c['bin_s'])
        if len(ga) != len(gb) or np.any(nb + 1e-12 < na):
            raise ValueError('Candidati cambiati o pavimento del rumore diminuito')
        ta, tb = a['summary']['P_threshold_'+name], b['summary']['P_threshold_'+name]
        for x, y in zip(ga, gb):
            ident = lambda r: (r['representative']['idx'], r['start_idx'], r['end_idx'],
                               [m['idx'] for m in r['members']])
            if ident(x) != ident(y) or y['P'] > x['P'] + 1e-10:
                raise ValueError('Candidati/raggruppamento non identici o punteggio aumentato')
            dt = c['bin_s']
            key = event_key(dict(scale=scale, peak_s=(x['representative']['idx']+.5)*dt,
                                 start_s=x['start_idx']*dt, end_s=min(x['end_idx']*dt, duration)))
            selected42 = key in fired_sets['v42']
            selected43 = key in fired_sets['v43']
            members = []
            for m, n in zip(x['members'], y['members']):
                members.append(dict(peak_s=(m['idx']+.5)*dt, prominence=m['prominence'],
                                    noise42=m['noise'], noise43=n['noise'], P42=m['P'], P43=n['P'],
                                    critical_prominence42=ta*m['noise'],
                                    critical_prominence43=tb*n['noise']))
            rows.append(dict(scale=scale, peak_s=(x['representative']['idx']+.5)*dt,
                             start_s=x['start_idx']*dt, end_s=x['end_idx']*dt,
                             P42=x['P'], P43=y['P'], tau42=ta, tau43=tb,
                             selected42=selected42, selected43=selected43,
                             kept_by_filter=selected42 and selected43, members=members))
    return rows, arrays


def baseline_owners(events, anchors, rate, fs, wlen, noise, anchor_fn):
    """Preserve the owner of duplicate anchors in the COMPLETE v42 detection."""
    owner, rejected = {}, []
    for i, e in enumerate(events):
        chosen, reasons = anchor_fn([e], rate, fs, wlen, noise)
        if not chosen:
            rejected.append(dict(event_index=i, reasons=reasons))
            continue
        if len(chosen) != 1:
            raise ValueError('Una singola finestra ha prodotto piu ancore')
        k = int(chosen[0])
        if k in owner:
            rejected.append(dict(event_index=i, reason='baseline_duplicate', owner_index=owner[k]))
        else:
            owner[k] = i
    if sorted(owner) != sorted(int(x) for x in anchors):
        raise ValueError('La mappa dei proprietari non riproduce le ancore v42')
    return owner, rejected


def filtered_anchor_indices(events42, events_filter, owners):
    allowed = set(index_events(events_filter))
    indices = sorted(k for k, i in owners.items() if event_key(events42[i]) in allowed)
    if not set(indices).issubset(owners):
        raise ValueError('Il filtro ha creato una nuova ancora')
    return indices


def match_one_to_one(truth, events, tolerance=.5, interval_mode=False):
    """Maximum-cardinality assignment; each truth/detection used at most once.

    Peak mode breaks ties by minimum absolute error using ordered DP. Interval
    mode uses augmenting paths because nested/crossing supports need not admit
    an ordered optimal assignment (UTSA supports expanded by tolerance).
    """
    truth = sorted(float(x) for x in truth)
    events = sorted(events, key=lambda e: e['peak_s'])
    n, m = len(truth), len(events)
    if interval_mode:
        neighbors = [sorted([j for j, e in enumerate(events)
                             if e['start_s']-tolerance <= t <= e['end_s']+tolerance],
                            key=lambda j: (abs(t-events[j]['peak_s']), j)) for t in truth]
        owner = {}
        def augment(i, seen):
            for j in neighbors[i]:
                if j in seen: continue
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = i
                    return True
            return False
        for i in range(n): augment(i, set())
        pairs = sorted((i, j) for j, i in owner.items())
        hit_t, hit_e = {p[0] for p in pairs}, {p[1] for p in pairs}
        return dict(pairs=pairs, tp=len(pairs), fn=n-len(pairs), fp=m-len(pairs),
                    missed=[truth[i] for i in range(n) if i not in hit_t],
                    extras=[events[j]['peak_s'] for j in range(m) if j not in hit_e],
                    precision=len(pairs)/m if m else None, recall=len(pairs)/n if n else None)
    scores = [[(0, 0.) for _ in range(m+1)] for _ in range(n+1)]
    action = [[None for _ in range(m+1)] for _ in range(n+1)]
    for i in range(1, n+1): action[i][0] = 'truth'
    for j in range(1, m+1): action[0][j] = 'event'
    for i in range(1, n+1):
        for j in range(1, m+1):
            choices = [(scores[i-1][j], 'truth'), (scores[i][j-1], 'event')]
            t, e = truth[i-1], events[j-1]
            valid = abs(t-e['peak_s']) <= tolerance+1e-12
            if valid:
                old = scores[i-1][j-1]
                choices.append(((old[0]+1, old[1]-abs(t-e['peak_s'])), 'pair'))
            scores[i][j], action[i][j] = max(choices, key=lambda c: c[0])
    i, j, pairs = n, m, []
    while i or j:
        a = action[i][j]
        if a == 'pair': pairs.append((i-1, j-1)); i -= 1; j -= 1
        elif a == 'truth': i -= 1
        else: j -= 1
    pairs.reverse()
    hit_t, hit_e = {p[0] for p in pairs}, {p[1] for p in pairs}
    return dict(pairs=pairs, tp=len(pairs), fn=n-len(pairs), fp=m-len(pairs),
                missed=[truth[i] for i in range(n) if i not in hit_t],
                extras=[events[j]['peak_s'] for j in range(m) if j not in hit_e],
                precision=len(pairs)/m if m else None,
                recall=len(pairs)/n if n else None)
