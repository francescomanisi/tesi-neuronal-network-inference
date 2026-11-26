"""Coerenza v4.1 / AutoMIND: stessi rate, stesse formule, cambia solo DOVE sono i picchi.

Regole dichiarate prima dei risultati (vedi PROTOCOL.json):
- ancoraggio: per ogni evento v4.1 il picco e l'indice di MASSIMO del rate ufficiale
  nell'intervallo [start_s-0.3, end_s+0.3]; NON il massimo locale piu vicino (il ponte
  del job 145105 agganciava micro-massimi e dava larghezze ~100 volte piu piccole);
- larghezza, offset, altezze, finestre: formule ufficiali get_popburst_peaks
  (peak_prominences con wlen, peak_widths con rel_height, stesso rumore 1e-7);
- burst iniziale: variante principale aggiunge i picchi ufficiali con t < 2 s e prima
  dell'inizio del primo evento v4.1 (transitorio di avvio della simulazione, presente
  nella convenzione di training). La variante senza aggiunta e sempre riportata.
Nessun training, inferenza o nuova simulazione.
"""
import numpy as np

from core import FEATURES

PAD_S = .3
INITIAL_WINDOW_S = 2.
MATCH_TOLERANCE_S = .5
ANALYSIS_SEED = 20261013

CRITERIA = dict(min_both_measured=30, measurability_agreement=.90, count_identical=.80,
                median_abs_log10=.05, p90_abs_log10=.15, self_control_tolerance=1e-9)


def anchor_indices(events, rate, fs, pad_s=PAD_S):
    """Indice del massimo del rate dentro ogni evento v4.1 (con margine dichiarato)."""
    rate = np.asarray(rate, float)
    chosen, reasons = [], []
    for i, e in enumerate(events):
        lo = max(0, int(np.floor((e['start_s'] - pad_s) * fs)))
        hi = min(len(rate), int(np.ceil((e['end_s'] + pad_s) * fs)) + 1)
        if hi <= lo:
            reasons.append(dict(index=i, reason='empty_interval'))
            continue
        k = int(lo + np.argmax(rate[lo:hi]))
        if k in chosen:
            reasons.append(dict(index=i, reason='duplicate_anchor', anchor_s=k / fs))
            continue
        chosen.append(k)
    return sorted(chosen), reasons


def add_initial(anchors, official_times, events, fs, window_s=INITIAL_WINDOW_S):
    """Aggiunge i picchi ufficiali del transitorio iniziale non coperti da v4.1."""
    first = min([e['start_s'] for e in events], default=np.inf)
    extra = [int(round(t * fs)) for t in official_times if t < window_s and t < first]
    extra = [k for k in extra if k not in anchors]
    return sorted(set(anchors) | set(extra)), extra


def match(a, b, tol=MATCH_TOLERANCE_S):
    """Abbinamento uno-a-uno greedy per distanza crescente fra due liste di tempi."""
    a, b = list(map(float, a)), list(map(float, b))
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)
                   if abs(x - y) <= tol)
    used_a, used_b, matched = set(), set(), []
    for d, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j); matched.append((a[i], b[j]))
    return dict(matched=len(matched), only_official=len(a) - len(matched),
                only_candidate=len(b) - len(matched),
                max_shift_s=max([abs(x - y) for x, y in matched], default=None))


def burst_from_indices(rate, fs, indices, kwargs, ss, noise):
    """Stesso dizionario di get_popburst_peaks, ma con picchi imposti."""
    from scipy import signal
    pk = np.asarray(sorted(indices), dtype=int)
    x = rate + noise
    if len(pk):
        proms = signal.peak_prominences(x, pk, wlen=int(kwargs['burst_wlen'] * fs))
        widths = signal.peak_widths(x, pk, rel_height=kwargs['burst_rel_height'], prominence_data=proms)
    else:
        widths = (np.array([]), np.array([]), np.array([]), np.array([]))
    window = [int(kwargs['burst_win'][0] * fs), int(kwargs['burst_win'][1] * fs)]
    kernels = ss._collect_epochs(rate, pk, window, True)
    return {'burst_times': pk / fs, 'burst_heights': rate[pk], 'burst_kernels': kernels,
            'burst_widths': widths[0] / fs, 'burst_width_heights': widths[1],
            'burst_width_ips': (np.vstack([ips for ips in zip(widths[2], widths[3])]) / fs
                                if widths[2].any() else [])}


def analysis_noise(n, seed=ANALYSIS_SEED):
    """Rumore identico a quello estratto da get_popburst_peaks dopo np.random.seed(seed)."""
    np.random.seed(seed)
    return np.random.normal(0, 1e-7, size=n)


def abs_log10(a, b):
    if a is None or b is None or not np.isfinite([a, b]).all() or a <= 0 or b <= 0:
        return None
    return abs(float(np.log10(b / a)))


def evaluate(records, method, criteria=CRITERIA):
    """Criteri pre-dichiarati per una vista e un metodo; records: lista di dict per simulazione."""
    rows = [r for r in records if r.get('state') == 'analyzed']
    measured = [(r['official']['state'] == 'measured', r[method]['state'] == 'measured') for r in rows]
    both = [r for r, (a, b) in zip(rows, measured) if a and b]
    agree = float(np.mean([a == b for a, b in measured])) if measured else None
    same_count = float(np.mean([r['official']['n_peaks'] == r[method]['n_peaks'] for r in both])) if both else None
    per_feature = {}
    for k in FEATURES:
        vals = [abs_log10(r['official']['features'][k], r[method]['features'][k]) for r in both]
        vals = np.array([v for v in vals if v is not None], float)
        per_feature[k] = dict(n=int(len(vals)),
                              median_abs_log10=float(np.median(vals)) if len(vals) else None,
                              p90_abs_log10=float(np.percentile(vals, 90)) if len(vals) else None)
    # Missing legacy output is unknown, never a successful internal check.
    unknown = sum('self_control_max_abs_diff' not in r for r in rows)
    failures = 0
    for r in rows:
        if 'self_control_max_abs_diff' not in r:
            continue
        value = r['self_control_max_abs_diff']
        if r.get('self_control_state') == 'failed':
            failures += 1
        elif value is None:
            if r.get('self_control_state') != 'passed':
                unknown += 1
        elif not isinstance(value, (int, float)) or not np.isfinite(value) or value > criteria['self_control_tolerance'] or value < 0:
            failures += 1
    self_ok = False if failures else (None if unknown or not rows else True)
    checks = dict(self_control=self_ok,
                  enough=len(both) >= criteria['min_both_measured'],
                  measurability=agree is not None and agree >= criteria['measurability_agreement'],
                  counts=same_count is not None and same_count >= criteria['count_identical'])
    for k, v in per_feature.items():
        checks['feature_' + k] = (v['median_abs_log10'] is not None
                                  and v['median_abs_log10'] <= criteria['median_abs_log10']
                                  and v['p90_abs_log10'] <= criteria['p90_abs_log10'])
    if failures:
        verdict = 'NON_VALIDO_controllo_interno_fallito'
    elif self_ok is None:
        verdict = 'INCONCLUSIVO_controllo_interno_non_registrato'
    elif not checks['enough']:
        verdict = 'INCONCLUSIVO_poche_simulazioni_misurabili'
    elif all(checks.values()):
        verdict = 'COERENTE'
    else:
        verdict = 'NON_COERENTE'
    return dict(method=method, analyzed=len(rows), both_measured=len(both),
                measurability_agreement=agree, count_identical_fraction=same_count,
                per_feature=per_feature, checks=checks, verdict=verdict,
                self_control_unknown=unknown, self_control_failed=failures,
                self_control_recorded=len(rows)-unknown)
