"""Protocollo di ricerca locale multistart, fissato prima delle simulazioni."""
import numpy as np

ANCHORS = ['high_density_043', 'prior_108', 'prior_187']
SAMPLE_SEED = 2026092401
VALIDATION_SEEDS = [930001, 930002, 930003]
N_LOCAL = 50
N_GLOBAL = 50
OBJECTIVES = ['timing_score', 'shape_score', 'occupancy_score', 'tail_score']
PROTOCOL = {
    'version': 'targeted_search_1', 'training': False,
    'target': 'Riferimento reale ufficiale Demo 2 LFP_Sp_161223.mat; nessun dato UTSA',
    'search': {'anchors': ANCHORS, 'local_per_anchor': N_LOCAL, 'global_prior': N_GLOBAL,
               'sample_seed': SAMPLE_SEED, 'discovery_seeds': [510001, 510200],
               'method': 'Un solo round: 150 perturbazioni locali + 50 estrazioni prior indipendenti. Non e un nuovo posterior o un algoritmo ABC calibrato.',
               'local_coordinates': 'Coordinate lineari normalizzate sui limiti Uniform originali. Maschere casuali di 4, 10 o 28 parametri; sigma 0.005, 0.02, 0.08 delle rispettive escursioni, nove combinazioni alternate. Riflessione ai limiti; nessuna modifica delle unita. n_clusters resta gestito dal simulatore ufficiale.'},
    'evaluation': 'Rate exc, bin 1 ms, smoothing 5 ms, finestra [5.1,200). Detector originale, epoche [-1,3] s e QC quality_pilot_1 invariati. Almeno 3 epoche QC e 3 picchi per ranking. Tutti i rigetti e gli arresti anticipati restano nel report.',
    'scores': {
        'timing_score': 'Media di: |ln(IBI/target)|/ln1.25; |CV-targetCV|/0.1; |ln(width/target)|/ln1.25; |ln(offset/target)|/ln1.25. CV=0 ammesso. Non direttamente confrontabile con il vecchio timing_score logaritmico sul CV.',
        'shape_score': 'RMSE del profilo mediano normalizzato /0.1, su [-1,3] s',
        'occupancy_score': '|mediana frazione del primo secondo >=80% del picco - target|/0.1',
        'tail_score': '|mediana frazione area positiva tra 1 e 3 s - target|/0.1',
        'balanced_score': 'Media dei quattro score precedenti',
        'morphology_score': 'Media di shape_score, occupancy_score, tail_score',
        'height_score': 'Solo descrittivo: |ln(peak_rate_median/target)|/ln1.25. Elettrodo e neurone non sono unita equivalenti.',
        'interpretation': 'Scale di bilanciamento esplorative, NON tolleranze biologiche o probabilita. Forma, tempi e coda sono misure correlate; pubblicare anche ogni misura separatamente.'},
    'selection': 'Primi 2 balanced, primi 2 morphology, primo shape, primo timing; deduplicazione, massimo 6 nuovi circuiti. Ordinamento stabile per ID in caso di parita. Frontiera di Pareto sui quattro score. Nessun filtro che richieda un miglioramento apparente.',
    'validation': {'seeds': VALIDATION_SEEDS, 'controls': ANCHORS, 'max_total_simulations': 227,
                   'method': 'Selezione congelata e hash prima di 3 nuovi semi comuni per ogni selezionato e i 3 controlli. Nessuna riselezione sui semi di verifica. Frequenze di valutabilita su tutti e tre i tentativi, mediane solo sui tentativi validi e loro numerosita esplicita.'},
    'limits': 'Ricerca esplorativa su un unico riferimento gia esaminato. Tre semi sono una verifica preliminare, non generalizzazione ad altri dati. Possibile selezione fortuita nella discovery. Un esito negativo non dimostra incapacita del modello. Un calo dello score aggregato non garantisce un miglioramento simultaneo dei quattro aspetti. Arresti anticipati = osservazioni censurate. Il modello AdEx, il prior e il posterior non sono modificati.',
}


def reflect(x):
    """Ripiega qualsiasi coordinata reale in [0,1], senza masse da clipping."""
    z = np.mod(x, 2.)
    return np.where(z <= 1., z, 2.-z)


def local_draws(anchor, low, high, rng, n=N_LOCAL):
    anchor, low, high = map(lambda x: np.asarray(x, float), (anchor, low, high))
    if anchor.shape != (28,) or low.shape != (28,) or high.shape != (28,):
        raise ValueError('Attesi 28 parametri')
    if not np.isfinite([anchor, low, high]).all() or (high <= low).any():
        raise ValueError('Limiti non validi')
    z = (anchor-low)/(high-low)
    if (z < -1e-7).any() or (z > 1+1e-7).any():
        raise ValueError('Centro fuori dal prior')
    rows, details = [], []
    for i in range(n):
        k = (4, 10, 28)[i % 3]
        sigma = (.005, .02, .08)[(i//3) % 3]
        dims = rng.choice(28, size=k, replace=False)
        perturbed = z.copy()
        perturbed[dims] += rng.normal(0, sigma, k)
        rows.append(low + reflect(perturbed)*(high-low))
        details.append({'sigma_fraction_of_range': sigma, 'changed_coordinate_indices': dims.tolist()})
    return np.asarray(rows), details


def timing_features(bursts):
    times = np.asarray(bursts.get('burst_times', []), float)
    if times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('Picchi non validi')
    mask = (times >= 5.1) & (times < 200)
    if mask.sum() < 3: return None
    widths, ips = np.asarray(bursts['burst_widths'], float), np.asarray(bursts['burst_width_ips'], float)
    if widths.shape != times.shape or ips.shape != (len(times), 2):
        raise ValueError('Larghezze incoerenti')
    intervals = np.diff(times[mask])
    out = np.array([intervals.mean(), intervals.std()/intervals.mean(), widths[mask].mean(),
                    (ips[mask, 1]-times[mask]).mean()])
    return out if np.isfinite(out).all() and (out[[0, 2, 3]] > 0).all() and out[1] >= 0 else None


def scores(values, summary, target):
    v, t = np.asarray(values, float), np.asarray(target['timing'], float)
    if v.shape != (4,) or t.shape != (4,) or not np.isfinite([v,t]).all():
        raise ValueError('Feature non valide')
    if min(v[1],t[1]) < 0 or (v[[0,2,3]] <= 0).any() or (t[[0,2,3]] <= 0).any():
        raise ValueError('Feature fuori dominio')
    terms = list(np.abs(np.log(v[[0,2,3]]/t[[0,2,3]]))/np.log(1.25)) + [abs(v[1]-t[1])/.1]
    out = {'timing_score': float(np.mean(terms)), 'shape_score': summary['normalized_profile_rmse']/.1}
    for key, name in [('occupancy80_first_second_median','occupancy_score'), ('late_area_fraction_median','tail_score')]:
        out[name] = abs(summary[key]-target['summary'][key])/.1
    out['balanced_score'] = float(np.mean([out[k] for k in OBJECTIVES]))
    out['morphology_score'] = float(np.mean([out[k] for k in OBJECTIVES[1:]]))
    out['height_score'] = abs(np.log(summary['peak_rate_median']/target['summary']['peak_rate_median']))/np.log(1.25)
    if not np.isfinite(list(out.values())).all() or min(out.values()) < 0:
        raise ValueError('Score non finiti o negativi')
    return out


def eligible(row):
    return row.get('eligible') is True and row.get('state') == 'evaluated' and all(
        isinstance(row.get(k), (int,float)) and np.isfinite(row[k]) and row[k] >= 0
        for k in OBJECTIVES + ['balanced_score','morphology_score'])


def select(rows):
    valid = [r for r in rows if eligible(r)]
    chosen = {}
    for key, n in [('balanced_score',2), ('morphology_score',2), ('shape_score',1), ('timing_score',1)]:
        for row in sorted(valid, key=lambda r: (r[key], r['candidate_id']))[:n]:
            item = chosen.setdefault(row['candidate_id'], {'candidate_id':row['candidate_id'], 'arm':row['arm'], 'selected_by':[]})
            item['selected_by'].append(key)
    return list(chosen.values())


def pareto_ids(rows):
    valid = [r for r in rows if eligible(r)]
    out = []
    for r in valid:
        a = np.asarray([r[k] for k in OBJECTIVES])
        if not any(np.all(np.asarray([s[k] for k in OBJECTIVES]) <= a) and
                   np.any(np.asarray([s[k] for k in OBJECTIVES]) < a) for s in valid):
            out.append(r['candidate_id'])
    return sorted(out)
