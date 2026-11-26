"""Matching uno-a-uno fra annotazioni visive approssimative e rilevazioni.

Categorie separate, mai fuse in una sola accuratezza:
  matched            annotazione e rilevazione abbinate
  missed             annotazione interna senza rilevazione vicina
  missed_edge        annotazione censurata o entro edge_s dal bordo
  missed_uncertain   annotazione marcata incerta
  merged             annotazione vicina a una rilevazione gia' abbinata (errore di conteggio)
  merged_ambiguous   come merged ma dentro una coppia che il revisore considera forse un evento solo
  unlocated          annotazione senza tempo (es. coda al bordo): esclusa
  split              rilevazione extra vicina a un'annotazione gia' abbinata (errore di conteggio)
  extra              rilevazione interna senza annotazione
  extra_edge         rilevazione extra al bordo o che lo attraversa
  extra_uncertain    rilevazione extra dentro una regione che il revisore ha lasciato incerta
Finestre con solo conteggio: confronto di conteggio, nessun matching.
"""

TOLERANCE = dict(interval_s=0.3, point_s=0.5, edge_s=0.5)


def distance(peak, det):
    return max(0., det['start_s'] - peak, peak - det['end_s'])


def tolerance(det, tol):
    return tol['point_s'] if det['end_s'] <= det['start_s'] else tol['interval_s']


def in_window(det, a, b):
    if det['end_s'] <= det['start_s']:
        return a <= det['peak_s'] < b
    return det['start_s'] < b and det['end_s'] > a


def match_window(window, detections, tol=None):
    tol = dict(TOLERANCE if tol is None else tol)
    a, b = window['start_s'], window['end_s']
    dets = [d for d in detections if in_window(d, a, b)]
    if window.get('count_only'):
        return dict(count_only=True, annotated=window['count'], detected=len(dets),
                    count_difference=len(dets) - window['count'], rows=[])
    anns = window.get('events', [])
    pairs = []
    for i, ann in enumerate(anns):
        if ann.get('peak_s') is None:
            continue
        for j, det in enumerate(dets):
            d = distance(ann['peak_s'], det)
            if d <= tolerance(det, tol) + 1e-9:
                pairs.append((d, i, j))
    pairs.sort()
    ann_to, det_to = {}, {}
    for d, i, j in pairs:
        if i not in ann_to and j not in det_to:
            ann_to[i], det_to[j] = j, i
    rows = []
    for i, ann in enumerate(anns):
        p = ann.get('peak_s')
        row = dict(kind='annotation', index=i, peak_s=p)
        if p is None:
            row['category'] = 'unlocated'
        elif i in ann_to:
            det = dets[ann_to[i]]
            row.update(category='matched', detection_peak_s=det['peak_s'],
                       offset_s=det['peak_s'] - p)
        else:
            near = [j for j, det in enumerate(dets) if j in det_to and
                    distance(p, det) <= tolerance(det, tol) + 1e-9]
            edge = ann.get('censored') or min(p - a, b - p) <= tol['edge_s']
            if near:
                other = anns[det_to[near[0]]]
                same_group = ann.get('group') and other.get('group') == ann.get('group')
                row['category'] = 'merged_ambiguous' if same_group else 'merged'
            elif edge:
                row['category'] = 'missed_edge'
            elif ann.get('uncertain'):
                row['category'] = 'missed_uncertain'
            else:
                row['category'] = 'missed'
        rows.append(row)
    regions = window.get('uncertain_regions', [])
    for j, det in enumerate(dets):
        if j in det_to:
            continue
        row = dict(kind='detection', index=j, peak_s=det['peak_s'],
                   start_s=det['start_s'], end_s=det['end_s'])
        near = [i for i in ann_to if anns[i].get('peak_s') is not None and
                distance(anns[i]['peak_s'], det) <= tolerance(det, tol) + 1e-9]
        crosses = det['start_s'] < a or det['end_s'] > b
        if near:
            row['category'] = 'split'
        elif crosses or min(det['peak_s'] - a, b - det['peak_s']) <= tol['edge_s']:
            row['category'] = 'extra_edge'
        elif any(lo <= det['peak_s'] <= hi for lo, hi in regions):
            row['category'] = 'extra_uncertain'
        else:
            row['category'] = 'extra'
        rows.append(row)
    summary = {}
    for row in rows:
        summary[row['category']] = summary.get(row['category'], 0) + 1
    return dict(count_only=False, annotated=len(anns), detected=len(dets),
                count_difference=len(dets) - len(anns), categories=summary, rows=rows)


def aggregate(results):
    total = {}
    for r in results:
        for k, v in r.get('categories', {}).items():
            total[k] = total.get(k, 0) + v
    return total
