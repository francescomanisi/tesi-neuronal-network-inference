"""Rianalisi in sola lettura: v4 a inviluppo + controlli (v3, v2, v1 ricalcolati; AutoMIND congelato).

Sorgente: rapporto congelato del job 144846 e SPK originali (hash verificati).
Uscite: eventi, tracce, matching di sviluppo (53 finestre), pannelli ciechi su finestre
NUOVE (U01-U16), diagnostica e archivio finale. Nessun training, posterior o simulazione.
"""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import traceback
from pathlib import Path
import numpy as np
import candidate_v1
import detector_v2
import detector_v3
import detector_v4
import matching
from spiq_io import read_meta, read_spikes

ARCHIVE = 'report_rilevatore_rete_utsa_v4_da_condividere.tar.gz'
ROOT = Path(__file__).resolve().parent
SOURCE_JOB = '144846'
VERIFY_STARTS = [800., 1100., 500., 1400., 200., 1650., 1350., 550., 1050., 250., 1700., 850.]
VERIFY_LENGTH = 20.
VERIFY_BUFFER = 20.
VERIFY_SEED = 20261015
VERIFY_PREFIX = 'U'
# Variante secondaria dichiarata prima della verifica: unione v4 + v2, budget 0.05 + 0.05.
SECONDARY_RATE = 0.05
CONTROL_METHODS = ['global_official', 'global_r05', 'global_r02',
                   'local_official', 'local_r05', 'local_r02']
METHODS = ['v4', 'v4_union_v2', 'v3', 'v2', 'v1'] + CONTROL_METHODS
CATEGORIES = ['matched', 'missed', 'missed_edge', 'missed_uncertain', 'merged', 'merged_ambiguous',
              'unlocated', 'split', 'extra', 'extra_edge', 'extra_uncertain']


def js(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csvwrite(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def archive(out):
    target = out / ARCHIVE
    temp = out / (ARCHIVE + '.tmp')
    with tarfile.open(temp, 'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in [target, temp] and 'matplotlib_cache' not in p.parts:
                tar.add(p, arcname=str(p.relative_to(out)), recursive=False)
    temp.replace(target)


def verification_windows(duration, excluded, count=2):
    """Finestre nuove prefissate, a >= 20 s da ogni finestra gia' vista."""
    chosen = []
    for start in VERIFY_STARTS:
        end = start + VERIFY_LENGTH
        if end > duration:
            continue
        blocked = excluded + chosen
        if any(start < b + VERIFY_BUFFER and end > a - VERIFY_BUFFER for a, b in blocked):
            continue
        chosen.append((start, end))
        if len(chosen) == count:
            return chosen
    raise ValueError('insufficient verification windows')


def events_text(events):
    return json.dumps(events, indent=2, allow_nan=False) + '\n'


def interval_events(events):
    return [dict(start_s=e['start_s'], end_s=e['end_s'], peak_s=e['peak_s']) for e in events]


def point_events(controls, method):
    return [dict(start_s=float(e['peak_s']), end_s=float(e['peak_s']), peak_s=float(e['peak_s']))
            for e in controls if e['method'] == method]


def union_events(primary, other):
    """Eventi di primary + eventi di other che non si sovrappongono a primary."""
    out = [dict(e, source='v4') for e in primary]
    for e in other:
        if not any(e['start_s'] < p['end_s'] and e['end_s'] > p['start_s'] for p in primary):
            out.append(dict(e, source='v2'))
    return sorted(out, key=lambda e: e['peak_s'])


def load_frozen_report(inputfile, frozen):
    name = inputfile.parent.name
    for filename, sha in frozen[name].items():
        if digest(inputfile.parent / filename) != sha:
            raise ValueError('Frozen report file changed: ' + filename)
    info = json.loads(inputfile.read_text())
    folder = Path(info['folder'])
    expected_files = {s.replace('\\', '/') for s in info['source_hashes']}
    actual = {'meta.toml'} | {str(p.relative_to(folder)).replace('\\', '/') for p in (folder / 'SPK').glob('spk_*.txt')}
    if expected_files != actual:
        raise ValueError('Spike file inventory changed')
    for rel, sha in info['source_hashes'].items():
        if digest(folder / rel) != sha:
            raise ValueError('Input hash changed: ' + rel)
    meta = read_meta(folder)
    trains, qc = read_spikes(folder, meta)
    if meta['duration_consistent'] is False or qc['problems']:
        raise ValueError('Input QC failure')
    with np.load(inputfile.parent / 'rate_trace.npz', allow_pickle=False) as z:
        t, rate = z['t'], z['rate']
    if t.shape != rate.shape or not np.isfinite(rate).all() or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError('Invalid frozen rate')
    with (inputfile.parent / 'events.csv').open(encoding='utf-8') as f:
        controls = list(csv.DictReader(f))
    with (inputfile.parent / 'windows_to_review.csv').open(encoding='utf-8') as f:
        oldwindows = [(float(w['start_s']), float(w['end_s'])) for w in csv.DictReader(f)]
    return info, meta, trains, t, rate, controls, oldwindows


def analyze(source, out, render=True):
    import plots
    dev = json.loads((ROOT / 'annotations_dev.json').read_text(encoding='utf-8'))['windows']
    frozen = json.loads((ROOT / 'frozen_report_hashes.json').read_text(encoding='utf-8'))
    expected = {k: json.loads((ROOT / ('%s_expected_events.json' % k)).read_text(encoding='utf-8'))['sha256']
                for k in ['v1', 'v2', 'v3']}
    js(out / 'config_v4.json', dict(detector=detector_v4.CONFIG, secondary_union_rate_each=SECONDARY_RATE))
    js(out / 'config_v1.json', candidate_v1.CONFIG)
    js(out / 'matching_tolerance.json', matching.TOLERANCE)
    shutil.copyfile(ROOT / 'annotations_dev.json', out / 'annotations_dev.json')
    sources = sorted((source / 'recordings').glob('*/input.json'))
    if len(sources) != 8:
        raise ValueError('Expected exactly 8 recordings from job ' + SOURCE_JOB)
    jobfile = source / 'slurm_job_id.txt'
    if not jobfile.exists() or jobfile.read_text().strip().split(';')[0] != SOURCE_JOB:
        raise ValueError('Source is not frozen job ' + SOURCE_JOB)
    blind = out / 'DA_ANNOTARE_V4'
    blind.mkdir()
    sealed = out / 'SIGILLATO_aprire_dopo_annotazione'
    sealed.mkdir()
    results, failures, dev_rows, verify_map, render_errors = [], [], [], [], []
    for inputfile in sources:
        name = inputfile.parent.name
        print('Analisi ' + name, flush=True)
        rec = out / 'recordings' / name
        rec.mkdir(parents=True)
        try:
            info, meta, trains, t, rate, controls, oldwindows = load_frozen_report(inputfile, frozen)
            duration = meta['duration_s']
            v1 = candidate_v1.segment(trains, duration)
            texts = {'v1': events_text(v1['events'])}
            v2 = detector_v2.detect(trains, duration)
            texts['v2'] = events_text(v2['events'])
            counts = detector_v2.bin_counts(trains, duration, detector_v4.CONFIG['bin_s'])
            hy = detector_v3.detect_hybrid(counts, duration)
            texts['v3'] = events_text(hy['events'])
            for k, txt in texts.items():
                (rec / ('%s_events.json' % k)).write_text(txt, encoding='utf-8')
            v4 = detector_v4.detect_counts(counts, duration)
            js(rec / 'v4_events.json', v4['events'])
            js(rec / 'v4_rejected_candidates.json', v4['rejected'])
            js(rec / 'v4_summary.json', v4['summary'])
            v4h = detector_v4.detect_counts(counts, duration, dict(detector_v4.CONFIG, false_peak_rate_per_min=SECONDARY_RATE))
            v2h = detector_v2.detect(trains, duration, dict(detector_v2.CONFIG, false_episode_rate_per_min=SECONDARY_RATE))
            un = union_events(v4h['events'], v2h['events'])
            js(rec / 'v4_union_v2_events.json', un)
            np.savez_compressed(rec / 'v4_traces.npz', t=v4['t'], occ=v4['occ'], z=v4['z'], noise=v4['noise'],
                                null_P=v4['null_P'], counts_uint8=np.minimum(counts, 255).astype(np.uint8),
                                E_v2=v2['E'], occupancy_v1=v1['occupancy'])
            js(rec / 'input.json', info)
            shutil.copyfile(inputfile.parent / 'events.csv', rec / 'control_events.csv')
            own = [w for w in dev if w['recording'] == name]
            by_method = {'v4': interval_events(v4['events']), 'v4_union_v2': interval_events(un),
                         'v3': interval_events(hy['events']), 'v2': interval_events(v2['events']),
                         'v1': interval_events(v1['events'])}
            for method in CONTROL_METHODS:
                by_method[method] = point_events(controls, method)
            for w in own:
                row = dict(window_id=w['window_id'], recording=name, start_s=w['start_s'], end_s=w['end_s'],
                           annotated=w['count'])
                for method in METHODS:
                    row[method] = matching.match_window(w, by_method[method])
                dev_rows.append(row)
                if render:
                    try:
                        plots.dev_panel(rec / ('sviluppo_' + w['window_id']), t, rate, trains, v4, by_method,
                                        controls, w, w['window_id'] + ' ' + name)
                    except Exception:
                        render_errors.append(dict(recording=name, figure=w['window_id'], error=traceback.format_exc()))
            excluded = oldwindows + [(w['start_s'], w['end_s']) for w in own]
            for a, b in verification_windows(duration, excluded):
                verify_map.append(dict(recording=name, start_s=a, end_s=b, trains=trains, t=t, rate=rate, v1=v1))
            if render:
                try:
                    plots.recording_summary(rec / 'riepilogo_registrazione', v4, by_method, controls, duration, name)
                except Exception:
                    render_errors.append(dict(recording=name, figure='riepilogo', error=traceback.format_exc()))
            s = v4['summary']
            row = dict(recording=name, state='completed', duration_s=duration,
                       v4_events=s['events'], v4_P_threshold=s['P_threshold'],
                       v4_check_false_rate_per_min=s['check_false_rate_per_min'],
                       v4_union_v2_events=len(un),
                       v4_union_v2_false_rate_upper_bound=v4h['summary']['check_false_rate_per_min'] +
                       v2h['summary']['check_accepted_rate_per_min'],
                       v3_events=len(hy['events']), v2_events=len(v2['events']), v1_events=len(v1['events']),
                       global_official_events=sum(e['method'] == 'global_official' for e in controls),
                       official_rate_negative_samples=int((rate < 0).sum()),
                       morphology='not recalculated; previous negative-rate issue unresolved')
            for k, txt in texts.items():
                row['%s_reproduced' % k] = hashlib.sha256(txt.encode()).hexdigest() == expected[k].get(name)
            results.append(row)
        except Exception:
            error = traceback.format_exc()
            js(rec / 'error.json', {'traceback': error})
            failures.append(dict(recording=name, error=error))
        js(out / 'results.json', results)
        js(out / 'failures.json', failures)
    order = np.random.default_rng(VERIFY_SEED).permutation(len(verify_map))
    sheet, mapping = [], []
    for k, idx in enumerate(order):
        item = verify_map[int(idx)]
        code = VERIFY_PREFIX + '%02d' % (k + 1)
        mapping.append(dict(window_id=code, recording=item['recording'], start_s=item['start_s'], end_s=item['end_s']))
        sheet.append(dict(window_id=code, network_burst_count='', approximate_peaks_s='', uncertain='',
                          edge_events='', notes=''))
        if render:
            try:
                plots.blind_panel(blind / code, item['t'], item['rate'], item['trains'], item['v1']['t'],
                                  item['v1']['occupancy'], item['start_s'], item['end_s'],
                                  code + ' | annotare senza risposte del rilevatore')
            except Exception:
                render_errors.append(dict(recording='sealed', figure=code, error=traceback.format_exc()))
    js(sealed / 'verification_mapping.json', mapping)
    csvwrite(blind / 'RISPOSTE_V4.csv', sheet,
             ['window_id', 'network_burst_count', 'approximate_peaks_s', 'uncertain', 'edge_events', 'notes'])
    (blind / 'LEGGIMI.txt').write_text(
        'Finestre NUOVE U01-U16, mai mostrate prima, in ordine casuale prefissato.\n'
        'Non aprire SIGILLATO_aprire_dopo_annotazione, recordings o REPORT.md prima di aver finito.\n'
        'Per ogni finestra: numero di burst di rete e tempi approssimativi dei picchi;\n'
        '0 se nessuno; "incerto" con motivo; se preferisci un intervallo affidabile, indicalo.\n'
        'Una sola scheda: RISPOSTE_V4.csv oppure un solo messaggio U01: ... U16: ...\n', encoding='utf-8')
    js(out / 'development_matching.json', dev_rows)
    flat = []
    for row in dev_rows:
        for method in METHODS:
            m = row[method]
            flat.append(dict(window_id=row['window_id'], method=method, annotated=row['annotated'],
                             detected=m['detected'], count_difference=m['count_difference'],
                             count_only=m['count_only'], **{c: m.get('categories', {}).get(c, 0) for c in CATEGORIES}))
    csvwrite(out / 'development_matching.csv', flat,
             ['window_id', 'method', 'annotated', 'detected', 'count_difference', 'count_only'] + CATEGORIES)
    totals = {method: matching.aggregate([row[method] for row in dev_rows]) for method in METHODS}
    js(out / 'development_totals.json', totals)
    js(out / 'render_errors.json', render_errors)
    write_report(out, results, failures, dev_rows, totals, render_errors)
    state = 'complete' if not failures and not render_errors else 'partial_or_failed'
    js(out / 'run_status.json', dict(state=state, completed=len(results), failed=len(failures),
                                     render_errors=len(render_errors)))
    return 3 if failures or render_errors else 0


def write_report(out, results, failures, dev_rows, totals, render_errors):
    lines = ['# Rilevatore UTSA v4 (inviluppo): rapporto di sviluppo', '',
             'Registrazioni complete: %d/8. Errori tecnici: %d. Errori di rendering: %d.' % (len(results), len(failures), len(render_errors)),
             '', 'v4: gobbe dell inviluppo dei canali attivi (0.3 s) con prominenza normalizzata dal rumore veloce,',
             'soglia calibrata con 100 surrogate (0.1 picchi/min). Parametri congelati (config_v4.json, PROTOCOLLO.md).',
             'Le 53 finestre di sviluppo NON stimano accuratezza. La verifica richiede le annotazioni cieche U01-U16.',
             'Durate operative, NON burst_width AutoMIND. Rate negativi/morfologia: questione aperta separata.', '',
             '## Per registrazione', '',
             '| registrazione | v4 | soglia P | falsi/min v4 | unione v4+v2 (sec.) | falsi/min unione (lim. sup.) | v3 | v2 | v1 | riprodotti v1/v2/v3 | global_official |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        lines.append('| %s | %d | %.2f | %.3f | %d | %.3f | %d | %d | %d | %s/%s/%s | %d |' % (
            r['recording'], r['v4_events'], r['v4_P_threshold'], r['v4_check_false_rate_per_min'],
            r['v4_union_v2_events'], r['v4_union_v2_false_rate_upper_bound'], r['v3_events'], r['v2_events'],
            r['v1_events'], r['v1_reproduced'], r['v2_reproduced'], r['v3_reproduced'], r['global_official_events']))
    lines += ['', '## Finestre di sviluppo (annotati/rilevati)', '',
              '| finestra | annotati | v4 | unione | v3 | v2 | v1 | global_official |', '|---|---|---|---|---|---|---|---|']
    for row in dev_rows:
        lines.append('| %s | %d | %d | %d | %d | %d | %d | %d |' % (
            row['window_id'], row['annotated'], row['v4']['detected'], row['v4_union_v2']['detected'],
            row['v3']['detected'], row['v2']['detected'], row['v1']['detected'], row['global_official']['detected']))
    lines += ['', '## Categorie aggregate di sviluppo', '']
    for method, cats in totals.items():
        lines.append('- %s: %s' % (method, json.dumps(cats, sort_keys=True)))
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    source, out = Path(args.source).resolve(), Path(args.out).resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('Output must be separate from source')
    out.mkdir(parents=True, exist_ok=True)
    js(out / 'run_status.json', {'state': 'running', 'source': str(source)})
    rc = 1
    try:
        rc = analyze(source, out)
    except Exception:
        js(out / 'fatal_error.json', {'traceback': traceback.format_exc()})
        js(out / 'run_status.json', {'state': 'failed'})
    finally:
        js(out / 'python_exit.json', {'exit_code': rc})
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
