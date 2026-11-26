"""Rianalisi in sola lettura: v3 ibrido + controlli (v2 e v1 ricalcolati, AutoMIND congelato).

Sorgente: rapporto congelato del job 144846 e SPK originali (hash verificati).
Uscite: eventi, tracce, matching di sviluppo (37 finestre), pannelli ciechi di
verifica su finestre NUOVE (T01-T16), diagnostica e archivio finale.
Nessun training, posterior o simulazione.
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
import matching
from spiq_io import read_meta, read_spikes

ARCHIVE = 'report_rilevatore_rete_utsa_v3_da_condividere.tar.gz'
ROOT = Path(__file__).resolve().parent
SOURCE_JOB = '144846'
VERIFY_STARTS = [1000., 400., 1300., 700., 1600., 200., 1100., 500., 1400., 800.]
VERIFY_LENGTH = 20.
VERIFY_BUFFER = 20.
VERIFY_SEED = 20261014
VERIFY_PREFIX = 'T'
CONTROL_METHODS = ['global_official', 'global_r05', 'global_r02',
                   'local_official', 'local_r05', 'local_r02']
METHODS = ['v3', 'v3_union', 'v2', 'v1'] + CONTROL_METHODS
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
    expected_v1 = json.loads((ROOT / 'v1_expected_events.json').read_text(encoding='utf-8'))['sha256']
    expected_v2 = json.loads((ROOT / 'v2_expected_events.json').read_text(encoding='utf-8'))['sha256']
    js(out / 'config_v3.json', dict(detector=detector_v3.CONFIG, hybrid=detector_v3.HYBRID,
                                    secondary_union=detector_v3.SECONDARY))
    js(out / 'config_v1.json', candidate_v1.CONFIG)
    js(out / 'matching_tolerance.json', matching.TOLERANCE)
    shutil.copyfile(ROOT / 'annotations_dev.json', out / 'annotations_dev.json')
    sources = sorted((source / 'recordings').glob('*/input.json'))
    if len(sources) != 8:
        raise ValueError('Expected exactly 8 recordings from job ' + SOURCE_JOB)
    jobfile = source / 'slurm_job_id.txt'
    if not jobfile.exists() or jobfile.read_text().strip().split(';')[0] != SOURCE_JOB:
        raise ValueError('Source is not frozen job ' + SOURCE_JOB)
    blind = out / 'DA_ANNOTARE_V3'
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
            text1 = events_text(v1['events'])
            (rec / 'v1_events.json').write_text(text1, encoding='utf-8')
            counts = detector_v2.bin_counts(trains, duration, detector_v3.CONFIG['bin_s'])
            hy = detector_v3.detect_hybrid(counts, duration)
            v2, sens = hy['strict'], hy['sensitive']
            # v2 congelato eseguito dal suo modulo originale: confronto byte per byte con job 144879
            v2_original = detector_v2.detect(trains, duration)
            if [e['peak_s'] for e in v2_original['events']] != [e['peak_s'] for e in v2['events']]:
                raise ValueError('v3 strict regime differs from frozen v2')
            text2 = events_text(v2_original['events'])
            (rec / 'v2_events.json').write_text(text2, encoding='utf-8')
            js(rec / 'v3_events.json', hy['events'])
            union = detector_v3.detect_hybrid(
                counts, duration,
                config=dict(detector_v3.CONFIG,
                            false_episode_rate_per_min=detector_v3.SECONDARY['false_episode_rate_per_min']),
                hybrid=detector_v3.SECONDARY['hybrid'])
            js(rec / 'v3_union_events.json', union['events'])
            js(rec / 'v3_union_summary.json', union['summary'])
            js(rec / 'v3_sensitive_300ms_events.json', sens['events'])
            js(rec / 'v3_summary.json', hy['summary'])
            grid = np.arange(0, duration, 1.)
            regime = hy['regime'](grid)
            np.savez_compressed(rec / 'v3_traces.npz', t=v2['t'], E=v2['E'], R300=sens['R'],
                                threshold_v2=v2['threshold'], null_median_v2=v2['null_median'],
                                threshold_300=sens['threshold'], null_median_300=sens['null_median'],
                                regime_grid_s=grid, burst_regime=regime,
                                engaged_packed=np.packbits(v2['engaged'], axis=1),
                                counts_uint8=np.minimum(counts, 255).astype(np.uint8),
                                occupancy_v1=v1['occupancy'])
            js(rec / 'input.json', info)
            shutil.copyfile(inputfile.parent / 'events.csv', rec / 'control_events.csv')
            own = [w for w in dev if w['recording'] == name]
            by_method = {'v3': interval_events(hy['events']), 'v3_union': interval_events(union['events']), 'v2': interval_events(v2_original['events']),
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
                        plots.dev_panel(rec / ('sviluppo_' + w['window_id']), t, rate, trains, hy, v1, controls, w,
                                        w['window_id'] + ' ' + name)
                    except Exception:
                        render_errors.append(dict(recording=name, figure=w['window_id'], error=traceback.format_exc()))
            excluded = oldwindows + [(w['start_s'], w['end_s']) for w in own]
            for a, b in verification_windows(duration, excluded):
                verify_map.append(dict(recording=name, start_s=a, end_s=b, trains=trains, t=t, rate=rate, v1=v1))
            if render:
                try:
                    plots.recording_summary(rec / 'riepilogo_registrazione', hy, v1, controls, duration, name)
                except Exception:
                    render_errors.append(dict(recording=name, figure='riepilogo', error=traceback.format_exc()))
            s = hy['summary']
            results.append(dict(recording=name, state='completed', duration_s=duration,
                                v1_events=len(v1['events']),
                                v1_reproduced_job144876=hashlib.sha256(text1.encode()).hexdigest() == expected_v1.get(name),
                                v2_events=len(v2['events']),
                                v2_reproduced_job144879=hashlib.sha256(text2.encode()).hexdigest() == expected_v2.get(name),
                                v3_events=s['events'], v3_from_sensitive=s['events_from_sensitive'],
                                burst_regime_fraction=s['burst_regime_fraction'],
                                v3_check_false_rate_per_min=s['check_accepted_rate_per_min'],
                                v3_union_events=union['summary']['events'],
                                v3_union_check_false_rate_per_min=union['summary']['check_accepted_rate_per_min'],
                                v2_check_false_rate_per_min=s['strict_summary']['check_accepted_rate_per_min'],
                                sensitive_check_false_rate_per_min=s['sensitive_summary']['check_accepted_rate_per_min'],
                                global_official_events=sum(e['method'] == 'global_official' for e in controls),
                                official_rate_negative_samples=int((rate < 0).sum()),
                                morphology='not recalculated; previous negative-rate issue unresolved'))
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
    csvwrite(blind / 'RISPOSTE_V3.csv', sheet,
             ['window_id', 'network_burst_count', 'approximate_peaks_s', 'uncertain', 'edge_events', 'notes'])
    (blind / 'LEGGIMI.txt').write_text(
        'Finestre NUOVE T01-T16, mai mostrate prima, in ordine casuale prefissato.\n'
        'Non aprire SIGILLATO_aprire_dopo_annotazione, recordings o REPORT.md prima di aver finito.\n'
        'Per ogni finestra: numero di burst di rete e tempi approssimativi dei picchi;\n'
        '0 se nessuno; "incerto" con motivo se ambiguo; segnala gli episodi tagliati dal bordo.\n'
        'Annota anche eventi deboli o brevi se ti sembrano coordinati. Scale locali.\n'
        'Una sola scheda: RISPOSTE_V3.csv oppure un solo messaggio T01: ... T16: ...\n', encoding='utf-8')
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
    lines = ['# Rilevatore UTSA v3 (ibrido): rapporto di sviluppo', '',
             'Registrazioni complete: %d/8. Errori tecnici: %d. Errori di rendering: %d.' % (len(results), len(failures), len(render_errors)),
             '', 'v3 = eventi v2 fuori dal regime di burst; eventi della variante a 300 ms dove v2 ha >= 2 eventi entro +-60 s.',
             'Parametri congelati prima del job (config_v3.json, PROTOCOLLO.md). Nessun training, posterior o simulazione.',
             'Le 37 finestre di sviluppo (W, D, V) NON stimano accuratezza: v3 e stato progettato su di esse.',
             'La verifica richiede le annotazioni cieche di DA_ANNOTARE_V3 (T01-T16), da fare PRIMA di leggere questo rapporto.',
             'Durate operative, NON burst_width AutoMIND. Rate negativi/morfologia: questione aperta separata.', '',
             '## Per registrazione', '',
             '| registrazione | v1 | v1 rip. | v2 | v2 rip. | v3 | da 300 ms | regime burst | falsi/min v3 | falsi/min v2 | unione (sec.) | falsi/min unione | global_official |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        lines.append('| %s | %d | %s | %d | %s | %d | %d | %.2f | %.3f | %.3f | %d | %.3f | %d |' % (
            r['recording'], r['v1_events'], r['v1_reproduced_job144876'], r['v2_events'], r['v2_reproduced_job144879'],
            r['v3_events'], r['v3_from_sensitive'], r['burst_regime_fraction'], r['v3_check_false_rate_per_min'],
            r['v2_check_false_rate_per_min'], r['v3_union_events'], r['v3_union_check_false_rate_per_min'],
            r['global_official_events']))
    lines += ['', 'falsi/min: surrogate di controllo indipendenti con soglie fissate; riferimento nominale 0.1.', '',
              '## Finestre di sviluppo (annotati/rilevati)', '',
              '| finestra | annotati | v3 | unione (sec.) | v2 | v1 | global_official | local_r05 |', '|---|---|---|---|---|---|---|---|']
    for row in dev_rows:
        lines.append('| %s | %d | %d | %d | %d | %d | %d | %d |' % (row['window_id'], row['annotated'], row['v3']['detected'],
                                                                 row['v3_union']['detected'],
                                                            row['v2']['detected'], row['v1']['detected'],
                                                            row['global_official']['detected'], row['local_r05']['detected']))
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
