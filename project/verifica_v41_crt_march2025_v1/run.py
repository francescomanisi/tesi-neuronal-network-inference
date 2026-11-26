"""Verifica esterna della v41 congelata: inventario, esclusioni, rilevazione, finestre cieche.

Sorgenti in sola lettura. Gli ZIP vengono estratti in <out>/estratti (escluso dall'archivio).
Nessun training, posterior o simulazione; nessuna etichetta biologica dai nomi.
"""
import argparse
import csv
import json
import tarfile
import time
import traceback
from pathlib import Path
import numpy as np
import detector_v2
import detector_v41
import inventario
from core import safe
from spiq_io import InventoryError, read_meta, read_spikes

ARCHIVE = 'report_verifica_march2025_v41_da_condividere.tar.gz'
ROOT = Path(__file__).resolve().parent
MIN_DURATION_S = 120.
MIN_ACTIVE_CHANNELS = 8
MIN_SPIKES = 100
MAX_PROCESSED = 40
MAX_VERIFY_RECORDINGS = 10
WINDOWS_PER_RECORDING = 2
WINDOW_S = 20.
WINDOW_GAP_S = 40.
SEED = 20261016
PREFIX = 'M'
BLIND_DIR = 'DA_ANNOTARE_MARCH2025'
SERIES_RE = r'Mesh-MEA-(M\d+)'


def series(r):
    """Serie del dispositivo dal nome, SOLO per bilanciare il campione (non e' un'etichetta)."""
    import re
    m = re.search(SERIES_RE, Path(r['path']).name)
    return m.group(1) if m else r['group']


def js(path, obj):
    Path(path).write_text(json.dumps(safe(obj), indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')


def csvwrite(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def archive(out):
    target = out / ARCHIVE
    temp = out / (ARCHIVE + '.tmp')
    with tarfile.open(temp, 'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p not in [target, temp] and not {'estratti', 'matplotlib_cache'} & set(p.relative_to(out).parts):
                tar.add(p, arcname=str(p.relative_to(out)), recursive=False)
    temp.replace(target)


def check_recording(r):
    """Lettura e idoneita'. Restituisce (meta, trains) se idonea, altrimenti None; aggiorna r."""
    try:
        meta = read_meta(r['path'])
        trains, qc = read_spikes(r['path'], meta)
    except (InventoryError, ValueError, OSError, KeyError) as e:
        r['status'], r['reason'] = 'escluso', 'lettura/QC: %s' % e
        return None
    d = meta['duration_s']
    active = sum(len(t) > 0 for t in trains)
    last = max((float(t[-1]) for t in trains if len(t)), default=0.)
    r.update(duration_s=d, fs=meta['fs'], nchans_meta=meta['nchans'], spk_files=qc['files'], spikes=qc['n_spikes'],
             active_channels=active, last_spike_s=last, mea=meta.get('mea'), date=meta.get('date'),
             flag_unita='ultimo spike prima di meta durata' if d > 0 and last < .5 * d else '')
    if meta['duration_consistent'] is False:
        r['status'], r['reason'] = 'escluso', 'durata incoerente in meta.toml'
    elif qc['problems']:
        r['status'], r['reason'] = 'escluso', 'QC SPK: ' + '; '.join(qc['problems'])
    elif d < MIN_DURATION_S:
        r['status'], r['reason'] = 'escluso', 'durata < %g s' % MIN_DURATION_S
    elif active < MIN_ACTIVE_CHANNELS:
        r['status'], r['reason'] = 'escluso', 'canali con spike < %d' % MIN_ACTIVE_CHANNELS
    elif qc['n_spikes'] < MIN_SPIKES:
        r['status'], r['reason'] = 'escluso', 'spike totali < %d' % MIN_SPIKES
    else:
        r['status'], r['reason'] = 'idoneo', ''
        return meta, trains
    return None


def choose_windows(duration, rng, count=WINDOWS_PER_RECORDING):
    starts = np.arange(20., duration - 40. + 1e-9, 10.)
    chosen = []
    for s in rng.permutation(starts):
        if all(abs(s - c) >= WINDOW_GAP_S for c in chosen):
            chosen.append(float(s))
        if len(chosen) == count:
            break
    return sorted((c, c + WINDOW_S) for c in chosen)


def choose_recordings(processed, rng, k=MAX_VERIFY_RECORDINGS):
    """Rotazione fra gruppi di origine in ordine casuale (seed)."""
    groups = {}
    for r in processed:
        groups.setdefault(series(r), []).append(r)
    order = [g for g in rng.permutation(sorted(groups))]
    queues = {g: [groups[g][i] for i in rng.permutation(len(groups[g]))] for g in order}
    out = []
    while len(out) < k and any(queues.values()):
        for g in order:
            if queues[g] and len(out) < k:
                out.append(queues[g].pop(0))
    return out


def population_rate(trains, a, b, nch):
    """Spike/s per canale, bin 1 ms, gaussiana 5 ms, su [a-1, b+1] (solo per i pannelli)."""
    lo, hi = a - 1., b + 1.
    edges = np.arange(lo, hi + 1e-9, .001)
    counts = np.zeros(len(edges) - 1)
    for t in trains:
        i0, i1 = np.searchsorted(t, [lo, hi])
        counts += np.histogram(t[i0:i1], edges)[0]
    k = np.arange(-25, 26) * .001
    g = np.exp(-k ** 2 / (2 * .005 ** 2))
    g /= g.sum()
    rate = np.convolve(counts, g, 'same') / max(nch, 1) / .001
    return edges[:-1] + .0005, rate


def analyze(roots, dev_source, out, render=True):
    import plots
    found = inventario.walk(roots, out)
    estratti = out / 'estratti'
    estratti.mkdir(exist_ok=True)
    inventario.expand_zips(found, estratti)
    dev = inventario.dev_fingerprints(dev_source)
    if len(dev) != 8:
        raise ValueError('Attese 8 registrazioni di sviluppo nel job 144846, trovate %d' % len(dev))
    records = inventario.classify(found['spiq'], dev)
    loaded = {}
    for r in records:
        if r['status'] == 'candidato':
            res = check_recording(r)
            if res is not None:
                loaded[r['path']] = res
    eligible = [r for r in records if r['status'] == 'idoneo']
    for r in eligible[MAX_PROCESSED:]:
        r['status'], r['reason'] = 'non elaborato', 'limite di %d registrazioni' % MAX_PROCESSED
    fields = ['path', 'origin', 'root', 'zip_member', 'group', 'status', 'reason', 'content_id', 'duration_s', 'fs',
              'nchans_meta', 'spk_files', 'active_channels', 'spikes', 'last_spike_s', 'flag_unita', 'mea', 'date']
    csvwrite(out / 'inventario_registrazioni.csv', records, fields)
    js(out / 'inventario_completo.json', dict(spiq=records, zips=found['zips'], h5=found['h5'], skipped=found['skipped'],
                                              roots=[str(r) for r in roots]))
    sealed = out / 'SIGILLATO_aprire_dopo_annotazione'
    sealed.mkdir(exist_ok=True)
    processed, failures = [], []
    for r in [x for x in records if x['status'] == 'idoneo']:
        rid = 'R%02d' % (len(processed) + len(failures) + 1)
        r['rid'] = rid
        rec = sealed / 'recordings' / rid
        rec.mkdir(parents=True)
        print('v41 ' + rid + ' ' + r['path'], flush=True)
        t0 = time.monotonic()
        try:
            meta, trains = loaded[r['path']]
            d = meta['duration_s']
            res = detector_v41.detect_counts(detector_v2.bin_counts(trains, d, detector_v41.CONFIG['bin_s']), d)
            js(rec / 'v41_events.json', res['events'])
            js(rec / 'v41_summary.json', res['summary'])
            np.savez_compressed(rec / 'v41_traces.npz', t=res['t'], occ=res['occ'], z=res['z'], noise=res['noise'])
            r.update(v41_events=len(res['events']), v41_P_threshold=res['summary']['P_threshold'],
                     v41_check_false_rate_per_min=res['summary']['check_false_rate_per_min'],
                     elapsed_s=round(time.monotonic() - t0, 1))
            processed.append(r)
        except Exception:
            r['status'], r['reason'] = 'errore tecnico', traceback.format_exc()[-1500:]
            failures.append(r)
        js(sealed / 'risultati_v41.json', [{k: x.get(k) for k in ['rid', 'path', 'group', 'duration_s', 'active_channels',
                                                                 'v41_events', 'v41_P_threshold',
                                                                 'v41_check_false_rate_per_min', 'elapsed_s', 'status',
                                                                 'reason']} for x in processed + failures])
    rng = np.random.default_rng(SEED)
    sample = choose_recordings(processed, rng)
    windows = []
    for r in sample:
        for a, b in choose_windows(r['duration_s'], rng):
            windows.append(dict(rid=r['rid'], path=r['path'], group=r['group'], start_s=a, end_s=b))
    order = rng.permutation(len(windows))
    blind = out / BLIND_DIR
    blind.mkdir(exist_ok=True)
    mapping, sheet, render_errors = [], [], []
    for k, idx in enumerate(order):
        w = windows[int(idx)]
        code = PREFIX + '%02d' % (k + 1)
        mapping.append(dict(w, window_id=code))
        sheet.append(dict(window_id=code, network_burst_count='', approximate_peaks_s='', uncertain='', notes=''))
        if render:
            try:
                meta, trains = loaded[w['path']]
                tr, rate = population_rate(trains, w['start_s'], w['end_s'], len(trains))
                plots.blind_panel(blind / code, tr, rate, trains, w['start_s'], w['end_s'], code + ' | annotare senza risposte del rilevatore')
            except Exception:
                render_errors.append(dict(window=code, error=traceback.format_exc()[-1500:]))
    js(sealed / 'verification_mapping.json', mapping)
    csvwrite(blind / 'RISPOSTE_MARCH2025.csv', sheet, ['window_id', 'network_burst_count', 'approximate_peaks_s', 'uncertain', 'notes'])
    (blind / 'LEGGIMI.txt').write_text(
        'Finestre M.., da sara_march2025.zip. Se gia viste/annotate, dichiararlo: non sono cieche, in ordine casuale.\n'
        'Non aprire SIGILLATO_aprire_dopo_annotazione prima di aver finito.\n'
        'Per ogni finestra: numero di burst di rete e tempi approssimativi; 0 se nessuno; incerti e tagliati ai bordi\n'
        'segnalati; se serve indica un intervallo affidabile. Il rate in alto e calcolato dagli spike (non e il rate AutoMIND).\n'
        'Una sola scheda o un unico messaggio X01: ... \n', encoding='utf-8')
    js(out / 'render_errors.json', render_errors)
    counts = {}
    for r in records:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    lines = ['# Verifica v41 su sara_march2025.zip: inventario', '',
             'ZIP: ' + '; '.join('%s (%s byte, SHA256 %s)' % (z['path'], z['size'], z.get('sha256', 'n/d')) for z in found['zips']),
             'Campione stratificato per serie del nome (%s): %s' % (SERIES_RE, ', '.join(
                 '%s=%d' % (k, v) for k, v in sorted(__import__('collections').Counter(series(r) for r in sample).items()))),
             '',
             'Registrazioni SpiQ trovate: %d. Per stato: %s' % (len(records), json.dumps(counts, ensure_ascii=False)),
             'ZIP trovati: %d. File .h5 trovati (solo elencati): %d. Cartelle saltate: %d.' % (len(found['zips']), len(found['h5']), len(found['skipped'])),
             'Registrazioni elaborate con v41: %d; errori tecnici: %d. Finestre da annotare: %d (da %d registrazioni). Errori di rendering: %d.' % (
                 len(processed), len(failures), len(mapping), len(sample), len(render_errors)),
             '', 'I risultati v41 sono in SIGILLATO_aprire_dopo_annotazione: annotare prima ' + BLIND_DIR + '.',
             'Nomi di file e cartelle riportati come testo: nessuna identita o condizione biologica dedotta.',
             'Verifica su dati aggiuntivi, NON validazione sui nuovi organoidi Crt-Crt.', '',
             '## Registrazioni (stato e motivo)', '', '| gruppo | percorso | stato | motivo | durata s | canali attivi | spike |',
             '|---|---|---|---|---|---|---|']
    for r in records:
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (r.get('group'), r['path'], r['status'],
                                                         (r.get('reason') or '').replace('|', '/')[:160],
                                                         r.get('duration_s', ''), r.get('active_channels', ''), r.get('spikes', '')))
    lines += ['', '## ZIP', '']
    for z in found['zips']:
        lines.append('- %s: %s byte, registrazioni SpiQ %d, membri %s, h5 interni %d%s' % (
            z['path'], z['size'], len(z.get('recordings', [])), z.get('members'), len(z.get('h5', [])),
            (' ERRORE ' + z['error']) if z.get('error') else ''))
    lines += ['', '## File .h5 (non elaborati: servirebbe SpiQ)', ''] + ['- %s (%s byte)' % (h['path'], h['size']) for h in found['h5'][:200]]
    if len(found['h5']) > 200:
        lines.append('- ... altri %d' % (len(found['h5']) - 200))
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    state = 'complete' if processed and mapping and not failures and not render_errors else 'partial_or_failed'
    js(out / 'run_status.json', dict(state=state, recordings_found=len(records), processed=len(processed),
                                     failed=len(failures), windows=len(mapping), render_errors=len(render_errors)))
    return 3 if not processed or not mapping or failures or render_errors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev-source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('roots', nargs='+')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    roots = [Path(r).resolve() for r in a.roots]
    out.mkdir(parents=True, exist_ok=True)
    js(out / 'run_status.json', {'state': 'running'})
    rc = 1
    try:
        rc = analyze(roots, Path(a.dev_source).resolve(), out)
    except Exception:
        js(out / 'fatal_error.json', {'traceback': traceback.format_exc()})
        js(out / 'run_status.json', {'state': 'failed'})
    finally:
        js(out / 'python_exit.json', {'exit_code': rc})
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
