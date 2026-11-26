"""Verifica di sviluppo della v4.2 (due scale) contro v4.1. Nessun training o inferenza.

Parte S: simulazioni gia salvate (256 del job 145197 + 320 del job 145246), osservazione MEA a
60 canali e nativa. Per ogni rilevatore: eventi, misurabilita (>= 2 epoche complete) e feature
con ancoraggio v2 + formule ufficiali, confrontate con il rilevatore ufficiale AutoMIND.
Domanda principale: la v4.2 rende misurabili le simulazioni con burst lunghi?
Parte R: colture i23252 (6 registrazioni, 120 canali): v4.1 contro v4.2 su tutta la traccia e
sulle 18 finestre N gia annotate a conteggio; figure di ogni evento aggiunto dalla scala lunga.
"""
import argparse
import concurrent.futures as cf
import copy
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from core import FEATURES, write, select
import coherence as co
import procedura as pr

ROOTS = ('nsf_ricostruzione', 'round_mirato', 'verifica_multiseed', 'round_locale_0018', 'posterior_4plus3')
DETECTORS = ('v41', 'v42')


def analyze_view(view, data, opts, ss):
    import detector_v41, detector_v42
    from fatt_run import source_rates, frame, max_diff
    t, rate, burst, kwargs = source_rates(data, opts, ss)
    fs = 1 / float(t[1] - t[0])
    noise = co.analysis_noise(len(rate))
    res = dict(view=view, state='analyzed', official=frame(burst, ss))
    control = frame(co.burst_from_indices(rate, fs, np.round(burst['burst_times'] * fs).astype(int), kwargs, ss, noise), ss)
    difference = max_diff(res['official']['features'], control['features'])
    same_state = res['official']['state'] == control['state']
    same_peaks = (len(res['official']['peaks_s']) == len(control['peaks_s']) and
                  np.allclose(res['official']['peaks_s'], control['peaks_s'], rtol=0, atol=1e-10))
    passed = same_state and same_peaks and (difference is None or (np.isfinite(difference) and difference <= co.CRITERIA['self_control_tolerance']))
    res.update(self_control_max_abs_diff=difference, self_control_state='passed' if passed else 'failed')
    pops = opts['params_analysis']['pop_sampler']
    trains = [tr for pop, us in data.items() if pop != 't_end' and pop.split('_')[0] in pops for tr in us.values()]
    res['channels'] = len(trains)
    for name, det in (('v41', detector_v41), ('v42', detector_v42)):
        out = det.detect(trains, data['t_end'])
        k, why = pr.anchor_indices_v2(out['events'], rate, fs, kwargs['burst_wlen'], noise)
        res[name] = frame(co.burst_from_indices(rate, fs, k, kwargs, ss, noise), ss)
        res[name].update(n_events=len(out['events']), summary=out['summary'], anchor_rejections=len(why),
                         long_added=sum(e.get('scale') == 'lunga' for e in out['events']))
        res['match_' + name] = co.match(res['official']['peaks_s'], res[name]['peaks_s'])
    return res


def worker(raw, options_path, out, seed):
    from fatt_run import official, parse_raw
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spikes, excluded = parse_raw(raw)
    if excluded:
        write(out / 'result.json', [dict(source=str(raw), view=v, state='excluded_' + excluded) for v in ('native', 'mea60')])
        return
    options = pickle.loads(Path(options_path).read_bytes())
    ss = official(); records = []
    mea, info = pr.mea_view(spikes, seed)
    om = copy.deepcopy(options); om['params_analysis']['pop_sampler'] = {'exc': None}
    for view, data, opts in (('native', spikes, copy.deepcopy(options)), ('mea60', mea, om)):
        r = analyze_view(view, data, opts, ss); r['source'] = str(raw); records.append(r)
    write(out / 'result.json', records)


def part_s(args, out):
    base = Path(args.base); sources = []
    for name in ROOTS:
        if (base / name).exists(): sources.extend((base / name).rglob('simulation_raw.pickle'))
    sources = select(sorted(sources), 256)
    fatt = sorted((base / 'fattibilita_riaddestramento').glob('*/B_simulazioni/*/simulation_raw.pickle'))
    items = [('S%03d' % i, p, 20261015 + i, 'job145197') for i, p in enumerate(sources)] + \
            [('B%03d' % i, p, 20261015 + i, 'job145246') for i, p in enumerate(fatt)]
    write(out / 'S_selection.json', dict(n_145197=len(sources), n_145246=len(fatt), items=[(a, str(b), d) for a, b, _, d in items]))
    workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))

    def one(item):
        task, raw, seed, origin = item
        dest = out / 'S_tasks' / task; dest.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--raw', str(raw), '--options',
               args.options, '--out', str(dest), '--seed', str(seed)]
        with (dest / 'worker.log').open('w') as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=2400).returncode
            except subprocess.TimeoutExpired:
                return item, None, 'timeout'
        if rc: return item, None, 'failed_%d' % rc
        return item, json.loads((dest / 'result.json').read_text()), None

    records, failures = [], []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for (task, raw, seed, origin), recs, err in pool.map(one, items):
            if err: failures.append(dict(task=task, source=str(raw), reason=err)); continue
            for r in recs: r.update(task=task, origin=origin)
            records.extend(recs)
    write(out / 'S_results.json', records); write(out / 'S_failures.json', failures)
    summary = aggregate_s(records, out)
    return summary, failures


def aggregate_s(records, out):
    """Summarize saved rows; no detector, simulator or official runtime needed."""
    summary = []
    for view in ('native', 'mea60'):
        rows = [r for r in records if r['view'] == view and r['state'] == 'analyzed']
        long_official = [r for r in rows if r['official']['features']['burst_width_mean'] is not None
                         and r['official']['features']['burst_width_mean'] >= 3.]
        for name in DETECTORS:
            entry = dict(view=view, detector=name, analyzed=len(rows),
                         measurable=sum(r[name]['state'] == 'measured' for r in rows),
                         official_measurable=sum(r['official']['state'] == 'measured' for r in rows),
                         zero_events=sum(r[name]['n_events'] == 0 for r in rows),
                         long_bursts_official_ge3s=len(long_official),
                         long_bursts_measurable=sum(r[name]['state'] == 'measured' for r in long_official),
                         sims_with_long_added=sum(r[name]['long_added'] > 0 for r in rows))
            e = co.evaluate(rows, name)
            entry.update(both_measured=e['both_measured'], count_identical=e['count_identical_fraction'],
                         per_feature=e['per_feature'], self_control_unknown=e['self_control_unknown'],
                         self_control_failed=e['self_control_failed'], evaluation_verdict=e['verdict'])
            summary.append(entry)
    write(out / 'S_summary.json', summary)
    return summary


def part_r(args, out):
    import detector_v2, detector_v41, detector_v42, spiq_io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    windows = json.loads((Path(__file__).parent / 'FINESTRE_N.json').read_text())['windows']
    rows, wrows = [], []
    figs = out / 'R_figure'; figs.mkdir(parents=True, exist_ok=True)
    for folder in sorted(Path(args.rats).glob('*.dat')):
        meta = spiq_io.read_meta(folder); trains, _ = spiq_io.read_spikes(folder, meta)
        d = meta['duration_s']
        counts = detector_v2.bin_counts(trains, d, .1)
        a = detector_v41.detect_counts(counts, d); b = detector_v42.detect_counts(counts, d)
        rows.append(dict(recording=folder.name, duration_s=d, v41=len(a['events']), v42=len(b['events']),
                         long_added=b['summary']['long_added'], check_v41=a['summary']['check_false_rate_per_min'],
                         check_v42_upper=b['summary']['check_false_rate_per_min']))
        for w in windows:
            if Path(w['path']).name != folder.name: continue
            inside = lambda ev: [e for e in ev if e['start_s'] < w['end_s'] and e['end_s'] > w['start_s']]
            wrows.append(dict(window=w['window_id'], manual=w['manual_count'], uncertain=w['uncertain'],
                              v41=len(inside(a['events'])), v42=len(inside(b['events']))))
        for i, e in enumerate([e for e in b['events'] if e['scale'] == 'lunga'][:10]):
            lo, hi = max(0, e['peak_s'] - 15), min(d, e['peak_s'] + 15)
            m = (b['t'] >= lo) & (b['t'] < hi)
            fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
            ax[0].plot(b['t'][m], b['occ'][m], lw=.6, color='gray')
            for x in b['events']:
                if lo <= x['peak_s'] < hi: ax[0].axvline(x['peak_s'], color='crimson' if x['scale'] == 'lunga' else 'blue')
            ax[0].axvspan(e['start_s'], e['end_s'], color='crimson', alpha=.1)
            ax[1].imshow(counts[:, int(lo / .1):int(np.ceil(hi / .1))] > 0, aspect='auto', origin='lower', cmap='Greys',
                         extent=(lo, hi, 0, counts.shape[0]))
            fig.suptitle(f'{folder.name[:40]} evento lungo {e["peak_s"]:.1f} s'); fig.tight_layout()
            fig.savefig(figs / f'{folder.name[:30]}_{i}.png', dpi=80); plt.close(fig)
    write(out / 'R_recordings.json', rows); write(out / 'R_windows.json', wrows)
    return rows, wrows


def report(out, S, R, notes):
    fmt = lambda v: 'NA' if v is None else (f'{v:.3f}' if isinstance(v, float) else str(v))
    L = ['# Verifica di sviluppo v4.2 (due scale) contro v4.1', '', *notes, '', '## Parte S - simulazioni', '',
         '| Vista | Rilevatore | Analizzate | Misurabili | Con 0 eventi | Burst lunghi (ufficiale >= 3 s) misurabili | Stesso n picchi dell\'ufficiale |',
         '|---|---|---:|---:|---:|---:|---:|']
    for e in S or []:
        L.append(f"| {e['view']} | {e['detector']} | {e['analyzed']} | {e['measurable']} | {e['zero_events']} | "
                 f"{e['long_bursts_measurable']}/{e['long_bursts_official_ge3s']} | {fmt(e['count_identical'])} |")
    L += ['', '| Vista | Rilevatore | Feature | N | Mediana abs log10 | P90 abs log10 |', '|---|---|---|---:|---:|---:|']
    for e in S or []:
        for k, v in e['per_feature'].items():
            L.append(f"| {e['view']} | {e['detector']} | {k} | {v['n']} | {fmt(v['median_abs_log10'])} | {fmt(v['p90_abs_log10'])} |")
    L += ['', '### Controllo interno e limiti del recupero', '',
          '| Vista | Rilevatore | Controlli non registrati | Controlli falliti | Esito del confronto |',
          '|---|---|---:|---:|---|']
    for e in S or []:
        L.append(f"| {e['view']} | {e['detector']} | {e['self_control_unknown']} | {e['self_control_failed']} | {e['evaluation_verdict']} |")
    L += ['', 'Controlli mancanti NON sono considerati superati. Le statistiche recuperate descrivono gli output salvati;',
          'non certificano il controllo interno mancante ne la correttezza biologica di ogni evento aggiunto.']
    L += ['', '## Parte R - colture i23252', '', '| Registrazione | v4.1 | v4.2 | aggiunti scala lunga | controllo v4.1 | controllo v4.2 (lim. sup.) |', '|---|---:|---:|---:|---:|---:|']
    for r in (R[0] if R else []):
        L.append(f"| {r['recording'][:45]} | {r['v41']} | {r['v42']} | {r['long_added']} | {r['check_v41']:.3f} | {r['check_v42_upper']:.3f} |")
    L += ['', '| Finestra | Manuale | Incerti | v4.1 | v4.2 |', '|---|---:|---:|---:|---:|']
    for w in (R[1] if R else []):
        L.append(f"| {w['window']} | {w['manual']} | {w['uncertain']} | {w['v41']} | {w['v42']} |")
    L += ['', 'Le finestre N contano i supporti che intersecano la finestra, non soltanto i picchi interni.',
          'Le annotazioni ambigue gia discusse (N11/N13) non sono un riferimento binario indipendente.',
          'Sviluppo, non verifica indipendente: le finestre N e le simulazioni sono gia state viste.',
          'R_figure contiene solo esempi reali aggiunti dalla scala lunga (massimo 10 per registrazione); zero aggiunte implica zero figure.',
          'La soglia 15% per aggiungere eventi lunghi resta una scelta di sviluppo; non e una definizione universale di burst.',
          'Nessun training, inferenza o clipping.']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true'); p.add_argument('--raw'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True); p.add_argument('--options', required=True)
    p.add_argument('--base', default='/scratch1/fmanisi/automind_sara_test'); p.add_argument('--rats')
    a = p.parse_args()
    if a.worker: worker(a.raw, a.options, a.out, a.seed); return 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write(out / 'run_status.json', dict(state='running'))
    notes, S, R, failures = [], None, None, []
    try: R = part_r(a, out)
    except Exception:
        notes.append('ERRORE parte R (R_error.txt)'); (out / 'R_error.txt').write_text(traceback.format_exc())
    try: S, failures = part_s(a, out)
    except Exception:
        notes.append('ERRORE parte S (S_error.txt)'); (out / 'S_error.txt').write_text(traceback.format_exc())
    report(out, S, R, notes)
    ok = S is not None and R is not None and not failures and not any(e['self_control_failed'] for e in S)
    write(out / 'run_status.json', dict(state='complete' if ok else 'partial', failures=len(failures)))
    return 0 if ok else 3


if __name__ == '__main__': raise SystemExit(main())
