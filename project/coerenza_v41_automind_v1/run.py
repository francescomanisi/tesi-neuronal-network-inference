"""Job di coerenza v4.1 / AutoMIND su simulazioni gia salvate (sola lettura).

Per ogni simulation_raw.pickle e per ogni osservazione (native, 60_exc_neurons):
  official                 = rilevatore AutoMIND ufficiale (convenzione del training);
  v41_ancorato             = picchi v4.1 ancorati al massimo del rate, formule ufficiali;
  v41_ancorato_con_iniziale= come sopra + transitorio iniziale (regola dichiarata);
  v41_operativo            = durate operative v4.1 (solo riferimento, NON feature ufficiali).
Controllo interno: i picchi ufficiali passati alla stessa funzione devono ridare
esattamente le feature ufficiali, altrimenti il risultato non e valido.
Nessuna nuova simulazione, nessun training, nessuna inferenza.
"""
import argparse
import concurrent.futures as cf
import copy
import csv
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from core import FEATURES, write, digest, stats, select
import coherence as co

ROOTS = ('nsf_ricostruzione', 'round_mirato', 'verifica_multiseed', 'round_locale_0018', 'posterior_4plus3')
METHODS = ('v41_ancorato_con_iniziale', 'v41_ancorato', 'v41_operativo')
VIEWS = ('native', '60_exc_neurons')


def official():
    import importlib.util
    p = Path(__file__).parent / 'spikes_summary_official.py'
    spec = importlib.util.spec_from_file_location('coerenza_official_spikes', p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def source_rates(spikes, options, ss):
    """Rate e picchi ufficiali, identici a compute_summary_features (test HPC)."""
    import brian2 as b2
    p = options['params_analysis']; dt = float(p['dt_poprate'] / b2.second)
    duration = float(spikes['t_end'])
    raw = ss.compute_poprate_from_spikes(spikes, t_collect=(0, duration), dt=dt, dt_bin=dt,
                                         pop_sampler={k.split('_')[0]: None for k in spikes if k != 't_end'})
    for pop in p['pop_sampler']:
        key = pop + '_rate'
        if key in raw: raw[key] = ss.smooth_with_gaussian(raw[key], dt, p['smooth_std'])
    rate = ss.compute_average_pop_rates(raw, p['pop_sampler'])
    kwargs = {k: v for k, v in p.items() if 'burst_' in k}
    kwargs['verbose'] = False
    np.random.seed(co.ANALYSIS_SEED)
    burst = ss.get_popburst_peaks(rate, fs=1 / dt, **kwargs)
    return raw['t_ds'], rate, burst, kwargs


def frame(burst, ss):
    n = int(len(burst['burst_times']))
    if len(burst['burst_kernels']) <= 1:
        return dict(features={k: None for k in FEATURES}, state='insufficient_complete_epochs', n_peaks=n,
                    peaks_s=list(map(float, burst['burst_times'])))
    df = ss.compute_burst_summaries(burst)
    return dict(features={k: float(df.iloc[0][k]) for k in FEATURES}, state='measured', n_peaks=n,
                peaks_s=list(map(float, burst['burst_times'])))


def parse_raw(path):
    import brian2 as b2
    with Path(path).open('rb') as f: raw = pickle.load(f)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3: raise ValueError('Unsupported raw simulator tuple')
    params, spikes, _ = raw
    duration = float(params['params_settings']['sim_time'] / b2.second)
    if params['params_analysis'].get('early_stopped', False): return None, 'early_stopped'
    if not np.isclose(duration, 200.1): return None, 'not_200.1s'
    out = {}
    for pop, units in spikes.items():
        if pop == 't_end': continue
        if not pop.endswith('_spikes') or not isinstance(units, dict): raise ValueError('Unsupported population')
        out[pop] = {}
        for unit, train in units.items():
            a = np.asarray(train, float)
            if not np.isfinite(a).all() or (a < 0).any() or (a >= duration).any(): raise ValueError('Invalid spike seconds')
            out[pop][unit] = np.sort(a)
    out['t_end'] = duration
    return out, None


def views(spikes, options):
    out = [('native', spikes, copy.deepcopy(options))]
    if 'exc_spikes' in spikes:
        units = list(sorted(spikes['exc_spikes'], key=str))
        rng = np.random.default_rng(20261013)
        take = rng.choice(len(units), min(60, len(units)), replace=False)
        sub = {'exc_spikes': {i: spikes['exc_spikes'][units[j]] for i, j in enumerate(take)}, 't_end': spikes['t_end']}
        opts = copy.deepcopy(options); opts['params_analysis']['pop_sampler'] = {'exc': None}
        out.append(('60_exc_neurons', sub, opts))
    return out


def max_diff(a, b):
    diffs = [abs(a[k] - b[k]) for k in FEATURES if a[k] is not None and b[k] is not None]
    same_missing = all((a[k] is None) == (b[k] is None) for k in FEATURES)
    if not same_missing: return float('inf')
    return max(diffs, default=None)


def analyze_view(view, data, opts, ss, detector_v41):
    t, rate, burst, kwargs = source_rates(data, opts, ss)
    fs = 1 / float(t[1] - t[0])
    off = frame(burst, ss)
    noise = co.analysis_noise(len(rate))
    control = frame(co.burst_from_indices(rate, fs, np.round(burst['burst_times'] * fs).astype(int), kwargs, ss, noise), ss)
    pops = opts['params_analysis']['pop_sampler']
    trains = [tr for pop, us in data.items() if pop != 't_end' and pop.split('_')[0] in pops for tr in us.values()]
    det = detector_v41.detect(trains, data['t_end'])
    events = det['events']
    anchors, reasons = co.anchor_indices(events, rate, fs)
    with_init, added = co.add_initial(anchors, burst['burst_times'], events, fs)
    res = dict(view=view, state='analyzed', channels=len(trains), official=off,
               self_control_max_abs_diff=max_diff(off['features'], control['features']),
               v41_events=events, v41_summary=det['summary'], anchor_rejections=reasons,
               initial_added_s=[k / fs for k in added], negative_rate_samples=int((rate < 0).sum()),
               effective_burst_settings=kwargs)
    res['v41_ancorato'] = frame(co.burst_from_indices(rate, fs, anchors, kwargs, ss, noise), ss)
    res['v41_ancorato_con_iniziale'] = frame(co.burst_from_indices(rate, fs, with_init, kwargs, ss, noise), ss)
    op = stats([e['peak_s'] for e in events], [e['end_s'] - e['start_s'] for e in events],
               [e['end_s'] - e['peak_s'] for e in events])
    res['v41_operativo'] = dict(features=op, n_peaks=len(events), peaks_s=[e['peak_s'] for e in events],
                                state='measured' if len(events) > 1 else 'insufficient_complete_epochs')
    for m in METHODS:
        res['match_' + m] = co.match(off['peaks_s'], res[m]['peaks_s'])
    return res, (t, rate, det)


def plot(path, t, rate, det, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    ax[0].plot(t, rate, lw=.6, color='black')
    for p in res['official']['peaks_s']: ax[0].axvline(p, color='blue', lw=.8, alpha=.6)
    for p in res['v41_ancorato_con_iniziale']['peaks_s']: ax[0].axvline(p, color='crimson', lw=.8, alpha=.6, ls='--')
    ax[0].set_ylabel('Rate (Hz)')
    ax[0].set_title(res['view'] + ' | blu: AutoMIND ufficiale; rosso tratteggiato: v4.1 ancorato')
    ax[1].plot(det['t'], det['occ'], lw=.7, label='Canali attivi / 100 ms')
    ax[1].plot(det['t'], det['z'], lw=.7, label='Inviluppo v4.1')
    ax[1].set_xlabel('Tempo (s)'); ax[1].legend(fontsize=7); fig.tight_layout()
    fig.savefig(str(path) + '.png', dpi=110); plt.close(fig)


def worker(raw, options_path, out, figures):
    import detector_v41
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spikes, excluded = parse_raw(raw)
    base = dict(source=str(raw), raw_sha256=digest(raw), options_sha256=digest(options_path))
    if excluded:
        write(out / 'result.json', [dict(base, view=v, state='excluded_' + excluded) for v in VIEWS]); return
    with Path(options_path).open('rb') as f: options = pickle.load(f)
    ss = official(); records = []
    for view, data, opts in views(spikes, options):
        res, (t, rate, det) = analyze_view(view, data, opts, ss, detector_v41)
        res.update(base); records.append(res)
        if figures: plot(out / view, t, rate, det, res)
    write(out / 'result.json', records)


def run_task(i, path, args, run):
    dest = run / 'tasks' / f'{i:03d}'; dest.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--raw', str(path),
           '--options', args.options, '--out', str(dest)] + (['--plot'] if i < args.figures else [])
    with (dest / 'worker.log').open('w', encoding='utf-8') as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.task_timeout).returncode
        except subprocess.TimeoutExpired:
            return [], dict(source=str(path), reason='worker_timeout')
    if rc: return [], dict(source=str(path), reason='worker_failed', exit_code=rc)
    return json.loads((dest / 'result.json').read_text()), None


def figures_summary(run, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for view in VIEWS:
        rows = [r for r in records if r.get('view') == view and r.get('state') == 'analyzed']
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for key, ax in zip(FEATURES, axes.flat):
            for m, color in (('v41_ancorato_con_iniziale', 'crimson'), ('v41_ancorato', 'orange')):
                pairs = np.array([(r['official']['features'][key], r[m]['features'][key]) for r in rows
                                  if r['official']['features'][key] is not None and r[m]['features'][key] is not None], float)
                if len(pairs):
                    ax.scatter(pairs[:, 0], pairs[:, 1], s=12, color=color, alpha=.7, label=m)
            lim = [v for r in rows for v in (r['official']['features'][key],) if v is not None]
            if lim: ax.plot([min(lim), max(lim)], [min(lim), max(lim)], 'k--', lw=.7)
            ax.set_title(key); ax.set_xlabel('AutoMIND ufficiale'); ax.set_ylabel('v4.1'); ax.legend(fontsize=6)
        ax = axes.flat[4]
        c = np.array([(r['official']['n_peaks'], r['v41_ancorato_con_iniziale']['n_peaks']) for r in rows], float)
        if len(c):
            ax.scatter(c[:, 0], c[:, 1], s=12, color='crimson'); top = c.max() + 1; ax.plot([0, top], [0, top], 'k--', lw=.7)
        ax.set_title('Numero di picchi'); ax.set_xlabel('AutoMIND ufficiale'); ax.set_ylabel('v4.1 con iniziale')
        axes.flat[5].axis('off')
        fig.suptitle(view + ' - stesso rate, stesse formule; cambia solo la posizione dei picchi')
        fig.tight_layout(); fig.savefig(run / ('confronto_' + view + '.png'), dpi=130); plt.close(fig)


def report(run, records, failures, chosen, evaluations):
    lines = ['# Coerenza v4.1 / AutoMIND sulle simulazioni', '',
             f'Simulazioni selezionate: {len(chosen)}; record: {len(records)}; fallimenti: {len(failures)}.',
             'Esclusioni dichiarate (early stop, durata diversa) restano nei JSON e non sono fallimenti.', '',
             'Domanda: se i picchi li trova v4.1 e larghezza/offset li calcola il codice AutoMIND sullo stesso rate,',
             'le 4 feature del posterior coincidono con quelle del rilevatore ufficiale (convenzione del training)?', '',
             'Criteri pre-dichiarati (PROTOCOL.json): almeno ' + str(co.CRITERIA['min_both_measured']) +
             ' simulazioni misurabili con entrambi; accordo di misurabilita >= 90%; stesso numero di picchi >= 80%;',
             'per ogni feature mediana |log10(v4.1/ufficiale)| <= 0.05 e 90 percentile <= 0.15; controllo interno esatto.', '',
             'Vista decisionale: native (stessa osservazione del training). 60_exc_neurons e diagnostica.', '',
             '| Vista | Metodo | N entrambi | Misurabilita | Stesso n picchi | Verdetto |', '|---|---|---:|---:|---:|---|']
    fmt = lambda v: 'NA' if v is None else f'{v:.3f}'
    for e in evaluations:
        lines.append(f"| {e['view']} | {e['method']} | {e['both_measured']} | {fmt(e['measurability_agreement'])} | "
                     f"{fmt(e['count_identical_fraction'])} | {e['verdict']} |")
    lines += ['', '| Vista | Metodo | Feature | N | Mediana abs log10 | P90 abs log10 |', '|---|---|---|---:|---:|---:|']
    for e in evaluations:
        for k, v in e['per_feature'].items():
            lines.append(f"| {e['view']} | {e['method']} | {k} | {v['n']} | {fmt(v['median_abs_log10'])} | {fmt(v['p90_abs_log10'])} |")
    lines += ['', 'Lettura: COERENTE nella vista native per v41_ancorato_con_iniziale = si possono usare le feature',
              'v4.1 col posterior originale (per la parte temporale). NON_COERENTE = serve ricalcolare le feature',
              'del training con v4.1 su simulazioni rigenerate e riaddestrare SOLO il posterior.',
              'v41_operativo e riportato per confronto: le durate operative NON sono burst_width AutoMIND.',
              'Le simulazioni sono PPC/vicini gia salvati, non un campione casuale del training: limite dichiarato.',
              'Nessun training, inferenza, nuova simulazione o clipping dei rate negativi.']
    (run / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def orchestrate(args):
    run = Path(args.out).resolve(); run.mkdir(parents=True, exist_ok=True)
    base = Path(args.base).resolve(); sources = []
    for name in ROOTS:
        if (base / name).exists(): sources.extend((base / name).rglob('simulation_raw.pickle'))
    sources = [p for p in sources if run not in p.parents]
    if not sources: raise ValueError('Nessun simulation_raw.pickle nelle radici documentate')
    chosen = select(sources, args.limit)
    write(run / 'selection.json', dict(available=len(sources), chosen=list(map(str, chosen)), limit=args.limit,
                                       roots=ROOTS, rule='round-robin per run, hash del percorso; nessuna scelta su feature',
                                       options=args.options, options_sha256=digest(args.options)))
    write(run / 'criteria.json', co.CRITERIA)
    write(run / 'run_status.json', dict(state='running', planned=len(chosen)))
    records, failures = [], []; started = time.monotonic()
    workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for i, path in enumerate(chosen):
            futures[pool.submit(lambda i=i, p=path: (None if time.monotonic() - started > args.deadline
                                                     else run_task(i, p, args, run)))] = path
        for fut in cf.as_completed(futures):
            out = fut.result()
            if out is None:
                failures.append(dict(source=str(futures[fut]), reason='soft_deadline_unattempted')); continue
            recs, fail = out; records.extend(recs)
            if fail: failures.append(fail)
            write(run / 'progress.json', dict(done=len(records) // 2 + len(failures), planned=len(chosen)))
    records.sort(key=lambda r: (r['source'], r['view']))
    write(run / 'results.json', records); write(run / 'failures.json', failures)
    rows = []
    for r in records:
        if r.get('state') != 'analyzed': continue
        for m in METHODS:
            for k in FEATURES:
                a, b = r['official']['features'][k], r[m]['features'][k]
                rows.append(dict(source=r['source'], view=r['view'], method=m, feature=k, official=a, v41=b,
                                 abs_log10=co.abs_log10(a, b), official_peaks=r['official']['n_peaks'],
                                 v41_peaks=r[m]['n_peaks']))
    if rows:
        with (run / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    evaluations = []
    for view in VIEWS:
        for m in METHODS:
            e = co.evaluate([r for r in records if r.get('view') == view], m); e['view'] = view
            evaluations.append(e)
    write(run / 'evaluation.json', evaluations)
    if rows: figures_summary(run, records)
    report(run, records, failures, chosen, evaluations)
    complete = not failures
    write(run / 'run_status.json', dict(state='complete' if complete else 'partial', planned=len(chosen),
                                        records=len(records), failures=len(failures), posterior_trained=False,
                                        decision=[e for e in evaluations if e['view'] == 'native'
                                                  and e['method'] == METHODS[0]][0]['verdict']))
    return 0 if complete else 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true'); p.add_argument('--raw'); p.add_argument('--plot', action='store_true'); p.add_argument('--figures', type=int, default=12)
    p.add_argument('--out', required=True); p.add_argument('--options', required=True)
    p.add_argument('--base', default='/scratch1/fmanisi/automind_sara_test')
    p.add_argument('--limit', type=int, default=256); p.add_argument('--task-timeout', type=int, default=1800)
    p.add_argument('--deadline', type=float, default=9.5 * 3600)
    a = p.parse_args()
    if a.worker: worker(a.raw, a.options, a.out, a.plot); return 0
    if not 1 <= a.limit <= 400: raise ValueError('limit must be 1..400')
    try: return orchestrate(a)
    except Exception:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write(Path(a.out) / 'run_status.json', dict(state='failed', error=traceback.format_exc())); raise


if __name__ == '__main__': raise SystemExit(main())
