"""Fattibilita del riaddestramento del solo posterior con feature v4.1 (nessun training).

Parte A (diagnostica, nessuna simulazione): ripete il confronto del job 145197 sulle
simulazioni gia salvate con l'ancoraggio corretto (v2). NON cambia il verdetto di 145197:
misura quanto del disaccordo dipendeva dall'ancoraggio.
Parte B (fattibilita): risimula un campione casuale di righe accettate del training con
i loro parametri e semi (stessa catena ppc_worker), poi misura: tempo per simulazione,
riproducibilita delle feature del CSV, frazione misurabile con la procedura v4.1 in
osservazione MEA, distribuzione delle feature. Stima il costo del riaddestramento.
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
import procedura as pr

ROOTS = ('nsf_ricostruzione', 'round_mirato', 'verifica_multiseed', 'round_locale_0018', 'posterior_4plus3')
METHODS = ('v41_v2', 'v41_v2_con_iniziale', 'v41_v1_ancorato', 'v41_operativo')
VIEWS = ('native', 'mea60')
SELECTION_SEED = 20261015
TARGETS = (10000, 20000, 50000, 100000)


# --------------------------------------------------------------------------- analisi di una simulazione
def official():
    import importlib.util
    p = Path(__file__).parent / 'spikes_summary_official.py'
    spec = importlib.util.spec_from_file_location('fattibilita_official_spikes', p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def source_rates(spikes, options, ss):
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
    peaks = list(map(float, burst['burst_times']))
    if len(burst['burst_kernels']) <= 1:
        return dict(features={k: None for k in FEATURES}, state='insufficient_complete_epochs', n_peaks=n, peaks_s=peaks)
    df = ss.compute_burst_summaries(burst)
    return dict(features={k: float(df.iloc[0][k]) for k in FEATURES}, state='measured', n_peaks=n, peaks_s=peaks)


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
        out[pop] = {u: np.sort(np.asarray(tr, float)) for u, tr in units.items()}
        for a in out[pop].values():
            if not np.isfinite(a).all() or (a < 0).any() or (a >= duration).any(): raise ValueError('Invalid spike seconds')
    out['t_end'] = duration
    return out, None


def max_diff(a, b):
    if not all((a[k] is None) == (b[k] is None) for k in FEATURES): return float('inf')
    return max([abs(a[k] - b[k]) for k in FEATURES if a[k] is not None], default=None)


def analyze_view(view, data, opts, ss, detector_v41):
    t, rate, burst, kwargs = source_rates(data, opts, ss)
    fs = 1 / float(t[1] - t[0])
    noise = co.analysis_noise(len(rate))
    off = frame(burst, ss)
    control = frame(co.burst_from_indices(rate, fs, np.round(burst['burst_times'] * fs).astype(int), kwargs, ss, noise), ss)
    pops = opts['params_analysis']['pop_sampler']
    trains = [tr for pop, us in data.items() if pop != 't_end' and pop.split('_')[0] in pops for tr in us.values()]
    det = detector_v41.detect(trains, data['t_end'])
    events = det['events']
    v2, why2 = pr.anchor_indices_v2(events, rate, fs, kwargs['burst_wlen'], noise)
    v2i, added = co.add_initial(v2, burst['burst_times'], events, fs)
    v1, _ = co.anchor_indices(events, rate, fs)
    res = dict(view=view, state='analyzed', channels=len(trains), official=off,
               self_control_max_abs_diff=max_diff(off['features'], control['features']),
               v41_summary=det['summary'], v41_n_events=len(events), anchor_rejections=why2,
               initial_added_s=[k / fs for k in added], negative_rate_samples=int((rate < 0).sum()))
    res['v41_v2'] = frame(co.burst_from_indices(rate, fs, v2, kwargs, ss, noise), ss)
    res['v41_v2_con_iniziale'] = frame(co.burst_from_indices(rate, fs, v2i, kwargs, ss, noise), ss)
    res['v41_v1_ancorato'] = frame(co.burst_from_indices(rate, fs, v1, kwargs, ss, noise), ss)
    op = stats([e['peak_s'] for e in events], [e['end_s'] - e['start_s'] for e in events],
               [e['end_s'] - e['peak_s'] for e in events])
    res['v41_operativo'] = dict(features=op, n_peaks=len(events), peaks_s=[e['peak_s'] for e in events],
                                state='measured' if len(events) > 1 else 'insufficient_complete_epochs')
    for m in METHODS:
        res['match_' + m] = co.match(off['peaks_s'], res[m]['peaks_s'])
    return res


def worker(raw, options_path, out, seed):
    import detector_v41
    started = time.monotonic()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spikes, excluded = parse_raw(raw)
    base = dict(source=str(raw), raw_sha256=digest(raw))
    if excluded:
        write(out / 'result.json', [dict(base, view=v, state='excluded_' + excluded) for v in VIEWS]); return
    with Path(options_path).open('rb') as f: options = pickle.load(f)
    ss = official(); records = []
    mea, info = pr.mea_view(spikes, seed)
    opts_mea = copy.deepcopy(options); opts_mea['params_analysis']['pop_sampler'] = {'exc': None}
    for view, data, opts in (('native', spikes, copy.deepcopy(options)), ('mea60', mea, opts_mea)):
        res = analyze_view(view, data, opts, ss, detector_v41)
        res.update(base)
        if view == 'mea60': res['mea_info'] = info
        records.append(res)
    for r in records: r['analysis_seconds'] = time.monotonic() - started
    write(out / 'result.json', records)


def run_analysis(items, args, run, folder):
    """items: [(task_id, raw_path, seed)] -> records; un sottoprocesso per simulazione."""
    records, failures = [], []
    workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))

    def one(task, raw, seed):
        dest = run / folder / task; dest.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--raw', str(raw),
               '--options', str(args.options), '--out', str(dest), '--seed', str(seed)]
        with (dest / 'worker.log').open('w', encoding='utf-8') as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                return task, None, dict(task=task, source=str(raw), reason='analysis_timeout')
        if rc: return task, None, dict(task=task, source=str(raw), reason='analysis_failed', exit_code=rc)
        return task, json.loads((dest / 'result.json').read_text()), None

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for task, recs, fail in pool.map(lambda it: one(*it), items):
            if fail: failures.append(fail)
            else:
                for r in recs: r['task'] = task
                records.extend(recs)
    records.sort(key=lambda r: (r['task'], r['view']))
    return records, failures


# --------------------------------------------------------------------------- parte B: risimulazione
def automind():
    import brian2  # noqa: F401
    from automind.sim import b2_interface, runners  # noqa: F401
    from automind.utils import data_utils
    return data_utils


def choose_rows(staged, n, seed=SELECTION_SEED):
    """Campione casuale semplice delle righe accettate: nessuna scelta su feature."""
    order = np.random.default_rng(seed).permutation(len(staged['row_id']))[:n]
    order = sorted(order, key=lambda i: int(staged['row_id'][i]))
    import feature_contract as fc
    return [dict(task='riga_%07d' % int(staged['row_id'][i]), row_id=int(staged['row_id'][i]),
                 split=str(staged['split'][i]), theta=[float(v) for v in staged['theta'][i]],
                 batch_seed=float(staged['batch_seed'][i]), random_seed=float(staged['random_seed'][i]),
                 features_csv=dict(zip(fc.FEATURES_6, map(float, staged['features'][i]))))
            for i in order]


def prepare(chosen, sims, params_path, prior, data_utils):
    import pandas as pd
    import feature_contract as fc
    import json_safe
    params_sim = pickle.loads(Path(params_path).read_bytes())
    tasks = []
    for item in chosen:
        folder = sims / item['task']; folder.mkdir(parents=True, exist_ok=True)
        frame_ = pd.DataFrame([dict(zip(fc.THETA_NAMES, item['theta']))], columns=fc.THETA_NAMES)
        params_run = data_utils.fill_params_dict(params_sim, frame_, prior.as_dict, 1)
        if isinstance(params_run, list): params_run = params_run[0]
        settings = params_run['params_settings']
        settings['random_seed'] = int(item['random_seed'])
        if np.isfinite(item['batch_seed']): settings['batch_seed'] = int(item['batch_seed'])
        (folder / 'params_input.pickle').write_bytes(pickle.dumps(params_run, protocol=pickle.HIGHEST_PROTOCOL))
        json_safe.write_json(folder / 'status.json', dict(state='prepared', row_id=item['row_id']))
        tasks.append((item['task'], item))
    return tasks


def simulate(tasks, sims, run_dir, params_path, workers, deadline):
    import pool_runner

    def command(task_id, item):
        return [sys.executable, '-u', str(Path(__file__).parent / 'ppc_worker.py'), '--folder', str(sims / task_id),
                '--target-dir', str(Path(run_dir) / 'target'), '--params', str(params_path),
                '--seed', str(int(item['random_seed'])), '--arm', 'fattibilita', '--circuit', '0',
                '--replicate', '0', '--cache', str(sims / '_brian2_cache'), '--analysis-seed', '2026093003']
    (sims / '_brian2_cache').mkdir(parents=True, exist_ok=True)
    return pool_runner.run_pool(tasks, command, sims / '_logs', workers=workers, per_task_timeout=3000.,
                                deadline_epoch=deadline)


def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError): return default


def reproducibility(item, folder):
    import feature_contract as fc
    status = read_json(folder / 'status.json', {}) or {}
    feats = (read_json(folder / 'analysis.json', {}) or {}).get('features') or {}
    diffs = [abs(feats[k] - item['features_csv'][k]) / max(abs(item['features_csv'][k]), 1e-9)
             for k in fc.FEATURES_6 if feats.get(k) is not None]
    return dict(task=item['task'], row_id=item['row_id'], state=status.get('state', 'missing'),
                wall_seconds=status.get('wall_seconds'),
                max_rel_diff=max(diffs) if len(diffs) == 6 else None,
                exact=len(diffs) == 6 and max(diffs) < 1e-6, within_5pct=len(diffs) == 6 and max(diffs) < .05)


# --------------------------------------------------------------------------- riassunti
def pct(values, q):
    v = [x for x in values if x is not None]
    return float(np.percentile(v, q)) if v else None


def summary_B(chosen, repro, records, failures, workers):
    states = {}
    for r in repro: states[r['state']] = states.get(r['state'], 0) + 1
    walls = [r['wall_seconds'] for r in repro if r['state'] in ('analyzed', 'insufficient_bursts', 'early_stopped')]
    mea = [r for r in records if r['view'] == 'mea60' and r.get('state') == 'analyzed']
    nat = [r for r in records if r['view'] == 'native' and r.get('state') == 'analyzed']
    measurable = sum(r['v41_v2']['state'] == 'measured' for r in mea)
    analysis_s = [r.get('analysis_seconds') for r in mea]
    usable = measurable / max(1, len(chosen))
    med = pct(walls, 50); a_med = pct(analysis_s, 50) or 0
    cost = {}
    for n in TARGETS:
        if med and usable > 0:
            sims = n / usable
            cost[str(n)] = dict(simulations=int(np.ceil(sims)), cpu_hours=sims * (med + a_med) / 3600,
                                hours_on_8_cpu=sims * (med + a_med) / 3600 / 8,
                                hours_on_64_cpu=sims * (med + a_med) / 3600 / 64)
    return dict(selected=len(chosen), states=states, analysis_failures=len(failures),
                wall_seconds=dict(p10=pct(walls, 10), p50=med, p90=pct(walls, 90), max=pct(walls, 100)),
                analysis_seconds_p50=a_med,
                reproduced_exact=sum(r['exact'] for r in repro), reproduced_within_5pct=sum(r['within_5pct'] for r in repro),
                mea60_analyzed=len(mea), mea60_measurable_v41_v2=measurable,
                native_measurable_official=sum(r['official']['state'] == 'measured' for r in nat),
                usable_fraction=usable, cost_estimate=cost)


def figures(out, recA, recB):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if recA:
        rows = [r for r in recA if r['view'] == 'native' and r.get('state') == 'analyzed']
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for ax, (key, title) in zip(axes, (('burst_width_mean', 'Larghezza media (s)'),
                                           ('burst_offset_time_mean', 'Offset medio (s)'),
                                           ('burst_interval_mean', 'Intervallo medio (s)'))):
            for m, c, lab in (('v41_v1_ancorato', '#d97706', 'ancoraggio v1 (job 145197)'),
                              ('v41_v2_con_iniziale', '#2b6cb0', 'ancoraggio v2')):
                p = np.array([(r['official']['features'][key], r[m]['features'][key]) for r in rows
                              if r['official']['features'][key] is not None and r[m]['features'][key] is not None], float)
                if len(p): ax.scatter(p[:, 0], p[:, 1], s=12, alpha=.7, color=c, label=lab)
            lim = [r['official']['features'][key] for r in rows if r['official']['features'][key] is not None]
            if lim: ax.plot([0, max(lim)], [0, max(lim)], 'k--', lw=.7)
            ax.set_title(title); ax.set_xlabel('AutoMIND ufficiale'); ax.set_ylabel('v4.1'); ax.legend(fontsize=7)
        fig.suptitle('Parte A, vista native: effetto della correzione dell\'ancoraggio (stesse simulazioni del job 145197)')
        fig.tight_layout(); fig.savefig(out / 'A_ancoraggio_v1_v2.png', dpi=130); plt.close(fig)
    if recB:
        mea = [r for r in recB if r['view'] == 'mea60' and r.get('state') == 'analyzed']
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, key in zip(axes, FEATURES):
            v = [r['v41_v2']['features'][key] for r in mea if r['v41_v2']['features'][key] is not None]
            if v: ax.hist(v, bins=30, color='#2b6cb0')
            ax.set_title(key, fontsize=9)
        fig.suptitle('Parte B: feature con la procedura v4.1 (osservazione MEA 60 canali) sulle righe risimulate')
        fig.tight_layout(); fig.savefig(out / 'B_distribuzioni_procedura.png', dpi=130); plt.close(fig)


def report(out, evalA, sumB, failA, notes):
    fmt = lambda v, f='{:.3f}': 'NA' if v is None else f.format(v)
    L = ['# Fattibilita del riaddestramento del solo posterior (v4.1)', '', *notes, '',
         '## Parte A - diagnostica: correzione dell\'ancoraggio sulle simulazioni del job 145197', '',
         'Il verdetto NON_COERENTE di 145197 resta valido: qui si misura solo quanto dipendeva dall\'ancoraggio.', '',
         '| Vista | Metodo | N entrambi | Stesso n picchi | Verdetto ai criteri di 145197 |', '|---|---|---:|---:|---|']
    for e in evalA:
        L.append(f"| {e['view']} | {e['method']} | {e['both_measured']} | {fmt(e['count_identical_fraction'])} | {e['verdict']} |")
    L += ['', '| Vista | Metodo | Feature | Mediana abs log10 | P90 abs log10 |', '|---|---|---|---:|---:|']
    for e in evalA:
        for k, v in e['per_feature'].items():
            L.append(f"| {e['view']} | {e['method']} | {k} | {fmt(v['median_abs_log10'])} | {fmt(v['p90_abs_log10'])} |")
    L += ['', f'Fallimenti analisi parte A: {failA}.', '', '## Parte B - fattibilita', '']
    if sumB:
        w = sumB['wall_seconds']
        L += [f"Righe del training risimulate: {sumB['selected']}; esiti: {json.dumps(sumB['states'])}.",
              f"Tempo per simulazione (s): p10 {fmt(w['p10'], '{:.0f}')}, mediana {fmt(w['p50'], '{:.0f}')}, p90 {fmt(w['p90'], '{:.0f}')}; "
              f"analisi v4.1 mediana {fmt(sumB['analysis_seconds_p50'], '{:.0f}')} s.",
              f"Riproduzione delle 6 feature del CSV: esatta {sumB['reproduced_exact']}, entro 5% {sumB['reproduced_within_5pct']}.",
              f"Misurabili con la procedura v4.1 (MEA 60 canali, ancoraggio v2): {sumB['mea60_measurable_v41_v2']} su {sumB['mea60_analyzed']} analizzate; "
              f"frazione utilizzabile sulle selezionate {fmt(sumB['usable_fraction'])}.", '',
              '| Righe utilizzabili desiderate | Simulazioni | Ore CPU | Ore su 8 CPU | Ore su 64 CPU |', '|---:|---:|---:|---:|---:|']
        for n, c in sumB['cost_estimate'].items():
            L.append(f"| {n} | {c['simulations']} | {c['cpu_hours']:.0f} | {c['hours_on_8_cpu']:.0f} | {c['hours_on_64_cpu']:.1f} |")
    else:
        L.append('Parte B non eseguita o non completata: vedere run_status.json.')
    L += ['', 'Riferimento: training originale 102,526 righe accettate. Nessun training, inferenza o clipping.',
          'Figure: A_ancoraggio_v1_v2.png, B_distribuzioni_procedura.png.']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


# --------------------------------------------------------------------------- orchestrazione
def orchestrate(args):
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    write(out / 'run_status.json', dict(state='running', phase='A'))
    notes = []
    # Parte A
    base = Path(args.base)
    sources = []
    for name in ROOTS:
        if (base / name).exists(): sources.extend((base / name).rglob('simulation_raw.pickle'))
    sources = sorted(p for p in sources if out not in p.parents and 'fattibilita_riaddestramento' not in str(p))
    sources = select(sources, args.limit_a) if sources else []
    write(out / 'A_selection.json', dict(available=len(sources), chosen=list(map(str, sources))))
    recA, failA = run_analysis([('A%03d' % i, p, 20261015 + i) for i, p in enumerate(sources)], args, out, 'A_tasks')
    write(out / 'A_results.json', recA); write(out / 'A_failures.json', failA)
    evalA = []
    for view in VIEWS:
        for m in ('v41_v2_con_iniziale', 'v41_v2', 'v41_v1_ancorato'):
            e = co.evaluate([r for r in recA if r.get('view') == view], m); e['view'] = view; evalA.append(e)
    write(out / 'A_evaluation.json', evalA)
    # Parte B
    sumB, recB, failB = None, [], []
    try:
        write(out / 'run_status.json', dict(state='running', phase='B_simulation'))
        import vicini_training
        import prior_guard
        staged = vicini_training.load_staged(args.run)
        chosen = choose_rows(staged, args.n_sims)
        write(out / 'B_selection.json', dict(accepted_rows=int(len(staged['row_id'])), seed=SELECTION_SEED,
                                             chosen=[{k: v for k, v in c.items() if k != 'theta'} for c in chosen]))
        data_utils = automind()
        prior, _, matched = prior_guard.load_prior(args.prior, args.prior_sha256, require_match=True)
        if not matched: raise RuntimeError('Hash del prior non corrispondente')
        sims = out / 'B_simulazioni'
        tasks = prepare(chosen, sims, args.params, prior, data_utils)
        workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
        pool = simulate(tasks, sims, args.run, args.params, workers, time.time() + args.sim_budget_s)
        write(out / 'B_pool.json', [{k: v for k, v in r.items() if k in ('task', 'state', 'elapsed_s', 'returncode')}
                                    for r in (pool or [])] if isinstance(pool, list) else pool)
        repro = [reproducibility(c, sims / c['task']) for c in chosen]
        write(out / 'B_reproducibility.json', repro)
        write(out / 'run_status.json', dict(state='running', phase='B_analysis'))
        items = [(c['task'], sims / c['task'] / 'simulation_raw.pickle', 20261015 + i) for i, c in enumerate(chosen)
                 if (sims / c['task'] / 'simulation_raw.pickle').is_file()]
        recB, failB = run_analysis(items, args, out, 'B_tasks')
        write(out / 'B_results.json', recB); write(out / 'B_failures.json', failB)
        sumB = summary_B(chosen, repro, recB, failB, workers)
        write(out / 'B_summary.json', sumB)
    except Exception:
        notes.append('ERRORE nella parte B (registrato in B_error.txt).')
        (out / 'B_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    rows = []
    for part, recs in (('A', recA), ('B', recB)):
        for r in recs:
            if r.get('state') != 'analyzed': continue
            for m in METHODS:
                for k in FEATURES:
                    rows.append(dict(part=part, task=r['task'], view=r['view'], method=m, feature=k,
                                     official=r['official']['features'][k], v41=r[m]['features'][k],
                                     abs_log10=co.abs_log10(r['official']['features'][k], r[m]['features'][k]),
                                     official_peaks=r['official']['n_peaks'], v41_peaks=r[m]['n_peaks']))
    if rows:
        with (out / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    figures(out, recA, recB)
    report(out, evalA, sumB, len(failA), notes)
    ok = sumB is not None and not failA and not failB
    write(out / 'run_status.json', dict(state='complete' if ok else 'partial', posterior_trained=False,
                                        part_A_records=len(recA), part_B=sumB is not None))
    return 0 if ok else 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true'); p.add_argument('--raw'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True); p.add_argument('--options', required=True)
    p.add_argument('--base', default='/scratch1/fmanisi/automind_sara_test')
    p.add_argument('--run'); p.add_argument('--prior'); p.add_argument('--prior-sha256'); p.add_argument('--params')
    p.add_argument('--limit-a', type=int, default=256); p.add_argument('--n-sims', type=int, default=320)
    p.add_argument('--sim-budget-s', type=float, default=6.5 * 3600)
    a = p.parse_args()
    if a.worker: worker(a.raw, a.options, a.out, a.seed); return 0
    try: return orchestrate(a)
    except Exception:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write(Path(a.out) / 'run_status.json', dict(state='failed', error=traceback.format_exc())); raise


if __name__ == '__main__': raise SystemExit(main())
