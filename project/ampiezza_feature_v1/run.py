"""Controllo predittivo sul prior delle misure di ampiezza (nessuna simulazione nuova, nessun training).

Rianalizza in sola lettura i simulation_raw.pickle gia' salvati sull'HPC:
- gruppo 'training': righe accettate del training risimulate dal job 145246 (decisivo);
- gruppo 'altre': simulazioni PPC/vicini di altri job (solo descrittivo, non e' un campione del prior).
Per ogni simulazione: vista MEA a 60 canali (procedura.mea_view, come nei job precedenti), conteggi in
bin da 100 ms, eventi v4.2, misure di features.py. Confronto con i valori reali UTSA (reali_utsa.json,
calcolati con lo stesso codice) secondo le regole di PROTOCOL.json, scritte prima dei risultati.
"""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features  # noqa: E402

TRAINING_GLOB = 'fattibilita_riaddestramento/*/B_simulazioni/*/simulation_raw.pickle'
OTHER_MAX_PER_FOLDER = 64
OTHER_MAX = 400
MEA_SEED = 20261018


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- una simulazione
def parse_raw(path):
    import brian2 as b2
    with Path(path).open('rb') as f:
        raw = pickle.load(f)
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ValueError('Tupla del simulatore non supportata')
    params, spikes, _ = raw
    duration = float(params['params_settings']['sim_time'] / b2.second)
    if params['params_analysis'].get('early_stopped', False):
        return None, 'early_stopped'
    if not np.isclose(duration, 200.1):
        return None, 'durata_non_200.1s'
    out = {}
    for pop, units in spikes.items():
        if pop == 't_end':
            continue
        if not pop.endswith('_spikes') or not isinstance(units, dict):
            raise ValueError('Popolazione non supportata')
        out[pop] = {u: np.sort(np.asarray(tr, float)) for u, tr in units.items()}
    out['t_end'] = duration
    return out, None


def analyze_spikes(spikes, seed):
    """Vista MEA, conteggi a 100 ms, eventi v4.2, misure. Testabile senza brian2."""
    import detector_v2
    import detector_v42
    import procedura as pr
    mea, info = pr.mea_view(spikes, seed)
    trains = list(mea['exc_spikes'].values())
    duration = float(mea['t_end'])
    counts = detector_v2.bin_counts(trains, duration, detector_v42.CONFIG['short']['bin_s'])
    det = detector_v42.detect_counts(counts, duration)
    active = det['summary']['active_channels']
    res = features.summarize(counts, det['events'], active)
    return dict(state='analizzata', mea_info=info, eventi_v42=len(det['events']), canali_attivi=int(active),
                v42_summary=det['summary'], riassunto=res[0] if res else None, per_evento=res[1] if res else [])


def worker(raw, out, seed):
    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spikes, excluded = parse_raw(raw)
    rec = dict(source=str(raw))
    if excluded:
        write(out / 'result.json', dict(rec, state='escluso_' + excluded))
        return
    rec.update(analyze_spikes(spikes, seed), secondi=time.monotonic() - t0)
    write(out / 'result.json', rec)


def run_pool(items, out):
    workers = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    records, failures = [], []

    def one(item):
        task, group, raw, seed = item
        dest = out / 'tasks' / task
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--raw', str(raw),
               '--out', str(dest), '--seed', str(seed)]
        with (dest / 'worker.log').open('w', encoding='utf-8') as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                return None, dict(task=task, gruppo=group, source=str(raw), motivo='timeout')
        if rc:
            return None, dict(task=task, gruppo=group, source=str(raw), motivo='errore', exit_code=rc)
        r = json.loads((dest / 'result.json').read_text())
        r.update(task=task, gruppo=group)
        return r, None

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for r, f in pool.map(one, items):
            (failures if f else records).append(f or r)
    records.sort(key=lambda r: r['task'])
    return records, failures


# --------------------------------------------------------------------------- selezione degli ingressi
def collect(base):
    training = sorted(base.glob(TRAINING_GLOB))
    tset = set(map(str, training))
    by_folder = {}
    for p in sorted(base.rglob('simulation_raw.pickle')):
        if str(p) in tset or 'ampiezza_feature' in str(p):
            continue
        top = p.relative_to(base).parts[0]
        by_folder.setdefault(top, []).append(p)
    other = []
    for top, paths in sorted(by_folder.items()):
        # sottocampione deterministico per hash del percorso, nessuna scelta sui risultati
        paths = sorted(paths, key=lambda q: hashlib.sha256(str(q).encode()).hexdigest())[:OTHER_MAX_PER_FOLDER]
        other.extend((top, q) for q in paths)
    other = sorted(other, key=lambda x: hashlib.sha256(str(x[1]).encode()).hexdigest())[:OTHER_MAX]
    return training, other, {k: len(v) for k, v in by_folder.items()}


# --------------------------------------------------------------------------- confronto
def evaluate(records, real, protocol):
    rule = protocol['regola']
    sims = [r for r in records if r['gruppo'] == 'training' and r.get('state') == 'analizzata'
            and r.get('riassunto') and r['eventi_v42'] >= rule['min_eventi_simulazione']]
    recs = {k: v for k, v in real.items()
            if v['riassunto'] and v['eventi_v42'] >= rule['min_eventi_registrazione']}
    out = dict(simulazioni_training_misurabili=len(sims), registrazioni=sorted(recs), feature={})
    for f in features.FEATURES:
        x = np.array([s['riassunto'][f] for s in sims], float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            out['feature'][f] = dict(stato='non_valutabile', n=0)
            continue
        lo, hi = np.percentile(x, [rule['percentile_basso'], rule['percentile_alto']])
        per = {}
        for name, v in recs.items():
            val = v['riassunto'][f]
            per[name] = dict(valore=val, percentile=float((x < val).mean() * 100),
                             dentro_centrale=bool(lo <= val <= hi), dentro_supporto=bool(x.min() <= val <= x.max()))
        n = len(per)
        inside = sum(p['dentro_centrale'] for p in per.values())
        outside = sum(not p['dentro_supporto'] for p in per.values())
        if inside >= rule['frazione_minima'] * n:
            stato = 'compatibile'
        elif outside >= rule['frazione_minima'] * n:
            stato = 'fuori_supporto'
        else:
            stato = 'parziale'
        out['feature'][f] = dict(stato=stato, n=int(len(x)), min=float(x.min()), max=float(x.max()),
                                 p_basso=float(lo), p_alto=float(hi), mediana=float(np.median(x)),
                                 dentro_centrale=inside, fuori_supporto=outside, registrazioni=per)
    return out


def figure(records, real, ev, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    names = dict(reclutamento='reclutamento al picco (frazione di canali attivi)',
                 contrasto='contrasto log10((picco+1)/(fondo+1))',
                 frazione_in_burst='frazione di spike dentro gli eventi',
                 occupazione_fondo='occupazione di fondo (frazione di canali)')
    for ax, f in zip(axs.flat, features.FEATURES):
        for group, col in (('training', '#2563eb'), ('altre', '#9ca3af')):
            x = [r['riassunto'][f] for r in records if r['gruppo'] == group and r.get('riassunto')
                 and r['eventi_v42'] >= 3 and np.isfinite(r['riassunto'][f])]
            if x:
                ax.hist(x, bins=30, alpha=.55 if group == 'training' else .4, color=col,
                        label=f'{group} (n={len(x)})', density=True)
        for name, v in real.items():
            if v['riassunto'] and name in ev['registrazioni']:
                ax.axvline(v['riassunto'][f], color='#dc2626', lw=1)
                ax.text(v['riassunto'][f], ax.get_ylim()[1] * .95, name, rotation=90, fontsize=6, va='top', color='#dc2626')
        st = ev['feature'].get(f, {}).get('stato', '?')
        ax.set_title(f'{names[f]}\nesito: {st}', fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'distribuzioni_ampiezza.png', dpi=150)


def report(out, ev, census, failures, n_items):
    L = ['# Misure di ampiezza: controllo predittivo sul prior', '',
         'Nessuna simulazione nuova, nessun training. Regole in PROTOCOL.json, scritte prima dei risultati.',
         f"Simulazioni del training misurabili (>= soglia eventi v4.2): {ev['simulazioni_training_misurabili']}.",
         f"Registrazioni UTSA confrontate: {', '.join(ev['registrazioni'])}.",
         f'Ingressi rianalizzati: {n_items}; fallimenti: {len(failures)}.', '',
         '| Misura | Esito | Simulazioni: P1 - mediana - P99 | Registrazioni dentro P1-P99 | Fuori da min-max |',
         '|---|---|---|---:|---:|']
    for f, d in ev['feature'].items():
        if d.get('n'):
            L.append(f"| {f} | **{d['stato']}** | {d['p_basso']:.3g} - {d['mediana']:.3g} - {d['p_alto']:.3g} | "
                     f"{d['dentro_centrale']}/{len(d['registrazioni'])} | {d['fuori_supporto']}/{len(d['registrazioni'])} |")
        else:
            L.append(f'| {f} | non valutabile | - | - | - |')
    L += ['', '## Valori per registrazione (percentile nella distribuzione del training)', '',
          '| Registrazione | ' + ' | '.join(features.FEATURES) + ' |', '|---|' + '---|' * len(features.FEATURES)]
    for name in ev['registrazioni']:
        cells = []
        for f in features.FEATURES:
            p = ev['feature'][f].get('registrazioni', {}).get(name)
            cells.append(f"{p['valore']:.3g} (P{p['percentile']:.0f})" if p else '-')
        L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Simulazioni trovate per cartella (gruppo "altre", solo descrittivo): ' + json.dumps(census), '',
          'Figura: distribuzioni_ampiezza.png. Dati: risultati_simulazioni.csv, valutazione.json.']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


def orchestrate(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'run_status.json', dict(state='running'))
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text(encoding='utf-8'))
    real = json.loads((HERE / 'reali_utsa.json').read_text(encoding='utf-8'))
    base = Path(args.base)
    training, other, census = collect(base)
    if args.limit:
        training, other = training[:args.limit], other[:args.limit]
    items = [('T%03d' % i, 'training', p, MEA_SEED + i) for i, p in enumerate(training)]
    items += [('O%03d_%s' % (i, top), 'altre', p, MEA_SEED + 10000 + i) for i, (top, p) in enumerate(other)]
    write(out / 'selezione.json', dict(training=list(map(str, training)), altre=[str(p) for _, p in other],
                                       censimento_altre=census))
    if not training:
        raise RuntimeError('Nessuna simulazione del training trovata con ' + TRAINING_GLOB)
    records, failures = run_pool(items, out)
    write(out / 'risultati.json', records)
    write(out / 'fallimenti.json', failures)
    rows = [dict(task=r['task'], gruppo=r['gruppo'], stato=r.get('state'), eventi_v42=r.get('eventi_v42'),
                 **{f: (r['riassunto'] or {}).get(f) if r.get('riassunto') else None for f in features.FEATURES},
                 source=r['source']) for r in records]
    if rows:
        with (out / 'risultati_simulazioni.csv').open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    ev = evaluate(records, real, protocol)
    write(out / 'valutazione.json', ev)
    figure(records, real, ev, out)
    report(out, ev, census, failures, len(items))
    write(out / 'run_status.json', dict(state='complete', training=len(training), altre=len(other),
                                        fallimenti=len(failures), posterior_addestrato=False))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--raw')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--base', default='/scratch1/fmanisi/automind_sara_test')
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    if a.worker:
        worker(a.raw, a.out, a.seed)
        return 0
    try:
        return orchestrate(a)
    except Exception:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        write(Path(a.out) / 'run_status.json', dict(state='failed', error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
