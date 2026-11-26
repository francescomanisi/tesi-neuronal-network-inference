"""Complete paired-arm report, fixed real views and post-transient diagnostics."""
import csv
from copy import deepcopy
import html
from pathlib import Path
import tarfile
import numpy as np
import feature_contract as fc
import json_safe
import native_core as core

ARMS = ('originale', 'v42')
LABELS = {'originale': 'ingresso originale', 'v42': 'ingresso v4.2'}


def af(output, target_id, arm):
    return Path(output) / 'targets' / target_id / 'arms' / arm


def load_trace(path):
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k], float) for k in z.files}


def targets(output, spec):
    result = []
    for target in spec['targets']:
        for arm in ARMS:
            folder = af(output, target['id'], arm)
            record = core.read(folder / 'target/target.json', {})
            status = core.read(folder / 'arm_status.json', {})
            count = record.get('detected') if arm == 'originale' else (record.get('burst') or {}).get('anchored')
            row = {'target_id': target['id'], 'label': target['label'], 'arm': arm,
                   'arm_state': status.get('state', 'not_started'), 'reason': status.get('reason'),
                   'measurement_state': record.get('state'), 'events': count,
                   'kernels': record.get('kernels_used_by_author'),
                   'frequency_per_min': count * 60 / target['duration_s'] if count is not None else None}
            row.update({n: (record.get('features') or {}).get(n) for n in fc.FEATURES_4})
            result.append(row)
    return result


def collect(output, spec):
    rows = []
    for target in spec['targets']:
        target_spec = deepcopy(spec)
        target_spec['simulation_seed_pairs'] = target['seed_pairs']
        for arm in ARMS:
            folder = af(output, target['id'], arm)
            status = core.read(folder / 'arm_status.json', {})
            measured = core.read(folder / 'target/target.json', {})
            for item in core.plan_tasks(target_spec):
                task_folder = folder / 'tasks' / item['task']
                task = core.read(task_folder / 'status.json', {})
                native = core.read(task_folder / 'native_analysis.json', {})
                ident = core.read(task_folder / 'identity_report.json', {})
                state = task.get('state', status.get('state', 'not_started'))
                local_plan = {p['task']: p for p in core.read(folder / 'plan.json', [])}
                actual = local_plan.get(item['task'], item)
                row = {'target_id': target['id'], 'label': target['label'], 'arm': arm,
                       'task': item['task'], 'sample_row': item['sample_row'], 'replicate': item['replicate'],
                       'random_seed': actual['random_seed'], 'batch_seed': actual['batch_seed'],
                       'state': state, 'reason': task.get('reason', status.get('reason')),
                       'identity_ok': ident.get('ok'), 'events': native.get('detected'),
                       'kernels': native.get('kernels_used_by_author'),
                       'frequency_per_min': native.get('frequency_per_min')}
                for name in fc.FEATURES_4:
                    row['target_' + name] = (measured.get('features') or {}).get(name)
                    row['native_' + name] = (native.get('features') or {}).get(name)
                rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def intervals_diagnostic(trace):
    if trace is None:
        return {'events': None, 'events_after20': None, 'mean_IBI_after20': None, 'CV_after20': None}
    anchors = trace['burst_times']
    diffs = np.diff(anchors[anchors >= 20.])
    return {'events': len(anchors), 'events_after20': int((anchors >= 20).sum()),
            'mean_IBI_after20': float(diffs.mean()) if len(diffs) else None,
            'CV_after20': float(diffs.std()/diffs.mean()) if len(diffs)>1 and diffs.mean()>0 else None}


def first_late(trace):
    if trace is None:
        return None
    return next((float(a) for a in trace['burst_times'] if a >= 60 and a+1.5 <= trace['t'][-1]), None)


def plot(axis, trace, title, color, window, burst=False, anchor=None):
    axis.set_title(title, loc='left', fontsize=12, fontweight='bold', color=color)
    if burst:
        window = (-1., 1.5)
        origin = first_late(trace) if anchor is None else anchor
    else:
        origin = 0.
    if trace is None or origin is None:
        axis.text(.5, .5, 'Nessuna traccia o nessun picco dopo 60 s: vedere gli stati, nessun evento sostitutivo',
                  ha='center', transform=axis.transAxes, fontsize=10)
    else:
        x = trace['t'] - origin
        take = (x >= window[0]) & (x <= window[1])
        axis.plot(x[take], trace['rate'][take], color=color, lw=.8)
        if burst:
            axis.axvline(0, color='gray', ls='--', lw=.7)
    axis.set_xlim(*window)
    axis.set_ylabel('Rate: scala propria')
    axis.set_xlabel('Tempo dalla propria ancora (s)' if burst else 'Secondi nella finestra')
    axis.grid(axis='y', alpha=.2)


def figure_plan(output, spec):
    names = []
    for target in spec['targets']:
        tid = target['id']
        if any(load_trace(af(output, tid, arm) / 'target/rate_trace.npz') is not None for arm in ARMS):
            names.append('FIGURE/' + tid + '_reale_completo.png')
            names.extend('FIGURE/' + tid + '_' + v['id'] + '_raster.png' for v in target['views'])
        if any(core.read(af(output, tid, arm) / 'arm_status.json', {}).get('state') == 'sampled' for arm in ARMS):
            names.extend('FIGURE/' + tid + '_' + item['task'] + '_' + mode + '.png'
                         for item in core.plan_tasks(spec) for mode in ('completo', '20s', 'burst'))
    return names


def figures(output, spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    (output / 'FIGURE').mkdir(exist_ok=True)
    made = []
    diagnostics = []
    for target in spec['targets']:
        tid = target['id']
        real = {arm: load_trace(af(output, tid, arm) / 'target/rate_trace.npz') for arm in ARMS}
        shared = real['v42'] if real['v42'] is not None else real['originale']
        for arm in ARMS:
            diagnostics.append(dict(target_id=tid, arm=arm, source='real', task=None,
                                    **intervals_diagnostic(real[arm])))
        if shared is not None:
            with np.load(output / 'targets' / tid / 'real/occupancy.npz', allow_pickle=False) as z:
                ot, occupancy = z['t'], z['active_channels']
            fig, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
            plot(axes[0], shared, 'REALE | ' + target['label'] + ' | 200.1 secondi completi', '#17669a', (0., target['duration_s']))
            for arm, color, marker in [('originale', '#c45815', 'o'), ('v42', '#258458', 'x')]:
                if real[arm] is not None:
                    axes[0].scatter(real[arm]['burst_times'], real[arm]['burst_heights'], color=color,
                                    marker=marker, s=20, label=LABELS[arm])
            axes[0].legend(fontsize=9)
            axes[1].plot(ot, occupancy, color='#152b3b', lw=.8)
            axes[1].set_xlim(0, target['duration_s'])
            axes[1].set_xlabel('Secondi nella finestra')
            axes[1].set_ylabel('Canali attivi / bin 100 ms')
            axes[1].set_title('Occupazione dei canali: diagnostica dello sfondo, non una nuova definizione di burst')
            name = 'FIGURE/' + tid + '_reale_completo.png'
            fig.savefig(output / name, dpi=150); plt.close(fig); made.append(name)
            with np.load(output / 'targets' / tid / 'real/spikes_window.npz', allow_pickle=False) as z:
                channels = [z[k] for k in sorted(z.files)]
            for view in target['views']:
                lo = view['start_s'] - target['start_s']; hi = lo + view['duration_s']
                fig, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
                plot(axes[0], shared, 'REALE | ' + view['id'] + ' | conteggio manuale precedente: ' + str(view['manual_count']), '#17669a', (lo, hi))
                for arm, color, marker in [('originale', '#c45815', 'o'), ('v42', '#258458', 'x')]:
                    if real[arm] is not None:
                        mask = (real[arm]['burst_times'] >= lo) & (real[arm]['burst_times'] < hi)
                        axes[0].scatter(real[arm]['burst_times'][mask], real[arm]['burst_heights'][mask],
                                        color=color, marker=marker, s=28, label=LABELS[arm])
                axes[0].legend(fontsize=9)
                axes[1].eventplot([x[(x >= lo) & (x < hi)] for x in channels], colors='black', linewidths=.45)
                axes[1].set_xlim(lo, hi); axes[1].set_xlabel('Secondi nella finestra')
                axes[1].set_ylabel('Canale (ordine SPK)')
                axes[1].set_title('Raster reale: ' + str(view['start_s']) + '-' + str(view['start_s']+view['duration_s']) + ' s della registrazione')
                name = 'FIGURE/' + tid + '_' + view['id'] + '_raster.png'
                fig.savefig(output / name, dpi=150); plt.close(fig); made.append(name)
        sampled = any(core.read(af(output, tid, arm) / 'arm_status.json', {}).get('state') == 'sampled' for arm in ARMS)
        if not sampled:
            continue
        for item in core.plan_tasks(spec):
            sim = {arm: load_trace(af(output, tid, arm) / 'tasks' / item['task'] / 'native_rate_trace.npz') for arm in ARMS}
            for arm in ARMS:
                diagnostics.append(dict(target_id=tid, arm=arm, source='simulation', task=item['task'],
                                        **intervals_diagnostic(sim[arm])))
            for mode in ('completo', '20s', 'burst'):
                window = (0., target['duration_s']) if mode == 'completo' else (
                    target['views'][0]['start_s'] - target['start_s'],
                    target['views'][0]['start_s'] - target['start_s'] + 20.)
                fig, axes = plt.subplots(3, 1, figsize=(13, 10), constrained_layout=True)
                for axis, trace, label, color in zip(axes, [shared, sim['originale'], sim['v42']],
                    ['REALE | ' + target['label'], 'SIMULATO | ingresso originale', 'SIMULATO | ingresso v4.2'],
                    ['#17669a', '#c45815', '#258458']):
                    plot(axis, trace, label, color, window, burst=mode == 'burst')
                fig.suptitle(tid + ' | ' + item['task'] + ' | ' + mode + '\nStesso posterior e simulatore originali in entrambi i bracci', fontsize=14)
                fig.supxlabel('Scale proprie non calibrate. Primo evento dopo 60 s per lo zoom; nessun timewarp. Rango uguale non implica theta uguale.', fontsize=9)
                name = 'FIGURE/' + tid + '_' + item['task'] + '_' + mode + '.png'
                fig.savefig(output / name, dpi=150); plt.close(fig); made.append(name)
    write_csv(output / 'DIAGNOSTICA_POST20.csv', diagnostics)
    return made


def generate(output, spec):
    output = Path(output)
    rows, measured = collect(output, spec), targets(output, spec)
    write_csv(output / 'RISULTATI.csv', rows)
    write_csv(output / 'TARGET_REALI.csv', measured)
    counts = {}
    for row in rows:
        counts[row['state']] = counts.get(row['state'], 0) + 1
    json_safe.write_json(output / 'summary.json', {'target_measurements': measured, 'rows': rows,
        'counts': counts, 'planned_maximum': len(rows), 'retraining': False,
        'density_selected_not_unbiased': True, 'same_rank_does_not_mean_same_theta': True})
    try:
        images, error = figures(output, spec), None
    except Exception as exc:
        images, error = [], type(exc).__name__ + ': ' + str(exc)
    json_safe.write_json(output / 'figures_status.json', {'images': images, 'error': error})
    state = core.read(output / 'run_status.json', {})
    if state.get('state') == 'complete' and (error or set(images) != set(figure_plan(output, spec)) or not images):
        state.update(state='science_complete_report_incomplete', science_exit_code=0, exit_code=2,
                     report_error=error or 'Figure incomplete rispetto al piano effettivo')
        json_safe.write_json(output / 'run_status.json', state)
    intro = ('Due prove distinte, fissate prima delle nuove simulazioni: Sara Glutamate e i23252 DIV20 baseline. '
             'Burst piu isolati e sfondo ridotto nei tratti scelti; le finestre200s non sono interamente annotate e la stazionarieta non e assunta. '
             'Originale e v4.2 misurano gli stessi spike reali. Posterior5065886, scaler, prior e simulatore restano originali. '
             'Massimo32simulazioni,4circuitix2semix2braccix2bersagli; nessun training.')
    caveat = ('Un ingresso non condizionabile resta tale: nessuna soglia abbassata, feature sostituita o target cambiato. '
              'Tutti gli slot sono riportati. I20rappresentanti ad alta densita non sono campioni imparziali per stimare correlazioni o incertezze. '
              'Le due acquisizioni non vengono aggregate. Le diagnostiche dopo20s sono separate dalle feature ufficiali su200.1s.')
    md = '# Confronto su segnali con burst isolati\n\n' + intro + '\n\n' + caveat + '\n\n'
    md += 'Stato: ' + state.get('state', 'unknown') + '\n\nEsiti: ' + json_safe.dumps(counts)
    if state.get('reason'): md += '\nErrore: ' + str(state['reason'])
    (output / 'RAPPORTO.md').write_text(md, encoding='utf-8', newline='\n')
    body = '<h1>Segnali piu semplici: originale e ingresso v4.2</h1><p>' + html.escape(intro) + '</p><p>' + html.escape(caveat) + '</p>'
    body += '<p class="status">Stato: ' + html.escape(state.get('state', 'unknown')) + '</p>'
    body += '<p><a href="TARGET_REALI.csv">Due misure di ogni bersaglio reale</a> | <a href="RISULTATI.csv">Tutti32slot pianificati</a> | <a href="DIAGNOSTICA_POST20.csv">Diagnostica dopo20s</a></p>'
    for target in spec['targets']:
        tid = target['id']
        body += '<h2>' + html.escape(target['label']) + '</h2><p>Finestra: ' + str(target['start_s']) + '-' + str(target['start_s']+target['duration_s']) + ' s</p>'
        columns = ['arm', 'arm_state', 'measurement_state', 'events', 'frequency_per_min'] + list(fc.FEATURES_4)
        body += '<div class="scroll"><table><tr>' + ''.join('<th>' + html.escape(c) + '</th>' for c in columns) + '</tr>'
        for r in measured:
            if r['target_id'] == tid:
                body += '<tr>' + ''.join('<td>' + html.escape(str(r[c])) + '</td>' for c in columns) + '</tr>'
                if r.get('reason'): body += '<tr><td colspan="9">' + html.escape(str(r['reason'])) + '</td></tr>'
        body += '</table></div>'
        for name in ['FIGURE/' + tid + '_reale_completo.png'] + ['FIGURE/' + tid + '_' + v['id'] + '_raster.png' for v in target['views']]:
            if name in images: body += '<a href="' + name + '"><img alt="Dati reali e finestre gia annotate" src="' + name + '"></a>'
        for item in core.plan_tasks(spec):
            paths = ['FIGURE/' + tid + '_' + item['task'] + '_' + mode + '.png' for mode in ('completo', '20s', 'burst')]
            if not any(p in images for p in paths): continue
            states = [r['arm'] + ': ' + r['state'] for r in rows if r['target_id'] == tid and r['task'] == item['task']]
            body += '<details' + (' open' if item['task']=='circuito01_seme1' else '') + '><summary>' + html.escape(item['task'] + ' | ' + '; '.join(states)) + '</summary>'
            for p in paths:
                if p in images: body += '<a href="' + p + '"><img loading="lazy" alt="Reale sopra, originale al centro, ingresso v4.2 sotto" src="' + p + '"></a>'
            body += '</details>'
    body += '<details><summary>Rapporto e motivi di errore</summary><pre>' + html.escape(md) + '</pre></details>'
    page = '<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Confronto burst isolati</title><style>body{font:17px/1.5 system-ui,sans-serif;max-width:1200px;margin:30px auto;padding:0 18px;color:#152b3b}img{width:100%;height:auto}table{border-collapse:collapse;font-size:14px}td,th{padding:8px;border:1px solid #ddd}.scroll{overflow-x:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;background:#edf3f8;padding:15px;font-weight:bold}.status{background:#edf3f8;padding:15px}a{color:#17669a}</style>' + body + '</html>'
    (output / 'APRI_QUI.html').write_text(page, encoding='utf-8', newline='\n')
    return rows


def archive(output, spec):
    output = Path(output).resolve()
    target = output / spec['archive_name']
    tmp = output / (target.name + '.tmp')
    with tarfile.open(tmp, 'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            relative = path.relative_to(output)
            if not path.is_file() or path.is_symlink() or path in (target, tmp): continue
            if path.name == 'execution.lock' or path.name.endswith('.tmp'): continue
            if any(part in relative.parts for part in ('cython_cache', 'matplotlib_cache', '__pycache__')): continue
            if path.suffix in ('.pickle', '.pyc'): continue
            tar.add(path, arcname=str(Path(spec['name']) / relative), recursive=False)
    tmp.replace(target)
    return target
