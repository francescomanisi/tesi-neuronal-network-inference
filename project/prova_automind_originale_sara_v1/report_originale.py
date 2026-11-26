"""Readable native-rate comparison, retaining every planned outcome."""
import csv
import html
import json
from pathlib import Path
import tarfile
import numpy as np
import feature_contract as fc
import json_safe


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def load_trace(path):
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=float) for k in z.files}


def collect(output, spec):
    output = Path(output)
    previous = read(output / 'reference_v42/summary.json', {})
    old_rows = {r['task']: r for r in previous.get('rows', [])}
    old_protocol = read(output / 'reference_v42/code/PROTOCOLLO.json', {})
    old_detected = old_protocol.get('target', {}).get('reference_anchors')
    target = read(output / 'target/target.json', {})
    blocked = read(output / 'run_status.json', {}).get('state') == 'target_not_conditionable'
    rows = []
    for task in read(output / 'plan.json', []):
        folder = output / 'tasks' / task['task']
        status = read(folder / 'status.json', {})
        native = read(folder / 'native_analysis.json', {})
        ident = read(folder / 'identity_report.json', {})
        old = old_rows.get(task['task'], {})
        row = {k: task[k] for k in ('task', 'sample_row', 'replicate', 'random_seed', 'batch_seed')}
        row.update(state=status.get('state', 'not_started_target_not_conditionable' if blocked else 'not_started'),
                   reason=status.get('reason'), identity_ok=ident.get('ok'),
                   original_target_detected=target.get('detected'),
                   original_target_kernels=target.get('kernels_used_by_author'),
                   original_sim_detected=native.get('detected'),
                   original_sim_kernels=native.get('kernels_used_by_author'),
                   previous_v42_target_detected=old_detected if old else None,
                   previous_native_sim_detected=old.get('native_bursts'),
                   original_target_frequency_per_min=target.get('frequency_per_min'),
                   original_sim_frequency_per_min=native.get('frequency_per_min'),
                   previous_native_sim_frequency_per_min=old.get('native_frequency_per_min'))
        for name in fc.FEATURES_4:
            row['original_target_' + name] = (target.get('features') or {}).get(name)
            row['original_sim_' + name] = (native.get('features') or {}).get(name)
            row['previous_v42_target_' + name] = old.get('target_' + name)
            row['previous_native_sim_' + name] = old.get('native_' + name)
        rows.append(row)
    return rows


def first_anchor(trace):
    if trace is None:
        return None
    return next((float(a) for a in trace['burst_times']
                 if a - 1 >= trace['t'][0] and a + 1.5 <= trace['t'][-1]), None)


def plot_segment(axis, trace, title, color, burst=False, markers=False):
    axis.set_title(title, loc='left', fontsize=13, fontweight='bold', color=color)
    xmin, xmax = (-1., 1.5) if burst else (1., 21.)
    if trace is None:
        axis.text(.5, .5, 'Traccia non disponibile: consultare lo stato del caso',
                  transform=axis.transAxes, ha='center')
    else:
        origin = first_anchor(trace) if burst else 0.
        if origin is None:
            axis.text(.5, .5, 'Nessun evento con finestra completa: nessuna selezione alternativa',
                      transform=axis.transAxes, ha='center')
        else:
            t = trace['t'] - origin
            take = (t >= xmin) & (t <= xmax)
            axis.plot(t[take], trace['rate'][take], color=color, linewidth=.85)
            if markers:
                selected = (trace['burst_times'] >= xmin) & (trace['burst_times'] <= xmax)
                axis.scatter(trace['burst_times'][selected], trace['burst_heights'][selected],
                             color=color, s=27, zorder=3)
            if burst:
                axis.axvline(0, color='#95a3af', ls='--', lw=.7)
    axis.set_xlim(xmin, xmax)
    axis.set_ylabel('Rate (scala propria)', fontsize=10)
    axis.set_xlabel("Tempo dalla propria ancora (s)" if burst else "Tempo dall'inizio della finestra (s)", fontsize=10)
    axis.grid(axis='y', alpha=.18)
    axis.tick_params(labelsize=10)


def figures(output, spec, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    dest = output / 'FIGURE'
    dest.mkdir(exist_ok=True)
    real = load_trace(output / 'target/rate_trace.npz')
    old_real = load_trace(output / 'reference_v42/target/rate_trace.npz')
    made = []
    if real is not None:
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
        plot_segment(axes[0], real, 'REALE: analisi originale AutoMIND e suoi marcatori', '#17669a', markers=True)
        plot_segment(axes[1], old_real, 'STESSO REALE: rate e marcatori della precedente procedura v4.2', '#258458', markers=True)
        fig.suptitle('Confronto della misura sperimentale | soglie originali invariate', fontsize=15)
        path = 'FIGURE/confronto_rilevazione_reale.png'
        fig.savefig(output / path, dpi=160)
        plt.close(fig)
        made.append(path)
    if read(output / 'run_status.json', {}).get('state') == 'target_not_conditionable':
        return made
    for row in rows:
        task = row['task']
        native = load_trace(output / 'tasks' / task / 'native_rate_trace.npz')
        previous = load_trace(output / 'reference_v42/tasks' / task / 'native_rate_trace.npz')
        for burst, suffix in ((False, '20s'), (True, 'burst')):
            fig, axes = plt.subplots(3, 1, figsize=(13, 10), constrained_layout=True)
            for axis, trace, title, color in zip(axes, (real, native, previous), (
                'REALE | Sara-CGP, misura ufficiale',
                'SIMULATO NUOVO | ingresso, posterior e simulatore tutti originali',
                'SIMULATO PRECEDENTE | ingresso v4.2, posterior e simulatore originali'),
                ('#17669a', '#c45815', '#258458')):
                plot_segment(axis, trace, title, color, burst=burst)
            fig.suptitle(task + ' | ' + row['state'] + '\n' +
                ('Primo evento con finestra completa [-1, +1.5] s; tempo invariato' if burst else
                 '20 secondi: non si richiede corrispondenza di fase'), fontsize=14)
            fig.supxlabel('Rate di popolazione, non voltaggi. Scale proprie non calibrate. '
                          'Circuiti confrontati per rango, non per identita dei parametri.', fontsize=9)
            name = 'FIGURE/' + task + '_' + suffix + '.png'
            fig.savefig(output / name, dpi=160)
            plt.close(fig)
            made.append(name)
    return made


def generate(output, spec):
    output = Path(output)
    rows = collect(output, spec)
    state = read(output / 'run_status.json', {})
    target = read(output / 'target/target.json', {})
    rejection = read(output / 'sampling/sampling_outcome.json', {})
    target_reason = {
        'insufficient_bursts': 'Il rilevatore originale ha prodotto meno di due kernel utilizzabili.',
        'insufficient_statistic': 'Almeno una delle quattro statistiche ufficiali e mancante o non finita.',
        'excluded_feature_domain': 'Almeno una statistica e zero o negativa e non e compatibile con il logaritmo salvato.'
    }.get(target.get('state'), '')
    if rejection.get('state') == 'target_not_conditionable':
        target_reason = 'Il vettore non supera la trasformazione salvata nel posterior: ' + str(rejection.get('reason'))
    if rows:
        with (output / 'RISULTATI.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row['state']] = counts.get(row['state'], 0) + 1
    json_safe.write_json(output / 'summary.json', {'counts': counts, 'rows': rows,
        'original_target': target, 'target_measurement': 'original_authors_Demo2',
        'custom_detector_used': False, 'retraining': False,
        'reference_run': '146276', 'pairing': 'density rank, not identical physical theta',
        'samples_high_density_not_unbiased': True})
    try:
        images, error = figures(output, spec, rows), None
    except Exception as exc:
        images, error = [], type(exc).__name__ + ': ' + str(exc)
    json_safe.write_json(output / 'figures_status.json', {'images': images, 'error': error})
    required = 17 if state.get('state') == 'complete' else 1
    if state.get('state') in ('complete', 'target_not_conditionable') and (
            error or len(images) != required or any(not (output / p).is_file() for p in images)):
        state.update(state='science_complete_report_incomplete', science_exit_code=0, exit_code=2,
                     report_error=error or 'Missing expected figures')
        json_safe.write_json(output / 'run_status.json', state)
    intro = ("Stessa registrazione Sara-CGP/UTSA06, finestra 800.4-1000.5 s. "
             "Conversione e analisi Demo2 originali, opzioni MK1 e checkpoint5065886 invariati; "
             "nessun rilevatore v4.x nel nuovo percorso e nessun riaddestramento. "
             "Quattro circuiti selezionati per densita, due semi ciascuno: non sono campioni imparziali del posterior.")
    note = ("La prova precedente146276 usava statistiche sperimentali v4.2. "
            "Il nuovo ingresso usa solo le quattro statistiche restituite dagli autori. "
            "Il confronto delle simulazioni usa sempre rate e misure nativi, senza proxyMEA. "
            "Stessi semi e ranghi di selezione non significano stessi28parametri. "
            "Il confronto riguarda le due procedure di misura complete, non isola il solo conteggio dei burst.")
    md = '# AutoMIND originale su Sara\n\n' + intro + '\n\n' + note + '\n\n'
    md += 'Stato: ' + state.get('state', 'unknown') + '\n\nEsiti: ' + json.dumps(counts) + '\n\n'
    md += 'Target originale: ' + json_safe.dumps(target) + '\n\n'
    if state.get('state') == 'target_not_conditionable':
        md += ('Il rilevatore/procedura originale non ha prodotto un ingresso valido per il posterior salvato. '
               'Nessuna soglia abbassata, sostituzione di feature, simulazione o fallback v4.2. '
               'Vedere target/analysis.json e sampling/sampling_outcome.json se presente.\n\n')
        md += 'Motivo: ' + target_reason + '\n\n'
    if state.get('reason'):
        md += 'Errore tecnico: ' + str(state['reason']) + '\n'
    (output / 'RAPPORTO.md').write_text(md, encoding='utf-8', newline='\n')
    tables = ['<tr><th>Caso</th><th>Stato nuovo</th><th>Eventi nativi nuovi</th><th>Eventi nativi precedenti</th></tr>']
    for r in rows:
        tables.append('<tr>' + ''.join('<td>' + html.escape(str(r[k])) + '</td>' for k in
                                     ('task', 'state', 'original_sim_detected', 'previous_native_sim_detected')) + '</tr>')
    body = '<h1>AutoMIND originale sul segnale di Sara</h1><p>' + html.escape(intro) + '</p><p>' + html.escape(note) + '</p>'
    body += '<p class="status">Stato: ' + html.escape(state.get('state', 'unknown')) + '</p>'
    body += '<p><a href="RISULTATI.csv">Statistiche complete, due ingressi reali e due bracci simulati</a></p><table>' + ''.join(tables) + '</table>'
    if 'FIGURE/confronto_rilevazione_reale.png' in images:
        body += '<h2>Prima: che cosa misura il programma originale sul reale?</h2><img src="FIGURE/confronto_rilevazione_reale.png">'
    if state.get('state') == 'target_not_conditionable':
        body += '<p class="status">Ingresso ufficiale non condizionabile: simulazioni non avviate, nessun fallback. ' + html.escape(target_reason) + '</p>'
    for r in rows:
        paths = ['FIGURE/' + r['task'] + '_' + s + '.png' for s in ('20s', 'burst')]
        if not any(p in images for p in paths):
            continue
        body += '<details' + (' open' if r['task'] == 'circuito01_seme1' else '') + '><summary>' + html.escape(r['task'] + ' | ' + r['state']) + '</summary>'
        for p in paths:
            if p in images:
                body += '<a href="' + p + '"><img loading="lazy" alt="Reale sopra, simulato nuovo al centro, precedente sotto" src="' + p + '"></a>'
        body += '</details>'
    body += '<details><summary>Rapporto e motivi di eventuali interruzioni</summary><pre>' + html.escape(md) + '</pre></details>'
    page = '<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AutoMIND originale su Sara</title><style>body{font:18px/1.5 system-ui,sans-serif;max-width:1150px;margin:30px auto;padding:0 20px;color:#152b3b}img{width:100%;height:auto}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold;padding:16px;background:#edf3f8}.status{background:#edf3f8;padding:15px}a{color:#17669a}</style>' + body + '</html>'
    (output / 'APRI_QUI.html').write_text(page, encoding='utf-8', newline='\n')
    return rows


def archive(output, spec):
    output = Path(output).resolve()
    target = output / spec['archive_name']
    temp = output / (target.name + '.tmp')
    with tarfile.open(temp, 'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            relative = path.relative_to(output)
            if not path.is_file() or path.is_symlink() or path in (target, temp):
                continue
            if path.name == 'execution.lock' or path.name.endswith('.tmp'):
                continue
            if any(x in relative.parts for x in ('cython_cache', 'matplotlib_cache', '__pycache__')):
                continue
            if path.suffix in ('.pickle', '.pyc'):
                continue
            tar.add(path, arcname=str(Path(spec['name']) / relative), recursive=False)
    temp.replace(target)
    return target
