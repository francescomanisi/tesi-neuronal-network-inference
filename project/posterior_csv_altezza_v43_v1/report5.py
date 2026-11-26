"""Report dell'ablazione: censimento completo, gallerie migliori10 (layout Demo 2), confronto fra bracci.

Classifica D5 identica nei due bracci; D4 temporale separata. Si riporta anche
il rapporto altezza simulata / reale.
"""
import csv
import html
from pathlib import Path
import tarfile
import traceback

import numpy as np

import contratto5 as c5
import json_safe
import native_core as core
import top10_figures as plots

CSS = ('body{font:17px Arial,sans-serif;max-width:1600px;margin:28px auto;padding:0 20px;color:#17212c}'
       'img{width:100%;height:auto;border:1px solid #cbd0d5}table{border-collapse:collapse;font-size:15px;margin:10px 0}'
       'th,td{padding:6px;border:1px solid #bdc7cf;text-align:right}th:first-child,td:first-child{text-align:left}'
       '.notice{background:#fff2d3;padding:14px;line-height:1.5}.ok{background:#e9f2f7;padding:14px}.bad{background:#fde8e8;padding:14px}'
       'a{color:#075993}article{margin-top:40px}summary{cursor:pointer;padding:10px;background:#edf2f5}'
       'nav{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ccc;z-index:3}'
       '.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}')
LABEL = c5.LABEL
MIXED_NOTICE = ('Esperimento esplorativo: training sulle statistiche originali del CSV; '
                'ingresso sperimentale e confronto primario misurati con v4.3. '
                'La compatibilita fra i due estrattori non e dimostrata dal numero di esempi '
                'o dal superamento del controllo di supporto numerico.')


def page(title, body):
    return ('<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + html.escape(title) + '</title><style>' + CSS + '</style><body>' + body + '</body></html>')


def num(x):
    return '-' if x is None else ('%.4g' % x if isinstance(x, (float, int)) else html.escape(str(x)))


def all_features(path):
    try:
        with open(path, encoding='utf-8') as fh:
            row = next(csv.DictReader(fh))
        return {k: float(v) for k, v in row.items() if v not in ('', None)}
    except (OSError, StopIteration, ValueError):
        return {}


def distance(sim, real, names):
    try:
        a = np.asarray([sim[n] for n in names], float); b = np.asarray([real[n] for n in names], float)
    except KeyError:
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all() and (b > 0).all()):
        return None
    return float(np.abs(np.log10(a) - np.log10(b)).sum())


def arm_folder(output, tid, arm):
    return Path(output) / 'targets' / tid / 'arms' / arm


def collect(output, target, arm):
    import driver_compare
    folder = arm_folder(output, target['id'], arm)
    real = all_features(folder / 'target/author_all_features.csv')
    rows = []
    plan = core.read(folder / 'plan.json')
    if plan is None:
        cfg = core.read(Path(output)/'code/JOB_ALTEZZA.json', {})
        plan = [{'task':'circuito%02d_seme1'%(i+1),'sample_row':i,'random_seed':None,'batch_seed':None}
                for i in range(cfg.get('sampling',{}).get('keep',20))]
    for item in plan:
        tf = folder / 'tasks' / item['task']
        status = core.read(tf / 'status.json', {})
        ident = core.read(tf / 'identity_report.json', {})
        artifact_ok = False
        if ident.get('ok') is True:
            try:
                artifact_ok = driver_compare.complete_task(tf, verify_raw=False)
            except (OSError, ValueError, RuntimeError):
                artifact_ok = False
        ok = status.get('state') == 'analyzed' and ident.get('ok') is True and artifact_ok
        sim = all_features(tf / 'author_all_features.csv') if ok else {}
        state = status.get('state', 'not_run')
        if state in core.DEFINITIVE and not artifact_ok:
            state = 'incomplete_artifacts'
        row = {'target': target['id'], 'arm': arm, 'candidate': item['sample_row'] + 1, 'task': item['task'],
               'fit_rank': None, 'state': state, 'identity_ok': ident.get('ok'),
               'random_seed': item['random_seed'], 'batch_seed': item['batch_seed'],
               'D4': distance(sim, real, c5.FEATURES_4) if ok else None,
               'D5': distance(sim, real, c5.FEATURES_5) if ok else None}
        for n in c5.FEATURES_5:
            row['sim_' + n] = sim.get(n); row['real_' + n] = real.get(n)
        h, r = sim.get(c5.HEIGHT), real.get(c5.HEIGHT)
        row['height_ratio_sim_over_real'] = (h / r) if (ok and positive(h) and positive(r)) else None
        rows.append(row)
    d4_valid = sorted([r for r in rows if r['D4'] is not None], key=lambda r: (r['D4'], r['candidate']))
    d5_valid = sorted([r for r in rows if r['D5'] is not None], key=lambda r:(r['D5'],r['candidate']))
    valid = d5_valid
    for i, r in enumerate(d4_valid, 1):
        r['fit_rank_D4'] = i
    for r in rows:
        r['fit_rank_D5'] = next((i for i,v in enumerate(d5_valid,1) if v is r), None)
    for i, r in enumerate(valid, 1):
        r['fit_rank'] = i
    return rows, valid, real


def write_csv(path, rows):
    if rows:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as fh:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            w = csv.DictWriter(fh, fieldnames=columns); w.writeheader(); w.writerows(rows)


def comparison_series(data, arms, name):
    """Plan empty/populated axes without creating values for missing measurements."""
    refs = [data[a][2].get(name) for a in arms if positive(data[a][2].get(name))]
    if refs and not np.allclose(refs, refs[0], rtol=1e-8, atol=1e-10):
        raise ValueError('Misura reale diversa fra i due bracci')
    values = {a:[r['sim_'+name] for r in data[a][0] if eligible_value(r, name)] for a in arms}
    return {'values': values, 'real': refs[0] if refs else None,
            'use_log': bool(refs or any(values.values()))}


def comparison_figure(output, target, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = c5.FEATURES_5
    titles = ['IBI medio (s)', 'CV degli IBI', 'larghezza (s)', 'offset (s)', 'Altezza media dei picchi']
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.5), squeeze=False)
    for row_index, (method, arms) in enumerate((('v4.3', ('csv4_v42', 'csv5_v42')),)):
        for ax, n, title in zip(axs[row_index], names, titles):
            series = comparison_series(data, arms, n)
            for k, (arm, color) in enumerate(zip(arms, ('#2b6cb0', '#c0392b'))):
                rows, valid, real = data[arm]
                vals = series['values'][arm]
                x = np.full(len(vals), k) + np.random.default_rng(k).uniform(-.18, .18, len(vals))
                ax.scatter(x, vals, s=25, color=color, alpha=.75, label='n=%d'%len(vals))
                if valid and eligible_value(valid[0], n):
                    ax.scatter([k+.25], [valid[0]['sim_'+n]], marker='*', s=145, color=color, edgecolor='k')
            if series['real'] is not None:
                ax.axhline(series['real'], color='black', lw=1.7)
            if series['use_log']:
                ax.set_yscale('log')
            else:
                ax.set_ylim(0., 1.)
                ax.text(.5, .5, 'Non ancora misurato', ha='center', transform=ax.transAxes)
                ax.set_yticks([])
            ax.set_xticks([0, 1]); ax.set_xticklabels(['4 statistiche', '4 + altezza'])
            ax.set_title(method + ' | ' + title, fontsize=10); ax.legend(fontsize=8)
    fig.suptitle(target['label'] + ': punti = candidati validi, stella = migliore D5; linea nera = misura v4.3 reale')
    fig.tight_layout(rect=(0, 0, 1, .95))
    path = Path(output) / ('CONFRONTO_' + target['id'] + '.png')
    fig.savefig(path, dpi=140); plt.close(fig)
    return path.name


def positive(value):
    return value is not None and np.isfinite(value) and value > 0


def eligible_value(row, name):
    return row['state'] == 'analyzed' and row.get('identity_ok') is True and positive(row.get('sim_'+name))


def support_notice(state):
    if state == 'supported':
        return 'ok', 'Supporto empirico compatibile: non prova calibrazione o correttezza biologica.'
    if state == 'not_supported':
        return 'bad', 'FUORI SUPPORTO: solo diagnostica esplorativa, non inferenza validata.'
    return 'bad', 'SUPPORTO NON VALUTABILE o campionamento assente: nessuna conclusione sul fit.'


def cross_reference(output, spec, cfg):
    """Tutte le simulazioni contro il medesimo reale, in ciascun sistema di misura."""
    rows = []
    for target in spec['targets']:
        tid = target['id']
        for arm in cfg['arms']:
            folder = arm_folder(output, tid, arm)
            collected, _, _ = collect(output, target, arm)
            for row in collected:
                tf = folder / 'tasks' / row['task']
                ident = core.read(tf / 'identity_report.json', {}).get('ok') is True
                for method in ('originale', 'v43'):
                    result = core.read(tf / 'measurements' / method / 'measurement.json', {})
                    real = core.read(Path(output) / 'targets' / tid / 'measured' / method / 'measurement.json', {}).get('features', {})
                    sim = result.get('features') or {}
                    valid = (ident and row['state'] in core.DEFINITIVE and result.get('valid5') is True)
                    rows.append({'target': tid, 'arm': arm, 'candidate': row['candidate'],
                                 'reference_extractor': method, 'identity_ok': ident,
                                 'measurement_state': result.get('state', 'not_measured'),
                                 'D4_common': distance(sim, real, c5.FEATURES_4) if valid else None,
                                 'D5_common': distance(sim, real, c5.FEATURES_5) if valid else None,
                                 'height_ratio': sim[c5.HEIGHT] / real[c5.HEIGHT] if
                                 valid and positive(sim.get(c5.HEIGHT)) and positive(real.get(c5.HEIGHT)) else None})
    write_csv(Path(output) / 'RIFERIMENTI_COMUNI.csv', rows)


def render(gallery, folder, target, arm, row, cfg, real_path, real_spike_path):
    real = plots.load_npz(real_path)
    real_spikes = list(plots.load_npz(real_spike_path).values())
    tf = folder / 'tasks' / row['task']
    sim = plots.load_npz(tf / 'native_rate_trace.npz')
    sim_spikes = list(plots.load_npz(tf / 'spikes_native.npz').values())
    meta = {'label': target['label'], 'arm': arm, 'rank': row['fit_rank'], 'candidate': row['candidate'],
            'score': row['D5'], 'random_seed': row['random_seed'], 'real_start_s': target['start_s'],
            'duration_s': target['duration_s']}
    text = '<article id="r%02d"><h2>Rango %02d - candidato %02d/20</h2>' % (row['fit_rank'], row['fit_rank'], row['candidate'])
    text += '<p>D4 %s | D5 %s | altezza simulata / reale %s</p><table><tr><th>Statistica</th><th>Reale</th><th>Simulato</th></tr>' % (
        num(row['D4']), num(row['D5']), num(row['height_ratio_sim_over_real']))
    for n in c5.FEATURES_5:
        text += '<tr><td>' + n + '</td><td>' + num(row['real_' + n]) + '</td><td>' + num(row['sim_' + n]) + '</td></tr>'
    text += '</table>'
    for mode, shared, label in (('intera', True, '200.1 s - stessa scala del rate'), ('burst', True, 'Primo evento completo dopo 60 s'),
                                ('intera', False, '200.1 s - scale proprie'), ('dettaglio', True, 'Zoom fisso 60-80 s')):
        panels = plots.build_panels(real, sim, real_spikes, sim_spikes, mode, target['duration_s'], shared, cfg['raster_max_rows'])
        base = 'rango_%02d_candidato_%02d_%s_%s' % (row['fit_rank'], row['candidate'], mode, 'comune' if shared else 'propria')
        plots.png(gallery / (base + '.png'), panels, meta, mode, shared)
        opened = mode == 'intera' and shared or mode == 'burst'
        text += ('<p>' + label + '</p>' if opened else '<details><summary>' + label + '</summary>')
        text += '<a href="' + base + '.png"><img loading="lazy" src="' + base + '.png"></a>'
        text += '' if opened else '</details>'
    return text + '</article>'


def generate(output, spec, cfg):
    output = Path(output); census, cards, errors = [], [], []
    stage = core.read(output / 'staged/stage_report.json', {})
    if stage:
        write_csv(output / 'CENSIMENTO_TRAINING.csv', [
            {'metric':name,'rows':count,'note':'motivi di esclusione possono sovrapporsi'}
            for name,count in stage['counts'].items()])
    else:
        write_csv(output / 'CENSIMENTO_TRAINING.csv', [{'state':'not_started_or_preflight_failed',
                  'note':'Nessuna misura del training conclusa: leggere run_status.json e i log'}])
    for target in spec['targets']:
        data = {}
        for arm in cfg['arms']:
            rows, valid, real = collect(output, target, arm)
            data[arm] = (rows, valid, real); census.extend(rows)
        write_csv(output / 'TUTTI_ESITI.csv', census)
        try:
            fig = comparison_figure(output, target, data)
        except Exception:
            fig = None; errors.append({'target': target['id'], 'figure': 'confronto', 'error': traceback.format_exc()})
        for arm in cfg['arms']:
            rows, valid, real = data[arm]
            folder = arm_folder(output, target['id'], arm)
            gallery = folder / 'GALLERIA_TOP10'; gallery.mkdir(parents=True, exist_ok=True)
            write_csv(gallery / 'TUTTI_20_CANDIDATI.csv', rows)
            samp = core.read(folder / 'sampling/sampling_report.json', {})
            sup = (samp.get('support') or {}).get('state')
            pct = samp.get('train_percentile', {})
            heading = target['label'] + ' | ' + LABEL[arm]
            notice, support_text = support_notice(sup)
            text = '<nav><a href="../../../../../APRI_QUI.html">Indice</a> | ' + ' '.join('<a href="#r%02d">%02d</a>' % (r['fit_rank'], r['fit_rank']) for r in valid[:10]) + '</nav>'
            text += '<h1>' + html.escape(heading) + '</h1><p class="notice">' + MIXED_NOTICE + '</p><p class="' + notice + '">Supporto del bersaglio nel training: <b>' + html.escape(str(sup)) + '</b>' + (
                ' - ' + support_text) + '<br>Percentile del dato reale nel training: ' + ', '.join(
                '%s P%.0f' % (k, v) for k, v in pct.items()) + '</p>'
            terminal = sum(r['state'] in core.DEFINITIVE for r in rows)
            text += '<p>%d/%d esiti conclusi; %d con D5 valido; mostrati %d. Classifica per D5 in entrambi i bracci; D4 temporale riportata separatamente.</p>' % (
                terminal, len(rows), len(valid), min(10, len(valid)))
            text += '<p><a href="TUTTI_20_CANDIDATI.csv">Tutti i 20 candidati</a> | <a href="../sampling/samples_physical.csv">28 parametri</a></p>'
            for row in valid[:10]:
                try:
                    text += render(gallery, folder, target, arm, row, cfg, folder / 'target/rate_trace.npz',
                                   output / 'targets' / target['id'] / 'real/spikes_window.npz')
                except Exception:
                    errors.append({'target': target['id'], 'arm': arm, 'candidate': row['candidate'], 'error': traceback.format_exc()})
                    text += '<p class="bad">Figure non disponibili per il candidato %02d.</p>' % row['candidate']
            text += '<h2>Tutti gli esiti</h2><table><tr><th>Candidato</th><th>Rango D5</th><th>Stato</th><th>D4</th><th>D5</th><th>Rango D4</th><th>altezza sim/reale</th></tr>'
            for r in rows:
                text += '<tr>' + ''.join('<td>' + num(v) + '</td>' for v in (r['candidate'], r['fit_rank'], r['state'], r['D4'], r['D5'], r.get('fit_rank_D4'), r['height_ratio_sim_over_real'])) + '</tr>'
            (gallery / 'APRI_QUI.html').write_text(page(heading, text + '</table>'), encoding='utf-8')
            best = valid[0] if valid else None
            cards.append('<div class="%s"><h3>%s</h3><p>Supporto: %s. %d validi su %d.%s</p><a href="%s">Apri migliori10</a></div>' % (
                notice, html.escape(heading), html.escape(str(sup)), len(valid), len(rows),
                (' Migliore: D5 %s, altezza sim/reale %s.' % (num(best['D5']), num(best['height_ratio_sim_over_real']))) if best else '',
                gallery.relative_to(output).as_posix() + '/APRI_QUI.html'))
        if fig:
            cards.append('<div style="grid-column:1/-1"><h3>Posterior sul CSV originale, ingresso v4.3 - ' + html.escape(target['label']) +
                         '</h3><img src="' + fig + '"></div>')
    cross_reference(output, spec, cfg)
    import transient_diagnostics
    transient_diagnostics.collect(output, spec, cfg)
    import confronto45
    try:
        thesis = confronto45.generate(output, spec, cfg)
    except Exception:
        thesis = []
        errors.append({'figure': 'confronto45', 'error': traceback.format_exc()})
    if thesis:
        cards.append('<div style="grid-column:1/-1"><h3>Figure per la tesi: 4 statistiche contro 4 + altezza</h3>'
                     '<p><a href="FIGURE_TESI/INDICE.html">Apri tutte le figure</a></p>' +
                     ''.join('<img src="FIGURE_TESI/' + n + '" style="margin:8px 0">' for n in thesis) + '</div>')
    status = core.read(output / 'run_status.json', {})
    if errors:
        status.update(report_incomplete=True, state='failed_or_partial', exit_code=2)
        json_safe.write_json(output / 'run_status.json', status)
    models = ''.join('<li>%s: %s</li>' % (arm, html.escape(str({k: (core.read(output / 'models' / arm / 'training_report.json', {}) or {}).get('metrics', {}).get(k)
                                                                 for k in ('best_validation_nll', 'test_nll')})))
                     for arm in cfg['arms'])
    recovery = core.read(output / 'TRAINING_RECUPERATO.json')
    recovery_text = ('<p class="ok">Training recuperato dal job ' + html.escape(str(recovery.get('source_job'))) +
                     ': pesi, scaler e split verificati e copiati; nessun nuovo addestramento. '
                     '<a href="TRAINING_RECUPERATO.json">Provenienza</a></p>') if recovery else ''
    body = ('<h1>Posterior allargato con l\'altezza - ablazione 4 contro 5 statistiche, rilevatore v4.3</h1>' + recovery_text +
            '<p class="notice">Stato job: ' + html.escape(str(status.get('state'))) + '. ' + MIXED_NOTICE + '</p><p>'
            'Stessi circuiti e split nei due bracci; medesimo preprocessing del rate. Rate per neurone (simulazioni) e per canale (dati) non sono unita equivalenti: '
            'l\'altezza confronta numeri, non una calibrazione MEA.</p>'
            '<p>CSV completo: righe lette/accettate e controlli: ' + html.escape(str(stage.get('counts'))) +
            '<br>Split: ' + html.escape(str(stage.get('splits'))) + '<br>Quantili altezza (tutte le righe accettate): ' +
            html.escape(str(stage.get('height_quantiles', 'vedere statistiche dei singoli split'))) + '</p><ul>' + models + '</ul>'
            '<p class="notice">Tutto il CSV viene letto senza limite1024; QC sulle4 statistiche temporali piu altezza positiva e metadati. Nessun filtro su misure morfologiche non usate. Un seed per candidato e un fit per braccio. I Top10 sono selezionati dopo PPC: non sono una misura di accuratezza del posterior e non garantiscono la morfologia.</p><p><a href="TUTTI_ESITI.csv">Tutti gli80 esiti previsti</a> | <a href="CENSIMENTO_TRAINING.csv">Censimento training</a> | <a href="RIFERIMENTI_COMUNI.csv">Distanze con entrambi gli estrattori</a> | <a href="TRANSITORIO.csv">CV e altezza: finestra intera e dopo20s (diagnostica)</a></p><div class="cards">' + ''.join(cards) + '</div>')
    (output / 'APRI_QUI.html').write_text(page('Posterior con altezza', body), encoding='utf-8')
    json_safe.write_json(output / 'figure_status.json', {'errors': errors})


def archive(output, cfg):
    output = Path(output)
    dest = output / cfg['archive_name']; tmp = dest.with_suffix('.tmp')
    skip_dirs = {'staging_attempts', 'cython_cache', 'matplotlib_cache', '__pycache__', 'plot_preflight', 'staged'}
    with tarfile.open(tmp, 'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            rel = path.relative_to(output)
            if not path.is_file() or path in (dest, tmp) or path.is_symlink():
                continue
            if any(p in skip_dirs for p in rel.parts) or path.suffix in {'.pickle', '.pyc', '.so', '.o', '.pt'}:
                continue
            if path.name == 'execution.lock':
                continue
            tar.add(path, arcname=cfg['name'] + '/' + rel.as_posix(), recursive=False)
        for name in ('stage_report.json','stage_complete.json'):
            sr = output / 'staged' / name
            if sr.is_file():
                tar.add(sr, arcname=cfg['name'] + '/staged/' + name)
    tmp.replace(dest)
