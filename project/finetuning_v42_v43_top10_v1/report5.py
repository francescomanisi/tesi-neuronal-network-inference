"""Report dell'ablazione: censimento completo, gallerie migliori10 (layout Demo 2), confronto fra bracci.

Classifica dentro ogni braccio: D4 (regola Demo 2, quattro statistiche temporali). Per entrambi i bracci
si riportano anche D5 (D4 + termine dell'altezza) e il rapporto altezza simulata / reale.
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
import transient_diagnostics as transient

CSS = ('body{font:17px Arial,sans-serif;max-width:1600px;margin:28px auto;padding:0 20px;color:#17212c}'
       'img{width:100%;height:auto;border:1px solid #cbd0d5}table{border-collapse:collapse;font-size:15px;margin:10px 0}'
       'th,td{padding:6px;border:1px solid #bdc7cf;text-align:right}th:first-child,td:first-child{text-align:left}'
       '.notice{background:#fff2d3;padding:14px;line-height:1.5}.ok{background:#e9f2f7;padding:14px}.bad{background:#fde8e8;padding:14px}'
       'a{color:#075993}article{margin-top:40px}summary{cursor:pointer;padding:10px;background:#edf2f5}'
       'nav{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ccc;z-index:3}'
       '.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}')
LABEL = c5.LABEL
VIEWS = (('intera', True, '200.1 s - stessa scala del rate'),
         ('burst', True, 'Primo evento completo dopo 60 s'),
         ('intera', False, '200.1 s - scale proprie'),
         ('dettaglio', True, 'Zoom fisso 60-80 s'))


def figure_name(row, mode, shared):
    return 'rango_%02d_candidato_%02d_%s_%s.png' % (
        row['fit_rank'], row['candidate'], mode, 'comune' if shared else 'propria')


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
        rd = transient.summarize(folder / 'target/rate_trace.npz')
        sd = transient.summarize(tf / 'native_rate_trace.npz') if artifact_ok else {}
        row.update(real_CV_after20=rd.get('CV_after20'), sim_CV_after20=sd.get('CV_after20'),
                   real_n_after20=rd.get('n_after20'), sim_n_after20=sd.get('n_after20'))
        rows.append(row)
    valid = sorted([r for r in rows if r['D4'] is not None], key=lambda r: (r['D4'], r['candidate']))
    d5_valid = sorted([r for r in rows if r['D5'] is not None], key=lambda r:(r['D5'],r['candidate']))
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


def comparison_figure(output, target, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = c5.FEATURES_5
    titles = ['IBI medio (s)', 'CV degli IBI', 'larghezza (s)', 'offset (s)', 'Altezza media dei picchi']
    fig, axs = plt.subplots(2, 5, figsize=(18, 8), squeeze=False)
    if not any(valid for _, valid, _ in data.values()):
        plt.close(fig)
        return None
    for row_index, method in enumerate(c5.STAGE_METHODS):
        arms = ('official_' + method, 'finetuned_' + method)
        for ax, n, title in zip(axs[row_index], names, titles):
            real = None
            for k, (arm, color) in enumerate(zip(arms, ('#2b6cb0', '#c0392b'))):
                rows, valid, real = data[arm]
                vals = [r['sim_'+n] for r in rows if eligible_value(r, n)]
                x = np.full(len(vals), k) + np.random.default_rng(k).uniform(-.18, .18, len(vals))
                ax.scatter(x, vals, s=25, color=color, alpha=.75, label='n=%d'%len(vals))
                if valid and eligible_value(valid[0], n):
                    ax.scatter([k+.25], [valid[0]['sim_'+n]], marker='*', s=145, color=color, edgecolor='k')
            if real and positive(real.get(n)):
                ax.axhline(real[n], color='black', lw=1.7)
            ax.set_yscale('log'); ax.set_xticks(range(len(arms))); ax.set_xticklabels(
                ['pesi ufficiali','fine tuning'])
            ax.set_title(method + ' | ' + title, fontsize=10); ax.legend(fontsize=8)
    fig.suptitle(target['label'] + ': punti = candidati validi, stella = migliore D4; linea nera = misura del relativo estrattore')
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
        return 'ok', 'Compatibile con il pool pilota comune: non prova calibrazione o copertura dell intero pretraining.'
    if state == 'not_supported':
        return 'bad', 'FUORI DAL POOL PILOTA: uso esplorativo; non dimostra di essere fuori dall intero training ufficiale.'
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
                for method in c5.MEASUREMENT_METHODS:
                    result = core.read(tf / 'measurements' / method / 'measurement.json', {})
                    real = core.read(Path(output) / 'targets' / tid / 'measured' / method / 'measurement.json', {}).get('features', {})
                    sim = result.get('features') or {}
                    valid = (ident and row['state'] in core.DEFINITIVE and result.get('valid5') is True)
                    rd = transient.summarize(Path(output) / 'targets' / tid / 'measured' / method / 'rate_trace.npz')
                    sd = transient.summarize(tf / 'measurements' / method / 'rate_trace.npz') if valid else {}
                    rows.append({'target': tid, 'arm': arm, 'candidate': row['candidate'],
                                 'reference_extractor': method, 'identity_ok': ident,
                                 'measurement_state': result.get('state', 'not_measured'),
                                 'D4_common': distance(sim, real, c5.FEATURES_4) if valid else None,
                                 'D5_common': distance(sim, real, c5.FEATURES_5) if valid else None,
                                 'real_CV_full':real.get('burst_interval_cv'),
                                 'sim_CV_full':sim.get('burst_interval_cv') if valid else None,
                                 'real_CV_after20':rd.get('CV_after20'), 'sim_CV_after20':sd.get('CV_after20'),
                                 'real_IBI_after20':rd.get('IBI_after20'), 'sim_IBI_after20':sd.get('IBI_after20'),
                                 'real_n_after20':rd.get('n_after20'),'sim_n_after20':sd.get('n_after20'),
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
            'score': row['D4'], 'random_seed': row['random_seed'], 'real_start_s': target['start_s'],
            'duration_s': target['duration_s']}
    text = '<article id="r%02d"><h2>Rango %02d - candidato %02d/20</h2>' % (row['fit_rank'], row['fit_rank'], row['candidate'])
    text += '<p>D4 %s | D5 %s | altezza simulata / reale %s</p><table><tr><th>Statistica</th><th>Reale</th><th>Simulato</th></tr>' % (
        num(row['D4']), num(row['D5']), num(row['height_ratio_sim_over_real']))
    for n in c5.FEATURES_5:
        text += '<tr><td>' + n + '</td><td>' + num(row['real_' + n]) + '</td><td>' + num(row['sim_' + n]) + '</td></tr>'
    text += '</table>'
    text += '<p class="notice">Diagnostica dopo20s (non usata nel ranking): CV reale %s, simulato %s; eventi reale %s, simulato %s.</p>' % (
        num(row['real_CV_after20']), num(row['sim_CV_after20']), num(row['real_n_after20']), num(row['sim_n_after20']))
    for mode, shared, label in VIEWS:
        panels = plots.build_panels(real, sim, real_spikes, sim_spikes, mode, target['duration_s'], shared, cfg['raster_max_rows'])
        base = figure_name(row, mode, shared)[:-4]
        plots.png(gallery / (base + '.png'), panels, meta, mode, shared)
        if not (gallery / (base + '.png')).is_file() or (gallery / (base + '.png')).stat().st_size < 1000:
            raise ValueError('Expected scientific PNG not created: ' + base)
        opened = mode == 'intera' and shared or mode == 'burst'
        text += ('<p>' + label + '</p>' if opened else '<details><summary>' + label + '</summary>')
        text += '<a href="' + base + '.png"><img loading="lazy" src="' + base + '.png"></a>'
        text += '' if opened else '</details>'
    return text + '</article>'


def paired_pages(output, spec, cfg):
    """Two-column, numbered comparisons; matching rank is not matching parameters."""
    links = '<h2>Confronti affiancati, ranghi 01-10</h2><ul>'
    for target in spec['targets']:
        tid = target['id']
        for group, arms in [('controlli', ('official_v42','official_v43')),
                            ('fine_tuning', ('finetuned_v42','finetuned_v43'))]:
            data = {arm:collect(output, target, arm)[1][:10] for arm in arms}
            body = '<a href="APRI_QUI.html">Indice</a><h1>' + html.escape(target['label']) + ' | ' + group + '</h1>'
            body += '<p>Ogni riga confronta lo stesso RANGO nei due bracci, non necessariamente lo stesso circuito. '
            body += 'D4 usa il rispettivo estrattore. Aprire le immagini per la risoluzione completa.</p>'
            body += '<nav>' + ' '.join('<a href="#r%02d">%02d</a>'%(i,i) for i in range(1,11)) + '</nav>'
            for rank in range(1,11):
                body += '<article id="r%02d"><h2>Rango %02d</h2><div class="cards">'%(rank,rank)
                for arm in arms:
                    body += '<div><h3>' + html.escape(c5.LABEL[arm]) + '</h3>'
                    if len(data[arm]) < rank:
                        body += '<p>Nessun candidato valido a questo rango.</p></div>'
                        continue
                    row = data[arm][rank-1]
                    gallery = arm_folder(output, tid, arm) / 'GALLERIA_TOP10'
                    name = 'rango_%02d_candidato_%02d_intera_propria.png'%(rank,row['candidate'])
                    path = gallery/name
                    href = gallery.relative_to(output).as_posix() + '/APRI_QUI.html#r%02d'%rank
                    body += '<p>Candidato %02d; D4 %s; CV intero %s; CV dopo20s %s.</p>'%(
                        row['candidate'],num(row['D4']),num(row['sim_burst_interval_cv']),num(row['sim_CV_after20']))
                    if path.is_file():
                        url = path.relative_to(output).as_posix()
                        body += '<a href="'+url+'"><img loading="lazy" src="'+url+'"></a>'
                    else:
                        body += '<p class="bad">Figura non prodotta: consultare figure_status.json.</p>'
                    body += '<p><a href="'+href+'">Tutte le viste e le statistiche</a></p></div>'
                body += '</div></article>'
            name = 'AFFIANCATO_' + tid + '_' + group + '.html'
            (Path(output)/name).write_text(page(target['label']+' | '+group,body),encoding='utf-8')
            links += '<li><a href="'+name+'">'+html.escape(target['label'])+' | '+group+'</a></li>'
    return links + '</ul>'


def generate(output, spec, cfg):
    output = Path(output); census, cards, errors = [], [], []
    expected_png_count = 0
    current_gallery_files = set()
    if not (output / 'CENSIMENTO_TRAINING.csv').is_file():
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
            expected_png_count += min(10, len(valid)) * 4
            folder = arm_folder(output, target['id'], arm)
            gallery = folder / 'GALLERIA_TOP10'; gallery.mkdir(parents=True, exist_ok=True)
            current_gallery_files.update((gallery/figure_name(row,mode,shared)).relative_to(output).as_posix()
                for row in valid[:10] for mode,shared,_ in VIEWS)
            write_csv(gallery / 'TUTTI_20_CANDIDATI.csv', rows)
            sample_path = folder / 'sampling/samples_physical.csv'
            if sample_path.is_file():
                with sample_path.open(encoding='utf-8') as handle:
                    samples = list(csv.DictReader(handle))
                selected = []
                for row in valid[:10]:
                    sample = samples[row['candidate']-1]
                    selected.append({'fit_rank':row['fit_rank'], 'candidate':row['candidate'],
                                     'D4':row['D4'], **sample})
                write_csv(gallery/'TOP10_PARAMETRI.csv',selected)
            samp = core.read(folder / 'sampling/sampling_report.json', {})
            sup = (samp.get('support') or {}).get('state')
            pct = samp.get('train_percentile', {})
            heading = target['label'] + ' | ' + LABEL[arm]
            notice, support_text = support_notice(sup)
            text = '<nav><a href="../../../../../APRI_QUI.html">Indice</a> | ' + ' '.join('<a href="#r%02d">%02d</a>' % (r['fit_rank'], r['fit_rank']) for r in valid[:10]) + '</nav>'
            text += '<h1>' + html.escape(heading) + '</h1><p class="' + notice + '">Supporto del bersaglio nel training: <b>' + html.escape(str(sup)) + '</b>' + (
                ' - ' + support_text) + '<br>Percentile del dato reale nel training: ' + ', '.join(
                '%s P%.0f' % (k, v) for k, v in pct.items()) + '</p>'
            terminal = sum(r['state'] in core.DEFINITIVE for r in rows)
            text += '<p>%d/%d esiti conclusi; %d con D4 valido; mostrati %d. Classifica per D4 (regola Demo 2), un seme per candidato.</p>' % (
                terminal, len(rows), len(valid), min(10, len(valid)))
            text += '<p><a href="TUTTI_20_CANDIDATI.csv">Tutti i 20 candidati</a> | <a href="../sampling/samples_physical.csv">28 parametri</a></p>'
            if (gallery/'TOP10_PARAMETRI.csv').is_file():
                text += '<p><a href="TOP10_PARAMETRI.csv">Parametri delle Top10 ordinati per rango</a></p>'
            model = core.read(output / 'models' / arm / 'training_report.json', {})
            text += '<p>Inizializzazione: %s. Epoche: %s. Miglioramento sulla validation rispetto al modello iniziale: %s. Pesi cambiati: %s.</p>' % (
                html.escape(str(model.get('initialization'))), num(model.get('training',{}).get('epochs_completed')),
                html.escape(str(model.get('metrics',{}).get('validation_improved_over_initial'))), html.escape(str(model.get('weights_changed'))))
            for row in valid[:10]:
                try:
                    text += render(gallery, folder, target, arm, row, cfg, folder / 'target/rate_trace.npz',
                                   output / 'targets' / target['id'] / 'real/spikes_window.npz')
                except Exception:
                    errors.append({'target': target['id'], 'arm': arm, 'candidate': row['candidate'], 'error': traceback.format_exc()})
                    text += '<p class="bad">Figure non disponibili per il candidato %02d.</p>' % row['candidate']
            text += '<h2>Tutti gli esiti</h2><table><tr><th>Candidato</th><th>Rango</th><th>Stato</th><th>D4</th><th>D5</th><th>Rango D5</th><th>altezza sim/reale</th></tr>'
            for r in rows:
                text += '<tr>' + ''.join('<td>' + num(v) + '</td>' for v in (r['candidate'], r['fit_rank'], r['state'], r['D4'], r['D5'], r['fit_rank_D5'], r['height_ratio_sim_over_real'])) + '</tr>'
            (gallery / 'APRI_QUI.html').write_text(page(heading, text + '</table>'), encoding='utf-8')
            best = valid[0] if valid else None
            cards.append('<div class="%s"><h3>%s</h3><p>Supporto: %s. %d validi su %d.%s</p><a href="%s">Apri migliori10</a></div>' % (
                notice, html.escape(heading), html.escape(str(sup)), len(valid), len(rows),
                (' Migliore: D4 %s, altezza sim/reale %s.' % (num(best['D4']), num(best['height_ratio_sim_over_real']))) if best else '',
                gallery.relative_to(output).as_posix() + '/APRI_QUI.html'))
        if fig:
            cards.append('<div style="grid-column:1/-1"><h3>Confronto pesi ufficiali / fine tuning, v4.2 / v4.3 - ' + html.escape(target['label']) +
                         '</h3><img src="' + fig + '"></div>')
    cross_reference(output, spec, cfg)
    status = core.read(output / 'run_status.json', {})
    if errors:
        status.update(report_incomplete=True, state='failed_or_partial', exit_code=2)
        json_safe.write_json(output / 'run_status.json', status)
    models = ''.join('<li>%s: %s</li>' % (arm, html.escape(str({k: (core.read(output / 'models' / arm / 'training_report.json', {}) or {}).get('metrics', {}).get(k)
                                                                 for k in ('initial_validation_nll','best_validation_nll', 'test_nll','validation_improved_over_initial')})))
                     for arm in cfg['arms'])
    stage = core.read(output / 'staged/stage_report.json', {})
    body = ('<h1>Top10: v4.2 / v4.3 completa, prima e dopo fine tuning</h1>'
            '<p class="notice">NLL confrontabile prima/dopo adattamento nello stesso estrattore; non ordina direttamente v4.2 e v4.3. '
            'I D4 interni usano il rispettivo reale: per confronti su uno stesso riferimento vedere RIFERIMENTI_COMUNI.csv.</p>'
            '<p class="notice">Stato job: ' + html.escape(str(status.get('state'))) + '. Quattro bracci: due controlli con pesi ufficiali e due posterior adattati. Tutti con quattro ingressi. '
            'Le due reti adattate usano gli stessi circuiti, split, scaler ufficiale, budget e learning rate. I controlli non sono riaddestrati: i pesi hanno imparato le misure ORIGINALI, e il loro ingresso v4.2/v4.3 e una prova sperimentale. La v4.3 e completa, non solo filtro. Rate per neurone (simulazioni) e per canale (dati) non sono unita equivalenti: '
            'l\'altezza confronta numeri, non una calibrazione MEA.</p>'
            '<p>Coorte comune per i due training: ' + html.escape(str(stage.get('splits'))) +
            '. Altezza e D5 sono diagnostiche, non ingressi.</p><ul>' + models + '</ul>'
            '<p class="notice">Pilota su un massimo di 1024 circuiti gia selezionati da QC originale e poi misurabili con v4.2 e v4.3. Il test e escluso da questi due training, ma puo essere stato visto dal checkpoint ufficiale nel pretraining: NON e una verifica di calibrazione globale indipendente. Un fit per metodo e un seme per candidato. Le Top10 sono selezionate dopo PPC, non misurano l accuratezza del posterior. Il CV dopo20s e una diagnostica predichiarata: non entra nel training o nel ranking.</p><p><a href="TUTTI_ESITI.csv">Tutti i 160 esiti previsti</a> | <a href="CENSIMENTO_TRAINING.csv">Censimento training</a> | <a href="RIFERIMENTI_COMUNI.csv">Le stesse tracce misurate con tre estrattori</a></p><div class="cards">' + ''.join(cards) + '</div>')
    body += paired_pages(output, spec, cfg)
    actual_png_count = sum((output/name).is_file() and (output/name).stat().st_size >= 1000
                           for name in current_gallery_files)
    all_png = {p.relative_to(output).as_posix() for p in output.glob('targets/*/arms/*/GALLERIA_TOP10/*.png')}
    if actual_png_count != expected_png_count:
        errors.append({'figure':'gallery_count', 'expected':expected_png_count, 'actual':actual_png_count})
    if errors:
        status.update(report_incomplete=True, state='failed_or_partial', exit_code=2)
        json_safe.write_json(output / 'run_status.json', status)
        body = '<p class="bad">REPORT INCOMPLETO: leggere figure_status.json e run_status.json.</p>' + body
        body = body.replace('Stato job: complete', 'Stato job: failed_or_partial')
    (output / 'APRI_QUI.html').write_text(page('Fine tuning v4.2/v4.3', body), encoding='utf-8')
    json_safe.write_json(output / 'figure_status.json', {'errors': errors,
        'expected_gallery_png':expected_png_count, 'actual_gallery_png':actual_png_count,
        'current_gallery_files':sorted(current_gallery_files),
        'unreferenced_old_gallery_png':len(all_png-current_gallery_files)})


def archive(output, cfg):
    output = Path(output)
    dest = output / cfg['archive_name']; tmp = dest.with_suffix('.tmp')
    skip_dirs = {'remeasured', 'raw_logs', 'cython_cache', 'matplotlib_cache', '__pycache__', 'plot_preflight', 'staged'}
    current_figures = set(core.read(output/'figure_status.json',{}).get('current_gallery_files',[]))
    with tarfile.open(tmp, 'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            rel = path.relative_to(output)
            if not path.is_file() or path in (dest, tmp) or path.is_symlink():
                continue
            if any(p in skip_dirs for p in rel.parts) or path.suffix in {'.pickle', '.pyc', '.so', '.o', '.pt'}:
                continue
            if path.name == 'execution.lock':
                continue
            if path.parent.name == 'GALLERIA_TOP10' and path.suffix == '.png' and rel.as_posix() not in current_figures:
                continue  # Keep old files on disk, but do not export stale ranks after a resume.
            tar.add(path, arcname=cfg['name'] + '/' + rel.as_posix(), recursive=False)
        raw_plan = output / 'raw_plan.json'
        if raw_plan.is_file():
            for item in core.read(raw_plan):
                result = output/'remeasured'/item['task']/'result.json'
                if result.is_file():
                    tar.add(result,arcname=cfg['name']+'/'+result.relative_to(output).as_posix(),recursive=False)
        sr = output / 'staged/stage_report.json'
        if sr.is_file():
            tar.add(sr, arcname=cfg['name'] + '/staged/stage_report.json')
    tmp.replace(dest)
