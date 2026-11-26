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

CSS = ('body{font:17px Arial,sans-serif;max-width:1600px;margin:28px auto;padding:0 20px;color:#17212c}'
       'img{width:100%;height:auto;border:1px solid #cbd0d5}table{border-collapse:collapse;font-size:15px;margin:10px 0}'
       'th,td{padding:6px;border:1px solid #bdc7cf;text-align:right}th:first-child,td:first-child{text-align:left}'
       '.notice{background:#fff2d3;padding:14px;line-height:1.5}.ok{background:#e9f2f7;padding:14px}.bad{background:#fde8e8;padding:14px}'
       'a{color:#075993}article{margin-top:40px}summary{cursor:pointer;padding:10px;background:#edf2f5}'
       'nav{position:sticky;top:0;background:white;padding:10px;border-bottom:1px solid #ccc;z-index:3}'
       '.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}')
LABEL = {'nsf4': 'Posterior riaddestrato - 4 statistiche', 'nsf5': 'Posterior riaddestrato - 4 statistiche + altezza'}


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
    folder = arm_folder(output, target['id'], arm)
    real = all_features(folder / 'target/author_all_features.csv')
    rows = []
    for item in core.read(folder / 'plan.json', []):
        tf = folder / 'tasks' / item['task']
        status = core.read(tf / 'status.json', {})
        ident = core.read(tf / 'identity_report.json', {})
        sim = all_features(tf / 'author_all_features.csv') if status.get('state') == 'analyzed' else {}
        ok = status.get('state') == 'analyzed' and ident.get('ok') is True
        row = {'target': target['id'], 'arm': arm, 'candidate': item['sample_row'] + 1, 'task': item['task'],
               'fit_rank': None, 'state': status.get('state', 'not_run'), 'identity_ok': ident.get('ok'),
               'random_seed': item['random_seed'], 'batch_seed': item['batch_seed'],
               'D4': distance(sim, real, c5.FEATURES_4) if ok else None,
               'D5': distance(sim, real, c5.FEATURES_5) if ok else None}
        for n in c5.FEATURES_5:
            row['sim_' + n] = sim.get(n); row['real_' + n] = real.get(n)
        h, r = sim.get(c5.HEIGHT), real.get(c5.HEIGHT)
        row['height_ratio_sim_over_real'] = (h / r) if (ok and h and r) else None
        rows.append(row)
    valid = sorted([r for r in rows if r['D4'] is not None], key=lambda r: (r['D4'], r['candidate']))
    for i, r in enumerate(valid, 1):
        r['fit_rank'] = i
    return rows, valid, real


def write_csv(path, rows):
    if rows:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def comparison_figure(output, target, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = c5.FEATURES_5
    titles = ['IBI medio (s)', 'CV degli IBI', 'larghezza (s)', 'offset (s)', 'ALTEZZA media dei picchi\n(spike/s per unita)']
    fig, axs = plt.subplots(1, 5, figsize=(17, 4.8))
    for ax, n, t in zip(axs, names, titles):
        real = None
        for k, (arm, col) in enumerate((('nsf4', '#2b6cb0'), ('nsf5', '#c0392b'))):
            rows, valid, real = data[arm]
            vals = [r['sim_' + n] for r in rows if r['sim_' + n] and r['state'] == 'analyzed']
            x = np.full(len(vals), k) + np.random.default_rng(k).uniform(-.18, .18, len(vals))
            ax.scatter(x, vals, s=26, color=col, alpha=.75)
            best = [r for r in valid[:1]]
            if best and best[0]['sim_' + n]:
                ax.scatter([k + .3], [best[0]['sim_' + n]], marker='*', s=160, color=col, edgecolor='k', zorder=4)
        if real and real.get(n):
            ax.axhline(real[n], color='k', lw=2); ax.text(1.45, real[n], ' reale', va='center', fontsize=9)
        ax.set_yscale('log'); ax.set_xticks([0, 1]); ax.set_xticklabels(['4 statistiche', '4 + altezza'])
        ax.set_xlim(-.5, 1.75); ax.set_title(t, fontsize=11, fontweight='bold' if n == c5.HEIGHT else 'normal')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(target['label'] + ' - i 20 candidati simulati di ogni posterior (punti) e il dato reale (linea nera); '
                 'stella = migliore per D4', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .92))
    path = Path(output) / ('CONFRONTO_' + target['id'] + '.png')
    fig.savefig(path, dpi=140); plt.close(fig)
    return path.name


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
    for mode, shared, label in (('intera', True, '200.1 s - stessa scala del rate'), ('burst', True, 'Primo evento completo dopo 60 s'),
                                ('intera', False, '200.1 s - scale proprie'), ('dettaglio', True, 'Zoom fisso 60-80 s')):
        panels = plots.build_panels(real, sim, real_spikes, sim_spikes, mode, target['duration_s'], shared, cfg['raster_max_rows'])
        base = 'rango_%02d_candidato_%02d_%s_%s' % (row['fit_rank'], row['candidate'], mode, 'comune' if shared else 'propria')
        plots.svg(gallery / (base + '.svg'), panels, meta, mode, shared)
        plots.png(gallery / (base + '.png'), panels, meta, mode, shared)
        opened = mode == 'intera' and shared or mode == 'burst'
        text += ('<p>' + label + '</p>' if opened else '<details><summary>' + label + '</summary>')
        text += '<a href="' + base + '.svg"><img loading="lazy" src="' + base + '.png"></a>'
        text += '' if opened else '</details>'
    return text + '</article>'


def generate(output, spec, cfg):
    output = Path(output); census, cards, errors = [], [], []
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
            notice = ('bad' if sup == 'not_supported' else 'ok')
            text = '<nav><a href="../../../../../APRI_QUI.html">Indice</a> | ' + ' '.join('<a href="#r%02d">%02d</a>' % (r['fit_rank'], r['fit_rank']) for r in valid[:10]) + '</nav>'
            text += '<h1>' + html.escape(heading) + '</h1><p class="' + notice + '">Supporto del bersaglio nel training: <b>' + html.escape(str(sup)) + '</b>' + (
                ' - FUORI SUPPORTO: il posterior estrapola, i risultati non sono un\'inferenza valida.' if sup == 'not_supported' else '') + '<br>Percentile del dato reale nel training: ' + ', '.join(
                '%s P%.0f' % (k, v) for k, v in pct.items()) + '</p>'
            terminal = sum(r['state'] in core.DEFINITIVE for r in rows)
            text += '<p>%d/%d esiti conclusi; %d con D4 valido; mostrati %d. Classifica per D4 (regola Demo 2), un seme per candidato.</p>' % (
                terminal, len(rows), len(valid), min(10, len(valid)))
            text += '<p><a href="TUTTI_20_CANDIDATI.csv">Tutti i 20 candidati</a> | <a href="../sampling/samples_physical.csv">28 parametri</a></p>'
            for row in valid[:10]:
                try:
                    text += render(gallery, folder, target, arm, row, cfg, folder / 'target/rate_trace.npz',
                                   output / 'targets' / target['id'] / 'real/spikes_window.npz')
                except Exception:
                    errors.append({'target': target['id'], 'arm': arm, 'candidate': row['candidate'], 'error': traceback.format_exc()})
                    text += '<p class="bad">Figure non disponibili per il candidato %02d.</p>' % row['candidate']
            text += '<h2>Tutti gli esiti</h2><table><tr><th>Candidato</th><th>Rango</th><th>Stato</th><th>D4</th><th>D5</th><th>altezza sim/reale</th></tr>'
            for r in rows:
                text += '<tr>' + ''.join('<td>' + num(v) + '</td>' for v in (r['candidate'], r['fit_rank'], r['state'], r['D4'], r['D5'], r['height_ratio_sim_over_real'])) + '</tr>'
            (gallery / 'APRI_QUI.html').write_text(page(heading, text + '</table>'), encoding='utf-8')
            best = valid[0] if valid else None
            cards.append('<div class="%s"><h3>%s</h3><p>Supporto: %s. %d validi su %d.%s</p><a href="%s">Apri migliori10</a></div>' % (
                notice, html.escape(heading), html.escape(str(sup)), len(valid), len(rows),
                (' Migliore: D4 %s, altezza sim/reale %s.' % (num(best['D4']), num(best['height_ratio_sim_over_real']))) if best else '',
                gallery.relative_to(output).as_posix() + '/APRI_QUI.html'))
        if fig:
            cards.append('<div style="grid-column:1/-1"><h3>Confronto fra i due posterior - ' + html.escape(target['label']) +
                         '</h3><img src="' + fig + '"></div>')
    status = core.read(output / 'run_status.json', {})
    models = ''.join('<li>%s: %s</li>' % (arm, html.escape(str({k: (core.read(output / 'models' / arm / 'training_report.json', {}) or {}).get('metrics', {}).get(k)
                                                                 for k in ('best_validation_nll', 'test_nll')})))
                     for arm in cfg['arms'])
    stage = core.read(output / 'staged/stage_report.json', {})
    body = ('<h1>Posterior allargato con l\'altezza - ablazione 4 contro 5 statistiche</h1>'
            '<p class="notice">Stato job: ' + html.escape(str(status.get('state'))) + '. Training, bersagli e simulazioni con l\'analisi originale degli autori. '
            'Stesse righe e stessi semi nei due bracci. Rate per neurone (simulazioni) e per canale (dati) non sono unita equivalenti: '
            'l\'altezza confronta numeri, non una calibrazione MEA.</p>'
            '<p>Righe di training: ' + html.escape(str(stage.get('splits'))) + '<br>Quantili dell\'altezza nel training: ' +
            html.escape(str(stage.get('height_quantiles'))) + '</p><ul>' + models + '</ul>'
            '<p><a href="TUTTI_ESITI.csv">Censimento completo</a></p><div class="cards">' + ''.join(cards) + '</div>')
    (output / 'APRI_QUI.html').write_text(page('Posterior con altezza', body), encoding='utf-8')
    json_safe.write_json(output / 'figure_status.json', {'errors': errors})
    if errors:
        status.update(report_incomplete=True); json_safe.write_json(output / 'run_status.json', status)


def archive(output, cfg):
    output = Path(output)
    dest = output / cfg['archive_name']; tmp = dest.with_suffix('.tmp')
    skip_dirs = {'cython_cache', 'matplotlib_cache', '__pycache__', 'plot_preflight', 'staged'}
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
        sr = output / 'staged/stage_report.json'
        if sr.is_file():
            tar.add(sr, arcname=cfg['name'] + '/staged/stage_report.json')
    tmp.replace(dest)
