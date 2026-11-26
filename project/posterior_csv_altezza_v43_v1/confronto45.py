"""Figure per la tesi: posterior classico (4 statistiche) contro posterior con altezza (5).

Usa solo file gia prodotti dal run: campioni del posterior (sampling/posterior_samples.npz),
esiti dei 20 candidati simulati, tracce di rate reali e simulate. Non simula e non stima nulla
di nuovo. Le figure finiscono in FIGURE_TESI/ con un INDICE.html che ne spiega il contenuto.

Le distribuzioni dei parametri sono mostrate nelle coordinate del prior (0 = limite inferiore,
1 = limite superiore), quindi sono confrontabili fra parametri con unita diverse.
"""
import html
from pathlib import Path

import numpy as np

import contratto5 as c5
import json_safe

ARMS = ('csv4_v42', 'csv5_v42')
COLOR = {'csv4_v42': '#2b6cb0', 'csv5_v42': '#c0392b'}
STAT_TITLE = {'burst_mean_IBI': 'IBI medio (s)', 'burst_cv_IBI': 'CV degli IBI',
              'burst_mean_width': 'larghezza (s)', 'burst_mean_offset': 'offset (s)',
              c5.HEIGHT: 'altezza media dei picchi (Hz)'}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def arm_folder(output, tid, arm):
    return Path(output) / 'targets' / tid / 'arms' / arm


def load_samples(output, tid, arm):
    path = arm_folder(output, tid, arm) / 'sampling' / 'posterior_samples.npz'
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {'unit': np.asarray(z['unit'], float), 'names': [str(n) for n in z['names']]}


def stat_title(name):
    return STAT_TITLE.get(name, name)


def fig_marginals(output, target, dest, plt):
    s4, s5 = (load_samples(output, target['id'], a) for a in ARMS)
    if s4 is None or s5 is None:
        return None, None
    names = s4['names']
    shift = np.abs(np.median(s5['unit'], 0) - np.median(s4['unit'], 0))
    iqr = lambda u: np.subtract(*np.percentile(u, [75, 25], axis=0))
    ratio = iqr(s5['unit']) / np.maximum(iqr(s4['unit']), 1e-9)
    order = np.argsort(-shift)
    # (a) marginali: tutti i 28 parametri
    fig, axs = plt.subplots(4, 7, figsize=(16, 8.6), sharex=True)
    bins = np.linspace(0, 1, 31)
    for ax, j in zip(axs.flat, range(len(names))):
        for arm, s in zip(ARMS, (s4, s5)):
            ax.hist(s['unit'][:, j], bins=bins, density=True, histtype='stepfilled', alpha=.35, color=COLOR[arm])
            ax.hist(s['unit'][:, j], bins=bins, density=True, histtype='step', lw=1.2, color=COLOR[arm])
        ax.set_title(names[j], fontsize=8.5, color='k' if j not in order[:6] else '#7a1f1f',
                     fontweight='bold' if j in order[:6] else 'normal')
        ax.set_yticks([])
    for ax in axs[-1]:
        ax.set_xticks([0, .5, 1]); ax.set_xticklabels(['min', '', 'max'])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[a], alpha=.5) for a in ARMS]
    fig.legend(handles, [c5.SHORT[a] for a in ARMS], loc='lower center', ncol=2, frameon=False)
    fig.suptitle(target['label'] + ': distribuzione a posteriori dei 28 parametri (asse = intervallo del prior). '
                 'In grassetto rosso i 6 che si spostano di più con l\'altezza', fontsize=11)
    fig.tight_layout(rect=(0, .04, 1, .95))
    a = target['id'] + '_A_marginali.png'
    fig.savefig(dest / a, dpi=150); plt.close(fig)
    # (b) quanto cambia ogni parametro: spostamento della mediana e restringimento
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    y = np.arange(len(names))[::-1]
    ax[0].barh(y, shift[order], color='#7a4fa0')
    ax[0].set_yticks(y); ax[0].set_yticklabels([names[j] for j in order], fontsize=8.5)
    ax[0].set_xlabel('|mediana(4 + altezza) − mediana(4)|, in frazione del prior')
    ax[0].set_title('(a) spostamento della mediana', loc='left')
    ax[1].barh(y, ratio[order], color=['#2e8b57' if r < 1 else '#b7791f' for r in ratio[order]])
    ax[1].axvline(1, color='k', lw=.9)
    ax[1].set_xlabel('ampiezza interquartile: (4 + altezza) / (4)')
    ax[1].set_title('(b) < 1: l\'altezza restringe il parametro', loc='left')
    fig.suptitle(target['label'] + ': che cosa aggiunge l\'altezza all\'inferenza dei parametri', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    b = target['id'] + '_B_spostamento_parametri.png'
    fig.savefig(dest / b, dpi=150); plt.close(fig)
    top = [(names[j], float(shift[j]), float(ratio[j])) for j in order[:6]]
    return [a, b], top


def fig_statistics(output, target, data, dest, plt):
    names = c5.FEATURES_5
    fig, axs = plt.subplots(2, 5, figsize=(16, 7), gridspec_kw={'height_ratios': [1.25, 1]})
    any_value = False
    for k, n in enumerate(names):
        real = next((data[a][2].get(n) for a in ARMS if data[a][2].get(n)), None)
        errs = []
        for i, arm in enumerate(ARMS):
            vals = [r['sim_' + n] for r in data[arm][0] if r['state'] == 'analyzed' and r.get('sim_' + n)]
            vals = [v for v in vals if v and np.isfinite(v) and v > 0]
            any_value |= bool(vals)
            x = i + np.random.default_rng(k * 10 + i).uniform(-.17, .17, len(vals))
            axs[0, k].scatter(x, vals, s=26, color=COLOR[arm], alpha=.8, edgecolor='white', lw=.4)
            errs.append(np.abs(np.log10(np.asarray(vals) / real)) if (vals and real) else np.asarray([]))
        if real:
            axs[0, k].axhline(real, color='k', lw=1.6)
            axs[0, k].text(1.45, real, ' reale', va='center', fontsize=8)
        axs[0, k].set_yscale('log'); axs[0, k].set_xticks([0, 1])
        axs[0, k].set_xticklabels(['4', '4 + alt.']); axs[0, k].set_xlim(-.5, 1.7)
        axs[0, k].set_title(stat_title(n), fontsize=10)
        box = axs[1, k].boxplot([e for e in errs], positions=[0, 1], widths=.5, patch_artist=True, showfliers=True)
        for patch, arm in zip(box['boxes'], ARMS):
            patch.set_facecolor(COLOR[arm]); patch.set_alpha(.45)
        axs[1, k].set_xticks([0, 1]); axs[1, k].set_xticklabels(['4', '4 + alt.'])
        axs[1, k].set_ylim(bottom=0)
        if k == 0:
            axs[0, k].set_ylabel('valore simulato (scala log)')
            axs[1, k].set_ylabel('errore |log10(sim / reale)|')
    if not any_value:
        plt.close(fig); return None
    fig.suptitle(target['label'] + ': statistiche delle simulazioni proposte dai due posterior (misurate con v4.3). '
                 'Sopra i valori, sotto l\'errore rispetto al dato reale (0 = identico)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .94))
    name = target['id'] + '_C_statistiche.png'
    fig.savefig(dest / name, dpi=150); plt.close(fig)
    return name


def _trace(path):
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k], float) for k in z.files}


def fig_best_traces(output, target, data, dest, plt):
    real = _trace(arm_folder(output, target['id'], ARMS[0]) / 'target' / 'rate_trace.npz')
    rows = [('Dato reale', real, 'k', None)]
    for arm in ARMS:
        valid = data[arm][1]
        if valid:
            best = valid[0]
            tr = _trace(arm_folder(output, target['id'], arm) / 'tasks' / best['task'] / 'native_rate_trace.npz')
            rows.append(('%s — migliore per D5 (candidato %02d, D5 %.2f)' % (c5.SHORT[arm], best['candidate'], best['D5']),
                         tr, COLOR[arm], best))
    rows = [r for r in rows if r[1] is not None]
    if len(rows) < 2:
        return None
    fig, axs = plt.subplots(len(rows), 2, figsize=(16, 2.4 * len(rows) + .6), gridspec_kw={'width_ratios': [3, 1]})
    axs = np.atleast_2d(axs)
    zoom = (60., 80.)
    for (label, tr, color, best), (ax, axz) in zip(rows, axs):
        t, r = tr['t'], tr['rate']
        ax.plot(t, r, color=color, lw=.6)
        if 'burst_times' in tr and len(tr['burst_times']):
            ax.plot(tr['burst_times'], tr['burst_heights'], 'v', color=color, ms=4, alpha=.8)
        ax.set_xlim(0, t[-1]); ax.set_title(label, loc='left', fontsize=9.5)
        m = (t >= zoom[0]) & (t < zoom[1])
        axz.plot(t[m], r[m], color=color, lw=.8); axz.set_xlim(*zoom)
        axz.set_title('zoom 60–80 s', loc='left', fontsize=9)
        ax.set_ylabel('Hz')
    axs[-1, 0].set_xlabel('tempo (s)'); axs[-1, 1].set_xlabel('tempo (s)')
    fig.suptitle(target['label'] + ': rate di popolazione del dato reale e del miglior circuito di ciascun posterior '
                 '(triangoli = burst ancorati da v4.3; ogni riga ha la propria scala)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    name = target['id'] + '_D_migliori_tracce.png'
    fig.savefig(dest / name, dpi=150); plt.close(fig)
    return name


def fig_summary(all_data, targets, dest, plt):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    xt, labels = [], []
    for ti, target in enumerate(targets):
        data = all_data.get(target['id'])
        if not data:
            continue
        for i, arm in enumerate(ARMS):
            rows = data[arm][0]
            pos = ti * 3 + i
            hr = [r['height_ratio_sim_over_real'] for r in rows if r.get('height_ratio_sim_over_real')]
            d4 = [r['D4'] for r in rows if r.get('D4') is not None]
            d5 = [r['D5'] for r in rows if r.get('D5') is not None]
            for ax, vals in zip(axs, (hr, d4, d5)):
                if vals:
                    x = pos + np.random.default_rng(pos).uniform(-.2, .2, len(vals))
                    ax.scatter(x, vals, s=22, color=COLOR[arm], alpha=.8, edgecolor='white', lw=.4)
                    ax.plot([pos - .3, pos + .3], [np.median(vals)] * 2, color='k', lw=1.6)
            xt.append(pos); labels.append(target['label'].split()[0] + '\n' + ('4' if i == 0 else '4 + alt.'))
    axs[0].set_yscale('log'); axs[0].axhline(1, color='k', ls='--', lw=1)
    axs[0].set_title('(a) altezza simulata / reale (1 = uguale)', loc='left')
    axs[1].set_title('(b) errore sui 4 tempi, D4 (più basso = meglio)', loc='left')
    axs[2].set_title('(c) errore complessivo, D5 (più basso = meglio)', loc='left')
    for ax in axs:
        ax.set_xticks(xt); ax.set_xticklabels(labels, fontsize=8.5)
    fig.suptitle('Riepilogo dei candidati simulati: ogni punto è un circuito, la barra nera è la mediana', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    name = 'E_riepilogo_altezza_tempi.png'
    fig.savefig(dest / name, dpi=150); plt.close(fig)
    return name


CAPTIONS = {
    'A': 'Distribuzione a posteriori dei 28 parametri nei due modelli, in coordinate del prior. Dove le due curve '
         'coincidono, l\'altezza non aggiunge informazione su quel parametro.',
    'B': 'Per ogni parametro: quanto si sposta la mediana aggiungendo l\'altezza e quanto si restringe la sua '
         'incertezza (rapporto delle ampiezze interquartili; sotto 1 = più vincolato).',
    'C': 'Le cinque statistiche misurate con v4.3 sulle simulazioni proposte da ciascun posterior, con il valore del '
         'dato reale (linea nera) e l\'errore |log10(sim/reale)|.',
    'D': 'Rate del dato reale e del circuito migliore (minimo D5) di ciascun posterior, su 200 s e nello zoom 60–80 s.',
    'E': 'Riepilogo sui due dati: rapporto di altezza, errore temporale D4 ed errore complessivo D5 di tutti i '
         'candidati simulati.'}


def generate(output, spec, cfg):
    import report5
    plt = _plt()
    output = Path(output)
    dest = output / 'FIGURE_TESI'
    dest.mkdir(parents=True, exist_ok=True)
    produced, notes, all_data = [], [], {}
    for target in spec['targets']:
        data = {arm: report5.collect(output, target, arm) for arm in ARMS}
        all_data[target['id']] = data
        names, top = fig_marginals(output, target, dest, plt)
        if names:
            produced += names
            notes.append('<p><b>%s</b>, parametri più spostati dall\'altezza: %s</p>' % (
                html.escape(target['label']), ', '.join('%s (spostamento %.2f, IQR ×%.2f)' % t for t in top)))
        for fn in (fig_statistics, fig_best_traces):
            name = fn(output, target, data, dest, plt)
            if name:
                produced.append(name)
    name = fig_summary(all_data, spec['targets'], dest, plt)
    if name:
        produced.append(name)
    body = ''.join('<figure><img src="%s" style="width:100%%"><figcaption>%s</figcaption></figure>' % (
        n, html.escape(CAPTIONS[_letter(n)])) for n in produced)
    (dest / 'INDICE.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Figure tesi 4 vs 5</title>'
        '<body style="font:16px Arial;max-width:1400px;margin:30px auto">'
        '<h1>Posterior classico (4 statistiche) contro posterior con altezza (5)</h1>'
        '<p>Stessi dati di training, stessi split, stesso rilevatore v4.3 per bersaglio e simulazioni. '
        'L\'unica differenza fra i due modelli è la quinta statistica condizionante.</p>' + ''.join(notes) + body,
        encoding='utf-8')
    json_safe.write_json(dest / 'figure_tesi.json', {'figures': produced})
    return produced


def _letter(name):
    for part in name.split('_'):
        if part in CAPTIONS:
            return part
    return 'E'
