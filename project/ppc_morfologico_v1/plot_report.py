"""All-candidate PPC plots and lightweight report, including incomplete runs."""
import json
import pickle
import sys
import tarfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_ppc import NAMES
import feature_contract as fc
from legacy_core import GRID

LABELS = ('4 caratteristiche', '6 caratteristiche')
COLORS = ('#2471a3', '#c0392b')

def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def save(fig, root, name):
    fig.tight_layout()
    fig.savefig(root / (name + '.png'), dpi=145, bbox_inches='tight')
    fig.savefig(root / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)

def generate(run, out, exit_code):
    figures = out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(run / 'target/quality_profiles.npz') as a:
        target = dict(a)
    target_features = read(run / 'target/target.json')['target']
    rates = pickle.loads((run / 'target/pop_rates.pickle').read_bytes())
    records = []
    counts = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
    for name, label, color, ax in zip(NAMES, LABELS, COLORS, axes):
        model = out / 'ppc' / name
        group = []
        curves = []
        gallery, cells = plt.subplots(5, 4, figsize=(14, 14), sharex=True, sharey=True)
        tracefig, traceaxes = plt.subplots(3, 1, figsize=(13, 7))
        # Fixed first two circuits for raw time traces; never selected for goodness of fit.
        traceaxes[0].plot(rates['t_ds'], rates['avgpop_rate'], color='black', lw=.65)
        traceaxes[0].set_title('Riferimento sperimentale - scala di rate propria')
        for i, cell in enumerate(cells.flat, 1):
            folder = model / 'candidates' / f'{i:03d}'
            r = read(folder / 'analysis.json')
            s = read(folder / 'status.json')
            if not r:
                r = {'candidate_id': f'{i:03d}', 'state': s.get('state', 'not_started')}
            group.append(r)
            cell.plot(GRID, target['normalized_median'], color='black', lw=1.2)
            path = folder / 'quality_profiles.npz'
            comparable = (r.get('quality', {}).get('comparison') or {}).get('state') == 'compared'
            if path.is_file() and comparable:
                with np.load(path) as a:
                    curve = a['normalized_median']
                curves.append(curve)
                ax.plot(GRID, curve, color=color, alpha=.2, lw=.7)
                cell.plot(GRID, curve, color=color, lw=1)
            cell.set_title(f'{i:02d}: ' + ('confrontabile' if comparable else r.get('state', '?')), fontsize=8)
            cell.set_xlim(-1, 3)
            if i <= 2:
                path = folder / 'rate_trace.npz'
                if path.is_file():
                    with np.load(path) as a:
                        traceaxes[i].plot(a['t'], a['rate'], color=color, lw=.65)
                traceaxes[i].set_title(f'{label}, circuito {i:02d} - scala di rate propria; {r.get("state")}')
        for ta in traceaxes:
            ta.set_xlim(0, 200.1)
            ta.set_ylabel('Rate (unita native)')
        traceaxes[-1].set_xlabel('Tempo (s)')
        save(tracefig, figures, name + '_tracce')
        gallery.suptitle(label + ': tutti i 20 circuiti; nero = riferimento; normalizzazione per picco', y=1.01)
        save(gallery, figures, name + '_tutti_circuiti')
        ax.plot(GRID, target['normalized_median'], color='black', lw=2, label='Riferimento')
        if curves:
            a = np.asarray(curves)
            ax.plot(GRID, np.median(a, axis=0), color=color, lw=2, label='Mediana circuiti QC')
            ax.fill_between(GRID, np.percentile(a, 25, axis=0), np.percentile(a, 75, axis=0), color=color, alpha=.15)
        ax.set_title(f'{label}: {len(curves)}/20 profili confrontabili')
        ax.set_xlabel('Tempo dal picco (s)')
        ax.set_ylabel('Rate sopra baseline / ampiezza del picco')
        ax.legend(fontsize=8)
        records.append(group)
        counts.append({'model': name, 'requested': 20, 'comparable': len(curves),
                       'states': {s: sum(r.get('state') == s for r in group) for s in sorted({r.get('state', '?') for r in group})}})
    save(fig, figures, 'confronto_profili')
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for key, ax in zip(fc.FEATURES_6, axes.flat):
        ax.axhline(target_features[key], color='black', label='Riferimento')
        for x, group, color in zip((0, 1), records, COLORS):
            values = [r.get('features', {}).get(key) for r in group]
            values = [v for v in values if v is not None and np.isfinite(v)]
            ax.scatter(np.full(len(values), x), values, color=color, alpha=.6)
        ax.set_xticks([0, 1], ['4 feature', '6 feature'])
        ax.set_title(key, fontsize=9)
    save(fig, figures, 'sei_caratteristiche')
    keys = ['normalized_profile_rmse', 'late_area_fraction_difference',
            'occupancy80_first_second_difference', 'time_above50_postpeak_s_difference', 'width_50_s_difference']
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    for key, ax in zip(keys, axes):
        ax.axhline(0, color='black', lw=.8)
        for x, group, color in zip((0, 1), records, COLORS):
            values = [(r.get('quality', {}).get('comparison') or {}).get(key) for r in group]
            values = [v for v in values if v is not None and np.isfinite(v)]
            ax.scatter(np.full(len(values), x), values, color=color, alpha=.6)
        ax.set_xticks([0, 1], ['4', '6'])
        ax.set_title(key.replace('_', '\n'), fontsize=8)
    save(fig, figures, 'metriche_morfologiche')
    report = {'job_exit_code': exit_code, 'groups': counts,
              'design': '20 circuits/model, one seed/circuit, same seeds across models; exploratory single-target pilot.',
              'interpretation': 'No multi-seed robustness established. QC exclusions and failures count in denominator; curves summarize comparable circuits only.'}
    (out / 'ppc_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# PPC morfologico: confronto 4 vs 6', '', f'Codice di uscita simulazioni: {exit_code}', '',
             '40 simulazioni previste: 20 circuiti per posterior, un seme per circuito, stessi semi fra gruppi.',
             'Prova esplorativa: non dimostra robustezza multiseed o generalizzazione ad altri dati.', '',
             '## Come leggere le immagini', '',
             '- confronto_profili: nero = riferimento; colore = circuiti; linea spessa = mediana dei circuiti confrontabili; fascia = quartili, non intervallo di confidenza.',
             '- tutti_circuiti: tutti i 20 candidati, anche quelli non confrontabili; nessuna selezione del migliore.',
             '- tracce: riferimento e primi due circuiti fissati prima della simulazione; ampiezze in scale native, non direttamente confrontabili biologicamente.',
             '- sei_caratteristiche: punti per circuito e linea nera del target.',
             '- metriche_morfologiche: RMSE piu basso e differenze piu vicine a zero indicano maggiore somiglianza descrittiva.', '',
             'Un miglioramento morfologico va valutato insieme alla qualita temporale e al numero di fallimenti. Non cambiare soglie dopo il confronto.', '']
    for c in counts:
        lines.append(f"- {c['model']}: {c['comparable']}/20 profili confrontabili; stati: {c['states']}")
    (out / 'RAPPORTO_PPC.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

def main():
    run, out = map(Path, sys.argv[1:3])
    rc = int(sys.argv[3])
    try:
        generate(run, out, rc)
    except Exception:
        import traceback
        (out / 'report_error.txt').write_text(traceback.format_exc())
        rc = rc or 6
    (out / 'job_exit_ppc.json').write_text(json.dumps({'exit_code': rc}) + '\n')
    archive = out / 'report_ppc_morfologico_da_condividere.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.is_symlink() or p == archive:
                continue
            if any(x in p.parts for x in ('cython_cache', 'matplotlib_cache', '__pycache__')):
                continue
            if p.suffix in ('.pickle', '.pt', '.npz') or p.stat().st_size > 30*1024*1024:
                continue
            tar.add(p, arcname='ppc_morfologico/' + p.relative_to(out).as_posix())
    print('Report:', archive)
    return rc

if __name__ == '__main__':
    sys.exit(main())
