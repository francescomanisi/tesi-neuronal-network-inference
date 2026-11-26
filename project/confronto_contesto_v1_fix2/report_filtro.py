"""Readable four-arm figures, complete census, and archive even on failure."""
import csv
import html
import json
from pathlib import Path
import tarfile
import time
import numpy as np
import json_safe

VERSIONS = ('v42', 'v43', 'v43_filtro','contesto_v1')
LABELS = dict(v42='v4.2', v43='v4.3', v43_filtro='v4.3 solo filtro',contesto_v1='Contesto v1 (prova)')
COLORS = dict(v42='#666666', v43='#d77817', v43_filtro='#087db5',contesto_v1='#9c38b0')


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding='utf8')) if Path(path).is_file() else default


def fmt(x):
    if x is None: return '—'
    if isinstance(x, (int, np.integer)): return str(x)
    return f'{x:.3f}' if isinstance(x, (float, np.floating)) else str(x)


def csv_file(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys or ['state']);w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k, v in r.items()})


def table(rows, columns):
    out = '<div class="scroll"><table><thead><tr>'
    out += ''.join('<th>'+html.escape(label)+'</th>' for _, label in columns)+'</tr></thead><tbody>'
    for r in rows:
        out += '<tr>'+''.join('<td>'+html.escape(fmt(r.get(k)))+'</td>' for k, _ in columns)+'</tr>'
    return out+'</tbody></table></div>'


def reduce_line(t, y, a, b, pixels=2200):
    """Min/max reduction preserves narrow peaks in overview plots."""
    sel = (t >= a) & (t <= b)
    x, v = t[sel], y[sel]
    if len(x) <= pixels*2: return x, v
    edges = np.linspace(0, len(x), pixels+1, dtype=int)
    keep = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo: keep.extend(sorted({lo+int(np.argmin(v[lo:hi])), lo+int(np.argmax(v[lo:hi]))}))
    return x[keep], v[keep]


def figure(run, item, analysis, plt, window=None, suffix=''):
    folder = run/'tasks'/item['task']
    with np.load(folder/'traces.npz', allow_pickle=False) as z: d = {k: z[k] for k in z.files}
    events = read(folder/'native_events.json')
    a, b = window if window else (0., float(analysis['duration_s']))
    fig, axs = plt.subplots(4, 1, figsize=(15, 9), sharex=True,
                            gridspec_kw=dict(height_ratios=[2.1, 1.6, 2.4, 1.2]), constrained_layout=True)
    title = item['task']+' | '+('rate ufficiale e ancore MK1' if 'rate' in d else 'conteggi binari; nessun rate fine ricostruito')
    fig.suptitle(title, fontsize=13, fontweight='bold')
    if 'rate' in d:
        x, y = reduce_line(d['rate_t'], d['rate'], a, b)
        axs[0].plot(x, y, color='#263746', linewidth=.6)
        axs[0].set_ylabel('Rate per unita (Hz)\nscala lineare')
    else:
        x, y = reduce_line(d['t'], d['occ'], a, b)
        axs[0].plot(x, y, color='#263746', linewidth=.7)
        axs[0].set_ylabel('Unita attive / 100 ms\nscala lineare')
    x, y = reduce_line(d['t'], d['occ'], a, b)
    axs[1].plot(x, y, color='#aab5bf', linewidth=.6, label='occupazione grezza')
    for key, label, color in (('z_short', 'inviluppo breve sopra il fondo', '#087db5'),
                               ('background_short', 'fondo lento', '#a17c14')):
        x, y = reduce_line(d['t'], d[key], a, b)
        axs[1].plot(x, y, linewidth=.9, color=color, label=label)
    axs[1].set_ylabel('Unita / inviluppo')
    axs[1].legend(loc='upper right', fontsize=8)
    left, right = max(0, int(a/.1)), min(d['fired'].shape[1], int(np.ceil(b/.1)))
    axs[2].imshow(d['fired'][:, left:right], cmap='Greys', aspect='auto', origin='lower',
                   interpolation='nearest', extent=(left*.1, right*.1, 0, d['fired'].shape[0]), vmin=0, vmax=1)
    axs[2].set_ylabel('Unita / canale\nalmeno uno spike / 100 ms')
    for i, v in enumerate(VERSIONS):
        tt = d.get('anchors_'+v)
        if tt is None: tt = np.asarray([e['peak_s'] for e in events[v]['events']])
        tt = tt[(tt >= a) & (tt <= b)]
        axs[3].scatter(tt, np.full(len(tt), 3-i), s=26, color=COLORS[v], marker='v' if i == 1 else 'o')
    truth = np.asarray(analysis.get('truth') or [], float)
    if len(truth):
        tt = truth[(truth >= a) & (truth <= b)]
        axs[3].scatter(tt, np.full(len(tt), -1), s=40, marker='|', color='#1c8d46')
    axs[3].set_yticks([3, 2, 1, 0]+([-1] if len(truth) else []),
                      [LABELS[v] for v in VERSIONS]+(['Eventi inseriti noti'] if len(truth) else []))
    axs[3].set_ylim(-1.5 if len(truth) else -.6, 3.6)
    axs[3].set_xlabel('Tempo (s); quattro bracci; ancore MK1 solo quando disponibili')
    for ax in axs:
        ax.set_xlim(a, b)
        if ax is not axs[2]: ax.grid(axis='x', alpha=.17)
    name = item['task']+suffix+'.png'
    fig.savefig(run/'FIGURE'/name, dpi=125);plt.close(fig)
    return name


def score_figure(run, item, plt):
    rows = [r for r in read(run/'tasks'/item['task']/'candidate_scores.json', []) if r['scale'] == 'breve']
    if not rows: return None
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for key, color, label in (('both', '#666666', 'entrambe'), ('only43', '#d77817', 'solo v4.3: esclusi dal filtro'),
                               ('only42', '#087db5', 'solo v4.2: tolti dal filtro'), ('neither', '#c9d2da', 'nessuna')):
        q = [r for r in rows if ('both' if r['selected42'] and r['selected43'] else
             'only43' if r['selected43'] else 'only42' if r['selected42'] else 'neither') == key]
        ax.scatter([r['P42'] for r in q], [r['P43'] for r in q], c=color, s=22, label=label)
    ax.axvline(rows[0]['tau42'], color='#666666', linestyle='--', label='soglia v4.2')
    ax.axhline(rows[0]['tau43'], color='#d77817', linestyle='--', label='soglia v4.3')
    ax.set(xscale='log', yscale='log', xlabel='Punteggio P con rumore v4.2', ylabel='Punteggio P con rumore v4.3',
           title=item['task']+' | candidati scala breve\nLe soglie vengono ricalibrate separatamente')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    name = item['task']+'_soglie.png';fig.savefig(run/'FIGURE'/name, dpi=130);plt.close(fig)
    return name


def generate(run, spec):
    run = Path(run);run.mkdir(parents=True, exist_ok=True);(run/'FIGURE').mkdir(exist_ok=True)
    census, rows, truth_rows, annotations, members, analysed = [], [], [], [], [], []
    for item in spec['tasks']:
        folder = run/'tasks'/item['task']
        status = read(folder/'status.json', dict(state='not_run'))
        analysis = read(folder/'analysis.json')
        census.append(dict(task=item['task'], type=item['type'],evaluation_set=item.get('evaluation_set'), state=status.get('state'), reason=status.get('reason')))
        if analysis is None: continue
        eligible = bool(status.get('state') == 'analyzed' and analysis.get('reproduction_ok'))
        analysed.append((item, analysis))
        annotations.extend(dict(r, eligible=eligible) for r in analysis.get('annotation_metrics', []))
        for v in VERSIONS:
            rec = analysis['measurements'].get(v, {})
            s = analysis['summaries'][v]
            late = s['late']
            rows.append(dict(task=item['task'], type=item['type'],evaluation_set=item.get('evaluation_set'), family=item.get('family'), version=v,
                             reproduction_ok=analysis['reproduction_ok'],
                             eligible=eligible, task_state=status.get('state'),
                             native_events=analysis['native_counts'][v], anchored_events=rec.get('burst', {}).get('anchored'),
                             time_basis='MK1 anchors' if rec else 'occupancy 100 ms native peaks',
                             IBI_after20=late['ibi_late'], CV_after20=late['cv_late'], n_after20=late['n_late'],
                             few_late_bursts=late['few_late_bursts'],
                             state=rec.get('state', 'count_measurement'),
                             D_sara=s.get('D_late', {}).get('sara_glut'), D_ipsc=s.get('D_late', {}).get('ipsc_div20'),
                             height_mean=(rec.get('features') or {}).get('burst_peak_fr_mean')))
            if v in analysis.get('truth_metrics', {}):
                truth_rows.append(dict(task=item['task'],evaluation_set=item.get('evaluation_set'),duration_s=item['duration_s'], family=item.get('family'), version=v, eligible=eligible,
                                       n_truth=len(analysis['truth']), **analysis['truth_metrics'][v]))
        for r in read(folder/'candidate_scores.json', []):
            for m in r['members']:
                members.append(dict(task=item['task'], scale=r['scale'], group_peak_s=r['peak_s'],
                                    selected42=r['selected42'], selected43=r['selected43'], kept_by_filter=r['kept_by_filter'],
                                    group_P42=r['P42'], group_P43=r['P43'], tau42=r['tau42'], tau43=r['tau43'], **m))
    csv_file(run/'CENSIMENTO.csv', census);csv_file(run/'RISULTATI.csv', rows)
    csv_file(run/'CONTROLLI_NOTI.csv', truth_rows);csv_file(run/'ANNOTAZIONI_UTSA.csv', annotations)
    csv_file(run/'CANDIDATI.csv', members)
    from report_contesto import context_outputs
    model,calibration_census=context_outputs(run,spec)
    complete = len(analysed) == len(spec['tasks']) and all(a['reproduction_ok'] for _, a in analysed) and all(r['state']=='analyzed' for r in census)
    violations = [i['task'] for i, a in analysed if not a.get('native_subset_verified') or
                  (i['type'] == 'native' and not a.get('anchor_subset_verified'))]
    calibration_ok=bool(model) and all(r['state']=='calibrated_record' for r in calibration_census)
    complete=complete and calibration_ok
    summary = dict(planned=len(spec['tasks']), analysed=len(analysed),calibration_ok=calibration_ok,calibration=model,reproduction_gate_ok=complete,
                   subset_violations=violations, run_status=read(run/'run_status.json', {}))
    json_safe.write_json(run/'summary.json', summary)
    intro = ('Confronto completo; tre bracci precedenti e calibrazione riprodotti.' if complete else
             'CONFRONTO INCOMPLETO O NON RIPRODOTTO: leggere stati ed errori prima di interpretare i numeri.')
    body = '<h1>Confronto a quattro bracci: controllo del contesto</h1><p class="notice">'+intro+'</p>'
    status=read(run/'run_status.json',{})
    if status.get('reason'):body+='<p class="notice">'+html.escape(status['reason'])+'</p>'
    body += '<p>Il filtro conserva solo eventi nativi v4.2 presenti anche in v4.3 con identica scala, picco e intervallo. '
    body += 'Non aggiunge eventi e conserva le ancore dei proprietari v4.2. Questo non garantisce zero falsi: quelli comuni alle due versioni possono restare.</p>'
    from report_contesto import explanation
    body += explanation(model)
    body += '<p>Nessuna nuova simulazione AdEx, nessun addestramento e nessun ranking globale delle 1024 righe. '
    body += 'I dati nativi senza annotazione non hanno precisione/recall assegnate. I controlli a fondo variabile hanno una verita operativa dichiarata, non una definizione biologica universale.</p>'
    body += f'<p>Pianificati: {len(spec["tasks"])}; analizzati: {len(analysed)}; violazioni del vincolo: {len(violations)}.</p>'
    body += '<p>'+ ' · '.join(f'<a href="{n}.csv">{n}</a>' for n in ('CENSIMENTO','RISULTATI','CONTROLLI_NOTI','ANNOTAZIONI_UTSA','CANDIDATI','CONTESTO_CANDIDATI','CONTESTO_DIAGNOSTICA','CALIBRAZIONE'))+'</p>'
    special = [r for r in rows if r['task'] in ('riga_0831770_originale','riga_0693289_originale','riga_0240122_originale','reale_sara_glut','reale_ipsc_div20')]
    body += '<h2>Casi principali</h2>'+table(special, [('task','Traccia'),('version','Versione'),('native_events','Eventi nativi'),('anchored_events','Ancore'),('CV_after20','CV dopo 20 s'),('IBI_after20','IBI dopo 20 s'),('D_sara','D Sara')])
    aggregates = []
    for evaluation,family in sorted(set((r['evaluation_set'],r['family']) for r in truth_rows)):
        for v in VERSIONS:
            q = [r for r in truth_rows if r['evaluation_set']==evaluation and r['family'] == family and r['version'] == v and r['eligible']]
            tp, fp, fn = (sum(r[k] for r in q) for k in ('tp','fp','fn'))
            exposure=sum(r['duration_s'] for r in q)/60.
            aggregates.append(dict(evaluation_set=evaluation,family=family, version=v, cases=len(q), tp=tp, fp=fp, fn=fn,
                                   fp_per_min=fp/exposure if exposure else None,
                                   precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None))
    csv_file(run/'CONTROLLI_AGGREGATI.csv',aggregates)
    body += '<h2>Controlli con eventi inseriti noti</h2><p>development_existing: gia osservati. validation_new: 64 nuovi casi con semi separati, regola congelata prima della verifica; '
    body += 'validazione interna ai generatori, non biologica. Le 3 challenge di drive rapido non hanno un’etichetta assegnata.</p>'+table(aggregates, [('evaluation_set','Insieme'),('family','Famiglia'),('version','Versione'),('cases','Casi'),('tp','Trovati'),('fp','Extra'),('fn','Persi'),('fp_per_min','Extra/min'),('precision','Precisione'),('recall','Richiamo')])
    ag = []
    for group in ('U_precedentemente_cieche','sviluppo_pregresso'):
        for v in VERSIONS:
            q = [r for r in annotations if r['group'] == group and r['version'] == v and r.get('scored') and r['eligible']]
            ag.append(dict(group=group, version=v, windows=len(q), tp=sum(r['tp'] for r in q), fp=sum(r['fp'] for r in q), fn=sum(r['fn'] for r in q)))
    body += '<h2>Finestre UTSA annotate in precedenza</h2><p>Queste finestre sono gia state osservate: non sono un nuovo test cieco. '
    body += 'Regioni incerte e annotazioni solo di conteggio sono trattate separatamente. Dettagli nel CSV.</p>'
    body += table(ag, [('group','Gruppo'),('version','Versione'),('windows','Finestre con tempi'),('tp','Trovati'),('fp','Extra interni'),('fn','Persi')])
    figure_errors, figures = [], []
    if analysed:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            start = time.monotonic()
            priority = lambda ia: (0 if ia[0]['task'] in ('riga_0831770_originale','riga_0693289_originale','riga_0240122_originale','reale_sara_glut','reale_ipsc_div20') else 1 if ia[0]['type']=='utsa' else 2, ia[0]['task'])
            for item, analysis in sorted(analysed, key=priority):
                if time.monotonic()-start > spec.get('figure_budget_s',600):
                    figure_errors.append(dict(task=item['task'], reason='Budget figure esaurito; numeri e conteggi restano salvati'));continue
                try:
                    names = [figure(run, item, analysis, plt)]
                    windows = {'riga_0831770_originale':(10,40), 'riga_0693289_originale':(138,150), 'riga_0240122_originale':(14,23)}
                    if item['task'] in windows:
                        names.append(figure(run,item,analysis,plt,windows[item['task']], '_dettaglio'))
                        extra = score_figure(run,item,plt)
                        if extra: names.append(extra)
                        from report_contesto import context_figure
                        extra=context_figure(run,item,plt,windows[item['task']],'_dettaglio')
                        if extra:names.append(extra)
                    if item['task'] in ('reale_sara_glut','reale_ipsc_div20'):
                        from report_contesto import context_figure
                        extra=context_figure(run,item,plt)
                        if extra:names.append(extra)
                    if item['type'] == 'utsa':
                        for w in item.get('windows', []):
                            if w['group'] == 'U_precedentemente_cieche':
                                names.append(figure(run,item,analysis,plt,(w['a'],w['b']),'_'+w['id']))
                        from report_contesto import context_figure
                        for w in spec.get('showcase_windows',[]):
                            if w['task']==item['task']:
                                names.append(figure(run,item,analysis,plt,(w['a'],w['b']),'_'+w['window']))
                                extra=context_figure(run,item,plt,(w['a'],w['b']),'_'+w['window'])
                                if extra:names.append(extra)
                    figures.append((item['task'], names))
                except Exception as exc:
                    plt.close('all');figure_errors.append(dict(task=item['task'], reason=type(exc).__name__+': '+str(exc)))
        except Exception as exc:
            figure_errors.append(dict(reason='Matplotlib non disponibile: '+str(exc)))
    json_safe.write_json(run/'figure_status.json', dict(figures=sum(len(n) for _,n in figures), errors=figure_errors))
    body += '<h2>Galleria</h2><p>Stessi dati nei quattro bracci. Primo pannello: scala lineare. Raster binario e occupazione permettono di valutare il reclutamento. '
    body += 'Le soglie del contesto sono punti per candidato su diverse durate, non una curva continua da confrontare bin per bin. Cliccare per ingrandire.</p>'
    for task, names in figures:
        body += '<details id="'+html.escape(task)+'"><summary>'+html.escape(task)+'</summary>'
        for n in names: body += '<a href="FIGURE/'+n+'"><img loading="lazy" src="FIGURE/'+n+'" alt="'+html.escape(n)+'"></a>'
        body += '</details>'
    if figure_errors: body += '<h2>Figure non prodotte</h2><pre>'+html.escape(json.dumps(figure_errors,indent=2,ensure_ascii=False))+'</pre>'
    body += '<h2>Stato di tutti i task</h2>'+table(census,[('task','Task'),('type','Tipo'),('state','Stato'),('reason','Motivo')])
    body += '<h2>Interpretazione</h2><p>Un numero minore di eventi non e automaticamente migliore. '
    body += 'Il vincolo di sottoinsieme dimostra solo che il filtro non introduce nuovi eventi. '
    body += 'Valutare insieme falsi, persi e stabilita IBI/CV. Un CV alto o una distanza piccola non validano i burst. '
    body += 'D Sara usa le convenzioni legacy (IBI simulato dopo 20 s, IBI reale intero; larghezza/offset interi), '
    body += 'senza adattarle ai risultati. I picchi grossolani dei controlli non vanno confusi con ancore MK1.</p>'
    css = 'body{max-width:1250px;margin:32px auto;padding:0 20px 60px;font:16px/1.6 system-ui;color:#183044;background:#f7fafc}h1{line-height:1.2}h2{margin-top:34px}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:8px 10px;border-bottom:1px solid #dbe3ea;text-align:left}th{background:#e7eff6}.scroll{overflow:auto}.notice{background:#fff0cb;padding:16px;font-weight:600}details{margin:14px 0;background:#edf3f8;padding:12px}summary{cursor:pointer;font-weight:600}img{max-width:100%;background:white;margin-top:14px}pre{white-space:pre-wrap}a{color:#075f9d}'
    (run/'APRI_QUI.html').write_text('<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Confronto contesto</title><style>'+css+'</style>'+body+'</html>', encoding='utf8')
    (run/'RAPPORTO.md').write_text('# Confronto contesto globale e locale\n\n'+intro+'\n\n'+json.dumps(summary,indent=2,ensure_ascii=False)+'\n\nAprire APRI_QUI.html per figure, casi principali, controlli e censimento.\n\nIl filtro puo mantenere falsi gia presenti in v4.2 e perdere eventi veri deboli. Nessuna conclusione di accuratezza sulle tracce native senza annotazione.\n',encoding='utf8')
    if figure_errors: raise RuntimeError('Figure incomplete: vedere figure_status.json e APRI_QUI.html')


def archive(run, spec):
    run = Path(run)
    dest = run/spec['archive_name']
    tmp = dest.with_name(dest.name+'.tmp')
    with tarfile.open(tmp, 'w:gz') as tf:
        for p in sorted(run.iterdir()):
            if p.name in (dest.name, tmp.name, 'matplotlib_cache', 'test_tmp', 'execution.lock'): continue
            tf.add(p, arcname=spec['name']+'/'+p.name)
    tmp.replace(dest)
    return dest
