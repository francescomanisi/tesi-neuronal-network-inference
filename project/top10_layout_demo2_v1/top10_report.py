"""All20 outcomes remain visible; top10 is conditional descriptive selection."""
import csv
import html
from pathlib import Path
import tarfile
import traceback
import numpy as np
import confronto_semplici as original
import feature_contract as fc
import json_safe
import native_core as core
import top10_figures as plots

CSS = '''body{font:18px Arial,sans-serif;max-width:1600px;margin:28px auto;padding:0 20px;color:#17212c}
img{width:100%;height:auto;border:1px solid #cbd0d5}table{border-collapse:collapse;font-size:15px}
th,td{padding:7px;border:1px solid #bdc7cf;text-align:right}th:first-child,td:first-child{text-align:left}
.notice{background:#fff2d3;padding:16px;line-height:1.5}.ok{background:#e9f2f7;padding:16px}
a{color:#075993}article{margin-top:46px}summary{cursor:pointer;padding:12px;background:#edf2f5}
nav{position:sticky;top:0;background:white;padding:12px;border-bottom:1px solid #ccc;z-index:3}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}
'''


def score(simulated, target):
    try:
        a = np.asarray([simulated[n] for n in fc.FEATURES_4], float)
        b = np.asarray([target[n] for n in fc.FEATURES_4], float)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a <= 0).any() or (b <= 0).any():
        return None
    return float(np.abs(np.log10(a) - np.log10(b)).sum())


def rank(rows):
    valid = [r for r in rows if r['state'] == 'analyzed' and r['identity_ok'] is True and r['score_own'] is not None]
    ordered = sorted(valid, key=lambda r: (r['score_own'], r['candidate']))
    if len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Duplicate candidate in ranking; replicas are not independent circuits')
    for i, row in enumerate(ordered, 1):
        row['fit_rank'] = i
    return ordered


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def collect(output, spec, target, arm, cfg=None):
    folder=original.arm_folder(output,target['id'],arm)
    own=core.read(folder/'target/target.json',{}).get('features',{})
    refs={a:core.read(original.arm_folder(output,target['id'],a)/'target/target.json',{}).get('features',{}) for a in original.ARMS}
    plan=core.read(folder/'plan.json',[])
    if not plan:
        import top10_driver
        cfg=cfg or core.read(Path(__file__).parent/'JOB_TOP10.json')
        plan=core.plan_tasks(top10_driver.plan_value(spec,cfg,target,arm))
    result=[]
    for item in plan:
        tf=folder/'tasks'/item['task']
        status=core.read(tf/'status.json',{})
        native=core.read(tf/'native_analysis.json',{})
        identity=core.read(tf/'identity_report.json',{})
        features=native.get('features',{})
        row={'target':target['id'],'arm':arm,'candidate':item['sample_row']+1,'task':item['task'],
             'fit_rank':None,'state':status.get('state','not_run'),'identity_ok':identity.get('ok'),
             'random_seed':item['random_seed'],'batch_seed':item['batch_seed'],
             'source_reuse':(tf/'reuse.json').is_file(),'events':native.get('detected'),
             'score_own':score(features,own),'score_vs_originale':score(features,refs['originale']),
             'score_vs_v42':score(features,refs['v42']),
             'native_rate_peak':None,'IBI_after20':None,'CV_after20':None,'reason':status.get('reason',core.read(Path(output)/'run_status.json',{}).get('reason'))}
        if row['state']!='analyzed' or row['identity_ok'] is not True:
            row['score_own']=row['score_vs_originale']=row['score_vs_v42']=None
        path=tf/'native_rate_trace.npz'
        if path.is_file():
            trace=plots.load_npz(path)
            row['native_rate_peak']=float(np.max(trace['rate']))
            intervals=np.diff(trace['burst_times'][trace['burst_times']>=20.])
            if len(intervals):row['IBI_after20']=float(np.mean(intervals))
            if len(intervals)>1 and np.mean(intervals)>0:row['CV_after20']=float(np.std(intervals)/np.mean(intervals))
        for name in fc.FEATURES_4:
            row['sim_'+name]=features.get(name)
            row['target_'+name]=own.get(name)
        result.append(row)
    return result


def number(x):
    return '-' if x is None else ('%.4g'%x if isinstance(x,(float,int)) else html.escape(str(x)))


def page(title, body):
    return '<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+CSS+'</style><body>'+body+'</body></html>'


def render_candidate(gallery, folder, target, arm, row, cfg, png, real_path, real_spike_path):
    text=''
    real=plots.load_npz(real_path)
    real_spikes=list(plots.load_npz(real_spike_path).values())
    tf=folder/'tasks'/row['task']
    sim=plots.load_npz(tf/'native_rate_trace.npz')
    sim_spikes=list(plots.load_npz(tf/'spikes_native.npz').values())
    meta={'label':target['label'],'arm':arm,'rank':row['fit_rank'],'candidate':row['candidate'],
          'score':row['score_own'],'random_seed':row['random_seed'],
          'real_start_s':target['start_s'],'duration_s':target['duration_s']}
    text+='<article id="r%02d"><h2>Rango %02d - candidato %02d/20</h2>'%(row['fit_rank'],row['fit_rank'],row['candidate'])
    text+='<p>Score %.4g; stato %s; %s. Picco rate simulato %.4g; reale %.4g. Rate per neurone/per canale: confronto numerico, senza calibrazione MEA.</p>'%(row['score_own'],row['state'],'riuso verificato' if row['source_reuse'] else 'nuova simulazione',row['native_rate_peak'],float(np.max(real['rate'])))
    text+='<table><tr><th>Statistica</th><th>Reale</th><th>Simulato</th></tr>'
    for name in fc.FEATURES_4:
        text+='<tr><td>'+name+'</td><td>'+number(row['target_'+name])+'</td><td>'+number(row['sim_'+name])+'</td></tr>'
    text+='</table>'
    for mode,shared,label in [('intera',True,'200.1s - stessa scala del rate'),('intera',False,'200.1s - scale proprie, layout delle vecchie prove'),('dettaglio',True,'Zoom fisso60-80s'),('burst',True,'Primo evento completo dopo60s')]:
        panels=plots.build_panels(real,sim,real_spikes,sim_spikes,mode,target['duration_s'],shared,cfg['raster_max_rows'])
        basename='rango_%02d_candidato_%02d_%s_%s'%(row['fit_rank'],row['candidate'],mode,'comune' if shared else 'propria')
        plots.svg(gallery/(basename+'.svg'),panels,meta,mode,shared)
        if png:plots.png(gallery/(basename+'.png'),panels,meta,mode,shared)
        if mode=='intera' and shared:
            text+='<p>'+label+'</p>'
        else:text+='<details><summary>'+label+'</summary>'
        text+='<a href="'+basename+'.svg"><img loading="lazy" src="'+basename+('.png' if png else '.svg')+'" alt="'+html.escape(label)+'"></a><p><a href="'+basename+'.svg">Apri vettoriale, ingrandibile</a></p>'
        if not(mode=='intera' and shared):text+='</details>'
    text+='</article>'
    return text,4


def generate(output, spec, cfg, png=True):
    output=Path(output);all_rows=[];home=[];rendered=0;errors=[];expected=0
    # Durable census and entry point exist even if later plotting fails.
    initial=[]
    for target in spec['targets']:
        for arm in original.ARMS:
            rows=collect(output,spec,target,arm,cfg)
            rank(rows);initial.extend(rows)
    write_csv(output/'TUTTI_80_ESITI.csv',initial)
    (output/'APRI_QUI.html').write_text(page('Report in preparazione','<h1>Report in preparazione</h1><p><a href="TUTTI_80_ESITI.csv">Tutti80 gli esiti</a></p>'),encoding='utf-8')
    for target in spec['targets']:
        for arm in original.ARMS:
            folder=original.arm_folder(output,target['id'],arm)
            rows=collect(output,spec,target,arm,cfg)
            ordered=rank(rows)
            chosen=ordered[:10]
            expected+=4*len(chosen)
            all_rows.extend(rows)
            gallery=folder/'GALLERIA_TOP10';gallery.mkdir(parents=True,exist_ok=True)
            write_csv(gallery/'TUTTI_20_CANDIDATI.csv',sorted(rows,key=lambda r:(r['fit_rank'] is None,r['fit_rank'] or r['candidate'])))
            samples=folder/'sampling/samples_physical.csv'
            if samples.is_file():
                import pandas as pd
                frame=pd.read_csv(samples)
                theta_rows=[]
                for row in chosen:
                    item={'Rango':row['fit_rank'],'Candidato':row['candidate'],'Distanza_4D':row['score_own'],
                          'random_seed':row['random_seed'],'batch_seed':row['batch_seed']}
                    item.update({n:float(frame.iloc[row['candidate']-1][n]) for n in fc.THETA_NAMES})
                    theta_rows.append(item)
                write_csv(gallery/'Top_10_Parametri_Migliori.csv',theta_rows)
            n_terminal=sum(r['state'] in core.DEFINITIVE for r in rows)
            complete=len(rows)==20 and n_terminal==20
            heading=target['label']+' | '+('AutoMIND classico' if arm=='originale' else 'AutoMIND + ingresso v4.2')
            text='<nav><a href="../../../../../APRI_QUI.html">Tutti i confronti</a> | '+ ' '.join('<a href="#r%02d">%02d</a>'%(r['fit_rank'],r['fit_rank']) for r in chosen)+'</nav><h1>'+html.escape(heading)+'</h1>'
            text+='<p class="notice">'+('Classifica completa' if complete else 'RISULTATO PARZIALE: classifica provvisoria')+': %d/20 esiti scientifici conclusi; %d candidati con score valido; mostrati %d. Un solo seme prefissato per candidato. La top10 non misura il tasso di successo del metodo.</p>'%(n_terminal,len(ordered),len(chosen))
            text+='<p>Distanza = somma |log10(statistica simulata) - log10(statistica reale del proprio ingresso)| sulle quattro statistiche temporali. Ampiezza e forma non sono ottimizzate. Gli score interni di ingressi differenti non misurano una stessa accuratezza indipendente dal rilevatore.</p>'
            text+='<p><a href="TUTTI_20_CANDIDATI.csv">Censimento completo20 + statistiche + CV dopo20s</a> | <a href="../sampling/samples_physical.csv">Tutti i28 parametri dei20 candidati</a>'
            if chosen:text+=' | <a href="Top_10_Parametri_Migliori.csv">Parametri migliori10</a>'
            text+='</p>'
            real_path=folder/'target/rate_trace.npz'
            real_spike_path=output/'targets'/target['id']/'real/spikes_window.npz'
            for row in chosen:
                try:
                    content,count=render_candidate(gallery,folder,target,arm,row,cfg,png,real_path,real_spike_path)
                    text+=content;rendered+=count
                except Exception:
                    error={'target':target['id'],'arm':arm,'candidate':row['candidate'],'error':traceback.format_exc()}
                    errors.append(error)
                    text+='<p class="notice">FIGURE NON DISPONIBILI per candidato %02d: errore tecnico, vedere figure_status.json.</p>'%row['candidate']
            text+='<h2>Tutti gli esiti</h2><table><tr><th>Candidato</th><th>Rango</th><th>Stato</th><th>Score</th></tr>'
            for r in rows:
                text+='<tr>'+''.join('<td>'+number(v)+'</td>' for v in (r['candidate'],r['fit_rank'],r['state'],r['score_own']))+'</tr>'
            text+='</table>'
            (gallery/'APRI_QUI.html').write_text(page(heading,text),encoding='utf-8')
            rel=gallery.relative_to(output).as_posix()+'/APRI_QUI.html'
            home.append('<div class="ok"><h2>'+html.escape(heading)+'</h2><p>%d/20 conclusi; %d validi; %d mostrati.</p><a href="%s">Apri migliori10 in ordine</a></div>'%(n_terminal,len(ordered),len(chosen),rel))
    write_csv(output/'TUTTI_80_ESITI.csv',all_rows)
    state=core.read(output/'run_status.json',{})
    if errors or rendered!=expected:
        state.update(state='failed_or_partial',exit_code=state.get('exit_code') or 2,report_incomplete=True)
        json_safe.write_json(output/'run_status.json',state)
    body='<h1>Confronto AutoMIND - migliori10, layout Demo2</h1><p class="notice">Stato job: '+html.escape(state.get('state','sconosciuto'))+'. Due registrazioni differenti, non un confronto farmacologico. Ingresso originale o v4.2; posterior, simulatore e analisi delle simulazioni originali.</p><p>Il job completa gli stessi20 candidati per ingresso, primo seme prefissato.16 riusi verificati e al massimo64 simulazioni nuove. Nessun training e nessuna nuova estrazione dal posterior. Le repliche secondo seme del vecchio run non sono selezionate per migliorare la classifica.</p><p><a href="TUTTI_80_ESITI.csv">Censimento di tutti80 gli esiti</a> | <a href="run_status.json">Stato tecnico</a></p><div class="cards">'+''.join(home)+'</div>'
    (output/'APRI_QUI.html').write_text(page('Migliori10 - AutoMIND',body),encoding='utf-8')
    json_safe.write_json(output/'figure_status.json',{'figure_pairs_svg_png':rendered,'expected_pairs':expected,'errors':errors,'png_generated':png,
        'raster_display_only_subsample':True,'rate_display_reduction':'chronological bin min-max retaining extrema',
        'metrics_from_full_saved_arrays':True,'no_time_warp_or_amplitude_rescaling':True})


def archive(output, cfg):
    output=Path(output)
    destination=output/cfg['archive_name']
    temporary=destination.with_suffix('.tmp')
    forbidden={'cython_cache','matplotlib_cache','__pycache__','plot_preflight'}
    with tarfile.open(temporary,'w:gz') as tar:
        for path in sorted(output.rglob('*')):
            rel=path.relative_to(output)
            if not path.is_file() or path in {destination,temporary} or path.is_symlink():continue
            if any(p in forbidden for p in rel.parts) or path.suffix in {'.pickle','.pyc','.so','.o'}:continue
            if path.name=='execution.lock':continue
            tar.add(path,arcname='top10_layout_demo2_v1/'+rel.as_posix(),recursive=False)
    temporary.replace(destination)
