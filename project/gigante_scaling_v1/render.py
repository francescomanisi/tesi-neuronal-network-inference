"""Readable galleries: all draws in order and ranked Top10 on separate pages."""
from pathlib import Path
import html
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read, transform, valid
from fit import model_key


def page(title,body):
    css='body{font:17px/1.55 system-ui,sans-serif;max-width:1450px;margin:auto;padding:26px;color:#203348;background:#fbfcfe}h1,h2{line-height:1.25}img{max-width:100%;height:auto;background:white}table{border-collapse:collapse;font-size:14px;display:block;overflow-x:auto}td,th{border:1px solid #ccd6e1;padding:8px;text-align:left}th{background:#e6eef7}a{color:#155da0}li{margin:9px 0}.note{padding:16px;background:#edf3fa;border-radius:8px}nav{padding:12px;background:#edf3fa}figure{margin:22px 0}code{overflow-wrap:anywhere}'
    return '<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'


def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'


def num(x):return 'n.d.' if x is None else f'{x:.3g}'


def picture(name,caption):return f'<figure><a href="{name}"><img src="{name}" alt="{html.escape(caption)}" loading="lazy"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def trace(out,record):
    with np.load(Path(out)/record['trace_file'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def numerical_page(out,result):
    out=Path(out)
    rows=[[x['point'],x['mode'],num(x['current']['mean_rate']),num(x['alternative']['mean_rate']),num(x['current']['median_duration']),num(x['alternative']['median_duration']),'; '.join(x['review_reasons']) or 'nessun allarme'] for x in result['comparisons']]
    body='<p class="note">Il controllo numerico richiede revisione. Dataset ampliato e training non sono stati avviati. Le soglie sono criteri conservativi di attenzione con pochi semi, non una prova automatica di errore del generatore. Leggere numerics.json e i log prima di modificare il protocollo.</p>'
    body+=table(['Punto','Alternativa','Rate attuale','Rate alternativa','Durata attuale','Durata alternativa','Motivi di revisione'],rows)
    body+='<p><a href="numerics.json">Dati del confronto numerico</a></p>'
    (out/'APRI_QUI.html').write_text(page('Gigante scaling: controllo numerico',body),encoding='utf-8')


def model_gallery(out,td,key,obs,records,scale,ranked=False):
    chosen=sorted(records,key=lambda r:(r['distance'],r['task']['draw'],r['task']['repeat']))[:10] if ranked else sorted(records,key=lambda r:(r['task']['draw'],r['task']['repeat']))
    data=[trace(out,r) for r in chosen];ob=trace(out,obs)
    ymax=max([float(ob['rate_plot'].max())]+[float(z['rate_plot'].max()) for z in data])*1.06
    end=max([float(ob['t_shape'][-1]) if len(ob['t_shape']) else .8]+[float(z['t_shape'][-1]) if len(z['t_shape']) else .8 for z in data])
    count=len(chosen)+1;fig,axes=plt.subplots(count,2,figsize=(15,1.8*count),squeeze=False)
    all_rows=[(None,ob)]+list(zip(chosen,data))
    for index,(r,z) in enumerate(all_rows):
        color='#2166ac' if r is None else '#238b45';left,right=axes[index]
        left.plot(z['t_plot'],z['rate_plot'],color=color,lw=.65)
        left.set(xlim=(0,200),ylim=(0,ymax),ylabel='Rate E/I (Hz)')
        label='BERSAGLIO SINTETICO' if r is None else f"Circuito {r['task']['draw']}, seme {r['task']['repeat']} | D={r['distance']:.3f}, N={int(r['features'][3])}"
        left.set_title(label,fontsize=10,loc='left')
        if r is not None and len(ob['t_shape']):right.plot(ob['t_shape'],ob['rate_shape'],color='#2166ac',lw=1,alpha=.7,label='Bersaglio')
        if len(z['t_shape']):right.plot(z['t_shape'],z['rate_shape'],color=color,lw=1.1)
        else:right.text(.05,.4,'Nessun episodio completo',transform=right.transAxes)
        right.set(xlim=(-.5,end),ylim=(0,ymax));right.grid(alpha=.15)
        if index==0:right.set_title('Episodio centrale per durata, allineato al proprio picco',fontsize=10)
    axes[-1,0].set_xlabel('Tempo dopo burn-in (s)');axes[-1,1].set_xlabel('Tempo dal proprio picco (s)')
    suffix='top10' if ranked else 'in_ordine'
    fig.suptitle(key+' | '+(f'Top10: {len(chosen)} repliche disponibili selezionate per distanza' if ranked else 'Tutte le repliche, ordine di estrazione')+'\nStesse unita e scale; nessuna corrispondenza di fase richiesta; zoom fino alla fine degli episodi',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.975]);filename=f'{key}_{suffix}.png';fig.savefig(td/filename,dpi=95);plt.close(fig)
    body='<nav><a href="APRI_QUI.html">Torna al bersaglio</a></nav><p>Sinistra: traccia intera di 200 s, medie per figura a 10 ms. Destra: episodio rappresentativo completo da analisi a 2 ms, allineato al proprio picco. Scale di tempo e ampiezza invariate. Le statistiche sono calcolate sulla traccia a 2 ms.</p>'
    body+='<p class="note">Le Top10 sono le migliori fra le 16 repliche disponibili per questo modello e bersaglio, non una misura della qualita media. Le due ripetizioni dello stesso circuito non sono circuiti indipendenti.</p>'
    body+=picture(filename,'Campioni selezionati per distanza' if ranked else 'Tutti i campioni in ordine')
    (td/f'{key}_{suffix}.html').write_text(page(key+' — '+suffix,body),encoding='utf-8')


def render(out,c,design,test_rows,rows,calibrations,models):
    out=Path(out);summary=read(out/'summary.json');sizes=design['sizes'];training_seeds=design['train_seeds']
    ck=torch.load(out/'inputs/posterior.pt',weights_only=True,map_location='cpu');scale=np.array(ck['std'])
    for r in rows:
        obs=test_rows[r['task']['target']]['features'];r['distance']=float(np.sqrt(np.mean(((transform(r['features'])-transform(obs))/scale)**2)))
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    for seed in training_seeds:
        keys=[model_key(size,seed) for size in sizes];x=[models[key]['contract']['training_ids'].__len__() for key in keys]
        axes[0].plot(x,[calibrations[key]['nll_logit_mean'] for key in keys],marker='o',label=f'fit {seed}')
    axes[0].set(xlabel='Circuiti nel train',ylabel='NLL logit sul nuovo test',title='Apprendimento: inferiore e migliore');axes[0].legend(fontsize=8)
    labels=['w_exc','w_inh','tau_STD','g_SFA'];x=np.arange(4)
    for size,color,offset in [(sizes[0],'#e08214',-.05),(sizes[-1],'#238b45',.05)]:
        vals=np.array([calibrations[model_key(size,seed)]['coverage']['0.9'] for seed in training_seeds])
        axes[1].errorbar(x+offset,vals.mean(0),yerr=vals.std(0),fmt='o',color=color,label=f'dataset {size}, media±SD fra fit')
    axes[1].axhline(.9,color='black',ls='--',lw=1);axes[1].set(xticks=x,xticklabels=labels,ylim=(0,1.02),title='Copertura marginale nominale 90%');axes[1].legend(fontsize=7)
    for seed in training_seeds:
        small=model_key(sizes[0],seed);large=model_key(sizes[-1],seed)
        a=[t['arms'][small]['mean_distance'] for t in summary['targets']];b=[t['arms'][large]['mean_distance'] for t in summary['targets']]
        axes[2].scatter(a,b,s=20,label=f'fit {seed}',alpha=.75)
    limit=max(axes[2].get_xlim()[1],axes[2].get_ylim()[1]);axes[2].plot([0,limit],[0,limit],color='black',ls='--',lw=1)
    axes[2].set(xlabel='Distanza con dataset piccolo',ylabel='Distanza con dataset ampliato',title='Sotto la diagonale: ampliato migliore');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.15)
    if design['smoke']:fig.suptitle('PROVA TECNICA RIDOTTA — NON RISULTATI SCIENTIFICI',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94] if design['smoke'] else None);fig.savefig(out/'confronto_globale.png',dpi=125);plt.close(fig)
    targetlinks=[]
    for i in design['target_ids']:
        td=out/'targets'/f'test_{i:04d}';td.mkdir(parents=True,exist_ok=True);rr=[r for r in rows if r['task']['target']==i];obs=test_rows[i];obsdata=trace(out,obs)
        target=next(t for t in summary['targets'] if t['target']==i);arms=sorted(target['arms'])
        fig,axes=plt.subplots(1,4,figsize=(18,4.8))
        for ax,j,title in zip(axes,[3,7,8,9],['Episodi completi','CV degli IBI','Durata mediana (s)','Altezza sopra fondo (Hz)']):
            for pos,arm in enumerate(arms):
                values=[r['features'][j] for r in rr if r['task']['arm']==arm and valid(r['features'],j)]
                jitter=np.random.default_rng(2000+j+pos).uniform(-.12,.12,len(values));ax.scatter(pos+jitter,values,s=12,alpha=.65)
                if values:ax.plot([pos-.2,pos+.2],[np.median(values)]*2,color='black',lw=1.5)
                ax.text(pos,.99,f'n={len(values)}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7)
            if valid(obs['features'],j):ax.axhline(obs['features'][j],color='#2166ac',ls='--')
            ax.set(title=title,xticks=range(len(arms)),xticklabels=arms);ax.tick_params(axis='x',rotation=65,labelsize=7);ax.grid(alpha=.15)
        fig.suptitle(f'Test {i}: distribuzioni e disponibilita (n), non soli campioni migliori',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(td/'distribuzioni.png',dpi=110);plt.close(fig)
        selected=[None]+[next(r for r in rr if r['task']['arm']==arm and r['task']['draw']==0 and r['task']['repeat']==0) for arm in ['oracle']+[x for x in arms if x not in ['oracle','prior']]]
        data=[obsdata if r is None else trace(out,r) for r in selected];maxrate=max(float(z['rate_plot'].max()) for z in data)*1.06
        fig,axes=plt.subplots(len(data),1,figsize=(14,1.8*len(data)),sharex=True,squeeze=False)
        for ax,r,z in zip(axes[:,0],selected,data):
            ax.plot(z['t_plot'],z['rate_plot'],lw=.65,color='#2166ac' if r is None else '#238b45')
            ax.set(title='BERSAGLIO SINTETICO' if r is None else r['task']['arm']+' — primo circuito, primo seme',ylabel='Rate (Hz)',ylim=(0,maxrate),xlim=(0,200))
        axes[-1,0].set_xlabel('Tempo dopo burn-in (s)');fig.tight_layout();fig.savefig(td/'prime_tracce.png',dpi=110);plt.close(fig)
        body='<nav><a href="../../APRI_QUI.html">Indice generale</a></nav><p>Questi sono dati sintetici indipendenti. Le simulazioni posterior non devono riprodurre gli stessi istanti casuali degli eventi. Il criterio di distanza usa tutte le 18 statistiche con lo stesso scaler originale.</p>'
        body+=picture('prime_tracce.png','Primi campioni in ordine, stessi assi')+picture('distribuzioni.png','Distribuzioni delle repliche, con numero di misure disponibili')
        body+='<h2>Ogni posterior: tutte le repliche e Top10 separate</h2><ul>'
        for key in [a for a in arms if a not in ['oracle','prior']]:
            relevant=[r for r in rr if r['task']['arm']==key]
            for ranked in [False,True]:model_gallery(out,td,key,obs,relevant,scale,ranked)
            body+=f'<li>{key}: <a href="{key}_in_ordine.html">tutte le repliche in ordine</a> · <a href="{key}_top10.html">Top10 per distanza</a></li>'
        body+='</ul>'
        (td/'APRI_QUI.html').write_text(page(f'Nuovo test {i:04d}',body),encoding='utf-8')
        targetlinks.append(f'<li><a href="targets/test_{i:04d}/APRI_QUI.html">Test {i:04d}</a> — N osservato={int(obs["features"][3])}, CV={num(obs["features"][7]) if valid(obs["features"],7) else "non disponibile"}</li>')
    marker='PROVA TECNICA RIDOTTA — NON RISULTATI SCIENTIFICI' if design['smoke'] else 'Esperimento sintetico nel prior locale a quattro parametri'
    body='<p class="note">'+marker+'</p><p>Dataset complessivi '+', '.join(map(str,sizes))+'. Validation originale fissa; tre inizializzazioni per dimensione. Nuovo test generato dopo i fit. Tutti i casi, inclusi quelli senza episodi o CV, restano nella verifica.</p>'
    body+=picture('confronto_globale.png','Apprendimento, copertura e confronto predittivo. Barre copertura: dispersione fra fit, non intervallo di confidenza della copertura.')
    body+='<h2>Risultati dei nove posterior</h2>'
    body+=table(['Modello','Train effettivo','NLL nuovo test','Copertura90% wE/wI/tauSTD/gSFA','Larghezza90% in coordinate prior'],[[key,len(models[key]['contract']['training_ids']),num(v['nll_logit_mean']),', '.join(num(x) for x in v['coverage']['0.9']),', '.join(num(x) for x in v['mean90_width_prior_units'])] for key,v in calibrations.items()])
    body+='<h2>Predizioni: leggere anche durata e assenza degli episodi</h2>'
    body+=table(['Condizione','Mediana distanze medie','Errore medio probabilita nessun episodio','Distanza durate (s), mediana','Bersagli con durata confrontabile'],[[key,num(v['median_target_mean_distance']),num(v['mean_abs_p_no_event_error']),num(v['median_duration_wasserstein_s']),v['n_targets_duration_available']] for key,v in summary['aggregate'].items()])
    body+='<p>La differenza media ampliato−piccolo nella distanza, prima mediata sui tre fit e poi sui bersagli, e '+num(summary['paired_large_minus_small']['mean'])+'. Valori negativi favoriscono il dataset ampliato. Il bootstrap e descrittivo per bersaglio; le repliche non sono casi indipendenti.</p>'
    body+='<p>CV e forma mancanti non sono valori biologicamente nulli. Le distanze delle distribuzioni disponibili vanno lette con le probabilita di disponibilita e di assenza degli episodi nel JSON. I parametri veri forniscono un controllo stocastico a campione finito.</p>'
    body+='<h2>Tracce e forme di tutti i bersagli selezionati per ID</h2><ol>'+''.join(targetlinks)+'</ol>'
    body+='<h2>Dati e limiti</h2><p>Il modello e il prior sono locali e sintetici. Nessuna inferenza sui dati Sara/iPSC o validazione del rilevatore v4.3 e eseguita. Una buona copertura con intervalli ampi non dimostra identificabilita. Le Top10 sono selezioni dichiarate, non accuratezza.</p>'
    body+='<p><a href="summary.json">Metriche complete</a> · <a href="numerics.json">Controllo numerico</a> · <a href="data/dataset.csv">Dataset ampliato CSV</a> · <a href="independent_test.csv">Nuovo test CSV</a> · <a href="inputs/design.json">Protocollo congelato</a></p>'
    (out/'APRI_QUI.html').write_text(page('Gigante SBI: confronto del dataset ampliato',body),encoding='utf-8')
