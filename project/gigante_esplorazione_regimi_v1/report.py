"""All-regime screening and fresh-seed confirmation; no best-trace-only verdict."""
from pathlib import Path
import csv,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from explore import read,score,artifacts

def fmt(x):return 'n.d.' if x is None else f'{x:.4g}'
def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
STYLE='body{font:17px system-ui;max-width:1500px;margin:30px auto;padding:0 20px;background:#f4f7fa;color:#203344}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}td,th{padding:8px;border:1px solid #bfcbd6;text-align:left}.warning{background:#ffe9c9;padding:15px}img{max-width:100%;height:auto}a{color:#075d95}code{overflow-wrap:anywhere}'
def page(path,title,body):Path(path).write_text('<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><h1>'+html.escape(title)+'</h1>'+body+'</html>',encoding='utf-8')

def summaries(rows,settings):
    output=[]
    parents=sorted(set(r.get('parent',r['key']) for r in rows))
    for parent in parents:
        group=[r for r in rows if r.get('parent',r['key'])==parent]
        for target in settings['targets']:
            good=[r for r in group if r['status']=='ok'];valid=[r for r in good if r['scores'][target['id']] is not None]
            row=dict(parent=parent,target=target['id'],n=len(group),technical_errors=len(group)-len(good),valid_score=len(valid),score_median=float(np.median([r['scores'][target['id']] for r in valid])) if valid else None)
            for label,index,flag in [('n_complete',3,None),('ibi',6,15),('cv',7,16),('duration',8,17),('height',9,17),('rise',10,17),('decay',11,17),('baseline',2,None)]:
                v=[r['features'][index] for r in good if flag is None or r['features'][flag]>0]
                row[label]=float(np.median(v)) if v else None;row[label+'_range']=[min(v),max(v)] if v else None
            ratio=[r['features'][2]/max(r['features'][9],1e-12) for r in good if r['features'][17]>0]
            row['baseline_height_ratio']=float(np.median(ratio)) if ratio else None;output.append(row)
    return output

def draw(axs,trace,shape,title,info,color):
    for ax,a,xlabel in [(axs[0],trace,'Tempo nella finestra (s)'),(axs[1],shape,'Tempo dal proprio picco (s)')]:
        ax.plot(a[:,0],a[:,1],color='.65',lw=.4,alpha=.6);ax.plot(a[:,0],a[:,2],color=color,lw=.8)
        ax.set(xlabel=xlabel,ylabel='Rate Hz (scala propria)');ax.grid(alpha=.15);ax.tick_params(labelsize=8)
    axs[0].set_title(title,fontsize=10,loc='left')
    for e in info['events']:axs[0].axvspan(e['onset_s'],e['end_s'],color=color,alpha=.09)
    complete=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    axs[1].set_title('Episodio vicino alla durata mediana' if complete else 'Nessun episodio completo: zoom al massimo',fontsize=9,loc='left');axs[1].axvline(0,color='.5',lw=.5,ls=':')

def comparison(path,out,settings,target,rows,title):
    c=settings['config'];h=c['bin_ms']/1000
    with np.load(out/'code'/target['observation_file'],allow_pickle=False) as z:y=z['rate_hz_per_channel']*target['gain']
    a=np.column_stack([1000*((np.arange(len(y))+1)*h+c['burn_s']),y,y]);_,info,_,_,trace,shape=artifacts(a,c)
    fig,axs=plt.subplots(len(rows)+1,2,figsize=(15,2.5*(len(rows)+1)),gridspec_kw={'width_ratios':[2,1]},squeeze=False)
    draw(axs[0],trace,shape,f"REALE {target['label']} | gain diagnostico fisso {target['gain']:.5g}",info,'#176b9c')
    for axes,row in zip(axs[1:],rows):
        if row['status']!='ok':
            axes[0].text(.1,.5,'Errore tecnico: '+row['error'],transform=axes[0].transAxes);continue
        with np.load(out/'results'/row['key']/'trace.npz',allow_pickle=False) as z:trace=z['trace'];shape=z['shape']
        draw(axes,trace,shape,f"Replica {row.get('repeat',0)+1}: {int(row['features'][3])} eventi | score {fmt(row['scores'][target['id']])}",row['detector'],'#ab510b')
    fig.suptitle(title+'\nTutti i quattro nuovi semi, in ordine; tempo invariato e scale proprie dichiarate',fontsize=12);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(path,dpi=110);plt.close(fig)

def render(out,settings,screen,confirmed,numerical,selection):
    out=Path(out);gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    good=[r for r in screen if r['status']=='ok'];bykey={r['key']:r for r in screen};summary=summaries(confirmed,settings)
    (out/'CONFIRMATION_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    fields=['key','group','status','w_exc','w_inh','tau_STD','g_SFA','nu_ext','tau_SFA','u_STD','tau_E','n_complete','n_complete_relative_threshold','ibi','cv','duration','baseline','height']+[t['id']+'_score' for t in settings['targets']]
    with (out/'SCREEN_ALL.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for r in screen:
            row=dict(key=r['key'],group=r['group'],status=r['status'],**dict(zip(settings['config']['free'],r['theta'])))
            if r['status']=='ok':
                f=r['features'];row.update(n_complete=f[3],n_complete_relative_threshold=r['relative_threshold_features'][3],ibi=f[6] if f[15] else None,cv=f[7] if f[16] else None,duration=f[8] if f[17] else None,baseline=f[2],height=f[9] if f[17] else None)
                row.update({t['id']+'_score':r['scores'][t['id']] for t in settings['targets']})
            writer.writerow(row)
    groups=['control','ofat','sobol4','sobol8'];colors=['#252a34','#e5a10d','#1b759c','#27845f']
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    for group,color in zip(groups,colors):
        rs=[r for r in good if r['group']==group];shape=[r for r in rs if r['features'][17]>0]
        axs[0].scatter([r['features'][3] for r in rs],[r['features'][2] for r in rs],s=17,alpha=.6,color=color,label=f'{group}, n={len(rs)}')
        axs[1].scatter([r['features'][3] for r in shape],[r['features'][2]/r['features'][9] for r in shape],s=17,alpha=.6,color=color,label=group)
    for t in settings['targets']:
        f=t['features'];axs[0].scatter(f[3],f[2],marker='*',s=180,label=t['label']);axs[1].scatter(f[3],f[2]/f[9],marker='*',s=180,label=t['label'])
    axs[0].set(xlabel='Eventi completi / 200 s',ylabel='Fondo mediano (Hz, gain dei reali dichiarato)',yscale='symlog',title='Tutti gli screening validi tecnicamente')
    axs[1].set(xlabel='Eventi completi / 200 s',ylabel='Fondo / altezza episodio (adimensionale)',yscale='symlog',title='Solo tracce con episodi completi')
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(gallery/'REGIMI.png',dpi=125);plt.close(fig)
    fig,axs=plt.subplots(4,2,figsize=(13,13))
    baseline=bykey['control_reference']
    for ax,name in zip(axs.flat,settings['config']['free']):
        rr=sorted([r for r in good if r['group']=='ofat' and r['changed']==name],key=lambda r:r['factor'])
        xy=[(r['factor'],r['features'][3]) for r in rr]
        if baseline['status']=='ok':xy.append((1.,baseline['features'][3]))
        xy=sorted(xy);ax.plot([x for x,y in xy],[y for x,y in xy],'o-',lw=.8)
        for target in settings['targets']:ax.axhline(target['features'][3],ls='--',lw=.7,label=target['id'])
        ax.set(title=name,xlabel='Fattore rispetto al riferimento',ylabel='Eventi / 200 s');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Un parametro alla volta: un solo seed/punto, variazione casuale inclusa');fig.tight_layout(rect=(0,0,1,.98));fig.savefig(gallery/'SENSIBILITA.png',dpi=110);plt.close(fig)
    body='<p class="warning">Esplorazione del generatore: nessun training e nessun utilizzo del posterior fuori dal suo prior. I parametri aggiuntivi sono scelte diagnostiche. I reali hanno gain fissato dal pilota: la somiglianza di altezza non è una verifica indipendente. Gli episodi di rate non certificano sincronia MEA.</p>'
    body+='<p>Screening completo: 323 configurazioni, inclusi tre controlli. Conferma di candidati selezionati su due reali, con quattro nuovi semi ciascuno; controllo dt separato. Le due registrazioni non sono un test sperimentale indipendente.</p><img src="gallery/REGIMI.png" alt="Mappa dei regimi"><img src="gallery/SENSIBILITA.png" alt="Variazioni di un parametro">'
    body+=table(['Gruppo','Totali','Errori tecnici','Con forma','Con IBI/CV'],[[g,len([r for r in screen if r['group']==g]),sum(r['status']!='ok' for r in screen if r['group']==g),sum(r['features'][17]>0 for r in good if r['group']==g),sum(r['features'][16]>0 for r in good if r['group']==g)] for g in groups])
    body+='<p>Score: distanza esplorativa su tempi e fondo relativo, più piccolo è meglio. Il requisito di disponibilità del CV esclude i casi con meno di tre episodi completi; sono comunque nel CSV. Altezza e massimi secondari non entrano nello score. La D a 18 feature del vecchio training è salvata separatamente.</p>'
    for target in settings['targets']:
        targetid=target['id'];keys=selection['top3_by_target'][targetid];body+='<h2>'+html.escape(target['label'])+'</h2>'
        body+=table(['Ingresso','Eventi','IBI s','CV','Durata s','Fondo / altezza'],[['Reale, gain fissato',target['features'][3],fmt(target['features'][6]),fmt(target['features'][7]),fmt(target['features'][8]),fmt(target['features'][2]/target['features'][9])]])
        show=['control_reference',target['old_control']]+[k for k in keys if k not in ['control_reference',target['old_control']]]
        body+=table(['Configurazione','Gruppo','Score screening','Score mediano nuovi semi','Score disponibili / 4','Eventi mediana [min,max]','IBI s','CV','Durata s','Fondo / altezza'],[[k,bykey[k]['group'],fmt(bykey[k].get('scores',{}).get(targetid)),fmt(s['score_median']),f"{s['valid_score']}/{s['n']}",f"{fmt(s['n_complete'])} {s['n_complete_range']}",fmt(s['ibi']),fmt(s['cv']),fmt(s['duration']),fmt(s['baseline_height_ratio'])] for k in show for s in summary if s['parent']==k and s['target']==targetid])
        for key in show:
            rows=[r for r in confirmed if r['parent']==key];image=targetid+'__'+key+'.png'
            comparison(gallery/image,out,settings,target,rows,target['label']+' | '+key)
            body+='<details><summary>'+html.escape(key)+' — tutti i nuovi semi e parametri</summary>'+table(['Parametro','Valore'],[[n,fmt(v)] for n,v in zip(settings['config']['free'],bykey[key]['theta'])])+f'<a href="gallery/{image}"><img src="gallery/{image}" loading="lazy" alt="Reale e tutte le quattro simulazioni"></a></details>'
    body+='<h2>Sensibilità al passo numerico</h2><p>Quattro semi a dt 0,05 ms e tre nuovi semi a ciascun altro dt. Confronto descrittivo: tre repliche non certificano convergenza; non confrontare traiettorie casuali punto per punto.</p>'
    nr=[]
    for parent in selection['numerical_ids']:
        for dt in [.025,.05,.1]:
            rr=[r for r in (confirmed if dt==.05 else numerical) if r['parent']==parent and r['dt_ms']==dt];ok=[r for r in rr if r['status']=='ok']
            nr.append([parent,dt,len(rr),len(rr)-len(ok),fmt(float(np.median([r['features'][3] for r in ok]))) if ok else None,fmt(float(np.median([r['features'][8] for r in ok if r['features'][17]]))) if any(r['features'][17] for r in ok) else None])
    body+=table(['Configurazione','dt ms','Semi','Errori','Eventi mediani','Durata mediana s'],nr)
    body+='<h2>Riproducibilità</h2><ul>'+''.join(f'<li><a href="{path}">{path}</a></li>' for path in ['RESULT.json','SCREEN_ALL.csv','SCREEN_RESULTS.json','SELECTION.json','CONFIRMATION.json','CONFIRMATION_SUMMARY.json','NUMERICAL.json','code/SETTINGS.json','code/SCREEN_PLAN.json'])+'</ul>'
    body+='<p>Motivazione teorica: <a href="https://doi.org/10.1371/journal.pcbi.1004547">Gigante et al. 2015</a>. Il ramo ringing con SFA e ingresso sovralineare è quello del codice esteso fornito dall’utente. Gli intervalli esplorati non sono range fisiologici dimostrati.</p>'
    page(out/'APRI_QUI.html','Esplorazione dei regimi Gigante: frequenza, fondo e forma',body)
