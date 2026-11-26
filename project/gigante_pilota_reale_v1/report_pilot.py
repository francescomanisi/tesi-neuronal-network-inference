"""Readable full-trace and whole-event galleries, including absent events and failures."""
from __future__ import annotations
import html,math
from pathlib import Path
import numpy as np
import pilot_core as p
import calibration as cal

def esc(x):return html.escape(str(x),quote=True)
STYLE='body{font:17px system-ui;max-width:1450px;margin:30px auto;padding:0 20px;color:#203044;background:#f4f7fa}img{width:100%;height:auto;background:white}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px;border:1px solid #cbd5df;text-align:left}.warning{background:#ffebce;padding:15px}.ok{background:#e2f3ed;padding:15px}a{color:#075f9c}details{margin:12px 0}code{overflow-wrap:anywhere}nav{margin:20px 0}'
def page(path,title,body):
    Path(path).write_text('<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+STYLE+'</style><h1>'+esc(title)+'</h1>'+body+'</html>',encoding='utf-8')
def table(headers,rows):return '<table><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</table>'
def fmt(v):return 'non disponibile' if v is None else f'{v:.4g}'
def plt_module():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def load_trace(out,key):
    with np.load(out/'simulations'/key/'trace.npz',allow_pickle=False) as z:return z['trace'],z['shape']

def draw_pair(axs,trace,shape,label,info,color):
    for ax,a,xlabel in [(axs[0],trace,'Tempo nella finestra (s)'),(axs[1],shape,'Tempo dal proprio picco (s)')]:
        ax.plot(a[:,0],a[:,1],color='.7',lw=.45,alpha=.65,label='rate, bin 10 ms per figura' if ax is axs[0] else 'rate, bin 2 ms')
        ax.plot(a[:,0],a[:,2],color=color,lw=.8,label='smussato sigma 10 ms')
        ax.set(xlabel=xlabel,ylabel='Rate (Hz, scala propria)');ax.grid(alpha=.15);ax.tick_params(labelsize=8)
    for ev in info['events']:axs[0].axvspan(ev['onset_s'],ev['end_s'],alpha=.1,color=color)
    axs[0].set_title(label,loc='left',fontsize=10)
    complete=sum(not x['left_censored'] and not x['right_censored'] for x in info['events'])
    axs[1].set_title('Episodio completo vicino alla durata mediana' if complete else 'Nessun episodio completo: zoom al massimo del rate',loc='left',fontsize=9)
    axs[1].axvline(0,color='.5',ls=':',lw=.6)

def gallery_plot(path,out,obs,rows,title):
    plt=plt_module();fig,axs=plt.subplots(len(rows)+1,2,figsize=(15,2.4*(len(rows)+1)),gridspec_kw={'width_ratios':[2,1]},squeeze=False)
    draw_pair(axs[0],*obs[:2],obs[2],obs[3],'#176ba0')
    for ax,row in zip(axs[1:],rows):
        trace,shape=load_trace(out,row['key']);record=p.read(out/'simulations'/row['key']/'result.json')
        label=f"{row['arm']} | draw {row['draw']+1}, replica {row['repeat']+1} | D={row['distance']:.3f} | {int(row['n_complete'])} episodi completi"
        draw_pair(ax,trace,shape,label,record['detector'],'#b14c0c' if row['arm']=='raw' else '#18805b')
    fig.suptitle(title+'\nTempi invariati, picchi allineati solo nello zoom; scale verticali proprie dichiarate',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(path,dpi=110);plt.close(fig)

def render(out,failed=False):
    out=Path(out);gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    if failed:
        failure=p.read(out/'failure.json') if (out/'failure.json').exists() else {'error':'Leggere i log Slurm'}
        page(out/'APRI_QUI.html','Pilota interrotto', '<p class="warning">Errore tecnico: nessun esito negativo viene convertito in assenza di burst.</p><pre>'+esc(failure.get('traceback',failure))+'</pre>');return
    spec=p.read(out/'inputs/contract.json');metrics=p.read(out/'audit_metrics.json');correction=p.read(out/'correction.json');ppc=p.read(out/'ppc_results.json');contexts=p.read(out/'PPC_PLAN.json')['contexts'];result=p.read(out/'RESULT.json')
    prefix='SMOKE TECNICO - ' if spec['smoke'] else ''
    links=[];c=spec['config'];targets={t['id']:t for t in spec['targets']}
    intro='<p class="warning">Prova esplorativa su dati MEA. Nessun riaddestramento. Lo stesso estrattore di rate del training (non v4.3) viene usato per osservazioni e simulazioni. Le scale normalizzate impongono l\'altezza; non validano l\'ampiezza biologica. Le migliori dieci sono una selezione: consultare anche tutte le repliche.</p>'
    if spec['smoke']:intro='<p class="warning"><b>SMOKE: verifica tecnica ridotta, nessuna conclusione scientifica sulla calibrazione.</b></p>'+intro
    for target in spec['targets']:
        with np.load(out/'inputs/real'/target['id']/'observation.npz',allow_pickle=False) as z:y=z['rate_hz_per_channel'];occ=z['active_channels_100ms']
        from real_data import observed_array
        _,info,trace,shape=p.trace_artifact(observed_array(y,1.,c),c)
        plt=plt_module();fig,axs=plt.subplots(2,1,figsize=(15,5));axs[0].plot(trace[:,0]+target['start_s'],trace[:,1],color='.7',lw=.4);axs[0].plot(trace[:,0]+target['start_s'],trace[:,2],color='#176ba0',lw=.7)
        axs[0].set(ylabel='Hz / canale (tutti i canali)',title=f"{target['label']} | {target['n_channels']} canali, inclusi quelli silenti",xlabel='Tempo assoluto nella registrazione (s)')
        axs[1].plot(np.arange(len(occ))*.1+target['start_s'],occ,lw=.7);axs[1].set(xlabel='Tempo assoluto (s)',ylabel='Canali attivi / bin 100 ms',ylim=(0,target['n_channels']))
        fig.tight_layout();image=target['id']+'_REALE.png';fig.savefig(gallery/image,dpi=110);plt.close(fig)
        body='<a href="../APRI_QUI.html">Indice</a>'+intro+f'<img src="{image}" alt="Rate reale e canali attivi">'
        body+=f"<p>Finestra prefissata {target['start_s']:g}–{target['start_s']+200:g} s. Rate = spike / (numero di canali × 0,002 s). È un rate per elettrodo, non un rate per neurone né una misura separata E/I. Taglio dichiarato da 200,1 a 200 s.</p>"
        body+=table(['Scenario','Gain imposto','OOD','Episodi completi','Nota'],[[sc['id'],fmt(sc['gain']),sc['ood']['warning'],int(sc['features'][3]),'altezza imposta' if sc['height_information_used_for_normalization'] else 'scala per canale originale'] for sc in target['scenarios']])
        body+='<ul>'+''.join(f'<li><a href="{target["id"]}__{sc["id"]}.html">Confronti {sc["id"]}</a></li>' for sc in target['scenarios'])+'</ul>'
        page(gallery/(target['id']+'.html'),prefix+target['label'],body);links.append((target['label'],f'gallery/{target["id"]}.html'))
    summaries=[]
    for context in contexts:
        if context['kind']=='real':
            target=targets[context['target']];scene=context['scene']
            with np.load(out/'inputs/real'/target['id']/'observation.npz',allow_pickle=False) as z:y=z['rate_hz_per_channel']
            from real_data import observed_array
            _,info,trace,shape=p.trace_artifact(observed_array(y,scene['gain'],c),c)
            obs=(trace,shape,f"REALE {target['label']} | gain esplicito {scene['gain']:.5g}",info)
            detail='<p class="warning">'+('INGRESSO OOD: distanza dal training oltre il riferimento 95%. ' if scene['ood']['warning'] else 'La distanza rientra nel riferimento; questo non valida il modello osservativo. ')+esc(scene['warning'])+'</p>'
            detail+=table(['Distanza dal training','Riferimento 95%','Feature fuori range'],[[fmt(scene['ood']['nearest_train_distance']),fmt(scene['ood']['reference95']),', '.join(spec['feature_names'][i] for i in scene['ood']['features_outside_train_marginal_range'])]])
        else:
            trace,shape=load_trace(out,context['observed_key']);r=p.read(out/'simulations'/context['observed_key']/'result.json');obs=(trace,shape,'SINTETICO tenuto fuori dalla calibrazione',r['detector']);detail='<p>Uno dei primi casi audit prefissati; nessuna selezione sulla distanza.</p>'
        body='<a href="../APRI_QUI.html">Indice</a>'+intro+detail
        body+='<p>La traccia superiore è sempre il dato di ingresso. A sinistra tutti i 200 secondi; a destra un episodio scelto con regola fissa. Le simulazioni restano nel rate nativo del modello. Zero negli slot delle feature mancanti è una convenzione accompagnata dalle tre flag di disponibilità.</p>'
        body+=table(['Feature','Ingresso'],[[n,fmt(v)] for n,v in zip(p.NAMES,context['features'])])
        for arm in ['raw','corrected']:
            group=[x for x in ppc if x['context']==context['id'] and x['arm']==arm];ordered=sorted(group,key=lambda x:(x['draw'],x['repeat']));ranked=sorted(group,key=lambda x:(x['distance'],x['draw'],x['repeat']))[:10]
            body+='<h2>'+('Posterior originale (miscela di tre reti)' if arm=='raw' else 'Nube con espansione empirica marginale')+'</h2>'
            body+=f"<p>{len(group)} repliche. Mediana D={np.median([x['distance'] for x in group]):.4g}. Con forma disponibile {sum(x['has_shape'] for x in group)}/{len(group)}; con IBI {sum(x['has_ibi'] for x in group)}/{len(group)}; con CV {sum(x['has_cv'] for x in group)}/{len(group)}.</p>"
            for mode,items in [('TUTTE_IN_ORDINE',ordered),('TOP10_SELEZIONATE',ranked)]:
                body+='<h3>'+mode.replace('_',' ')+'</h3>'
                body+=table(['Posizione','Draw','Replica','Distanza','Eventi','Altezza','IBI','CV'],[[i+1,x['draw']+1,x['repeat']+1,fmt(x['distance']),int(x['n_complete']),fmt(x['height_hz']),fmt(x['ibi_mean_s']),fmt(x['ibi_cv'])] for i,x in enumerate(items)])
                for start in range(0,len(items),6):
                    name=f"{context['id']}_{arm}_{mode}_{start//6+1}.png"
                    gallery_plot(gallery/name,out,obs,items[start:start+6],prefix+context['label']+' | '+arm+' | '+mode+f' | posizioni {start+1}–{min(start+6,len(items))}')
                    body+=f'<a href="{name}"><img src="{name}" loading="lazy" alt="Confronto reale simulato, intera traccia e zoom"></a>'
            summaries.append([context['id'],arm,len(group),fmt(np.median([x['distance'] for x in group])),sum(x['has_shape'] for x in group),sum(x['has_cv'] for x in group)])
        page(gallery/(context['id']+'.html'),prefix+context['label'],body)
        if context['kind']!='real':links.append((context['label'],'gallery/'+context['id']+'.html'))
    plt=plt_module();fig,axs=plt.subplots(1,2,figsize=(13,4))
    for arm,color,offset in [('raw','#b14c0c',-.08),('corrected','#18805b',.08)]:
        vals=np.array(metrics[arm]['coverage']['0.9']);ci=np.array(metrics[arm]['coverage_wilson95']['0.9']);x=np.arange(4)+offset
        axs[0].errorbar(x,vals,yerr=np.vstack([vals-ci[:,0],ci[:,1]-vals]),fmt='o',color=color,label=arm)
        axs[1].plot(np.arange(4),metrics[arm]['mean90_width_prior_units'],'o-',color=color,label=arm)
    axs[0].axhline(.9,color='.4',ls='--');axs[0].set(ylabel='Copertura marginale 90% ± Wilson 95%',ylim=(0,1.03))
    axs[1].set(ylabel='Ampiezza media intervallo 90% / range del prior')
    for ax in axs:ax.set_xticks(range(4),list(c['free']));ax.legend();ax.grid(alpha=.2)
    fig.suptitle(prefix+f"Audit indipendente: {metrics['n_audit']} casi, correzione stimata su altri {metrics['n_calibration']}");fig.tight_layout();fig.savefig(gallery/'AUDIT.png',dpi=130);plt.close(fig)
    body=intro+f"<p>{result['simulations']} simulazioni C totali; {result['new_simulations']} nuove in questa invocazione e {result['cached_simulations']} riprese da cache. Tre checkpoint già addestrati su {spec['source_training_n']} circuiti ciascuno, stessi circuiti e seed di training differenti. Non è stato creato un nuovo training set.</p>"
    body+='<h2>1. Calibrazione sintetica separata dal controllo</h2><img src="gallery/AUDIT.png" alt="Copertura audit e ampiezza degli intervalli">'
    body+=table(['Parametro','Fattore in logit','Copertura 90% originale','Copertura corretta','Saturazione correzione audit'],[[n,fmt(correction['factors'][i]),fmt(metrics['raw']['coverage']['0.9'][i]),fmt(metrics['corrected']['coverage']['0.9'][i]),fmt(metrics['saturation_per_parameter'][i])] for i,n in enumerate(c['free'])])
    body+='<p>Espansione empirica delle marginali, non un nuovo posterior bayesiano esatto. Il controllo con pochi casi ha incertezza ampia; non garantisce copertura congiunta, condizionale o sui dati MEA. La correzione può allargare l\'incertezza e peggiorare le singole simulazioni.</p><h2>2. Dati reali e confronti predittivi</h2><ul>'
    body+=''.join('<li><a href="'+url+'">'+esc(label)+'</a></li>' for label,url in links)+'</ul>'
    body+=table(['Ingresso','Nube','Repliche','Mediana D (tutte)','Forma presente','CV presente'],summaries)
    body+='<p>D è una distanza sulle statistiche standardizzate, non una probabilità di correttezza né una somiglianza morfologica completa. Usare tutte le repliche per giudicare il posterior; le Top10 mostrano solo i casi selezionati migliori.</p>'
    body+='<h2>File verificabili</h2><ul>'+''.join(f'<li><a href="{file}">{file}</a></li>' for file in ['inputs/contract.json','inputs/plan.json','correction.json','audit_metrics.json','posterior_samples.csv','ppc_results.csv','PPC_PLAN.json','RESULT.json','environment.json'])+'</ul>'
    page(out/'APRI_QUI.html',prefix+'Pilota Gigante: calibrazione e simulazioni sui dati reali',body)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--failure',action='store_true');a=ap.parse_args();render(a.out,a.failure)
