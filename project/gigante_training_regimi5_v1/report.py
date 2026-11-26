"""Common evaluator, readable real/simulation galleries and explicit limitations."""
import html,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as c

STYLE='body{font:17px system-ui;max-width:1500px;margin:30px auto;padding:0 20px;background:#f4f7fa;color:#203344}img{width:100%;height:auto;background:white}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}td,th{padding:8px;border:1px solid #c5d0da;text-align:left}.warning{padding:15px;background:#ffebce}a{color:#075e98}details{margin:15px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
LABEL={'legacy4':'Vecchio Gigante 4D, 18 statistiche','base18':'Nuovo 5D, 18 statistiche','forma37':'Nuovo 5D, 18 statistiche + 19 punti di forma','prior':'Campioni del prior 5D','oracle':'Nuovi semi ai parametri veri'}
COLOR={'legacy4':'#707781','base18':'#b26018','forma37':'#138263','prior':'#8772a4','oracle':'#4f7fa1'}
def fmt(x):return 'n.d.' if x is None else f'{x:.4g}'
def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table>'
def page(path,title,body):Path(path).write_text('<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><h1>'+html.escape(title)+'</h1>'+body+'</html>',encoding='utf-8')
def fallback(out,message,detail):
    page(Path(out)/'APRI_QUI.html','Training regimi 5D: controllo richiesto','<p class="warning">'+html.escape(message)+'</p><pre>'+html.escape(json.dumps(detail,indent=2))+'</pre>')

def load_plot(out,key):
    row=c.read(out/'rows'/key/'row.json')
    with np.load(out/'rows'/key/'trace.npz',allow_pickle=False) as z:return row,z['trace'],z['shape']

def draw(axes,trace,shape,info,title,color):
    for ax,a,label in [(axes[0],trace,'Tempo nella finestra (s)'),(axes[1],shape,'Tempo dal proprio picco (s)')]:
        ax.plot(a[:,0],a[:,1],color='.65',lw=.4,alpha=.6);ax.plot(a[:,0],a[:,2],color=color,lw=.8)
        ax.set(xlabel=label,ylabel='Rate Hz, scala propria');ax.grid(alpha=.15);ax.tick_params(labelsize=8)
    for event in info['events']:axes[0].axvspan(event['onset_s'],event['end_s'],color=color,alpha=.08)
    axes[0].set_title(title,loc='left',fontsize=10)
    good=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    axes[1].set_title('Episodio vicino alla durata mediana' if good else 'Nessun episodio completo: massimo del rate',loc='left',fontsize=9);axes[1].axvline(0,color='.5',ls=':',lw=.6)

def montage(path,out,observation,rows,title):
    fig,axes=plt.subplots(len(rows)+1,2,figsize=(15,2.4*(len(rows)+1)),gridspec_kw={'width_ratios':[2,1]},squeeze=False)
    limits=[(observation['shape'][0,0],observation['shape'][-1,0])]
    draw(axes[0],observation['trace'],observation['shape'],observation['detector'],observation['label'],'#146da5')
    for ax,r in zip(axes[1:],rows):
        raw,trace,shape=load_plot(out,r['key']);draw(ax,trace,shape,raw['detector'],f"{r['arm']} | draw {r['draw']+1}, replica {r['repeat']+1} | D37={r['D37']:.3f} | {int(r['n_complete'])} eventi",COLOR[r['arm']]);limits.append((shape[0,0],shape[-1,0]))
    for ax in axes[:,1]:ax.set_xlim(min(x[0] for x in limits),max(x[1] for x in limits))
    fig.suptitle(title+'\nTempi fisici invariati, picchi allineati solo nello zoom; scale verticali proprie',fontsize=12);fig.tight_layout(rect=(0,0,1,.97));fig.savefig(path,dpi=110);plt.close(fig)

def group_stats(group):
    def med(name):
        values=[r[name] for r in group if r[name] is not None];return float(np.median(values)) if values else None
    return dict(n=len(group),D37=med('D37'),D18=med('D18'),Dprofile=med('Dprofile'),events=med('n_complete'),ibi=med('ibi'),cv=med('cv'),duration=med('duration'),has_shape=sum(r['has_shape'] for r in group),has_cv=sum(r['has_cv'] for r in group))

def render(out):
    out=Path(out);contract,plan,_=c.bundle(out);ppc=c.read(out/'PPC_PLAN.json');results=c.read(out/'PPC_RESULTS.json');run=c.read(out/'RESULT.json');gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    prefix='SMOKE TECNICO — ' if plan['smoke'] else ''
    warning='<p class="warning">Due posterior nuovi sullo stesso prior 5D e sugli stessi dati. Questi reali sono casi di sviluppo: la loro somiglianza non è una validazione indipendente. Il gain è congelato dal pilota precedente; l’ampiezza biologica non è validata. Il rilevatore è quello di rate del modello, non v4.3. Aggiungere statistiche di forma non garantisce forme che il generatore non produce.</p>'
    if plan['smoke']:warning='<p class="warning"><b>SMOKE con dataset piccolo e otto epoch: verifica tecnica, nessun risultato scientifico sul training.</b></p>'+warning
    realood=c.read(out/'REAL_OOD.json');summary=[];links=[];synthetic=[]
    for context in ppc['contexts']:
        key=context['id'];group=[r for r in results if r['context']==key]
        if context['kind']=='real':
            scene=context['scene'];target=context['target']
            with np.load(out/'inputs/real'/target/(scene['id']+'.npz'),allow_pickle=False) as z:obs=dict(trace=z['trace'],shape=z['shape'],detector=scene['detector'],label=f"REALE {context['label']} | gain esplicito {scene['gain']:.5g}")
            title=context['label']+' | '+scene['id'];arms=['legacy4','base18','forma37']
        else:
            raw,trace,shape=load_plot(out,context['observed_row']);obs=dict(trace=trace,shape=shape,detector=raw['detector'],label='SINTETICO test indipendente, parametri noti')
            title=context['id']+' | '+context['subset'];arms=['oracle','prior','base18','forma37']
        body='<a href="../APRI_QUI.html">Indice</a>'+warning
        body+='<p>Sinistra: 200 s completi; destra: episodio completo vicino alla durata mediana. Le statistiche usano bin 2 ms; le sole figure complete aggregano a 10 ms. Le coordinate relative della forma sono usate nei descrittori e nel grafico di profilo, senza riscalare il tempo delle tracce.</p>'
        statrows=[]
        for arm in arms:
            rr=[r for r in group if r['arm']==arm];stats=group_stats(rr)
            statrows.append([LABEL[arm],stats['n'],fmt(stats['D37']),fmt(stats['D18']),fmt(stats['Dprofile']),fmt(stats['events']),fmt(stats['ibi']),fmt(stats['cv']),fmt(stats['duration']),f"{stats['has_shape']}/{stats['n']}"])
            summary.append(dict(context=key,kind=context['kind'],arm=arm,**stats))
            if context['kind']=='synthetic':synthetic.append(dict(context=key,subset=context['subset'],arm=arm,**stats))
        body+=table(['Braccio','Repliche','Mediana D37','D18','D profilo','Eventi','IBI s','CV','Durata s','Forma disponibile'],statrows)
        if context['kind']=='real':
            body+=table(['Braccio','Distanza al training','Riferimento validation95','OOD','Feature fuori range'],[[LABEL[arm],fmt(realood[arm]['targets'][key]['distance']),fmt(realood[arm]['targets'][key]['validation95']),realood[arm]['targets'][key]['warning'],', '.join(realood[arm]['targets'][key]['outside_feature_names'])] for arm in arms])
            fig,ax=plt.subplots(figsize=(10,4));observed=np.asarray(context['features'])
            if observed[17]>0:ax.plot(c.PHASE,observed[18:],color='#146da5',lw=2,label='Reale, profilo mediano')
            for arm in arms:
                rr=[r for r in group if r['arm']==arm];profiles=[]
                for r in rr:
                    v=np.asarray(c.read(out/'rows'/r['key']/'row.json')['features'])
                    if v[17]>0:profiles.append(v[18:])
                if profiles:
                    profiles=np.asarray(profiles);lo,med,hi=np.quantile(profiles,[.25,.5,.75],axis=0);ax.plot(c.PHASE,med,color=COLOR[arm],label=arm+f' ({len(profiles)}/{len(rr)} con forma)');ax.fill_between(c.PHASE,lo,hi,color=COLOR[arm],alpha=.1)
            ax.set(xlabel='Frazione della durata dell’episodio (descrittore, non tempo fisico)',ylabel='Rate sopra baseline / altezza propria',ylim=(-.03,1.03),title='Profilo mediano; banda IQR tra repliche con forma disponibile');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();name=key+'_PROFILI.png';fig.savefig(gallery/name,dpi=125);plt.close(fig);body+=f'<img src="{name}" alt="Confronto dei descrittori di forma">'
        # All real replications and separate Top10. Synthetic images on first four
        # declared targets only; statistics/traces for every target remain available.
        show_images=context['kind']=='real' or context in ppc['contexts'][:4]
        for arm in arms:
            rr=[r for r in group if r['arm']==arm];body+='<h2>'+html.escape(LABEL[arm])+'</h2>'
            modes=[('TUTTE_IN_ORDINE',sorted(rr,key=lambda r:(r['draw'],r['repeat'])))]
            if context['kind']=='real':modes.append(('TOP10_SELEZIONATE',sorted(rr,key=lambda r:(r['D37'],r['draw'],r['repeat']))[:10]))
            for mode,items in modes:
                body+='<h3>'+mode.replace('_',' ')+'</h3>'+table(['Posizione','Draw','Replica','D37','D profilo','Eventi','IBI s','CV','Durata s'],[[i+1,r['draw']+1,r['repeat']+1,fmt(r['D37']),fmt(r['Dprofile']),int(r['n_complete']),fmt(r['ibi']),fmt(r['cv']),fmt(r['duration'])] for i,r in enumerate(items)])
                if show_images:
                    for start in range(0,len(items),6):
                        name=f'{key}_{arm}_{mode}_{start//6+1}.png';montage(gallery/name,out,obs,items[start:start+6],prefix+title+' | '+arm+' | '+mode+f' | posizioni {start+1}–{min(start+6,len(items))}');body+=f'<a href="{name}"><img src="{name}" loading="lazy" alt="Ingresso e tutte le repliche in ordine"></a>'
        page(gallery/(key+'.html'),prefix+title,body);links.append((title,'gallery/'+key+'.html',context['kind']))
    c.write_json(out/'PPC_SUMMARY.json',summary);c.write_json(out/'SYNTHETIC_SUMMARY.json',synthetic)
    audit={arm:c.read(out/'audit'/arm/'metrics.json')['metrics'] for arm in ['base18','forma37']}
    fig,axes=plt.subplots(1,2,figsize=(14,4))
    for offset,arm in [(-.08,'base18'),(.08,'forma37')]:
        values=np.asarray(audit[arm]['coverage']['0.9']);ci=np.asarray(audit[arm]['coverage_wilson95']['0.9']);axes[0].errorbar(np.arange(5)+offset,values,yerr=np.stack([values-ci[:,0],ci[:,1]-values]),fmt='o',color=COLOR[arm],label=arm)
        axes[1].plot(np.arange(5),audit[arm]['mean90_width_prior_units'],'o-',color=COLOR[arm],label=arm)
    axes[0].axhline(.9,color='.4',ls='--');axes[0].set(ylabel='Copertura 90% ± Wilson95',ylim=(0,1.03));axes[1].set(ylabel='Ampiezza intervallo90 / range prior')
    for ax in axes:ax.set_xticks(range(5),list(contract['config']['free']));ax.legend();ax.grid(alpha=.2)
    fig.suptitle(prefix+'Audit test IID: informatività e calibrazione sono proprietà distinte');fig.tight_layout();fig.savefig(gallery/'AUDIT.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,4))
    for ax,arm in zip(axes,['base18','forma37']):
        for seed in plan['train_seeds']:
            history=c.read(out/'models'/f'{arm}_s{seed}'/'training.json')['history'];ax.plot([x['epoch'] for x in history],[x['validation_nll_logit'] for x in history],label=str(seed))
        ax.set(title=arm,xlabel='Epoch',ylabel='NLL validation in coordinate logit');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(gallery/'LEARNING.png',dpi=125);plt.close(fig)
    body=warning+f"<p>{run['n_simulations']} simulazioni C; sei nuovi fit, tre per braccio. Dataset: {plan['split_counts']}. Stesso prior, stesso split e stesso ottimizzatore. I vecchi punti 4D non sono stati inseriti nel training 5D.</p>"
    body+='<h2>Training e audit sintetico</h2><img src="gallery/LEARNING.png" alt="Curve di validation"><img src="gallery/AUDIT.png" alt="Copertura e larghezza degli intervalli">'
    body+=table(['Braccio','Test IID','NLL miscela logit','NLL prior logit','MAE mediana / range prior','Ampiezza90 / range prior'],[[arm,audit[arm]['n_cases'],fmt(audit[arm]['mixture_mean_nll_logit']),fmt(audit[arm]['prior_mean_nll_logit']),', '.join(fmt(x) for x in audit[arm]['mean_abs_median_error_prior_units']),', '.join(fmt(x) for x in audit[arm]['mean90_width_prior_units'])] for arm in ['base18','forma37']])
    body+='<p>NLL confrontabile tra i due nuovi bracci: stesso spazio parametrico 5D e stessi test. Non confrontare questi valori con la vecchia NLL 4D. Copertura non significa accuratezza biologica. Nessun seed migliore scelto dopo il test e nessuna espansione artificiale degli intervalli.</p>'
    body+='<h2>Verifica predittiva sintetica</h2>'
    ag=[]
    for subset in ['iid','burst_cv_subset']:
        for arm in ['oracle','prior','base18','forma37']:
            rr=[r for r in synthetic if r['subset']==subset and r['arm']==arm]
            if rr:ag.append([subset,arm,len(rr),fmt(float(np.mean([r['D37'] for r in rr]))),fmt(float(np.mean([r['has_shape']/r['n'] for r in rr])))])
    body+=table(['Gruppo bersagli','Braccio','Bersagli','Media delle mediane D37','Frazione con forma'],ag)
    body+='<p>Gruppo IID e sottogruppo con burst/CV sono separati; i semi dello stesso circuito non sono bersagli indipendenti. Oracle = nuovi semi ai parametri veri, con variabilità residua: non è un minimo teorico della distanza.</p>'
    body+='<h2>Dati reali: tutte le repliche e Top10</h2><ul>'+''.join(f'<li><a href="{url}">{html.escape(title)}</a></li>' for title,url,kind in links if kind=='real')+'</ul>'
    body+=table(['Ingresso','Braccio','Repliche','Mediana D37','D18','D profilo','Eventi','Durata s','Forma presente'],[[r['context'],r['arm'],r['n'],fmt(r['D37']),fmt(r['D18']),fmt(r['Dprofile']),fmt(r['events']),fmt(r['duration']),f"{r['has_shape']}/{r['n']}"] for r in summary if r['kind']=='real'])
    body+='<details><summary>Tutti i bersagli sintetici</summary><ul>'+''.join(f'<li><a href="{url}">{html.escape(title)}</a></li>' for title,url,kind in links if kind=='synthetic')+'</ul></details>'
    body+='<h2>File verificabili</h2><ul>'+''.join(f'<li><a href="{name}">{name}</a></li>' for name in ['RESULT.json','NUMERICS.json','data/manifest.json','data/dataset.csv','PPC_RESULTS.csv','PPC_SUMMARY.json','REAL_OOD.json','posterior_samples_real.csv','inputs/contract.json','inputs/plan.json','environment.json'])+'</ul>'
    page(out/'APRI_QUI.html',prefix+'Gigante: nuovo prior 5D e condizionamento sulla forma',body)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--failure',action='store_true');a=ap.parse_args()
    if a.failure:
        out=Path(a.out);detail=c.read(out/'failure.json') if (out/'failure.json').exists() else dict(status=(out/'STATUS.txt').read_text(),message='Leggere i log Slurm')
        fallback(out,'Run interrotto: dati e cache conservati.',detail)
    else:render(a.out)
