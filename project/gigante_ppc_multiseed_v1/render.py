"""Inspectable synthetic diagnostics: every target, fixed-order draws, valid CVs."""
from pathlib import Path
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from features import extract, NAMES

COLORS={'oracle':'#6a51a3','posterior':'#228b45','prior':'#d95f02'}
LABELS={'oracle':'Parametri veri','posterior':'Posterior','prior':'Prior'}


def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def number(x):return 'non disponibile' if x is None else f'{x:.3g}'


def valid(v,j):
    flag={6:15,7:16,**{i:17 for i in range(8,15)}}.get(j)
    return flag is None or v[flag]>0


def page(title,body):
    css='body{font:17px/1.5 system-ui,sans-serif;max-width:1320px;margin:auto;padding:25px;color:#173047;background:#fbfcfe}h1,h2{line-height:1.2}h2{margin-top:40px}img{max-width:100%;background:white;border:1px solid #d7dfe8}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px;border:1px solid #ccd6e1;text-align:left}th{background:#e6eef7}a{color:#165c9a}details{margin:20px 0}li{margin:12px 0}.note{padding:16px;background:#edf2f7;border-radius:8px}.scroll{overflow-x:auto}'
    return '<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style>'+body+'</html>'


def representative(a,c):
    _,info,(t,_,x)=extract(a,c)
    ev=[e for e in info['events'] if not e['left_censored'] and not e['right_censored']]
    if not ev:return None
    e=sorted(ev,key=lambda e:e['duration_s'])[len(ev)//2]
    keep=(t>=e['peak_s']-.5)&(t<=e['peak_s']+2.5)
    return t[keep]-e['peak_s'],x[keep]


def render(out,c,targets,rows):
    out=Path(out);summary=json.loads((out/'summary.json').read_text());cal=json.loads((out/'calibration.json').read_text())
    index_rows=[]
    for target in targets:
        key=target['key'];td=out/'targets'/key;rr=sorted([r for r in rows if r['target']==key],key=lambda r:(r['arm'],r['draw'],r['repeat']))
        su=next(s for s in summary['targets'] if s['target']==key);obs=np.array(target['observed_features'])
        a=np.load(td/'observation.npz')['a'];obshape=representative(a,c)
        selected=[]
        for arm in ['oracle','posterior','prior']:
            selected.extend([r for r in rr if r['arm']==arm and r['full_trace']][:2])
        fig,axs=plt.subplots(1+len(selected),1,figsize=(14,2.1*(1+len(selected))),sharex=True,squeeze=False)
        for ax,rec in zip(axs[:,0],[None]+selected):
            aa=a if rec is None else np.load(out/rec['full_trace'])['a']
            _,info,(tt,_,xx)=extract(aa,c)
            label='Osservazione sintetica' if rec is None else f'{LABELS[rec["arm"]]}: circuito {rec["draw"]}, seme {rec["repeat"]}'
            ax.plot(tt,xx,color='#2166ac' if rec is None else COLORS[rec['arm']],lw=.65)
            ax.set(title=label,ylabel='Rate E/I (Hz)',xlim=(0,c['duration_s']))
        axs[-1,0].set_xlabel('Tempo dopo burn-in (s)')
        fig.suptitle(key+': prime repliche in ordine, nessuna selezione per somiglianza',fontsize=13)
        fig.tight_layout(rect=[0,0,1,.975]);fig.savefig(td/'tracce.png',dpi=110);plt.close(fig)

        posterior=[r for r in rr if r['arm']=='posterior' and r['repeat']==0]
        ncol=min(4,len(posterior));nrow=(len(posterior)+ncol-1)//ncol
        fig,axs=plt.subplots(nrow,ncol,figsize=(4*ncol,3*nrow),sharex=True,sharey=True,squeeze=False)
        for ax,rec in zip(axs.flat,posterior):
            if obshape is not None:ax.plot(*obshape,color='#2166ac',lw=1.8,label='Osservazione')
            if rec['shape_file']:
                z=np.load(out/rec['shape_file']);ax.plot(z['t'],z['rate'],color=COLORS['posterior'],lw=1.2,label='Posterior')
            else:ax.text(.03,.6,'Nessun episodio completo\nnella replica',transform=ax.transAxes,fontsize=9)
            if obshape is None:ax.text(.03,.9,'Bersaglio: nessun episodio completo',transform=ax.transAxes,fontsize=8)
            ax.set_title(f'Circuito {rec["draw"]}, primo seme | N={int(rec["features"][3])}',fontsize=10)
            ax.set_xlim(-.3,2.2);ax.grid(alpha=.15)
        for ax in axs.flat[len(posterior):]:ax.set_visible(False)
        for ax in axs[-1]:ax.set_xlabel('Tempo dal proprio picco (s)')
        for ax in axs[:,0]:ax.set_ylabel('Rate E/I (Hz)')
        handles,labels=axs[0,0].get_legend_handles_labels()
        if handles:axs[0,0].legend(fontsize=8)
        fig.suptitle('Tutti i circuiti posterior, primo seme: episodio centrale per durata\nTempi e ampiezze invariati; allineamento al proprio picco',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(td/'forme.png',dpi=125);plt.close(fig)

        fig,axs=plt.subplots(1,4,figsize=(15,4))
        for ax,j,label in zip(axs,[3,7,8,9],['Eventi completi','CV degli IBI','Durata mediana (s)','Altezza sopra fondo (Hz)']):
            for pos,arm in enumerate(['oracle','posterior','prior']):
                ar=[r for r in rr if r['arm']==arm and valid(r['features'],j)]
                jitter=np.random.default_rng(700+j+pos).uniform(-.12,.12,len(ar))
                vals=[r['features'][j] for r in ar]
                ax.scatter(pos+jitter,vals,color=COLORS[arm],s=18,alpha=.7)
                if vals:ax.plot([pos-.18,pos+.18],[np.median(vals)]*2,color='black',lw=2)
                ax.text(pos,.98,f'n={len(ar)}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
            if valid(obs,j):ax.axhline(obs[j],color='#2166ac',ls='--',label='Osservazione')
            ax.set(xticks=[0,1,2],xticklabels=['Veri','Posterior','Prior'],title=label)
            ax.grid(axis='y',alpha=.15)
        fig.suptitle('Ogni punto è un seme: quelli dello stesso circuito non sono indipendenti\nPer IBI, CV e forma, valori assenti esclusi soltanto dal relativo pannello',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.87]);fig.savefig(td/'distribuzioni.png',dpi=135);plt.close(fig)

        obs_rows=[[NAMES[j],number(obs[j]) if valid(obs,j) else 'non disponibile'] for j in [0,3,6,7,8,9]]
        dist_rows=[[LABELS[arm],su['arms'][arm]['n'],number(su['arms'][arm]['mean_distance']),number(su['arms'][arm]['median_distance'])] for arm in ['oracle','posterior','prior']]
        feature_rows=[]
        for j in [3,6,7,8,9]:
            feature_rows.append([NAMES[j]]+[(' / '.join(number(x) for x in su['arms'][arm]['features'][NAMES[j]]['q05_q50_q95'])+'; disponibili '+str(su['arms'][arm]['features'][NAMES[j]]['n_available'])) if su['arms'][arm]['features'][NAMES[j]]['q05_q50_q95'] else 'non disponibile' for arm in ['oracle','posterior','prior']])
        var_rows=[]
        for name,p in su['arms']['posterior']['variance_parts'].items():
            var_rows.append([name,p['n_groups'],number(p['within']),number(p['between_corrected'])+(' — non risolta' if p.get('negative_component_unresolved') else '')])
        raw_rows=[[LABELS[r['arm']],r['draw'],r['repeat'],r['seed'],int(r['features'][3]),r['n_intervals'],number(r['features'][7]) if valid(r['features'],7) else 'non disponibile',number(r['features'][8]) if valid(r['features'],8) else 'non disponibile',number(r['distance'])] for r in rr]
        body=f'<p><a href="../../APRI_QUI.html">← Tutti i bersagli</a></p><h1>{html.escape(key)}</h1><p>{"Caso di riferimento separato" if target["kind"]=="reference" else "Circuito test indipendente, ID "+str(target["dataset_id"])}</p>'
        body+='<p class="note">Viola: stesso circuito vero, nuovi semi. Verde: circuiti estratti dal posterior, nuovi semi. Arancio: circuiti presi dal prior. Se anche il circuito vero cambia molto fra semi, una singola osservazione breve non determina esattamente ritmo e CV.</p>'+table(['Caratteristica','Osservazione sintetica'],obs_rows)
        body+='<h2>Distribuzioni delle repliche</h2><a href="distribuzioni.png"><img src="distribuzioni.png"></a><p>CV non disponibile con meno di due intervalli; con pochi intervalli rimane fragile. Nessuna assenza viene presentata come CV zero. I quantili seguenti sono descrittivi delle repliche, non intervalli di confidenza dell’inferenza.</p>'+table(['Caratteristica','Parametri veri: q05 / mediana / q95','Posterior: q05 / mediana / q95','Prior: q05 / mediana / q95'],feature_rows)
        body+='<h2>Distanze delle statistiche</h2>'+table(['Origine parametri','Repliche','Distanza media','Distanza mediana'],dist_rows)+'<p>Scaler congelato del training e 18 statistiche originali; questa distanza non misura da sola la forma e non è una percentuale di accuratezza. La distanza dei parametri veri quantifica qui quanto una replica può differire dall’osservazione per la sola stocasticità.</p>'
        body+='<h2>Forme senza selezione</h2><a href="forme.png"><img src="forme.png"></a><h2>Tracce complete: prime repliche</h2><a href="tracce.png"><img src="tracce.png"></a>'
        body+='<h2>Origine della dispersione nel posterior — esplorativa</h2>'+table(['Statistica (scala log1p)','Gruppi utilizzabili','Varianza entro circuito','Componente fra circuiti, corretta'],var_rows)+'<p>Con più semi per parametro: varianza fra medie meno varianza entro/R. Una componente negativa resta visibile come stima non risolta, senza dedurre che l’incertezza dei parametri sia nulla. Per caratteristiche mancanti si usano solo gruppi interamente disponibili: è un’analisi condizionale, non rappresenta tutto il posterior.</p>'
        body+='<details><summary>Tutte le repliche, parametri e semi</summary><p><a href="../../replications.csv">CSV completo, inclusi indicatori di disponibilità e parametri</a></p><div class="scroll">'+table(['Origine','Circuito','Replica','Seme','Eventi','Intervalli','CV','Durata (s)','Distanza'],raw_rows)+'</div></details>'
        (td/'APRI_QUI.html').write_text(page(key,body),encoding='utf-8')
        index_rows.append([key,int(obs[3]),number(obs[7]) if valid(obs,7) else 'non disponibile']+[number(su['arms'][arm]['mean_distance']) for arm in ['oracle','posterior','prior']])

    held=[s for s in summary['targets'] if s['kind']=='heldout'];x=np.arange(len(held))
    fig,ax=plt.subplots(figsize=(13,5))
    for arm,offset in [('oracle',-.22),('posterior',0),('prior',.22)]:ax.bar(x+offset,[s['arms'][arm]['mean_distance'] for s in held],width=.22,color=COLORS[arm],label=LABELS[arm])
    ax.set(xticks=x,xticklabels=[s['target'].replace('test_','') for s in held],xlabel='ID test (caso motivante escluso)',ylabel='Distanza media, scaler del training',title='Nuove repliche: parametri veri, posterior e prior')
    ax.legend();fig.tight_layout();fig.savefig(out/'confronto_globale.png',dpi=145);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for j,name in enumerate(cal['names']):axs[0].plot([.5,.8,.9],[cal['coverage'][str(v)][j] for v in [.5,.8,.9]],'o-',label=name)
    axs[0].plot([.4,1],[.4,1],'k--');axs[0].set(xlim=(.4,1),ylim=(.3,1),xlabel='Copertura nominale',ylabel='Copertura osservata',title=f'{cal["n_cases"]} casi heldout');axs[0].legend(fontsize=8)
    ranks=np.array(cal['ranks'])/(cal['draws_per_case']+1)
    for j,name in enumerate(cal['names']):axs[1].hist(ranks[:,j],bins=np.linspace(0,1,9),histtype='step',label=name)
    axs[1].axhline(cal['n_cases']/8,ls='--',color='grey');axs[1].set(xlabel='Rank normalizzato',ylabel='Numero casi',title='SBC marginale esplorativa');axs[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'calibrazione.png',dpi=140);plt.close(fig)
    ag=summary['aggregate_heldout']
    body='<h1>Verifica sintetica su più bersagli e più semi</h1><p class="note">Stesso posterior già addestrato; nessun nuovo training, nessuna modifica del rilevatore. Parametri veri = controllo del rumore del simulatore, posterior = inferenza, prior = riferimento senza osservazione. Non sono ancora dati MEA.</p>'
    body+=f'<p>{len(held)} primi circuiti del test più il punto motivante separato. Posterior più vicino del prior, per distanza media, in {ag["posterior_lower_mean_distance_than_prior"]}/{len(held)} bersagli: conteggio descrittivo, non accuratezza. Differenza media posterior−prior: {ag["mean_posterior_minus_prior"]:.3g}; intervallo bootstrap fra bersagli {ag["case_bootstrap95"][0]:.3g}–{ag["case_bootstrap95"][1]:.3g}. Una sola rete addestrata, campione piccolo.</p>'
    body+='<p><a href="confronto_globale.png"><img src="confronto_globale.png"></a></p><p>Per ogni caso apri distribuzioni, forme e tracce. Le distanze includono anche conteggi e disponibilità delle statistiche: consultare il dettaglio evita che una media nasconda un CV assente o un regime senza burst.</p>'
    body+='<ul>'+''.join(f'<li><a href="targets/{t["key"]}/APRI_QUI.html">{t["key"]}</a> — '+('punto motivante separato' if t['kind']=='reference' else 'test indipendente')+'</li>' for t in targets)+'</ul>'
    body+=table(['Caso','Eventi osservati','CV osservato','Distanza media parametri veri','Distanza media posterior','Distanza media prior'],index_rows)
    body+='<h2>Calibrazione su tutti i casi test disponibili</h2><p>Stesso posterior; nessun aggiustamento sui risultati. La copertura va letta insieme a contrazione e precisione: un posterior quasi uguale al prior può coprire bene senza essere informativo.</p><a href="calibrazione.png"><img src="calibrazione.png"></a>'
    body+=table(['Parametro','Copertura 90%','Larghezza 90% / prior','Errore medio mediana posterior','Errore medio mediana prior'],[[name,number(cal['coverage']['0.9'][j]),number(cal['mean90_width_prior_units'][j]),number(cal['mean_abs_error_median_prior_units'][j]),number(cal['prior_mean_abs_error_median_prior_units'][j])] for j,name in enumerate(cal['names'])])
    body+='<h2>Limiti da mantenere nelle conclusioni</h2><ul><li>Il prior è locale a quattro parametri del modello esteso con SFA e drive sovralineare. Non si inferiscono tutti i meccanismi della rete.</li><li>Miscela osservata E/I fissata: non è un modello validato degli elettrodi MEA. Altezza simile nel sintetico non dimostra altezza corretta su Sara.</li><li>Questa verifica mantiene dt, transfer, burn-in ed estrattore originali. Non certifica la numerica dell’intero prior.</li><li>I semi dello stesso circuito servono a misurare la variabilità; non sono nuovi circuiti indipendenti per il training.</li><li>CV, IBI e morfologia dipendono dagli eventi completi e dal numero di intervalli. Consultare quanti valori sono disponibili.</li><li>Forme allineate al proprio picco, senza deformare tempo o ampiezza. Prime estrazioni fissate, nessuna selezione della migliore.</li></ul>'
    body+='<p><a href="replications.csv">Tutte le repliche e i parametri</a> · <a href="summary.json">Metriche aggregate</a> · <a href="calibration.json">Calibrazione completa</a> · <a href="plan.json">Piano e semi congelati</a></p>'
    (out/'APRI_QUI.html').write_text(page('Gigante SBI: PPC multipunto e multiseed',body),encoding='utf-8')
