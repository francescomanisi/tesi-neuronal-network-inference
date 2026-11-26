"""Context diagnostics; no event decision or cutoff fitting in the report."""
import csv,html,json
import numpy as np
from report_filtro import read,csv_file,reduce_line


def context_outputs(run,spec):
    model=read(run/'calibration_model.json',{})
    fields=['task','evaluation_set','candidate_index','scale','native_peak_s','eligible','preselected',
            'accepted','candidate_reason','suppressed_by','chosen_duration','duration_s','testable','reason',
            'center_s','observed','background','noise','local_noise','global_noise','independent_noise',
            'score','neff','network_support','global_fallback','global_cells','kappa','absolute_threshold']
    with (run/'CONTESTO_CANDIDATI.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for item in spec['tasks']:
            rec=read(run/'tasks'/item['task']/'context_candidates.json',{})
            for i,r in enumerate(rec.get('candidates',[])):
                for q in r['tests']:
                    cutoff=model.get('kappa');best=r['best']
                    chosen=bool(best and q.get('testable') and q['duration_s']==best['duration_s'])
                    row=dict(task=item['task'],evaluation_set=item.get('evaluation_set'),candidate_index=i,
                        scale=r['proposal']['scale'],native_peak_s=r['proposal']['peak_s'],eligible=r['eligible'],
                        preselected=r['preselected'],accepted=bool(best and cutoff is not None and r['preselected'] and best['score']>cutoff),
                        candidate_reason=r['reason'],suppressed_by=r.get('suppressed_by'),chosen_duration=chosen,kappa=cutoff,**q)
                    row['absolute_threshold']=q['background']+cutoff*q['noise'] if q.get('testable') and cutoff is not None else None
                    w.writerow(row)
    calibration=[]
    for item in spec.get('calibration_tasks',[]):
        folder=run/'tasks'/item['task'];status=read(folder/'status.json',{})
        rec=read(folder/'context_candidates.json')
        events=sum(rec['candidates'][i]['best']['score']>model['kappa'] for i in rec['preselected']) if rec and model else None
        calibration.append(dict(task=item['task'],family=item['family'],units=item['units'],rate=item['rate'],
            duration_s=item['duration_s'],state=status.get('state','not_run'),accepted=events))
    csv_file(run/'CALIBRAZIONE.csv',calibration)
    diagnostics=[]
    for item in spec['tasks']:
        a=read(run/'tasks'/item['task']/'analysis.json')
        if a:diagnostics.append(dict(task=item['task'],evaluation_set=item.get('evaluation_set'),**a.get('context_diagnostics',{})))
    csv_file(run/'CONTESTO_DIAGNOSTICA.csv',diagnostics)
    return model,calibration


def explanation(model):
    return ('<p><b>Contesto v1</b> e una nuova prova, non un rilevatore validato. Riparte dalle proposte native non sogliate: '
    'puo aggiungere o togliere eventi. Confronta la media centrale con il maggiore dei due fondi laterali; '
    'la variabilita combina contesto locale, regime globale simile e un pavimento di indipendenza. '
    'Richiede almeno due unita efficaci nell’eccesso e rimuove duplicati prima del taglio sul punteggio. '
    'Kappa e unico; la soglia assoluta cambia con fondo, durata e variabilita. Nessun CV o conteggio desiderato entra nella decisione.</p>'
    '<p>La riga 0831770 non ha annotazioni certe: il raster mostra anche coattivazioni. Non imponiamo zero eventi come verita. '
    'Le finestre decisionali non ridefiniscono automaticamente inizio/fine fisiologici: per le statistiche conserviamo geometria proposta e ancoraggio MK1.</p>'
    '<h2>Calibrazione separata</h2><p>48 controlli negativi operativi; obiettivo aggregato 0.1 eventi/minuto. '
    'Comprende proposte, scelta della durata, supporto di rete e rimozione duplicati. Non garantisce quel tasso su nuovi regimi. '
    'Il mancato contesto resta segnalato come non testabile.</p><pre>'+html.escape(json.dumps(model,indent=2,ensure_ascii=False))+'</pre>')


def context_window(record,window=None):
    """Duration belongs to the measured record; native task metadata omits it."""
    duration=float(record['duration_s'])
    if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid measured context duration')
    a,b=window if window is not None else (0.,duration)
    if not np.isfinite([a,b]).all() or not 0<=a<b<=duration:
        raise ValueError('Context plot window outside measured duration')
    return float(a),float(b)


def context_figure(run,item,plt,window=None,suffix=''):
    record=read(run/'tasks'/item['task']/'context_candidates.json')
    model=read(run/'calibration_model.json')
    if not record or not model:return None
    a,b=context_window(record,window)
    with np.load(run/'tasks'/item['task']/'traces.npz',allow_pickle=False) as z:
        t,occ,slow=z['t'],z['occ'],z['context_slow']
    rows=[r for r in record['candidates'] if a<=r['proposal']['peak_s']<=b]
    fig,axs=plt.subplots(4,1,figsize=(15,10),sharex=True,constrained_layout=True)
    fig.suptitle(item['task']+' | decisione globale / locale (esplorativa)',fontsize=13,fontweight='bold')
    x,y=reduce_line(t,occ,a,b);axs[0].plot(x,y,color='#80909e',lw=.7,label='occupazione 100 ms')
    x,y=reduce_line(t,slow,a,b);axs[0].plot(x,y,color='#b18d28',lw=1,label='attivita lenta sigma 10 s')
    axs[0].legend(fontsize=8);axs[0].set_ylabel('Unita attive')
    for r in rows:
        x=r['proposal']['peak_s'];q=r['best']
        if q is None:
            axs[3].plot(x,.15,'x',color='#8f8f8f');continue
        accepted=r['preselected'] and q['score']>model['kappa']
        color='#9c38b0' if accepted else '#bdc6ce'
        marker='o' if r['preselected'] else 'x'
        threshold=q['background']+model['kappa']*q['noise']
        axs[1].plot(x,q['observed'],marker,color=color,ms=5)
        axs[1].plot(x,threshold,'_',color='#bd4827',ms=9)
        axs[2].plot(x,q['score'],marker,color=color,ms=5)
        axs[3].plot(x,q['neff'],marker,color=color,ms=5)
    axs[1].plot([],[],'o',color='#9c38b0',label='selezionato: media sulla durata scelta')
    axs[1].plot([],[],'_',color='#bd4827',label='soglia b + kappa × variabilita, per candidato')
    axs[1].legend(fontsize=8);axs[1].set_ylabel('Media / soglia\n(unita attive)')
    axs[2].axhline(model['kappa'],ls='--',color='#bd4827',label=f"kappa fisso = {model['kappa']:.3f}")
    axs[2].set_yscale('symlog',linthresh=2.)
    axs[2].legend(fontsize=8);axs[2].set_ylabel('Eccesso / variabilita\nscala symlog (lineare ±2)')
    axs[3].axhline(2.,ls='--',color='#bd4827');axs[3].set_ylabel('Unita efficaci\nnell’eccesso')
    axs[3].set_xlabel('Picco nativo (s). Grigio: escluso/soppresso; x in basso: non testabile. Durate e motivi nel CSV.')
    for ax in axs:ax.set_xlim(a,b);ax.grid(alpha=.13)
    name=item['task']+suffix+'_contesto.png';fig.savefig(run/'FIGURE'/name,dpi=125);plt.close(fig)
    return name
