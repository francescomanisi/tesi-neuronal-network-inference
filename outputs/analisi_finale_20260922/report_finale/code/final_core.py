"""Ultima valutazione retrospettiva: criteri simultanei, nessun ottimizzatore."""
import numpy as np
import quality_core as qc
import legacy_core as old
from previous_protocol import timing_features

BANDS = [(-.1,0),(0,.1),(.1,.25),(.25,.5),(.5,1),(1,1.5),(1.5,2),(2,3)]
BAND_KEYS = [f'level_{i}' for i in range(len(BANDS))]
MORPH_KEYS = BAND_KEYS+['rise_10_90_s','occupancy80_first_second','mass_before_0p5',
    'mass_before_1','mass_before_2','mass_t50_s','mass_t90_s','rebound_20ms']
FLOORS = {**{k:.05 for k in BAND_KEYS}, 'rise_10_90_s':.02,'occupancy80_first_second':.05,
    'mass_before_0p5':.05,'mass_before_1':.05,'mass_before_2':.05,
    'mass_t50_s':.05,'mass_t90_s':.05,'rebound_20ms':.10}
DOMAINS = {'levels':BAND_KEYS, 'onset_and_peak':['rise_10_90_s','occupancy80_first_second'],
           'tail_distribution':['mass_before_0p5','mass_before_1','mass_before_2','mass_t50_s','mass_t90_s'],
           'rebound':['rebound_20ms']}
SETTINGS = {
 'version':'final_joint_audit_1','new_simulations':0,'new_training':False,
 'design':'Valutazione retrospettiva definita DOPO aver visto i risultati precedenti: non preregistrazione, non validazione indipendente, non test statistico.',
 'target':'Riferimento ufficiale reale Demo 2; stessi 7 burst nella finestra 5.1-200 s. Mai UTSA.',
 'reuse':'Detector, rate 1 ms/smoothing 5 ms e QC quality_pilot_1 invariati. Epoche -1..3 s. Nessun riallineamento elastico, riscalamento del tempo o ritocco del denominatore.',
 'features':{'bands_s':BANDS,'band_definition':'Media del rate normalizzato sulla banda; valori negativi conservati.',
   'mass':'Distribuzione cumulativa dell\'area POSITIVA normalizzata dopo il picco, 0..3 s. t50 e t90 sono tempi per accumulare il 50/90% dell\'area, non attraversamenti della soglia del rate.',
   'rebound':'Somma degli incrementi positivi tra medie in bin di 20 ms da 0.1 a 3 s. Misura recuperi/risalite; non identifica numero o natura biologica dei sottopicchi. 10 e 50 ms riportati come sensibilita descrittiva, senza riselezione.',
   'rise':'Tempo 10-90% prima del picco, crossing originale.',
   'diagnostics_only':'Errore punto per punto, altezza assoluta, ampiezza sopra baseline, rebound a 10/50 ms. Altezza per elettrodo e per neurone non equivalente.'},
 'calibration':{'source':'SOLO epoche del riferimento; nessuna simulazione determina le tolleranze.',
   'center':'Mediana per caratteristica tra i burst QC del riferimento.',
   'radius':'max(max deviazione assoluta dei burst del riferimento dalla loro mediana, margine minimo prefissato). Intervallo simmetrico: centro +/- raggio.',
   'floors':FLOORS,
   'meaning':'Inviluppo empirico conservativo con margini operativi. Non CI, non intervallo predittivo calibrato, non soglia di equivalenza biologica. Sette eventi non definiscono la variabilita di altri organoidi.',
   'leave_one_out':'Verificare senza modificare soglie quanti singoli burst del riferimento rientrano nell\'inviluppo costruito sugli altri sei. Test di sensibilita interna, non prova indipendente. Se meno della meta rientra in tutti i limiti, segnalare inviluppo instabile: la decisione finale e inconclusiva per insufficienza del riferimento, non una bocciatura scientifica del modello.'},
 'timing':{'mean_interval_width_offset':'Rapporto simulazione/riferimento entro [1/1.25,1.25].',
   'cv':'Differenza assoluta <=0.10; CV=0 ammesso ma deve rispettare il criterio.',
   'origin':'Si trasformano in limiti operativi le scale dichiarate prima della ricerca mirata. Non sono nuove soglie apprese dai candidati.'},
 'eligibility':{'min_qc_events':5,'min_qc_fraction':.5,'finite_fraction_per_feature':.8,
   'meaning':'Con meno eventi o copertura insufficiente: inconclusivo, non assenza biologica di burst. Frazioni QC calcolate su tutti i picchi nella finestra, incluse epoche incomplete.'},
 'joint_rule':'Tempi tutti entro i limiti; mediana di OGNI caratteristica morfologica entro il suo inviluppo; almeno meta delle epoche QC soddisfa SIMULTANEAMENTE tutti i limiti morfologici. Nessuna media di score compensa una violazione.',
 'sensitivity':{'strict':.75,'primary':1.,'lenient':1.5,
   'meaning':'Moltiplicatore dei raggi morfologici, tolleranza CV e ln(1.25) per i rapporti. Versioni tutte fissate prima della rianalisi; decide primary, le altre mostrano dipendenza dalle scelte.'},
 'replicates':'Tenere ogni seme separato. Per gruppi con >=3 repliche gia archiviate, richiedere tutti i tentativi primary compatibili. NON chiamare questi semi nuovi/indipendenti: erano gia stati osservati prima del criterio attuale. Successo solo discovery = preliminare non confermato.',
 'stop':'Una sola applicazione a tutti i run specificati, nessuna nuova ricerca o modifica automatica dei criteri. Se non emerge compatibilita congiunta convincente nelle repliche, oppure il quadro e inconclusivo, chiudere questa fase e passare all\'inventario del dataset di training. Un eventuale candidato compatibile richiede revisione delle figure, non e automaticamente un modello valido.',
}


def finite(x):
    return x is not None and bool(np.isfinite(x))


def event_features(epoch):
    metrics,norm = qc.epoch_metrics(epoch)
    if norm is None:return metrics,None
    for key,(lo,hi) in zip(BAND_KEYS,BANDS):
        metrics[key]=float(np.mean(norm[(old.GRID>=lo)&(old.GRID<hi)]))
    post=np.maximum(norm[1000:],0)
    times=old.GRID[1000:]
    cumulative=np.concatenate(([0.],np.cumsum((post[1:]+post[:-1])*.5*old.DT)))
    if cumulative[-1]<=0:raise ValueError('Area positiva postpicco nulla')
    cumulative/=cumulative[-1]
    for key,time in [('mass_before_0p5',.5),('mass_before_1',1),('mass_before_2',2)]:
        metrics[key]=float(np.interp(time,times,cumulative))
    for key,fraction in [('mass_t50_s',.5),('mass_t90_s',.9)]:
        j=int(np.searchsorted(cumulative,fraction,side='left'))
        metrics[key]=float(np.interp(fraction,cumulative[j-1:j+1],times[j-1:j+1]))
    for width in (10,20,50):
        data=norm[1100:4000] # 0.1 <= t < 3 s, tutti i bin hanno uguale durata.
        binned=data[:len(data)//width*width].reshape(-1,width).mean(axis=1)
        metrics[f'rebound_{width}ms']=float(np.maximum(np.diff(binned),0).sum())
    return metrics,norm


def describe_epochs(epochs,indices):
    epochs=np.asarray(epochs,float);indices=np.asarray(indices)
    if epochs.ndim!=2 or epochs.shape[1]!=4001 or indices.ndim!=1 or not np.issubdtype(indices.dtype,np.integer):
        raise ValueError('Formato epoche/indici non valido')
    if len(indices)!=len(np.unique(indices)) or (indices<0).any() or (indices>=len(epochs)).any():raise ValueError('Indici QC non validi')
    rows=[];norms=[];observed=[]
    for i,epoch in enumerate(epochs):
        metrics,norm=event_features(epoch)
        if metrics['qc_accepted']:
            observed.append(i);rows.append({'saved_epoch_index':i,**metrics});norms.append(norm)
    if not np.array_equal(observed,indices):raise ValueError('QC ricostruito diverso dagli indici archiviati')
    return rows,np.asarray(norms).reshape((-1,4001))


def calibrate(rows,timing):
    if len(rows)<5:raise ValueError('Almeno 5 eventi riferimento necessari')
    bounds={}
    for key in MORPH_KEYS:
        values=np.array([r[key] for r in rows if finite(r.get(key))])
        if len(values)<5 or len(values)<.8*len(rows):raise ValueError('Riferimento insufficiente per '+key)
        center=float(np.median(values));radius=max(float(np.max(abs(values-center))),FLOORS[key])
        bounds[key]={'center':center,'radius':radius,'min_observed':float(min(values)),
                     'max_observed':float(max(values)),'floor':FLOORS[key],'n':len(values)}
    t=np.asarray(timing,float)
    if t.shape!=(4,) or not np.isfinite(t).all() or (t[[0,2,3]]<=0).any() or t[1]<0:raise ValueError('Timing riferimento non valido')
    return {'bounds':bounds,'timing':t.tolist(),'reference_events':len(rows)}


def event_inside(row,cal,factor):
    return all(finite(row.get(k)) and abs(row[k]-v['center'])<=factor*v['radius']+1e-12 for k,v in cal['bounds'].items())


def compare(rows,timing,peaks_count,cal,factor=1.):
    limits=SETTINGS['eligibility']
    fraction=len(rows)/peaks_count if peaks_count else 0.
    detail={}; insufficient=[]
    for key,bound in cal['bounds'].items():
        values=[r[key] for r in rows if finite(r.get(key))]
        enough=len(values)>=limits['min_qc_events'] and len(values)>=limits['finite_fraction_per_feature']*len(rows)
        if not enough:insufficient.append(key)
        value=float(np.median(values)) if values else None
        distance=abs(value-bound['center'])/bound['radius'] if value is not None else None
        detail[key]={'value':value,'n':len(values),'reference':bound['center'],
                     'lower':bound['center']-factor*bound['radius'],'upper':bound['center']+factor*bound['radius'],
                     'scaled_distance':distance,'within':distance<=factor+1e-12 if distance is not None else None}
    timing_details=[]
    t=np.asarray(timing,float) if timing is not None else np.array([])
    valid_t=t.shape==(4,) and np.isfinite(t).all() and (t[[0,2,3]]>0).all() and t[1]>=0
    if valid_t:
        z=np.asarray(cal['timing'])
        for i,key in enumerate(['interval_mean','interval_cv','width','offset']):
            if i==1: lo=max(0,z[i]-.1*factor);hi=z[i]+.1*factor
            else:lo=z[i]/1.25**factor;hi=z[i]*1.25**factor
            timing_details.append({'feature':key,'value':float(t[i]),'reference':float(z[i]),'lower':float(lo),'upper':float(hi),'within':bool(lo-1e-12<=t[i]<=hi+1e-12)})
    event_fraction=float(np.mean([event_inside(r,cal,factor) for r in rows])) if rows else 0.
    domains={name:all(detail[k]['within'] is True for k in keys) for name,keys in DOMAINS.items()}
    domains['timing']=bool(valid_t and all(r['within'] for r in timing_details))
    domains['individual_events']=event_fraction>=.5
    enough=len(rows)>=limits['min_qc_events'] and fraction>=limits['min_qc_fraction'] and not insufficient and valid_t
    state='inconclusive' if not enough else ('compatible_exploratory' if all(domains.values()) else 'not_jointly_compatible')
    return {'state':state,'qc_events':len(rows),'qc_fraction':fraction,'feature_details':detail,'timing_details':timing_details,
            'joint_event_fraction':event_fraction,'domains':domains,'insufficient_features':insufficient,
            'worst_morphology_distance':max([d['scaled_distance'] for d in detail.values() if d['scaled_distance'] is not None],default=None),
            'failed_domains':[k for k,v in domains.items() if not v]}


def evaluate(rows,timing,peaks_count,cal):
    return {name:compare(rows,timing,peaks_count,cal,SETTINGS['sensitivity'][name]) for name in ('strict','primary','lenient')}


def reference_leave_one_out(rows,timing):
    tests=[]
    for i,row in enumerate(rows):
        cal=calibrate(rows[:i]+rows[i+1:],timing)
        failed=[k for k,b in cal['bounds'].items() if not finite(row.get(k)) or abs(row[k]-b['center'])>b['radius']+1e-12]
        tests.append({'held_out_index':i,'within_all':not failed,'outside_features':failed})
    return tests
