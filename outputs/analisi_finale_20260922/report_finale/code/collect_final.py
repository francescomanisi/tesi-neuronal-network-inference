"""Report leggibile, figure e decisione di arresto; non simula ne addestra."""
from collections import Counter
from datetime import datetime,timezone
import csv
import json
import os
from pathlib import Path
import sys
import tarfile
import traceback
import numpy as np
import legacy_core as old
import final_core as core


def read(path,default=None):return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def groups(rows):
    keys=sorted(set((r['source_run'],r.get('source_candidate_id')) for r in rows if r.get('phase')=='validation' and r.get('source_candidate_id')))
    out=[]
    for source,cid in keys:
        subset=[r for r in rows if r['source_run']==source and r.get('phase')=='validation' and r.get('source_candidate_id')==cid]
        unique_seeds={r.get('random_seed') for r in subset}
        passed=sum(r['state']=='compatible_exploratory' for r in subset)
        ok=len(subset)>=3 and len(unique_seeds)==len(subset) and None not in unique_seeds and passed==len(subset)
        out.append({'source_run':source,'candidate_id':cid,'replicas':len(subset),'expected_replicas':3,
                    'compatible_primary':passed,'all_archived_replicas_compatible':ok,
                    'states':dict(Counter(r['state'] for r in subset)),'datasets':[r['dataset'] for r in subset]})
    return out


def decide(rows,status,selfcheck=None):
    complete=status.get('state')=='completed_for_review' and status.get('processed_cases')==583 and len(rows)==583 and not status.get('changed_inputs')
    good=[r for r in groups(rows) if r['all_archived_replicas_compatible']]
    if not complete:return {'state':'audit_incomplete','action':'Completare/verificare gli errori della sola rianalisi. Nessuna conclusione globale e nessun rilancio di simulazioni.'}
    loo=(selfcheck or {}).get('leave_one_out',[])
    if len(loo)!=7 or sum(r['within_all'] for r in loo)<4:
        return {'state':'reference_limits_unstable','action':'Giudizio congiunto inconclusivo: i sette burst non sostengono un inviluppo stabile nel controllo interno. Non ritoccare le soglie. Chiudere questa fase e passare al controllo del training e alla discussione di ulteriori dati di riferimento; nessuna conclusione di incapacita del modello.'}
    if good:return {'state':'candidate_requires_visual_review','groups':good,'action':'Rivedere profili e fallimenti individuali dei candidati. Compatibilita esplorativa retrospettiva, non convalida o generalizzazione; nessuna nuova ricerca automatica.'}
    return {'state':'stop_search_check_training','action':'Chiudere questa fase di ricerca con i criteri congelati. Controllare disponibilita e contenuto del dataset di training prima di scegliere un eventuale riaddestramento. Non modificare ancora le soglie e non affermare impossibilita del modello.'}


def inventory_training(base):
    """Solo nomi, dimensioni e prima riga CSV; limiti espliciti, nessun caricamento pickle."""
    tesi=base.parent/'tesi_automind'
    roots=[base/'demo2_data',tesi/'demo2_data',tesi/'automind/datasets',tesi/'automind/data',tesi/'datasets',tesi/'data']
    result={'roots':[str(r) for r in roots],'files':[],'unavailable':[],'truncated':False,
            'meaning':'Inventario preliminare, NON verifica del contenuto di training. Un summary_data_merged con x_o puo contenere simulazioni condizionate/posterior predictive: non identificarlo automaticamente col training sul prior.'}
    visited=0
    for root in roots:
        if not root.is_dir():result['unavailable'].append(str(root));continue
        for current,dirs,files in os.walk(root):
            depth=len(Path(current).relative_to(root).parts)
            dirs[:]=sorted(d for d in dirs if not d.startswith('.') and d not in ['node_modules','__pycache__','cython_cache']) if depth<3 else []
            for name in sorted(files):
                visited+=1
                if visited>2000:result['truncated']=True;return result
                path=Path(current)/name
                if path.suffix.lower() not in ['.npz','.npy','.h5','.hdf5','.csv','.pickle','.pkl','.pt','.md']:continue
                try:
                    item={'path':str(path),'bytes':path.stat().st_size}
                    if path.suffix=='.csv':
                        with path.open('r',encoding='utf-8-sig',errors='replace') as f:line=f.readline(16384)
                        item['header_truncated']=not line.endswith('\n') and len(line)>=16384
                        item['columns']=next(csv.reader([line]))[:150]
                        item['has_x_o']='x_o' in item['columns']
                    result['files'].append(item)
                except OSError as e:result['files'].append({'path':str(path),'error':str(e)})
    return result


def draw(folder,target,out,cal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(folder/'profile.npz') as z:pr={k:z[k] for k in z.files}
    with np.load(target/'profile.npz') as z:ref={k:z[k] for k in z.files}
    row=read(folder/'status.json',{})
    ev=row.get('evaluation',{}).get('primary')
    features=read(folder/'temporal_features.json',[])
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for i,y in enumerate(pr['first_norms']):axes[0,0].plot(old.GRID,y,lw=1,label=f'Burst QC {i+1}')
    axes[0,0].set(title='Esempi individuali: primi tre eventi QC',xlim=(-.2,3),xlabel='Tempo dal picco (s)',ylabel='Rate normalizzato')
    axes[0,0].legend(fontsize=8)
    for data,color,label in [(ref,'black','Riferimento'),(pr,'#2872b6','Simulazione')]:
        axes[0,1].plot(old.GRID,data['normalized_median'],color=color,label=label)
        axes[0,1].fill_between(old.GRID,data['normalized_q25'],data['normalized_q75'],color=color,alpha=.15)
    axes[0,1].set(title='Profilo completo: mediana e quartili',xlim=(-.2,3),xlabel='Tempo dal picco (s)',ylabel='Rate normalizzato')
    axes[0,1].legend(fontsize=8)
    centers=np.array([cal['bounds'][k]['center'] for k in core.BAND_KEYS])
    radii=np.array([cal['bounds'][k]['radius'] for k in core.BAND_KEYS])
    levels=[np.median([r[k] for r in features if core.finite(r.get(k))]) for k in core.BAND_KEYS]
    x=np.arange(len(core.BAND_KEYS))
    axes[1,0].errorbar(x,centers,yerr=radii,fmt='o',color='black',capsize=4,label='Riferimento e limiti operativi')
    axes[1,0].plot(x,levels,'s-',color='#2872b6',label='Simulazione')
    axes[1,0].set(xticks=x,xticklabels=[f'{a:g}-{b:g}' for a,b in core.BANDS],title='Ogni fase deve rientrare nei limiti',ylabel='Rate medio normalizzato',xlabel='Intervallo dal picco (s)')
    axes[1,0].tick_params(axis='x',rotation=30);axes[1,0].legend(fontsize=8)
    keys=['mass_before_0p5','mass_before_1','mass_before_2']
    for label,data,color in [('Riferimento',[cal['bounds'][k]['center'] for k in keys],'black'),
                             ('Simulazione',[np.median([r[k] for r in features]) for k in keys],'#2872b6')]:
        axes[1,1].plot([0,.5,1,2,3],[0,*data,1],'o-',label=label,color=color)
    axes[1,1].set(title='Quando si accumula l\'area del burst',xlabel='Tempo dal picco (s)',ylabel='Frazione cumulativa di area positiva',ylim=(-.03,1.03))
    axes[1,1].legend(fontsize=8)
    conclusion=ev['state']+'; limiti non rispettati: '+', '.join(ev['failed_domains']) if ev else 'Solo riferimento'
    fig.suptitle(folder.name+'\n'+conclusion,fontsize=10)
    fig.text(.5,.01,'Limiti empirici e operativi: non intervalli di confidenza. Punti cumulativi collegati per lettura; nessuna deformazione del tempo.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.92))
    fig.savefig(out/(folder.name+'.png'),dpi=145);fig.savefig(out/(folder.name+'.pdf'));plt.close(fig)


def collect(run,make_plots=True,inventory_base=None):
    run=Path(run).resolve()
    for name in ['tables','figures']:(run/name).mkdir(exist_ok=True)
    rows=read(run/'summary.json',[]);status=read(run/'run_status.json',{})
    decision=decide(rows,status,read(run/'reference_selfcheck.json',{}));replicas=groups(rows)
    old.write_json(run/'decision.json',decision)
    old.write_json(run/'tables/replicas.json',replicas)
    flat=[];detail=[]
    for row in rows:
        item={k:row.get(k) for k in ['dataset','source_run','phase','state','random_seed','source_candidate_id','qc_events','peaks_common_window',
             'normalized_profile_rmse','peak_rate_median','amplitude_above_baseline_median','rebound_10ms_median','rebound_50ms_median']}
        for name,ev in row.get('evaluation',{}).items():
            item[name+'_state']=ev['state'];item[name+'_joint_event_fraction']=ev['joint_event_fraction']
        if 'evaluation' in row:
            ev=row['evaluation']['primary']
            item.update({k+'_pass':v for k,v in ev['domains'].items()})
            for key,values in ev['feature_details'].items():detail.append({'dataset':row['dataset'],'feature':key,**values})
            for values in ev['timing_details']:detail.append({'dataset':row['dataset'],**values})
        flat.append(item)
    if flat:old.write_csv(run/'tables/all_cases.csv',flat)
    if detail:old.write_csv(run/'tables/all_criteria.csv',detail)
    if inventory_base is not None and decision['state'] in ['stop_search_check_training','reference_limits_unstable']:
        old.write_json(run/'training_inventory.json',inventory_training(Path(inventory_base)))
    cal=read(run/'calibration.json',{})
    candidates=[r for r in rows if r.get('evaluation') and r['evaluation']['primary']['worst_morphology_distance'] is not None]
    # Figure diagnostiche, non nuova selezione per simulare: sei casi piu vicini e tutti i successi fino a 20.
    order=sorted(candidates,key=lambda r:(len(r['evaluation']['primary']['failed_domains']),r['evaluation']['primary']['worst_morphology_distance'],r['dataset']))
    ids=list(dict.fromkeys([r['dataset'] for r in candidates if r['state']=='compatible_exploratory']+[r['dataset'] for r in order[:6]]))[:20]
    errors=[]
    if make_plots and cal:
        for cid in ids:
            try:draw(run/'cases'/cid,run/'target',run/'figures',cal)
            except Exception:errors.append({'dataset':cid,'error':traceback.format_exc()})
    old.write_json(run/'report_status.json',{'plot_errors':errors,'plotted_examples':ids,'generated_utc':datetime.now(timezone.utc).isoformat()})
    counts=dict(Counter(r['state'] for r in rows))
    loo=read(run/'reference_selfcheck.json',{}).get('leave_one_out',[])
    lines=['# Valutazione finale con criteri congiunti','',
        '**Zero nuove simulazioni e zero addestramenti.** Questa analisi cambia la valutazione, non i circuiti: non puo da sola migliorare le loro forme.',
        'Criteri definiti dopo aver visto i risultati precedenti. Analisi retrospettiva esplorativa; nessuna affermazione di validazione indipendente.','',
        f"Stato del job: {status.get('state','non disponibile')}. Exit: {read(run/'job_exit.json',{})}.",
        f'Casi presenti: {len(rows)}/583. Sono simulazioni archiviate, NON 583 circuiti distinti: ci sono repliche e controlli ripetuti.',
        f'Esiti primary: {counts}.',f'Errori figure: {len(errors)}. Errori analisi: {len(status.get("errors",[]))}.',
        '', '## Decisione di arresto','',decision['state'],decision['action'],
        '', 'Un esito negativo riguarda questi dati, questo modello/prior e le procedure esplorate. Non dimostra che siano state provate tutte le configurazioni.',
        '', '## Perche questi criteri','',
        'Tempi, salita, livelli in otto intervalli, distribuzione temporale dell\'area e risalite devono essere compatibili insieme. Un picco breve non puo compensare una coda assente; una coda lunga non puo compensare un plateau.',
        'Si richiede inoltre che almeno meta dei singoli burst QC soddisfi contemporaneamente i limiti morfologici: la mediana non basta. Con meno di cinque burst QC o copertura QC inferiore al 50% il caso e inconclusivo.',
        'I limiti morfologici vengono costruiti solo dai sette burst del riferimento, con margini operativi espliciti; non sono intervalli di confidenza o prove di equivalenza biologica. Le quattro soglie temporali riusano le scale gia dichiarate nella ricerca mirata.',
        f'Controllo interno lasciando fuori un burst alla volta: {sum(r["within_all"] for r in loo)}/{len(loo)} burst entro tutti i limiti costruiti sugli altri. Le soglie NON sono state corrette per migliorare questo risultato.',
        'Se questo controllo interno e scarso o strict/primary/lenient divergono, il giudizio dipende dai pochi dati o dai limiti operativi: non reinterpretarlo come prova di incapacita del modello.',
        '', '## Repliche gia disponibili','',
        '| Run | Circuito | Compatibili / tentativi | Tutte le repliche archiviate compatibili? |',
        '|---|---|---:|---|']
    for r in replicas:lines.append(f"| {r['source_run']} | {r['candidate_id']} | {r['compatible_primary']}/{r['replicas']} | {r['all_archived_replicas_compatible']} |")
    lines+=['','Sono i semi dei precedenti job, gia osservati. Un successo solo nella discovery non dispone automaticamente di tre repliche; non viene promosso a risultato confermato.',
            '', '## Come leggere le figure','',
            'In alto: singoli burst e profilo mediano con quartili. In basso a sinistra: ogni tratto temporale contro il suo inviluppo operativo. In basso a destra: frazione di area accumulata; se la curva raggiunge subito 1, manca attivita tardiva.',
            'all_criteria.csv mostra valore, riferimento, limiti e violazioni per ogni misura. all_cases.csv include anche casi censurati e inconclusivi. strict e lenient sono sensibilita prefissate; non cambiano retroattivamente la decisione primary.',
            '', '## Dopo questa fase','',
            'Se presente, training_inventory.json elenca file candidati nelle sole cartelle note e, per CSV, le intestazioni. Non carica i dataset e non certifica che siano dati di training. In particolare un CSV con x_o potrebbe contenere posterior predictive, non il milione di simulazioni del prior.',
            'Il controllo del training deve stabilire se sono disponibili parametri, spike/rate e metadati coerenti: nuove feature morfologiche non possono essere ricostruite dalle sole quattro feature scalari.',
            '', 'Riferimento metodologico generale: [Cranmer, Brehmer e Louppe, The frontier of simulation-based inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC7720103/). Il presente criterio operativo e specifico della tesi, non un metodo convalidato da quella fonte.',
            '', 'Input modificati: '+str(status.get('changed_inputs','controllo non disponibile'))]
    (run/'LEGGIMI_RISULTATI.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive=run/'report_finale_da_condividere.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for f in sorted(run.rglob('*')):
            if not f.is_file():continue
            rel=f.relative_to(run)
            if any(x in rel.parts for x in ['__pycache__','matplotlib_cache']):continue
            allowed=f.suffix in ['.json','.csv','.md','.py','.sh','.slurm','.png','.pdf','.out','.err'] or f.name=='SHA256SUMS'
            if f.name=='profile.npz':allowed=f.parent==run/'target' or f.parent.name in ids
            if allowed:tar.add(f,arcname='report_finale/'+rel.as_posix(),recursive=False)
    print('Report:',archive,flush=True)
    return archive


if __name__=='__main__':collect(Path(sys.argv[1]),inventory_base=Path('/scratch1/fmanisi/automind_sara_test'))
