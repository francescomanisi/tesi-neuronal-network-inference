"""Report ricostruibile anche dopo un job interrotto; non avvia simulazioni."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tarfile
import traceback
import numpy as np
import benchmark_core as b
import legacy_core as m
import protocol as p

MEASURES = p.OBJECTIVES + ['balanced_score','morphology_score','height_score','normalized_profile_rmse',
    'occupancy80_first_second_median','late_area_fraction_median','width_50_s_median',
    'rise_10_90_s_median','decay_90_10_s_median','time_above50_postpeak_s_median','peak_rate_median']


def read(path,default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def write_csv(path, rows):
    if not rows: return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)


def summarize_validation(rows):
    groups = sorted(set(r['source_candidate_id'] for r in rows))
    result=[]
    for cid in groups:
        group=[r for r in rows if r['source_candidate_id']==cid]
        valid=[r for r in group if p.eligible(r)]
        row={'candidate_id':cid,'control':cid in p.ANCHORS,'attempted':len(group),
             'expected_seeds':len(p.VALIDATION_SEEDS),'evaluable':len(valid),'states':dict(Counter(r['state'] for r in group))}
        for key in MEASURES:
            values=[r[key] for r in valid if isinstance(r.get(key),(int,float)) and np.isfinite(r[key])]
            row[key+'_n']=len(values)
            row[key+'_median']=float(np.median(values)) if values else None
            row[key+'_min']=float(min(values)) if values else None
            row[key+'_max']=float(max(values)) if values else None
        result.append(row)
    return result


def paired_comparisons(rows):
    result=[]
    ids=sorted(set(r['source_candidate_id'] for r in rows)-set(p.ANCHORS))
    for cid in ids:
        for control in p.ANCHORS:
            for seed in p.VALIDATION_SEEDS:
                a=next((r for r in rows if r['source_candidate_id']==cid and r['random_seed']==seed),None)
                c=next((r for r in rows if r['source_candidate_id']==control and r['random_seed']==seed),None)
                out={'candidate_id':cid,'control':control,'seed':seed,'paired_evaluable':bool(a and c and p.eligible(a) and p.eligible(c))}
                if out['paired_evaluable']:
                    for key in p.OBJECTIVES+['balanced_score']:
                        out[key+'_difference']=a[key]-c[key]
                    out['all_four_no_worse']=all(out[k+'_difference']<=0 for k in p.OBJECTIVES)
                    out['at_least_one_better']=any(out[k+'_difference']<0 for k in p.OBJECTIVES)
                result.append(out)
    return result


def plot_case(folder,target_folder,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not (folder/'profile.npz').is_file(): return
    summary=read(folder/'metrics.json',{})
    if summary.get('qc_state')!='qc_comparable': return
    with np.load(folder/'profile.npz') as z: profile={k:z[k] for k in z.files}
    with np.load(target_folder/'profile.npz') as z: target={k:z[k] for k in z.files}
    with np.load(folder/'epochs.npz') as z: epochs=z['raw_epochs']; indices=z['accepted_indices']
    events=read(folder/'events.json',[])
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    for index in indices[:3]:
        row=next(r for r in events if r.get('saved_epoch_index')==int(index))
        norm=(epochs[index]-row['baseline_rate'])/row['amplitude_above_baseline']
        axes[0].plot(m.GRID,norm,lw=1,label=f"Picco a {row['peak_time_s']:.2f} s")
    axes[0].set(title='Primi tre burst che superano il QC',ylabel='Rate normalizzato')
    axes[0].legend(fontsize=7)
    for ax,prefix,title in [(axes[1],'normalized','Forma: mediana e quartili dei burst'),(axes[2],'raw','Rate assoluto: confronto esplorativo')]:
        for data,color,label in [(target,'black','Riferimento'),(profile,'#2872b6','Simulazione')]:
            ax.plot(m.GRID,data[prefix+'_median'],color=color,label=label)
            ax.fill_between(m.GRID,data[prefix+'_q25'],data[prefix+'_q75'],color=color,alpha=.15)
        ax.set(title=title,ylabel='Rate normalizzato' if prefix=='normalized' else 'Spike/s per serie registrata')
        ax.legend(fontsize=8)
    for ax in axes: ax.set(xlim=(-1,3),xlabel='Tempo dal picco (s)'); ax.axvline(0,color='.6',lw=.5)
    fig.suptitle(f"{folder.name}: {summary['qc_accepted_epochs']}/{summary['peaks_common_window']} epoche QC")
    fig.text(.5,.01,'Quartili tra burst, non intervalli di confidenza. Elettrodo e neurone non sono unita equivalenti.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(out/(folder.name+'.png'),dpi=140)
    fig.savefig(out/(folder.name+'.pdf'))
    plt.close(fig)


def collect(run, make_plots=True):
    run=Path(run).resolve()
    (run/'tables').mkdir(exist_ok=True)
    (run/'figures').mkdir(exist_ok=True)
    discovery=[read(f) for f in sorted((run/'discovery').glob('*/status.json'))]
    validation=[read(f) for f in sorted((run/'validation').glob('*/status.json'))]
    state=read(run/'run_status.json',{})
    selection=read(run/'selection.json',{})
    selected=selection.get('selected_before_validation',[])
    b.save_json(run/'tables/discovery.json',discovery)
    b.save_json(run/'tables/validation.json',validation)
    write_csv(run/'tables/discovery.csv',discovery)
    write_csv(run/'tables/validation.csv',validation)
    groups=summarize_validation(validation)
    pairs=paired_comparisons(validation)
    b.save_json(run/'tables/validation_summary.json',groups)
    write_csv(run/'tables/validation_summary.csv',groups)
    write_csv(run/'tables/paired_comparisons.csv',pairs)
    folders=[run/'discovery'/r['candidate_id'] for r in selected]+[run/'validation'/r['candidate_id'] for r in validation]
    plot_errors=[]
    if make_plots and (run/'target/profile.npz').exists():
        for folder in [run/'target']+folders:
            try: plot_case(folder,run/'target',run/'figures')
            except Exception: plot_errors.append({'candidate':folder.name,'error':traceback.format_exc()})
    b.save_json(run/'report_status.json',{'plot_errors':plot_errors,'generated_utc':b.utc(),'plots_requested':make_plots})
    lines=['# Ricerca mirata sul riferimento ufficiale Demo 2','',
        'Modello originale invariato. 150 proposte locali e 50 dal prior; nessun nuovo addestramento.',
        'Questo e un esperimento esplorativo su un solo riferimento, non una dimostrazione di generalizzazione.','',
        f"Stato: {state.get('state','non disponibile')}; exit job: {read(run/'job_exit.json',{})}.",
        f'Discovery: {len(discovery)}/200 stati presenti; {sum(p.eligible(r) for r in discovery)} valutabili.',
        f'Verifica: {len(validation)} stati presenti; {sum(p.eligible(r) for r in validation)} valutabili.',
        f"Stati discovery: {dict(Counter(r['state'] for r in discovery))}.",
        f"Stati verifica: {dict(Counter(r['state'] for r in validation))}.",
        f'Errori figure: {len(plot_errors)}. Consultare report_status.json.',
        '','## Come leggere il risultato','',
        'La linea nera e il riferimento. Il primo pannello mostra burst singoli accettati dal QC; il secondo mediana e quartili; il terzo il rate assoluto. Le fasce descrivono differenze tra burst, non la certezza del fit.',
        'Occupancy80: frazione del primo secondo che resta sopra l\'80% del picco. La coda e la frazione di area positiva tra 1 e 3 secondi. Per entrambi cerchiamo vicinanza al riferimento, non il minimo valore.',
        'Gli score misurano distanza: piu basso = piu vicino. Le scale non sono soglie scientificamente convalidate. Controllare tutte le colonne e gli eventi, non soltanto balanced_score.',
        'I tre semi di verifica non sono stati usati per selezionare i nuovi circuiti. I controlli sono ripetuti con gli stessi semi. Le mediane escludono i tentativi non valutabili: leggere SEMPRE il conteggio x/3. Tre semi non bastano per affermare robustezza generale.',
        'paired_comparisons.csv riporta differenze candidato-controllo a parita di seme (negativo = score migliore). Un valore mancante indica un confronto non valutabile; non viene sostituito con zero.',
        'Timing usa ora una differenza assoluta per il CV: non confrontare direttamente questo score con il vecchio ranking. Il detector e il QC non cambiano.',
        'Arresti anticipati sono osservazioni censurate; meno di tre epoche QC impedisce questo confronto, senza dimostrare assenza di burst.',
        '','## Verifica sui nuovi semi','',
        '| Circuito | Valutabili | Score bilanciato mediano | RMSE mediana | Occupancy80 mediana | Coda mediana |',
        '|---|---:|---:|---:|---:|---:|']
    def fmt(x): return 'n.d.' if x is None else f'{x:.4g}'
    for r in groups:
        lines.append(f"| {r['candidate_id']} | {r['evaluable']}/{r['expected_seeds']} | {fmt(r['balanced_score_median'])} | {fmt(r['normalized_profile_rmse_median'])} | {fmt(r['occupancy80_first_second_median_median'])} | {fmt(r['late_area_fraction_median_median'])} |")
    target=read(run/'target/metrics.json',{})
    lines+=['',f"Riferimento: occupancy80={target.get('occupancy80_first_second_median')}; coda={target.get('late_area_fraction_median')}",
            '', 'Input protetti modificati: '+str(state.get('changed_inputs','controllo finale non disponibile')),
            'Un archivio puo contenere un job parziale: controllare stato, exit code, conteggi ed errori prima di interpretarlo.']
    (run/'LEGGIMI_RISULTATI.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    chosen_dirs=set(folders)
    members=[]
    for f in sorted(run.rglob('*')):
        if not f.is_file(): continue
        rel=f.relative_to(run)
        if '__pycache__' in rel.parts or 'cython_cache' in rel.parts or 'matplotlib_cache' in rel.parts: continue
        allowed=f.suffix in ['.json','.csv','.md','.py','.sh','.slurm','.png','.pdf'] or f.name=='SHA256SUMS'
        if f.suffix in ['.out','.err']: allowed=True
        if f.name in ['analysis.log','simulator.log']:
            s=read(f.parent/'status.json',{})
            allowed=s.get('state') in ['simulation_error','simulator_empty_return','analysis_error','worker_error']
        if f.suffix=='.npz': allowed=(f.parent==run/'target' or f.parent in chosen_dirs) and f.name in ['epochs.npz','profile.npz']
        if allowed: members.append(f)
    # Mai includere pickle degli spike, cache o l'archivio stesso.
    archive=run/'report_mirata_da_condividere.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for f in members: tar.add(f,arcname='report_mirata/'+f.relative_to(run).as_posix(),recursive=False)
    print('Archivio:',archive,flush=True)
    return archive


if __name__=='__main__': collect(Path(sys.argv[1]))
