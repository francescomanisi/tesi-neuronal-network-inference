"""Solo lettura degli spike salvati; nessuna inferenza o esecuzione di Brian2."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime,timezone
import importlib
import inspect
import json
import os
from pathlib import Path
import traceback
import numpy as np
import legacy_core as old
import quality_core as qc


def utc():return datetime.now(timezone.utc).isoformat()


def draw(out,label,rates,events,epochs,profiles,target_profiles,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    t,y=rates['t_ds'],rates['avgpop_rate']
    # Inviluppo min/max: non perdere picchi nel contesto dell'intera registrazione.
    size=len(y)//200
    trimmed=y[:size*200].reshape(size,200)
    tt=t[:size*200:200]
    axes[0].fill_between(tt,trimmed.min(axis=1),trimmed.max(axis=1),color='.3')
    axes[0].set(xlim=(0,200),xlabel='Tempo (s)',ylabel='Rate medio per serie',title='Contesto: inviluppo min/max')
    shown=0
    ordered=sorted(events,key=lambda r:r['qc_accepted'])
    for row in ordered:
        if 'saved_epoch_index' not in row:continue
        axes[1].plot(old.GRID,epochs[row['saved_epoch_index']],lw=1,label=f"t={row['peak_time_s']:.2f}, QC {'si' if row['qc_accepted'] else 'no'}")
        axes[1].axhline(row['baseline_rate'],color='.6',lw=.5,ls='--')
        shown+=1
        if shown==3:break
    if shown:axes[1].legend(fontsize=7)
    axes[1].set(xlabel='Tempo dal picco (s)',title='Prime epoche scartate, poi accettate',xlim=(-1,3))
    if target_profiles:
        axes[2].plot(old.GRID,target_profiles['normalized_median'],c='black',label='Riferimento QC')
        axes[2].fill_between(old.GRID,target_profiles['normalized_q25'],target_profiles['normalized_q75'],color='.4',alpha=.15)
    if summary['state']=='qc_comparable' and profiles:
        axes[2].plot(old.GRID,profiles['normalized_median'],c='#2872b6',label=label)
        axes[2].fill_between(old.GRID,profiles['normalized_q25'],profiles['normalized_q75'],color='#2872b6',alpha=.15)
    else:
        axes[2].text(.05,.1,'Meno di 3 epoche QC:\nnessun confronto di forma',transform=axes[2].transAxes)
    axes[2].set(xlabel='Tempo dal picco (s)',ylabel='Rate sopra baseline / ampiezza',title='Mediana e quartili delle epoche QC',xlim=(-1,3))
    axes[2].legend(fontsize=7)
    fig.suptitle(f"{label}: {summary['qc_accepted_epochs']}/{summary['peaks_common_window']} epoche accettate (criteri esplorativi)")
    fig.tight_layout()
    fig.savefig(out/f'{label}.png',dpi=140)
    fig.savefig(out/f'{label}.pdf')
    plt.close(fig)


def save_case(folder,label,rates,bursts,target=None):
    folder.mkdir(parents=True,exist_ok=False)
    summary,events,profiles,epochs,indices=qc.analyze(rates,bursts,label)
    if target:qc.compare(summary,profiles,*target)
    old.write_json(folder/'events.json',events)
    old.write_json(folder/'quality.json',summary)
    np.savez_compressed(folder/'epochs.npz',time_relative_s=old.GRID,raw_epochs=epochs,accepted_indices=indices)
    if profiles:np.savez_compressed(folder/'profile.npz',time_relative_s=old.GRID,**profiles)
    # Traccia completa su HPC per rianalisi, non inserita nel piccolo report.
    np.savez_compressed(folder/'rate.npz',time_s=rates['t_ds'],rate=rates['avgpop_rate'])
    return summary,events,profiles,epochs


def execute(args):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Usare il launcher Slurm')
    source,out=args.source.resolve(),args.output.resolve()
    if source==out or source in out.parents:raise ValueError('Output dentro gli input')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'execution.lock').open('x') as lock:lock.write(utc())
    for name in ('cases','figures','target','provenance'): (out/name).mkdir(exist_ok=True)
    old.write_json(out/'protocol.json',qc.SETTINGS)
    ledger={}
    status={'state':'initializing','started_utc':utc(),'source_run':str(source),'new_simulations':0,'new_training':False,'errors':[],'plot_errors':[]}
    old.write_json(out/'run_status.json',status)
    code=1
    try:
        env=old.load_recorded(source/'provenance/environment.json',ledger,'json')
        # Anche le dipendenze caricate per interpretare i pickle devono essere quelle verificate.
        for name,item in env['modules'].items():
            mod=importlib.import_module(name)
            path=Path(inspect.getsourcefile(mod)).resolve()
            if old.sha256(path)!=item['sha256']:raise ValueError('Sorgente AutoMIND diverso: '+name)
            ledger[str(path)]=item['sha256']
        from automind.analysis import spikes_summary
        prior_state=old.load_recorded(source/'run_status.json',ledger,'json')
        if prior_state.get('state')!='completed_for_review' or prior_state.get('total_simulations')!=221:
            raise ValueError('Run sorgente diverso dal pilota di 221 simulazioni verificato')
        cached=old.load_recorded(source/'target/evaluation.pickle',ledger)
        source_eval=old.load_recorded(source/'target/evaluation.json',ledger,'json')
        original_ledger=old.load_recorded(source/'provenance/protected_inputs.json',ledger,'json')
        target_path=args.baseline.resolve()/'target/spikes_seconds.pickle'
        if original_ledger.get(str(target_path))!=old.sha256(target_path):
            raise ValueError('Spike del riferimento diversi dal pilota')
        spikes=old.load_recorded(target_path,ledger)
        rates,bursts,obs=old.harmonized(spikes,cached['params'],spikes_summary)
        target_times=[r['peak_time_s'] for r in source_eval['events']]
        current=np.asarray(bursts['burst_times'])
        current=current[(current>=old.START)&(current<old.END)]
        if current.shape!=np.asarray(target_times).shape or not np.allclose(current,target_times,rtol=0,atol=1e-8):
            raise ValueError('Rilevamento del riferimento diverso da quello verificato')
        target_summary,target_events,target_profiles,target_epochs=save_case(out/'target'/'reference','reference',rates,bursts)
        if target_summary['state']!='qc_comparable':raise ValueError('Riferimento non confrontabile con il QC prefissato: rivedere senza cambiare soglie automaticamente')
        draw(out/'figures','reference',rates,target_events,target_epochs,target_profiles,target_profiles,target_summary)
        target=(target_summary,target_profiles)
        del spikes,rates,target_epochs
        manifest=[]
        for phase in ('discovery','validation'):
            for f in sorted((source/phase).glob('*/status.json')):
                s=old.load_recorded(f,ledger,'json')
                manifest.append((phase,f.parent,s))
        if len(manifest)!=221:raise ValueError('Attesi 221 stati sorgente')
        status.update(state='reanalyzing',expected_cases=len(manifest))
        old.write_json(out/'run_status.json',status)
        selected={'prior_032','prior_045','prior_049','prior_075','prior_095','prior_108','prior_141','prior_168','prior_193'}
        rows=[]
        for phase,folder,previous in manifest:
            label=folder.name
            row={'dataset':label,'phase':phase,'source_state':previous['state'],'source_candidate_id':previous.get('source_candidate_id'),
                 'old_eligible':previous.get('eligible',False),'old_normalized_profile_rmse':previous.get('normalized_profile_rmse'),
                 'old_timing_score':previous.get('timing_score'),'actual_sim_time_s':previous.get('actual_sim_time_s')}
            case=out/'cases'/label
            try:
                if previous.get('early_stopped') or previous.get('actual_sim_time_s',0)<200:
                    row['state']='censored_early_stop' if previous.get('early_stopped') else 'source_incomplete_or_error'
                    case.mkdir()
                elif previous['state'] in ('simulation_error','worker_error','simulator_empty_return'):
                    row['state']='source_incomplete_or_error';case.mkdir()
                else:
                    raw_path=folder/'simulation_raw.pickle'
                    digest=old.sha256(raw_path)
                    if digest!=previous.get('raw_sha256'):raise ValueError('Hash simulazione diverso: '+label)
                    raw=old.load_recorded(raw_path,ledger)
                    rates,bursts,obs=old.harmonized(raw[1],cached['params'],spikes_summary)
                    archived_bursts=folder/'burst_summary.json'
                    if archived_bursts.exists():
                        archived=old.load_recorded(archived_bursts,ledger,'json')
                        aa,bb=np.asarray(archived['burst_times']),np.asarray(bursts['burst_times'])
                        if aa.shape!=bb.shape or not np.allclose(aa,bb,rtol=0,atol=1e-8):raise ValueError('Picchi diversi dal pilota: '+label)
                    summary,events,profiles,epochs=save_case(case,label,rates,bursts,target)
                    row.update(summary)
                    row.update(obs)
                    if label in selected or phase=='validation':
                        try:draw(out/'figures',label,rates,events,epochs,profiles,target_profiles,summary)
                        except Exception:status['plot_errors'].append({'dataset':label,'error':traceback.format_exc()})
                    del raw,rates,epochs,profiles
                old.write_json(case/'status.json',row)
            except Exception:
                row.update(state='analysis_error',error=traceback.format_exc())
                case.mkdir(exist_ok=True)
                old.write_json(case/'status.json',row)
                status['errors'].append(label)
            rows.append(row)
            print(label,row['state'],flush=True)
            old.write_json(out/'summary.json',rows)
        code=4 if status['errors'] else 0
        status.update(state='completed_with_errors' if code else 'completed_for_review',processed_cases=len(rows))
    except Exception:
        status.update(state='failed',error=traceback.format_exc());traceback.print_exc()
    finally:
        changed=[path for path,digest in ledger.items() if not Path(path).is_file() or old.sha256(path)!=digest]
        if changed:code=5;status['state']='input_integrity_failed'
        status.update(changed_inputs=changed,protected_inputs=len(ledger),finished_utc=utc(),exit_code=code)
        old.write_json(out/'provenance/protected_inputs.json',ledger)
        old.write_json(out/'run_status.json',status)
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    import sys
    sys.exit(execute(parser.parse_args()))
