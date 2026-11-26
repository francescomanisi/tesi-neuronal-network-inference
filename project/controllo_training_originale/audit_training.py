#!/usr/bin/env python3
"""Audit training locale: tabelle complete e, se presenti, raw collegabili. Zero simulazioni."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile
import numpy as np
import legacy_core as old
import training_core as tc

BASE=Path('/scratch1/fmanisi/automind_sara_test')
PROJECT=Path('/scratch1/fmanisi/tesi_automind')
MIRATA='ricerca_mirata/mirata_20260921T144001Z_RUBzjy'
BENCH='benchmark_riferimento/demo2_20260918T152400Z_n6wWa2'
SKIP={'env_automind','.git','__pycache__','.cache','node_modules','outputs',
      'benchmark_riferimento','ricerca_circuiti','esplorazione_prior','ricerca_mirata',
      'valutazione_finale','verifica_training','controlli_durata','controlli_burst',
      'controlli_riferimento','controlli_morfologia','rianalisi_morfologia','rianalisi_qualita'}
RAW_LIMIT=40
TABLE_TOTAL_LIMIT=16*1024**3


def utc():return datetime.now(timezone.utc).isoformat()


def scan(roots):
    entries=[];notes=[];walked=0;truncated=False
    for root in roots:
        if not root.is_dir():notes.append({'root':str(root),'state':'absent'});continue
        for folder,dirs,files in os.walk(root,followlinks=False):
            depth=len(Path(folder).relative_to(root).parts)
            dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.startswith(('.','dati_')) and not (Path(folder)/d).is_symlink())
            if depth>=7:
                if dirs:notes.append({'path':folder,'state':'depth_limit','omitted':dirs[:]});truncated=True
                dirs[:]=[]
            for name in sorted(files):
                walked+=1
                if walked>20000:truncated=True;break
                path=Path(folder)/name
                if path.is_symlink():continue
                if path.suffix.lower() in ('.csv','.zip','.h5','.hdf5','.pickle','.npz','.toml','.md','.ipynb') or name.endswith(('.tar.gz','.tgz')):
                    st=path.stat();entries.append({'path':str(path),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
            if walked>20000:break
        if walked>20000:break
    return {'roots':[str(r) for r in roots],'files':entries,'notes':notes,'truncated':truncated,'visited_files':walked,
            'exclusions':sorted(SKIP),'depth_limit':7,'not_a_search_of_entire_HPC':True}


def discover_tables(entries):
    tables=[];archives=[];raw=[]
    for entry in entries:
        path=Path(entry['path']);low=str(path).lower()
        if path.suffix.lower()=='.csv':tables.append((path,None))
        elif path.suffix.lower()=='.zip':
            members=[];note={'path':str(path),'members':members}
            try:
                with zipfile.ZipFile(path) as z:
                    if len(z.infolist())>30000:raise ValueError('Archivio oltre limite 30000 membri')
                    for m in z.infolist():
                        if m.is_dir():continue
                        if not tc.safe_member(m.filename):raise ValueError('Percorso membro non sicuro')
                        if m.filename.lower().endswith(('.csv','.h5','.hdf5','.pickle','.md','.json','.toml')):
                            members.append({'name':m.filename,'bytes':m.file_size})
                        if m.filename.lower().endswith('.csv'):
                            if m.file_size<=tc.MAX_TABLE_BYTES:tables.append((path,m.filename))
                            else:members[-1]['skipped']='CSV maggiore di 4 GiB'
                note['state']='inspected_without_extraction'
            except Exception as e:note.update(state='error',error=str(e))
            archives.append(note)
        elif path.suffix.lower() in ('.h5','.hdf5') and ('raw_data' in low or 'training' in low):raw.append(path)
    return tables,archives,raw


def hard_h5_object(h,path,h5py):
    """Do not follow soft/external links at any level of a dataset path."""
    node=h
    for part in path.strip('/').split('/'):
        if not isinstance(node,h5py.Group) or not isinstance(node.get(part,getlink=True),h5py.HardLink):
            raise ValueError('Link HDF5 non locale o schema non supportato: '+path)
        node=node[part]
    return node


def preflight(base,project):
    required=[base/MIRATA/'target/evaluation.pickle',base/MIRATA/'provenance/protected_inputs.json',
              base/MIRATA/'provenance/environment.json',base/BENCH/'target/spikes_seconds.pickle',
              project/'automind/automind/analysis/spikes_summary.py',
              project/'automind/automind/utils/analysis_utils.py',
              base/BENCH/'provenance/environment.json']
    absent=[str(p) for p in required if not p.is_file()]
    if absent:raise FileNotFoundError('Sorgenti verificate mancanti:\n'+'\n'.join(absent))
    print('Preflight: sorgenti del riferimento presenti. Training non richiesto al preflight: la sua disponibilita e oggetto dell audit.')


def load_official_modules():
    # Same import order as the successful original reference check.
    # data_utils -> dist_utils -> analysis_utils resolves the upstream cycle;
    # analysis_utils first fails while its functions are still undefined.
    from automind.utils import data_utils, analysis_utils, dist_utils
    from automind.analysis import spikes_summary
    return analysis_utils,spikes_summary


def official_reference(spikes,params,analysis_utils,out):
    """Use the verified official pipeline, which also computes subpeak summaries."""
    expected=[24.393750,.2010137083,1.5242694571,1.4212443813]
    diagnostic={'method':'compute_spike_burst_features','duration_s':250.,'seed':20241121,
                'features':tc.TIMING,'expected':expected,'atol':1e-4,'state':'started'}
    old.write_json(out/'reference_250_check.json',diagnostic)
    rng_state=np.random.get_state()
    try:
        working=deepcopy(spikes);working['t_end']=250.
        np.random.seed(20241121)
        summary,rates,bursts=analysis_utils.compute_spike_burst_features(working,deepcopy(params))
        summary.to_csv(out/'reference_250_features.csv',index=False)
        if len(summary)!=1:raise ValueError('Riferimento: attesa una riga di feature')
        values=summary.iloc[0].to_dict()
        observed=np.array([values.get(k,np.nan) for k in tc.TIMING],float)
        matched=np.isclose(observed,expected,rtol=0,atol=1e-4)
        diagnostic.update(observed=observed,difference=observed-np.array(expected),within_tolerance=matched,
                          burst_times_s=bursts.get('burst_times',[]),state='matched' if matched.all() else 'mismatch')
        old.write_json(out/'reference_250_check.json',diagnostic)
        if not matched.all():raise ValueError('Quattro feature a 250 s diverse dal controllo ufficiale; vedere reference_250_check.json')
        required=['burst_mean_fr_mean','burst_numsubpeaks_mean']
        if any(not np.isfinite(values.get(k,np.nan)) for k in required):
            raise ValueError('Feature morfologiche dei sottopicchi assenti/non finite nel riferimento')
        return values
    except Exception as e:
        diagnostic['error']=str(e)
        if diagnostic['state'] in ('started','matched'):diagnostic['state']='failed'
        old.write_json(out/'reference_250_check.json',diagnostic)
        raise
    finally:np.random.set_state(rng_state)


def prepare_target(base,out,ledger):
    import final_core as core
    import quality_core as qc
    analysis_utils,ss=load_official_modules()
    benchmark_env=old.load_recorded(base/BENCH/'provenance/environment.json',ledger,'json')
    module_path=Path(inspect.getsourcefile(analysis_utils)).resolve()
    expected_hash=benchmark_env['modules']['automind.utils.analysis_utils']['sha256']
    if old.sha256(module_path)!=expected_hash:raise ValueError('Funzione ufficiale cambiata rispetto al benchmark')
    ledger[str(module_path)]=expected_hash
    (out/'provenance/analysis_utils.py').write_text(inspect.getsource(analysis_utils),encoding='utf-8')
    protocol=old.load_recorded(Path(__file__).parent/'PROTOCOL_FROZEN.json',ledger,'json')
    if old.clean(core.SETTINGS)!=protocol:raise ValueError('Protocollo diverso dai criteri congelati')
    prior_env=old.load_recorded(base/MIRATA/'provenance/environment.json',ledger,'json')
    for name in ('automind.analysis.spikes_summary','automind.sim.b2_models','automind.sim.runners'):
        module=importlib.import_module(name);path=Path(inspect.getsourcefile(module))
        expected=prior_env['modules'][name]['sha256'];actual=old.sha256(path)
        if expected!=actual:raise ValueError('Codice AutoMIND cambiato: '+name)
        ledger[str(path.resolve())]=actual
    cache=old.load_recorded(base/MIRATA/'target/evaluation.pickle',ledger)
    protected=old.load_recorded(base/MIRATA/'provenance/protected_inputs.json',ledger,'json')
    source=base/BENCH/'target/spikes_seconds.pickle'
    if old.sha256(source)!=protected[str(source)]:raise ValueError('Spike di riferimento cambiati')
    spikes=old.load_recorded(source,ledger)
    rates,bursts,info=old.harmonized(spikes,cache['params'],ss)
    q,_,profiles,epochs,indices=qc.analyze(rates,bursts,'reference')
    rows,_=core.describe_epochs(epochs,indices);timing=core.timing_features(bursts)
    cal=core.calibrate(rows,timing)
    frozen=old.load_recorded(Path(__file__).parent/'CALIBRAZIONE_RIFERIMENTO.json',ledger,'json')
    if len(rows)!=7 or not np.allclose(timing,frozen['timing'],rtol=0,atol=1e-8):raise ValueError('Riferimento congelato non riprodotto')
    for key in frozen['bounds']:
        if not np.allclose([cal['bounds'][key][v] for v in ('center','radius')],
                           [frozen['bounds'][key][v] for v in ('center','radius')],rtol=0,atol=1e-8):raise ValueError('Calibrazione cambiata: '+key)
    target200=ss.compute_burst_summaries(bursts).iloc[0].to_dict()
    target250=official_reference(spikes,cache['params'],analysis_utils,out)
    result={'250':target250,'200_detector_full':target200,'200_frozen_window_timing':dict(zip(tc.TIMING,timing)),
            'note':'CSV screening uses the 250 s target; duration/detector provenance of each CSV still requires checking. Raw profile audit uses the unchanged common [5.1,200) window.'}
    old.write_json(out/'reference_summary.json',result);old.write_json(out/'reference_calibration.json',cal)
    np.savez_compressed(out/'reference_profile.npz',time_relative_s=old.GRID,**profiles)
    (out/'provenance/spikes_summary.py').write_text(inspect.getsource(ss),encoding='utf-8')
    old.write_json(out/'provenance/reference_environment.json',{'previous':prior_env,'python':sys.version,'reference_info':info})
    return result,cache['params'],ss,cal,profiles


def documentation(project,out):
    repo=project/'automind';results=[]
    for path in [repo/'datasets/README.md',repo/'README.md']+sorted((repo/'notebooks').glob('*.ipynb')):
        if not path.is_file() or path.stat().st_size>8*1024**2:continue
        txt=path.read_text(encoding='utf-8')
        if path.suffix=='.ipynb':
            cells=json.loads(txt)['cells'];txt='\n'.join(''.join(c.get('source',[])) for c in cells)
        lines=[line for line in txt.splitlines() if any(k in line.lower() for k in ('training_prior','training.zip','heldout','discovered_posterior','summary_data','raw simulation','coming soon','read_csv','figshare'))]
        results.append({'path':str(path),'sha256':old.sha256(path),'relevant_lines':lines[:100]})
    try:
        git=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,timeout=10)
        revision=git.stdout.strip() if git.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):revision=None
    old.write_json(out/'provenance/dataset_documentation.json',{'repository_commit':revision,'sources':results,
        'official_url':'https://github.com/mackelab/automind/blob/main/datasets/README.md'})


def inspect_raw(paths,selected,params,ss,cal,profiles,out):
    """Match identifiers without extracting archives. Bounded independent raw re-analysis."""
    import h5py
    import quality_core as qc
    import final_core as core
    results=[];inspections=[];attempts=0
    # Training candidates first, then heldout, then other datasets; deterministic row order.
    chosen=sorted(selected,key=lambda r:('training_candidate' not in r['source_kind'], 'uniform_control' not in r['selected_by'],r['table'],int(r['_data_row'])))
    used=set()
    for path in sorted(paths):
        before=path.stat();note={'path':str(path),'before_size':before.st_size,'before_mtime_ns':before.st_mtime_ns,'matches':0}
        try:
            with h5py.File(path,'r') as h:
                note['top_level_keys']=list(h.keys())[:30]
                for row in chosen:
                    batch=row.get(tc.META[0]);seed=row.get(tc.META[1])
                    if not isinstance(batch,(int,float)) or not isinstance(seed,(int,float)) or not np.isfinite([batch,seed]).all():continue
                    if int(batch)!=batch or int(seed)!=seed:continue
                    runid=f'{int(batch)}/{int(seed)}';group=f'{runid}/spikes/exc_spikes'
                    if attempts>=RAW_LIMIT or (str(path),runid) in used:continue
                    try:hard_h5_object(h,group,h5py)
                    except (ValueError,KeyError):continue
                    used.add((str(path),runid));attempts+=1;note['matches']+=1
                    item={'source':str(path),'run_id':runid,'table':row['table'],'source_kind':row['source_kind'],
                          'selected_by':row['selected_by'],'link_basis':'batch_seed/random_seed only; model version/config identity requires provenance review'}
                    print(f'Raw {attempts}/{RAW_LIMIT}: {path.name} {runid}',flush=True)
                    try:
                        # Prevent transparent reads through external links and cap each spike payload at 64 MiB.
                        g=hard_h5_object(h,group,h5py)
                        if any(not isinstance(g.get(k,getlink=True),h5py.HardLink) for k in g):raise ValueError('Non-hard link in raw')
                        if len(g)>10000:raise ValueError('Troppi canali')
                        if any(not isinstance(g[k],h5py.Dataset) or g[k].ndim!=1 for k in g):raise ValueError('Schema raw non supportato')
                        if sum(g[k].size*8 for k in g)>64*1024**2:raise ValueError('Raw oltre 64 MiB per circuito')
                        pop={k:np.asarray(g[k],float) for k in g}
                        digest=hashlib.sha256()
                        for k in sorted(pop):digest.update(k.encode()+b'\0');digest.update(pop[k].tobytes())
                        item['selected_spikes_sha256']=digest.hexdigest()
                        try:metadata_end=hard_h5_object(h,runid+'/timeseries/t_end',h5py)
                        except (ValueError,KeyError):metadata_end=None
                        item['raw_t_end_s']=float(metadata_end[()]) if isinstance(metadata_end,h5py.Dataset) and metadata_end.shape==() else None
                        if item['raw_t_end_s'] is not None and item['raw_t_end_s']<200:raise ValueError('Raw durata <200 s')
                        # The summary row provides simulation duration; max spike time is NOT a duration estimate.
                        if not np.isfinite(row.get('params_settings.sim_time',np.nan)) or row['params_settings.sim_time']<200:raise ValueError('Durata non documentata')
                        rates,bursts,info=old.harmonized({'exc_spikes':pop},params,ss)
                        q,events,prof,epochs,indices=qc.analyze(rates,bursts,runid)
                        features,_=core.describe_epochs(epochs,indices);timing=core.timing_features(bursts)
                        evaluation=core.evaluate(features,timing,q['peaks_common_window'],cal)
                        folder=out/'raw_cases'/f'case_{attempts:03d}';folder.mkdir()
                        old.write_json(folder/'evaluation.json',evaluation);old.write_json(folder/'events.json',events)
                        old.write_json(folder/'features.json',features);old.write_json(folder/'quality.json',q)
                        if prof:
                            np.savez_compressed(folder/'profile.npz',time_relative_s=old.GRID,**prof)
                            import matplotlib
                            matplotlib.use('Agg')
                            import matplotlib.pyplot as plt
                            fig,ax=plt.subplots(figsize=(8,4))
                            for p,title,color in ((profiles,'Riferimento','#222222'),(prof,'Raw candidato','#2764aa')):
                                ax.plot(old.GRID,p['normalized_median'],label=title,color=color)
                                ax.fill_between(old.GRID,p['normalized_q25'],p['normalized_q75'],alpha=.15,color=color)
                            ax.set(xlabel='Secondi dal picco',ylabel='Rate normalizzato per burst',title=f'{runid}: {evaluation["primary"]["state"]}')
                            ax.legend();fig.tight_layout();fig.savefig(folder/'profilo.png',dpi=150);plt.close(fig)
                        item.update(state='evaluated_raw_candidate',evaluation=evaluation,info=info,output=str(folder))
                    except Exception as e:item.update(state='inconclusive_raw_error',error=str(e))
                    results.append(item);old.write_json(out/'raw_results.json',results)
        except Exception as e:note.update(error=str(e))
        after=path.stat();note['unchanged_stat']=before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns
        inspections.append(note)
    old.write_json(out/'raw_inventory.json',{'files':inspections,'limit':RAW_LIMIT,'attempted':attempts,
        'selection':'Per table: up to 20 temporal-near, 20 temporal+coarse-morph-near, 20 uniform controls. Global cap 40 attempted raw matches, training/uniform prioritized. No exhaustive raw search or negative proof.',
        'integrity':'Raw files read-only: size/mtime checked, selected spike arrays hashed. No full-file cryptographic immutability claim for large raw HDF5.',
        'absence':'Raw within ZIP is inventoried but not extracted or analyzed automatically.'})
    return results


def run(base,project,out):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Lanciare con lo script Slurm')
    preflight(base,project)
    if out.resolve().parent!=(base/'verifica_training').resolve():raise ValueError('Output fuori dalla cartella nuova prevista')
    (out/'execution.lock').open('x').close()
    for name in ('provenance','tables','raw_cases'):(out/name).mkdir()
    state={'started':utc(),'state':'initializing','new_simulations':0,'new_training':False,'errors':[]}
    ledger={};code=0
    old.write_json(out/'run_status.json',state)
    try:
        targets,params,ss,cal,profiles=prepare_target(base,out,ledger)
        documentation(project,out)
        inv=scan([project,base]);old.write_json(out/'inventory.json',inv)
        tables,archives,raw=discover_tables(inv['files']);old.write_json(out/'archive_inventory.json',archives)
        contract=old.load_recorded(Path(__file__).parent/'PRIOR_CONTRACT.json',ledger,'json')
        reports=[];selected=[];digests={};seen_tables=set();total_bytes=0
        # Analyze plausible training locations before posterior/demo files if budget is exhausted.
        tables.sort(key=lambda x:('training' not in (str(x[0])+(x[1] or '')).lower(),str(x[0]),x[1] or ''))
        for path,member in tables:
            label=str(path)+('!'+member if member else '')
            try:
                header,_=tc.read_header(path,member)
                if not set(tc.TIMING).issubset(header):continue
                if member:
                    with zipfile.ZipFile(path) as z:logical_size=z.getinfo(member).file_size
                else:logical_size=path.stat().st_size
                if path.stat().st_size>8*1024**3:
                    state['errors'].append({'table':label,'state':'container_larger_than_8_GiB'});continue
                if total_bytes+logical_size>TABLE_TOTAL_LIMIT:
                    state['errors'].append({'table':label,'state':'skipped_total_table_budget'});continue
                if str(path) not in digests:
                    digests[str(path)]=old.sha256(path);ledger[str(path.resolve())]=digests[str(path)]
                identity=(digests[str(path)],member)
                if identity in seen_tables:
                    reports.append({'label':label,'state':'byte_identical_alias','identity':identity});continue
                seen_tables.add(identity);total_bytes+=logical_size
                print('Analisi tabella: '+label,flush=True)
                report,rows=tc.analyze_table(path,member,contract['names'],targets,lambda n:print(f'  {n} righe',flush=True) if n%100000==0 else None)
                report['source_sha256']=digests[str(path)];reports.append(report)
                for row in rows:row['source_kind']=report['source_kind']
                selected.extend(rows)
                tag=f'table_{len(reports):03d}'
                old.write_json(out/'tables'/f'{tag}.json',report);old.write_csv(out/'tables'/f'{tag}_shortlist.csv',rows)
                old.write_json(out/'table_results.json',reports)
            except Exception as e:
                state['errors'].append({'table':label,'error':str(e)})
                old.write_json(out/'run_status.json',state)
        old.write_json(out/'table_results.json',reports)
        old.write_json(out/'shortlist.json',selected)
        raw_results=inspect_raw(raw,selected,params,ss,cal,profiles,out)
        raw_inventory=json.loads((out/'raw_inventory.json').read_text(encoding='utf-8'))
        if any(not item['unchanged_stat'] for item in raw_inventory['files']):raise ValueError('Raw modificato durante la lettura')
        for item in raw_inventory['files']:
            if item.get('error'):state['errors'].append({'raw_file':item['path'],'error':item['error']})
        for item in archives:
            if item.get('error'):state['errors'].append({'archive':item['path'],'error':item['error']})
        analyzed=[r for r in reports if r.get('state')=='analyzed']
        candidates=[r for r in analyzed if r.get('source_kind')=='training_candidate_by_path_requires_provenance']
        raw_matches=[r for r in raw_results if r.get('state')=='evaluated_raw_candidate']
        compatible=[r for r in raw_matches if r['evaluation']['primary']['state']=='compatible_exploratory']
        decision='training_not_identified_in_scanned_locations' if not candidates else 'training_candidate_summaries_available_raw_confirmation_needed'
        if raw_matches:decision='raw_candidates_analyzed_provenance_and_coverage_require_review'
        if compatible:decision='preliminary_joint_raw_candidates_exist_not_yet_training_validation'
        result={'decision':decision,'analyzed_tables':len(analyzed),'training_path_candidates':len(candidates),
                'training_membership_verified_automatically':False,'raw_evaluated':len(raw_matches),'raw_joint_primary':len(compatible),
                'retraining_started':False,'model_impossibility_proven':False,
                'next_if_training_missing':'Locate official training_prior_samples/training.zip (not organoids.zip), plus generation/configuration provenance. Do not launch another random search.',
                'next_if_summary_only':'Existing summaries permit only coarse screening. Full plateau/tail/rebound needs saved raw spikes or documented regeneration from matching parameters, seeds, model/config and observation settings. Regeneration not performed in this job.',
                'next_if_negative':'No suitable observed examples is limited evidence, not proof of model incapacity. Close the current morphology search; temporal UTSA validation can proceed as a separate scoped objective.',
                'inventory_truncated':inv['truncated']}
        old.write_json(out/'decision.json',result)
        state.update(state='completed_for_review' if not state['errors'] else 'completed_with_gaps',decision=decision)
    except Exception as e:
        code=1;state.update(state='failed',exception=str(e));(out/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    finally:
        changed=[]
        for path,digest in ledger.items():
            try:
                if old.sha256(path)!=digest:changed.append(path)
            except Exception:changed.append(path)
        if changed:code=2;state['state']='failed_input_changed'
        state.update(finished=utc(),protected_files=len(ledger),changed_inputs=changed,exit_code=code)
        old.write_json(out/'provenance/protected_inputs.json',ledger);old.write_json(out/'run_status.json',state)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=BASE);p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--output',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:
        preflight(a.base,a.project)
        analysis_utils,ss=load_official_modules()
        print('Import AutoMIND riusciti: '+str(inspect.getsourcefile(analysis_utils)),flush=True)
    elif a.output:sys.exit(run(a.base,a.project,a.output))
    else:p.error('Specificare --preflight o --output')
