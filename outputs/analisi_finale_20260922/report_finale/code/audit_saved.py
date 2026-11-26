#!/usr/bin/env python3
"""Rilegge quattro esperimenti archiviati; nessuna nuova simulazione o inferenza."""
import argparse
from datetime import datetime,timezone
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import legacy_core as old
import quality_core as qc
import final_core as core

BASE=Path('/scratch1/fmanisi/automind_sara_test')
SOURCES={
 'benchmark':('benchmark_riferimento/demo2_20260918T152400Z_n6wWa2',20),
 'posterior':('ricerca_circuiti/step2_20260921T084812Z_fCVRWY',118),
 'prior':('esplorazione_prior/prior_20260921T102142Z_RX77f6',221),
 'mirata':('ricerca_mirata/mirata_20260921T144001Z_RUBzjy',224),
}


def utc():return datetime.now(timezone.utc).isoformat()


def save_case(folder,label,rates,bursts,cal=None):
    folder.mkdir(parents=True,exist_ok=False)
    quality,events,profiles,epochs,indices=qc.analyze(rates,bursts,label)
    rows,norms=core.describe_epochs(epochs,indices)
    timing=core.timing_features(bursts)
    old.write_json(folder/'quality.json',quality)
    old.write_json(folder/'events.json',events)
    old.write_json(folder/'temporal_features.json',rows)
    old.write_json(folder/'bursts.json',{k:bursts.get(k,[]) for k in ['burst_times','burst_widths','burst_width_ips']})
    if profiles:
        np.savez_compressed(folder/'profile.npz',time_relative_s=old.GRID,first_norms=norms[:3],**profiles)
    result={'qc_events':len(rows),'peaks_common_window':quality['peaks_common_window'],'timing_features':timing,
            'peak_rate_median':quality['peak_rate_median'],'amplitude_above_baseline_median':quality['amplitude_above_baseline_median'],
            'rebound_10ms_median':float(np.median([r['rebound_10ms'] for r in rows])) if rows else None,
            'rebound_50ms_median':float(np.median([r['rebound_50ms'] for r in rows])) if rows else None}
    if cal:result['evaluation']=core.evaluate(rows,timing,quality['peaks_common_window'],cal)
    return result,rows,timing,profiles


def preserved_hash(path,expected,ledger):
    path=Path(path).resolve()
    if old.sha256(path)!=expected:raise ValueError('Hash cambiato: '+str(path))
    ledger[str(path)]=expected


def preflight(base):
    missing=[]
    for name,(rel,_) in SOURCES.items():
        folder=base/rel
        for item in ['run_status.json','provenance/environment.json']:
            if not (folder/item).is_file():missing.append(str(folder/item))
    latest=base/SOURCES['mirata'][0]
    for path in [latest/'target/evaluation.pickle',latest/'provenance/protected_inputs.json',
                 base/SOURCES['benchmark'][0]/'target/spikes_seconds.pickle']:
        if not path.is_file():missing.append(str(path))
    if missing:raise FileNotFoundError('File necessari mancanti:\n'+'\n'.join(missing))
    print('Quattro run sorgente presenti; gli hash e i raw verranno controllati nel job.')


def execute(base,out):
    base,out=base.resolve(),out.resolve()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Usare il launcher Slurm')
    if any(out==base/r or base/r in out.parents for r,_ in SOURCES.values()):raise ValueError('Output dentro una sorgente')
    preflight(base)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'execution.lock').open('x') as f:f.write(utc())
    for name in ['cases','provenance','figures','tables']:(out/name).mkdir(exist_ok=True)
    old.write_json(out/'protocol.json',core.SETTINGS)
    old.write_json(out/'quality_protocol.json',qc.SETTINGS)
    protocol_hash=old.sha256(out/'protocol.json')
    ledger={};all_rows=[]
    status={'state':'initializing','started_utc':utc(),'new_simulations':0,'new_training':False,'expected_cases':583,'errors':[]}
    old.write_json(out/'run_status.json',status)
    code=1
    try:
        package=Path(__file__).resolve().parent
        frozen=old.load_recorded(package/'PROTOCOL_FROZEN.json',ledger,'json')
        if frozen!=old.clean(core.SETTINGS):raise ValueError('Criteri diversi dalla versione congelata')
        latest=base/SOURCES['mirata'][0]
        env=old.load_recorded(latest/'provenance/environment.json',ledger,'json')
        for name,entry in env['modules'].items():
            module=importlib.import_module(name)
            preserved_hash(Path(inspect.getsourcefile(module)),entry['sha256'],ledger)
        from automind.analysis import spikes_summary
        import importlib.metadata as metadata
        old.write_json(out/'provenance/environment.json',{'source_environment':env,'current_python':sys.version,
            'current_versions':{name:metadata.version(name) for name in ['numpy','scipy','brian2','torch','sbi']}})
        cached=old.load_recorded(latest/'target/evaluation.pickle',ledger)
        source_ledger=old.load_recorded(latest/'provenance/protected_inputs.json',ledger,'json')
        target_path=base/SOURCES['benchmark'][0]/'target/spikes_seconds.pickle'
        preserved_hash(target_path,source_ledger[str(target_path)],ledger)
        spikes=old.load_recorded(target_path,ledger)
        rates,bursts,_=old.harmonized(spikes,cached['params'],spikes_summary)
        _,target_rows,target_timing,target_profiles=save_case(out/'target','reference',rates,bursts)
        if len(target_rows)!=7 or target_timing is None:raise ValueError('Riferimento diverso dai 7 eventi verificati')
        if not np.allclose(target_timing,cached['timing'],rtol=0,atol=1e-8):raise ValueError('Timing riferimento cambiato')
        if not np.allclose(target_profiles['normalized_median'],cached['profile']['normalized_median'],rtol=0,atol=1e-8):raise ValueError('Profilo riferimento cambiato')
        cal=core.calibrate(target_rows,target_timing)
        expected=old.load_recorded(package/'CALIBRAZIONE_RIFERIMENTO.json',ledger,'json')
        if set(cal['bounds'])!=set(expected['bounds']):raise ValueError('Contratto calibrazione cambiato')
        for key in cal['bounds']:
            for value in ['center','radius']:
                if not np.isclose(cal['bounds'][key][value],expected['bounds'][key][value],rtol=0,atol=1e-8):
                    raise ValueError('Calibrazione riferimento differente: '+key)
        old.write_json(out/'calibration.json',cal)
        cal_hash=old.sha256(out/'calibration.json')
        old.write_json(out/'reference_selfcheck.json',{'same_data_not_validation':core.evaluate(target_rows,target_timing,len(target_rows),cal),
                'leave_one_out':core.reference_leave_one_out(target_rows,target_timing)})
        old.write_json(out/'freeze.json',{'created_before_candidate_analysis':utc(),'protocol_sha256':protocol_hash,
                  'calibration_sha256':cal_hash,'retrospective':True,'reference_only_calibration':True})
        del spikes,rates
        manifest=[]
        for source,(rel,expected_count) in SOURCES.items():
            folder=base/rel
            source_state=old.load_recorded(folder/'run_status.json',ledger,'json')
            if source_state.get('state')!='completed_for_review' or source_state.get('changed_inputs'):
                raise ValueError('Run sorgente non integro/completo: '+source)
            source_env=old.load_recorded(folder/'provenance/environment.json',ledger,'json')
            for name in ['automind.analysis.spikes_summary','automind.sim.b2_models','automind.sim.runners']:
                if source_env['modules'][name]['sha256']!=env['modules'][name]['sha256']:raise ValueError('Modello/analisi incoerenti tra run: '+source)
            paths=sorted((folder/'candidates').glob('*/status.json')) if source=='benchmark' else sorted((folder/'discovery').glob('*/status.json'))+sorted((folder/'validation').glob('*/status.json'))
            if len(paths)!=expected_count:raise ValueError(f'{source}: attesi {expected_count} stati, trovati {len(paths)}')
            for path in paths:
                row=old.load_recorded(path,ledger,'json')
                manifest.append((source,path.parent,row))
        old.write_json(out/'provenance/case_manifest.json',[{'source':s,'path':str(f),'source_state':r['state']} for s,f,r in manifest])
        status.update(state='reanalyzing',calibration_sha256=cal_hash,protocol_sha256=protocol_hash)
        old.write_json(out/'run_status.json',status)
        for source,folder,previous in manifest:
            label=source+'__'+folder.name
            case=out/'cases'/label
            row={'dataset':label,'source_run':source,'source_folder':str(folder),'source_state':previous['state'],
                 'phase':folder.parent.name,'source_candidate_id':previous.get('source_candidate_id'),
                 'random_seed':previous.get('random_seed'),'raw_sha256':previous.get('raw_sha256')}
            try:
                if previous.get('early_stopped'):
                    row['state']='censored_early_stop';case.mkdir()
                elif previous.get('actual_sim_time_s',0)<200 or previous['state'] in ['simulation_error','worker_error','simulator_empty_return']:
                    row['state']='source_incomplete_or_error';case.mkdir()
                else:
                    path=folder/'simulation_raw.pickle'
                    preserved_hash(path,previous['raw_sha256'],ledger)
                    raw=old.load_recorded(path,ledger)
                    rates,bursts,_=old.harmonized(raw[1],cached['params'],spikes_summary)
                    # Se gia armonizzati, i picchi devono coincidere; il benchmark usa un altro orizzonte.
                    archived=next((folder/n for n in ['bursts.json','burst_summary.json'] if (folder/n).is_file()),None)
                    if archived:
                        before=old.load_recorded(archived,ledger,'json')
                        a,z=np.asarray(before['burst_times']),np.asarray(bursts['burst_times'])
                        if a.shape!=z.shape or not np.allclose(a,z,rtol=0,atol=1e-8):raise ValueError('Detection diversa: '+label)
                    result,_,_,profiles=save_case(case,label,rates,bursts,cal)
                    if profiles and result['qc_events']>=3:
                        result['normalized_profile_rmse']=float(np.sqrt(np.mean((profiles['normalized_median']-target_profiles['normalized_median'])**2)))
                    row.update(result);row['state']=result['evaluation']['primary']['state']
                    del raw,rates
                old.write_json(case/'status.json',row)
            except Exception:
                case.mkdir(exist_ok=True)
                row.update(state='analysis_error',error=traceback.format_exc())
                old.write_json(case/'status.json',row)
                status['errors'].append(label)
            all_rows.append(row)
            print(f'{len(all_rows)}/{len(manifest)} {label}: {row["state"]}',flush=True)
            old.write_json(out/'summary.json',all_rows)
        if old.sha256(out/'protocol.json')!=protocol_hash or old.sha256(out/'calibration.json')!=cal_hash:
            raise RuntimeError('Criteri modificati durante la rianalisi')
        code=4 if status['errors'] else 0
        status.update(state='completed_with_errors' if code else 'completed_for_review',processed_cases=len(all_rows),
                      compatible_cases=sum(r['state']=='compatible_exploratory' for r in all_rows))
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
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight(args.base)
    elif args.output is None:parser.error('--output necessario')
    else:sys.exit(execute(args.base,args.output))
