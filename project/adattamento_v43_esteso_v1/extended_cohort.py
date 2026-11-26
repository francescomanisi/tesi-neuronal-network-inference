"""Verified raw reuse/new simulations, paired CSV and v43-only fit data."""
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import pickle
import shutil
import traceback
import numpy as np
import cohort_task
import v43_extractors
import contratto5 as c5
import corpus
import feature_contract as fc
import json_safe
import native_core as core
import observation


def prepare(output,cfg,stop=lambda:False):
    return corpus.prepare(output,cfg,stop)


def complete(output,item):
    folder=Path(output)/'remeasured'/item['task']
    done=core.read(folder/'complete.json')
    if done is None: return False
    if done.get('task_spec')!=item: raise core.TrialError('Completed task specification changed')
    rec=core.read(folder/'result.json',{})
    if rec.get('state') not in ('measured','early_stopped','outside_prior'):
        raise core.TrialError('Invalid cohort completion state')
    for path,digest in done['files'].items(): core.check(path,digest)
    return True


def write_complete(folder,item,record,paths):
    json_safe.write_json(folder/'result.json',record)
    paths=list(paths)+[folder/'result.json',folder/'task_spec.json']
    json_safe.write_json(folder/'complete.json',{'task_spec':item,
        'files':{str(p.resolve()):core.sha(p) for p in paths}})


def worker(output,task,spec):
    import prior_guard
    from automind.utils import data_utils
    output=Path(output); folder=output/'remeasured'/task
    item=core.read(folder/'task_spec.json')
    cfg=core.read(Path(__file__).parent/'JOB_ALTEZZA.json')
    try:
        if item is None or item['task']!=task or core.read(folder/'identity.json')!=item['identity']:
            raise core.TrialError('Task specification/identity missing or changed')
        identity=item['identity']
        prior_file=spec['inputs']['prior']; options=spec['inputs']['mk1_options']
        prior,_,_=prior_guard.load_prior(prior_file['path'],prior_file['sha256'])
        if not prior_guard.check_support(prior,np.asarray([identity['theta']]))['all_inside']:
            write_complete(folder,item,{'state':'outside_prior','identity_ok':False,'measurements':{}},[])
            return 0
        core.check(options['path'],options['sha256'])
        params=pickle.loads(Path(options['path']).read_bytes())
        expected=cohort_task.build_params(identity,deepcopy(params),prior,data_utils)
        if not np.isclose(float(expected['params_settings']['sim_time']),200.1,rtol=0,atol=1e-6):
            raise core.TrialError('Simulation template duration differs from published rows')
        paths=[]
        if identity['mode']=='reuse':
            for key in ('raw','params','source_identity'):
                pin=item[key]; core.check(pin['path'],pin['sha256']); paths.append(Path(pin['path']))
            raw=Path(item['raw']['path']); inp=Path(item['params']['path'])
        else:
            raw=folder/'simulation_raw.pickle'; inp=folder/'params_input.pickle'
            if not raw.is_file():
                if shutil.disk_usage(output).free < cfg['raw_disk_floor_gib']*1024**3:
                    raise core.TrialError('Disk below safety floor; no simulation started')
                import brian2 as b2
                from automind.sim import b2_interface,runners
                with inp.open('wb') as handle: pickle.dump(expected,handle,protocol=pickle.HIGHEST_PROTOCOL)
                cache=output/'cython_cache'/task; cache.mkdir(parents=True,exist_ok=True)
                b2.start_scope(); b2_interface.set_b2_cache(str(cache),True)
                result=runners.run_simulator(deepcopy(expected))
                tmp=raw.with_suffix('.tmp')
                with tmp.open('wb') as handle: pickle.dump(result,handle,protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp,raw)
            if not inp.is_file(): raise core.TrialError('Saved raw without params_input')
            paths.extend([raw,inp])
        saved=pickle.loads(inp.read_bytes())
        spikes,duration,returned,excluded=observation.parse_simulation_raw(raw)
        if excluded=='simulator_empty_return' and bool(returned.get('params_analysis',{}).get('early_stopped',False)):
            excluded='early_stopped'
        ident=cohort_task.identity_report(expected,saved,returned)
        json_safe.write_json(folder/'identity_report.json',ident); paths.append(folder/'identity_report.json')
        if not ident['ok']: raise core.TrialError('Raw physical identity mismatch')
        if excluded:
            if excluded!='early_stopped': raise core.TrialError('Invalid raw: '+str(excluded))
            record={'state':'early_stopped','identity_ok':True,'measurements':{}}
        else:
            units=spikes.get('exc_spikes')
            if not isinstance(units,dict) or not units: raise core.TrialError('Native exc units missing')
            records=v43_extractors.measure_all(list(units.values()),25000.,duration,params,folder/'measurements',options['path'])
            record={'state':'measured','identity_ok':True,'measurements':records}
            paths.extend(folder/'measurements'/method/'measurement.json' for method in c5.MEASUREMENT_METHODS)
            if not item.get('keep_audit_trace',False):
                for method in c5.MEASUREMENT_METHODS:
                    trace=folder/'measurements'/method/'rate_trace.npz'
                    if not trace.resolve().is_relative_to(folder.resolve()): raise core.TrialError('Unsafe trace path')
                    trace.unlink(missing_ok=True)
        for key in ('raw','params','source_identity'):
            if key in item: core.check(item[key]['path'],item[key]['sha256'])
        write_complete(folder,item,record,paths)
        return 0
    except Exception:
        json_safe.write_json(folder/'result.json',{'state':'technical_failure','reason':traceback.format_exc()})
        traceback.print_exc(); return 3


def stage(output,plan,minimum):
    from report5 import write_csv
    output=Path(output); accepted=[]; census=[]; comparison=[]
    for item in plan:
        folder=output/'remeasured'/item['task']; rec=core.read(folder/'result.json',{})
        ready=complete(output,item) if (folder/'complete.json').is_file() else False
        row={'task':item['task'],'row_id':item['identity']['row_id'],'mode':item['identity']['mode'],
             'state':rec.get('state','missing'),'split':item['identity']['split'],'included':False,
             'sample_weight':item['sample_weight'],'stratum':item['stratum']}
        if not ready or rec.get('state') not in ('measured','early_stopped','outside_prior'):
            row['technical']=True
        measurements=rec.get('measurements',{})
        for method in c5.MEASUREMENT_METHODS:
            row[method]=measurements.get(method,{}).get('state',rec.get('state','missing'))
            row[method+'_events']=measurements.get(method,{}).get('detected')
        v43=measurements.get('v43',{})
        if ready and rec.get('identity_ok') is True and v43.get('valid4') is True:
            vals=np.asarray([[v43['features'][n] for n in c5.FEATURES_4]],float)
            if not fc.valid_mask(vals,c5.FEATURES_4)[0] or v43['detected']<3:
                raise core.TrialError('Inconsistent valid4 flag')
            row['included']=True; accepted.append((item,v43))
        census.append(row)
        comp={**row,**dict(zip(fc.THETA_NAMES,item['identity']['theta'])),
              'random_seed':item['identity']['random_seed'],'batch_seed':item['identity']['batch_seed']}
        for n,value in zip(c5.FEATURES_4,item['original_features']): comp['published_'+n]=value
        for method in c5.MEASUREMENT_METHODS:
            for n in c5.FEATURES_5: comp[method+'_'+n]=measurements.get(method,{}).get('features',{}).get(n)
        comparison.append(comp)
    write_csv(output/'CENSIMENTO_TRAINING.csv',census)
    write_csv(output/'CONFRONTO_CSV.csv',comparison)
    counts=Counter(i['identity']['split'] for i,_ in accepted)
    weights={s:np.asarray([i['sample_weight'] for i,_ in accepted if i['identity']['split']==s]) for s in minimum}
    summary={'source_rows':len(plan),'accepted_v43':len(accepted),'splits':dict(counts),
        'technical_failures':sum(bool(r.get('technical')) for r in census),
        'effective_sample_sizes':{s:float(w.sum()**2/(w*w).sum()) if len(w) else 0. for s,w in weights.items()},
        'inclusion':'complete raw, verified theta/seeds, >=3v43anchors, four temporal features in domain; no original feature/height/morphology gate',
        'sample_weight':'inverse design inclusion probability; not fitted to real targets',
        'is_full_official_dataset_remeasured':False,'target_used_in_selection':False}
    json_safe.write_json(output/'staged/stage_report.json',summary)
    import corpus_report
    corpus_report.generate(output,comparison)
    if summary['technical_failures']: raise core.TrialError('Cohort incomplete/technical failures; no partial fit')
    if any(counts[s]<n for s,n in minimum.items()): raise core.TrialError('Too few valid v43 cases: '+str(dict(counts)))
    groups={}
    for split in minimum:
        subset=[(i,m) for i,m in accepted if i['identity']['split']==split]
        ids=np.asarray([i['identity']['row_id'] for i,_ in subset],dtype=np.int64)
        theta=np.asarray([i['identity']['theta'] for i,_ in subset],float)
        features=np.asarray([[m['features'].get(n,np.nan) for n in c5.FEATURES_5] for _,m in subset],float)
        groups[split]={fc.group_key(t) for t in theta}
        dest=output/'staged/v43'; dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/(split+'.npz'),row_id=ids,theta=theta,features=features,weights=weights[split])
    if any(groups[a]&groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise core.TrialError('Circuit leakage between splits')
    write_csv(output/'TRAINING_V43.csv',[r for r in comparison if r['included']])
    return output/'staged'
