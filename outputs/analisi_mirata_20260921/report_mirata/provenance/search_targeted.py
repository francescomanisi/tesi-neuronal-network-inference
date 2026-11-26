#!/usr/bin/env python3
"""Ricerca locale multistart + prior, modello ufficiale invariato, QC congelato."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import inspect
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import benchmark_core as b
import legacy_core as m
import quality_core as q
import protocol as p
from previous_search import draw_prior, verify_prior, make_task, read_json


def analyze_case(raw_spikes, params, label, folder, target=None):
    from automind.analysis import spikes_summary
    rates, bursts, observation = m.harmonized(raw_spikes, params, spikes_summary)
    summary, events, profile, epochs, indices = q.analyze(rates, bursts, label)
    if target: q.compare(summary, profile, target['summary'], target['profile'])
    summary.update(observation)
    summary['qc_state'] = summary['state']
    timing = p.timing_features(bursts)
    summary['timing_features_common_window'] = timing
    summary['eligible'] = False
    summary['analysis_state'] = summary['qc_state']
    if target and summary['qc_state'] == 'qc_comparable':
        if timing is not None:
            summary.update(p.scores(timing, summary, target))
            summary.update(eligible=True, analysis_state='evaluated')
        else: summary['analysis_state'] = 'invalid_or_insufficient_timing'
    b.save_json(folder/'metrics.json', summary)
    b.save_json(folder/'events.json', events)
    b.save_json(folder/'bursts.json', {k:bursts.get(k,[]) for k in ['burst_times','burst_widths','burst_width_ips','burst_heights']})
    np.savez_compressed(folder/'epochs.npz', time_relative_s=m.GRID, raw_epochs=epochs, accepted_indices=indices)
    if profile: np.savez_compressed(folder/'profile.npz', time_relative_s=m.GRID, **profile)
    return summary, profile, timing


def run_one(task):
    cid, folder, target_path = task
    folder = Path(folder).resolve()
    b.simulate_one((cid,str(folder)))
    status = read_json(folder/'status.json')
    status['eligible'] = False
    if status['state'] != 'simulated': return cid, status['state']
    if status.get('early_stopped') or status.get('actual_sim_time_s',0) < 200:
        status['state'] = 'early_stopped'
    else:
        try:
            with (folder/'analysis.log').open('w',encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
                target = b.load_pickle(target_path)
                raw = b.load_pickle(folder/'simulation_raw.pickle')
                metrics, _, _ = analyze_case(raw[1], target['params'], cid, folder, target)
            status.update(metrics)
            status['state'] = metrics['analysis_state']
        except Exception:
            status.update(state='analysis_error', error=traceback.format_exc(), eligible=False)
    b.save_json(folder/'status.json', status)
    return cid, status['state']


def run_pool(tasks, workers):
    if not tasks: return
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks)), mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(run_one,task):task for task in tasks}
        for future in as_completed(futures):
            cid, folder, _ = futures[future]
            try:
                _, state = future.result()
                print(f'{cid}: {state}', flush=True)
            except Exception:
                path = Path(folder)/'status.json'
                status = read_json(path)
                status.update(state='worker_error',eligible=False,error=traceback.format_exc())
                b.save_json(path,status)


def extract_vector(config, prior):
    return np.asarray([float(config[n.split('.')[0]][n.split('.')[1]]/prior.as_dict[n]['unit']) for n in prior.names])


def execute(args):
    run, old = args.output.resolve(), args.baseline.resolve()
    sources = [old,args.models.resolve(),args.previous_search.resolve(),args.prior_run.resolve()]
    if any(run == s or s in run.parents for s in sources): raise ValueError('Output dentro una sorgente')
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Usare il launcher SLURM incluso')
    run.mkdir(parents=True,exist_ok=True)
    with (run/'execution.lock').open('x') as f: f.write(b.utc())
    for name in ['provenance','target','tables','figures','discovery','validation']:(run/name).mkdir(exist_ok=True)
    b.save_json(run/'protocol.json',p.PROTOCOL)
    b.save_json(run/'quality_protocol.json',q.SETTINGS)
    protocol_hash = b.sha256(run/'protocol.json')
    protected, status = {}, {'state':'initializing','started_utc':b.utc(),'training':False,'max_simulations':227,'plot_errors':[]}
    b.save_json(run/'run_status.json',status)
    code = 1
    try:
        import torch
        import pandas as pd
        import brian2 as b2
        import automind
        from automind.inference import inferer
        from automind.utils import data_utils, dist_utils
        from automind.analysis import spikes_summary
        from automind.sim import runners, b2_models, b2_interface
        torch.set_num_threads(1)
        env = m.load_recorded(old/'provenance/environment.json',protected,'json')
        modules = [inferer,data_utils,dist_utils,spikes_summary,runners,b2_models,b2_interface]
        for mod in modules:
            path = Path(inspect.getsourcefile(mod)).resolve()
            expected = env['modules'][mod.__name__]['sha256']
            if b.sha256(path) != expected: raise ValueError('Sorgente AutoMIND cambiato: '+mod.__name__)
            protected[str(path)] = expected
        input_hashes = m.load_recorded(old/'provenance/input_hashes_before.json',protected,'json')
        paths = {key:args.models.resolve()/b.MODEL_FILES[key] for key in ['posterior','params_dict_analysis_updated']}
        for path in paths.values():
            if input_hashes.get(str(path)) != b.sha256(path): raise ValueError('Modelli diversi dal benchmark: '+str(path))
        posterior = m.load_recorded(paths['posterior'],protected)
        params = m.load_recorded(paths['params_dict_analysis_updated'],protected)
        prior_path = args.models.resolve()/'5065886_prior.pickle'
        if b.sha256(prior_path) != 'a5a35e7eb1209a3bc22f0c08ea76c54759cf12a99422f5be3d0d4f858f4f0279':
            raise ValueError('Prior diverso da quello gia verificato')
        prior = m.load_recorded(prior_path,protected)
        verify_prior(prior,posterior)
        if list(posterior.x_bounds_and_transforms) != b.FEATURES: raise ValueError('Contratto feature cambiato')
        if not all(isinstance(marginal,torch.distributions.Uniform) for marginal in prior.marginals):
            raise ValueError('Il protocollo locale richiede marginali Uniform')
        low = np.array([float(x.low) for x in prior.marginals])
        high = np.array([float(x.high) for x in prior.marginals])
        b.save_json(run/'provenance/prior_contract.json',{'names':list(prior.names),'low':low,'high':high,
            'prior_sha256':b.sha256(prior_path),'units':{n:str(prior.as_dict[n]['unit']) for n in prior.names},'posterior_sampled':False})
        analysis = m.load_recorded(old/'target/analysis.pickle',protected)
        reference = m.load_recorded(old/'target/reference_check.json',protected,'json')
        spikes_path = old/'target/spikes_seconds.pickle'
        prior_ledger = m.load_recorded(args.prior_run/'provenance/protected_inputs.json',protected,'json')
        if prior_ledger.get(str(spikes_path)) != b.sha256(spikes_path): raise ValueError('Spike riferimento cambiati')
        spikes = m.load_recorded(spikes_path,protected)
        feature_state, raw_features = b.feature_vector(analysis[0])
        transformed, standardized, _ = b.transformed_features(analysis[0],posterior,dist_utils,torch)
        if feature_state != 'valid' or reference['recording_name'] != 'LFP_Sp_161223.mat' or not np.allclose(raw_features,b.EXPECTED_RAW,rtol=0,atol=1e-4) or not np.allclose(standardized,b.EXPECTED_STANDARD,rtol=0,atol=2e-4):
            raise ValueError('Controllo riferimento non superato')
        if not np.isclose(float(params['params_settings']['sim_time']/b2.second),200.1): raise ValueError('Durata inattesa')
        if not np.isclose(params['params_analysis']['smooth_std'],.005) or not np.isclose(float(params['params_analysis']['dt_poprate']/b2.second),.001): raise ValueError('Impostazioni rate diverse')
        summary, profile, timing = analyze_case(spikes,params,'reference',run/'target')
        if summary['qc_accepted_epochs'] != 7 or timing is None: raise ValueError('QC del riferimento diverso dalla rianalisi verificata')
        if not np.isclose(summary['occupancy80_first_second_median'],.114,atol=1e-8) or not np.isclose(summary['late_area_fraction_median'],.4386003,atol=1e-6):
            raise ValueError('Morfologia del riferimento diversa da quella verificata')
        target = {'params':params,'summary':summary,'profile':profile,'timing':timing}
        target_path = run/'target/evaluation.pickle'
        b.save_pickle(target_path,target)
        b.save_json(run/'target/reference_check.json',{'raw':raw_features,'standardized':standardized,'source':reference})
        b.capture_provenance(run,[automind]+modules,{'search_targeted.py':Path(__file__)})
        del spikes,analysis,posterior
        controls = {}
        for cid in p.ANCHORS:
            source = args.previous_search if cid.startswith('high_density') else args.prior_run
            table = m.load_recorded(source/'tables/parameters.json',protected,'json')
            config = m.load_recorded(source/'discovery'/cid/'params_input.pickle',protected)
            records = [r for r in table if r['candidate_id'] == cid]
            if len(records) != 1: raise ValueError('Centro mancante o duplicato: '+cid)
            vector = extract_vector(config,prior)
            if not np.allclose(vector,[records[0][n] for n in prior.names],rtol=1e-10,atol=1e-12):
                raise ValueError('Parametri centro incoerenti: '+cid)
            controls[cid] = config
        rng = np.random.default_rng(p.SAMPLE_SEED)
        batches = []
        for cid in p.ANCHORS:
            values, details = p.local_draws(extract_vector(controls[cid],prior),low,high,rng)
            batches.append(('local_'+cid,values,details,controls[cid]))
        data_utils.set_all_seeds(p.SAMPLE_SEED)
        batches.append(('global_prior',draw_prior(prior,p.N_GLOBAL),[{'method':'prior.sample'}]*p.N_GLOBAL,params))
        tasks, exported, proposals = [], [], []
        for arm, values, details, template_original in batches:
            # Controllo sia numerico sia mediante il prior effettivo, senza campionare il posterior.
            if not np.isfinite(values).all() or (values<low).any() or (values>high).any(): raise ValueError('Proposta fuori supporto')
            if not torch.isfinite(prior.log_prob(torch.as_tensor(values,dtype=prior.marginals[0].low.dtype))).all():
                raise ValueError('Prior rifiuta una proposta')
            df = pd.DataFrame(values,columns=prior.names)
            seeds = list(range(510001+len(tasks),510001+len(tasks)+len(df)))
            df.insert(0,'params_settings.batch_seed',p.SAMPLE_SEED)
            df.insert(1,'params_settings.random_seed',seeds)
            template = deepcopy(template_original)
            template['params_analysis']['analysis_window'] = [.1,None]
            template['params_analysis']['early_stopped'] = False
            configs = data_utils.fill_params_dict(template,df,prior.as_dict,len(df))
            for i,config in enumerate(configs):
                cid = f'{arm}_{i+1:03d}'
                if not np.allclose(extract_vector(config,prior),values[i],rtol=1e-12,atol=1e-12): raise ValueError('Conversione unita incoerente')
                tasks.append(make_task(run/'discovery'/cid,config,target_path,cid,arm,'discovery',seeds[i]))
                exported.append({'candidate_id':cid,'arm':arm,**df.iloc[i].to_dict()})
                proposals.append({'candidate_id':cid,**details[i]})
        if len(tasks) != 200: raise ValueError('Budget discovery diverso da 200')
        b.save_json(run/'tables/parameters.json',exported)
        pd.DataFrame(exported).to_csv(run/'tables/parameters.csv',index=False,float_format='%.17g')
        b.save_json(run/'tables/proposals.json',proposals)
        proposal_hash = b.sha256(run/'tables/parameters.json')
        workers = min(20,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
        if workers < 1: raise ValueError('CPU non disponibili')
        status.update(state='discovery',workers=workers,discovery_count=len(tasks),proposal_sha256=proposal_hash)
        b.save_json(run/'run_status.json',status)
        run_pool(tasks,workers)
        rows = [read_json(Path(folder)/'status.json') for _,folder,_ in tasks]
        b.save_json(run/'tables/discovery.json',rows)
        selected = p.select(rows)
        selection = {'protocol_sha256':protocol_hash,'proposal_sha256':proposal_hash,'frozen_utc':b.utc(),
                     'selected_before_validation':selected,'pareto_ids':p.pareto_ids(rows)}
        b.save_json(run/'selection.json',selection)
        selection_hash = b.sha256(run/'selection.json')
        validation_tasks = []
        for item in selected+[{'candidate_id':cid,'arm':'control'} for cid in p.ANCHORS]:
            cid = item['candidate_id']
            source_params = controls[cid] if cid in controls else b.load_pickle(run/'discovery'/cid/'params_input.pickle')
            for seed in p.VALIDATION_SEEDS:
                config = deepcopy(source_params)
                config['params_settings']['random_seed'] = seed
                config['params_analysis']['early_stopped'] = False
                config['params_analysis']['analysis_window'] = [.1,None]
                vid = f'{cid}_seed{seed}'
                validation_tasks.append(make_task(run/'validation'/vid,config,target_path,vid,item['arm'],'validation',seed,source_id=cid))
        if len(tasks)+len(validation_tasks) > 227: raise ValueError('Budget totale superato')
        status.update(state='validation',selected_count=len(selected),validation_runs=len(validation_tasks),selection_sha256=selection_hash)
        b.save_json(run/'run_status.json',status)
        run_pool(validation_tasks,workers)
        validation = [read_json(Path(folder)/'status.json') for _,folder,_ in validation_tasks]
        b.save_json(run/'tables/validation.json',validation)
        if b.sha256(run/'selection.json') != selection_hash or b.sha256(run/'protocol.json') != protocol_hash or b.sha256(run/'tables/parameters.json') != proposal_hash:
            raise RuntimeError('Protocollo, proposte o selezione modificati durante il job')
        errors = [r['candidate_id'] for r in rows+validation if r.get('state') in ['simulation_error','simulator_empty_return','analysis_error','worker_error']]
        status.update(state='completed_with_errors' if errors else 'completed_for_review',errors=errors,
                      discovery_evaluable=sum(p.eligible(r) for r in rows),validation_evaluable=sum(p.eligible(r) for r in validation),
                      total_simulations=len(tasks)+len(validation_tasks),selection_frozen=True)
        code = 4 if errors else 0
    except Exception:
        status.update(state='failed',error=traceback.format_exc())
        traceback.print_exc()
    finally:
        changed = [path for path,digest in protected.items() if not Path(path).is_file() or b.sha256(path) != digest]
        if changed: code=5; status['state']='input_integrity_failed'
        status.update(changed_inputs=changed,protected_inputs_checked=len(protected),finished_utc=b.utc(),exit_code=code)
        b.save_json(run/'provenance/protected_inputs.json',protected)
        b.save_json(run/'run_status.json',status)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','models','previous-search','prior-run','output']: parser.add_argument('--'+name,type=Path,required=True)
    sys.exit(execute(parser.parse_args()))
