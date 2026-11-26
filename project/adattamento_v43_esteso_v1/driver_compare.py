"""Full CSV -> saved/new raw -> original/v43 -> adapted/control ->80PPC ->four Top10 galleries."""
import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import pickle
import shutil
import signal
import sys
import time
import traceback
import numpy as np
import extended_cohort as compare_cohort
import v43_extractors as compare_extractors
import contratto5 as c5
import json_safe
import native_core as core
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent


def configuration():
    return core.read(HERE / 'PROTOCOLLO.json'), core.read(HERE / 'JOB_ALTEZZA.json')


def arm_folder(output, tid, arm):
    if arm not in c5.ARMS:
        raise core.TrialError('Braccio non pianificato')
    return Path(output) / 'targets' / tid / 'arms' / arm


def source_file(cfg, relative):
    root = Path(cfg['source_run']).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or relative not in cfg['source_pins']:
        raise core.TrialError('Sorgente non fissata: ' + relative)
    core.check(path, cfg['source_pins'][relative])
    return path


def preflight(output, spec, cfg):
    from verifica_pacchetto import verify
    verify(HERE)
    for name, digest in spec['frozen_copied_sha256'].items():
        core.check(HERE / name, digest)
    checks = {name: core.check(source_file(cfg, name), digest) for name, digest in cfg['source_pins'].items()}
    for name in ('prior', 'mk1_options', 'posterior'):
        item = spec['inputs'][name]
        checks[name] = core.check(item['path'], item['sha256'])
    for name, digest in spec['author_module_sha256'].items():
        checks[name] = core.check(importlib.import_module(name).__file__, digest)
    import simulator_contract
    checks['native_model'] = simulator_contract.check_installed()
    checks['versions'] = {n: importlib.metadata.version(n) for n in
                          ('numpy', 'scipy', 'pandas', 'torch', 'sbi', 'brian2', 'matplotlib')}
    if checks['versions']['sbi'] != '0.22.0':
        raise core.TrialError('Adattatore verificato per sbi 0.22.0')
    import transfer_contract
    checks['official_transfer_contract'] = transfer_contract.technical_probe(spec, cfg)
    import adaptation_probe
    checks['real_gradient_contract'] = adaptation_probe.run(spec, cfg)
    import top10_figures
    top10_figures.smoke(output / 'plot_preflight')
    import regression_gate
    checks['detector_regression'] = regression_gate.run(output, spec, cfg)
    json_safe.write_json(output / 'input_checks.json', checks)


def checked_pool(tasks, command, logs, workers, deadline, stop, timeout):
    aborted = {'value': False}
    def event(_, result):
        if result['state'] in ('failed','timeout','orphan_cleaned'):
            aborted['value'] = True
    results = task_pool.run_pool(tasks, command, logs, workers=workers,
                                 per_task_timeout=timeout, deadline=deadline,
                                 stop=lambda: stop() or aborted['value'], on_event=event)
    json_safe.write_json(Path(logs) / 'pool_results.json', results)
    if any(r['state'] != 'ok' for r in results) or len(results) != len(tasks):
        raise core.TrialError('Fase incompleta/fallita: vedere ' + str(logs))


def phase_cohort(output, cfg, deadline, stop):
    plan = compare_cohort.prepare(output, cfg, stop)
    todo = []
    for item in plan:
        result = output / 'remeasured' / item['task'] / 'result.json'
        if not compare_cohort.complete(output, item):
            todo.append((item['task'], item))
    try:
        for mode in ('reuse','new'):
            phase = [(key,item) for key,item in todo if item['identity']['mode']==mode]
            if not phase: continue
            print('Coorte '+mode+': '+str(len(phase))+' task',flush=True)
            checked_pool(phase, lambda key, _: [sys.executable, '-B', '-u', str(HERE / 'driver_compare.py'),
                         '--output', str(output), '--raw-worker', key], output / 'raw_logs' / mode,
                         cfg['measure_workers'], deadline, stop, cfg['per_task_timeout_s'])
    finally:
        # Anche se un processo muore prima di result.json, il censimento lo mostra.
        staged = compare_cohort.stage(output, plan, cfg['raw_cohort']['minimum_splits'])
    return staged


def complete_fit(folder, staged=None, arm=None, config=None, prior_sha=None):
    done = core.read(Path(folder) / 'fit_complete.json')
    if done is None:
        return False
    if done.get('training_complete') is not True or done.get('stopped_by') not in ('patience', 'max_epochs', 'official_unchanged'):
        raise core.TrialError('Fit dichiarato completo senza criterio valido')
    required = {'training_report.json', 'transform.json', 'density_estimator.pickle',
                'density_estimator_state.pt', 'posterior.pickle', 'model.json', 'fit_identity.json',
                'external_scaler.pickle','external_scaler_meta.json'}
    if set(done.get('files', {})) != required:
        raise core.TrialError('Manifest del fit incompleto')
    for name, digest in done['files'].items():
        core.check(Path(folder) / name, digest)
    if staged is not None:
        import trainer5
        identity = core.read(Path(folder) / 'fit_identity.json')
        current = trainer5.data_fingerprints(trainer5.load_splits(staged, c5.ARMS[arm]))
        if identity.get('arm') != arm or identity.get('staged_data_sha256') != current:
            raise core.TrialError('Il fit completo non corrisponde ai dati attuali: ' + str(folder))
        if config is not None and identity.get('config') != {**trainer5.DEFAULTS, **config}:
            raise core.TrialError('Configurazione di training differente dal fit salvato')
        if prior_sha is not None and identity.get('prior') != prior_sha:
            raise core.TrialError('Prior differente dal fit salvato')
    return True


def phase_training(output, spec, cfg, staged, deadline, stop):
    fit_cfg = {'threads': cfg['training']['threads_per_arm'], 'max_epochs': cfg['training']['max_epochs'],
               **{k:cfg['training'][k] for k in ('learning_rate','batch_size','patience')}}
    tasks = [(arm, arm) for arm in cfg['arms'] if not complete_fit(
             output / 'models' / arm, staged / c5.METHOD[arm], arm, fit_cfg, spec['inputs']['prior']['sha256'])]
    pi = spec['inputs']['prior']
    def command(arm, _):
        return [sys.executable, '-B', '-u', str(HERE / 'trainer5.py'),
                '--staged', str(staged / c5.METHOD[arm]), '--out', str(output / 'models' / arm),
                '--arm', arm, '--prior', pi['path'], '--prior-sha256', pi['sha256'],
                '--threads', str(cfg['training']['threads_per_arm']),
                '--max-epochs', str(cfg['training']['max_epochs']), '--deadline', str(deadline - 30),
                '--learning-rate',str(cfg['training']['learning_rate']),
                '--batch-size',str(cfg['training']['batch_size']),'--patience',str(cfg['training']['patience'])]
    checked_pool(tasks, command, output / 'training_logs', 2, deadline, stop, cfg['soft_walltime_s'])
    if not all(complete_fit(output / 'models' / a, staged / c5.METHOD[a], a, fit_cfg,
                            spec['inputs']['prior']['sha256']) for a in cfg['arms']):
        raise core.TrialError('I due modelli non sono tutti completi e verificati')
    transforms = [core.read(output / 'models' / a / 'transform.json') for a in cfg['arms']]
    if any(t['row_id_sha256'] != transforms[0]['row_id_sha256'] for t in transforms[1:]):
        raise core.TrialError('I bracci non hanno gli stessi circuiti/split del pool diagnostico')


def phase_targets(output, spec, cfg):
    options = spec['inputs']['mk1_options']['path']
    params = pickle.loads(Path(options).read_bytes())
    for target in spec['targets']:
        tid = target['id']
        for name in cfg['source_pins']:
            if name.startswith('targets/' + tid + '/real/'):
                dest = output / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_file(cfg, name), dest)
        with np.load(output / 'targets' / tid / 'real/spikes_window.npz', allow_pickle=False) as z:
            trains = [np.asarray(z[k], float) for k in z.files]
        measured = output / 'targets' / tid / 'measured'
        records = compare_extractors.measure_all(trains, target['fs_hz'], target['duration_s'], params, measured, options)
        if not all(records[m]['valid4'] for m in c5.STAGE_METHODS):
            raise core.TrialError('Bersaglio non misurabile in entrambi i metodi: ' + tid)
        # Verifica contro le misure originali fissate del job precedente.
        import pandas as pd
        old = pd.read_csv(source_file(cfg, 'targets/' + tid + '/arms/originale/target/author_all_features.csv')).iloc[0]
        if not np.allclose([old[n] for n in c5.FEATURES_5],
                           [records['originale']['features'][n] for n in c5.FEATURES_5], rtol=1e-8, atol=1e-10):
            raise core.TrialError('Il ricalcolo originale del dato reale non riproduce il riferimento')
        for arm in cfg['arms']:
            dest = arm_folder(output, tid, arm) / 'target'
            dest.mkdir(parents=True, exist_ok=True)
            src = measured / c5.METHOD[arm]
            shutil.copyfile(src / 'features5.csv', dest / 'author_all_features.csv')
            shutil.copyfile(src / 'rate_trace.npz', dest / 'rate_trace.npz')
            shutil.copyfile(src / 'measurement.json', dest / 'target.json')


def phase_sampling(output, spec, cfg, staged):
    import campiona5
    import pandas as pd
    items = []
    for ti, target in enumerate(spec['targets']):
        for arm in cfg['arms']:
            folder = arm_folder(output, target['id'], arm)
            value = {'inputs': {k: spec['inputs'][k] for k in ('prior', 'mk1_options')},
                     'sampling': {'simulated_rows': cfg['sampling']['keep']},
                     'simulation_seed_pairs': [target['seed_pairs'][cfg['simulation']['primary_seed_index']]],
                     'n_simulations': cfg['sampling']['keep'], 'conditioning_arm': arm}
            json_safe.write_json(folder / 'code/PROTOCOLLO.json', value)
            outcome = campiona5.sample(output / 'models' / arm, staged / c5.METHOD[arm],
                        folder / 'target/author_all_features.csv', folder / 'sampling',
                        n_keep=cfg['sampling']['keep'], oversample=cfg['sampling']['oversample'],
                        seed=cfg['sampling']['seed_base'] + ti)
            if outcome.get('state') != 'sampled':
                raise core.TrialError('Campionamento fallito: ' + target['id'] + ' ' + arm)
            frame = pd.read_csv(folder / 'sampling/samples_physical.csv')
            plan = core.plan_tasks(value, frame)
            json_safe.write_json(folder / 'plan.json', plan)
            for item in plan:
                tf = folder / 'tasks' / item['task']
                identity_file = tf / 'identity.json'
                if identity_file.is_file() and core.read(identity_file) != item['identity']:
                    raise core.TrialError('Ripresa con circuiti differenti: ' + str(tf))
                json_safe.write_json(identity_file, item['identity'])
                items.append(dict(item, target_id=target['id'], arm=arm,
                                  key=target['id'] + '__' + arm + '__' + item['task']))
    json_safe.write_json(output / 'plan.json', items)
    return items


def worker(output, key, spec):
    item = next(r for r in core.read(output / 'plan.json') if r['key'] == key)
    folder = arm_folder(output, item['target_id'], item['arm'])
    rc = core.worker(folder, item['task'])
    if rc:
        return rc
    tf = folder / 'tasks' / item['task']
    try:
        spikes, duration, _, excluded = observation.parse_simulation_raw(tf / 'simulation_raw.pickle')
        if excluded:
            if core.read(tf/'status.json',{}).get('state')=='early_stopped': excluded='early_stopped'
            write_dual_complete(tf, excluded)
            return 0  # core ha verificato identita e censurato l'early stop.
        units = spikes['exc_spikes']
        options = spec['inputs']['mk1_options']['path']
        params = pickle.loads(Path(options).read_bytes())
        records = compare_extractors.measure_all(list(units.values()), 25000., duration, params,
                                               tf / 'measurements', options)
        method = c5.METHOD[item['arm']]
        shutil.copyfile(tf / 'measurements' / method / 'features5.csv', tf / 'author_all_features.csv')
        shutil.copyfile(tf / 'measurements' / method / 'rate_trace.npz', tf / 'native_rate_trace.npz')
        json_safe.write_json(tf / 'native_analysis.json', records[method])
        np.savez_compressed(tf / 'spikes_native.npz',
                            **{'unit_%05d' % i: np.asarray(v, float) for i, v in enumerate(units.values())})
        state = 'analyzed' if records[method]['valid4'] else records[method]['state']
        if state == 'measured':
            state = 'excluded_feature_domain'
        cohort_task_status(tf, state)
        write_dual_complete(tf, state)
        return 0
    except Exception:
        cohort_task_status(tf, 'technical_failure', traceback.format_exc())
        traceback.print_exc()
        return 3


def cohort_task_status(folder, state, reason=None):
    import cohort_task
    cohort_task.update_status(folder, state=state, reason=reason)


def task_artifacts(state):
    files = ['status.json', 'identity.json', 'identity_report.json', 'raw_provenance.json',
             'simulation_raw.pickle', 'params_input.pickle']
    if state != 'early_stopped':
        files += ['author_all_features.csv', 'native_analysis.json', 'native_rate_trace.npz', 'spikes_native.npz',
                  'measurements/measurement_context.json']
        files += ['measurements/' + m + '/' + f for m in c5.MEASUREMENT_METHODS
                  for f in ('measurement.json', 'features5.csv', 'rate_trace.npz')]
    return files


def write_dual_complete(folder, state):
    files = {name: core.sha(Path(folder) / name) for name in task_artifacts(state)}
    json_safe.write_json(Path(folder) / 'dual_complete.json',
                         {'state': state, 'identity_checked': True, 'files': files})


def complete_task(folder, verify_raw=True):
    folder = Path(folder)
    done = core.read(folder / 'dual_complete.json')
    if done is None:
        return False
    if (done.get('state') not in core.DEFINITIVE or done.get('identity_checked') is not True or
            core.read(folder / 'identity_report.json', {}).get('ok') is not True or
            core.read(folder / 'status.json', {}).get('state') != done.get('state') or
            set(done.get('files', {})) != set(task_artifacts(done['state']))):
        raise core.TrialError('PPC dichiarato completo ma non verificabile: ' + str(folder))
    for name, digest in done['files'].items():
        if not verify_raw and name.endswith('.pickle'):
            if not (folder / name).is_file():
                raise core.TrialError('Raw/input non disponibile: ' + str(folder / name))
        else:
            core.check(folder / name, digest)
    return True


def execute(output, spec, cfg, stop, start):
    deadline = start + cfg['soft_walltime_s'] - cfg['report_reserve_s']
    if os.environ.get('SLURM_JOB_END_TIME'):
        deadline = min(deadline, float(os.environ['SLURM_JOB_END_TIME']) - cfg['report_reserve_s'])
    preflight(output, spec, cfg)
    phase_targets(output, spec, cfg)
    print('CSV intero, riuso verificato e massimo8192nuove simulazioni; originale e v43', flush=True)
    staged = phase_cohort(output, cfg, deadline, stop)
    print('Un controllo ufficiale invariato e un fine tuning v43 sullo stesso split', flush=True)
    training_deadline = min(deadline, time.time() + cfg['training']['max_seconds'])
    phase_training(output, spec, cfg, staged, training_deadline, stop)
    items = phase_sampling(output, spec, cfg, staged)
    todo = [(r['key'], r) for r in items if not complete_task(
            arm_folder(output, r['target_id'], r['arm']) / 'tasks' / r['task'])]
    print('PPC: %d da eseguire su %d previsti' % (len(todo), len(items)), flush=True)
    def event(key, result):
        if result['state'] != 'ok':
            r = next(i for i in items if i['key'] == key)
            cohort_task_status(arm_folder(output, r['target_id'], r['arm']) / 'tasks' / r['task'],
                               'technical_failure', result)
    results = task_pool.run_pool(todo, lambda key, _: [sys.executable, '-B', '-u', str(HERE / 'driver_compare.py'),
                '--output', str(output), '--worker', key], output / 'pool_logs', workers=cfg['workers'],
                per_task_timeout=cfg['per_task_timeout_s'], deadline=deadline, stop=stop, on_event=event)
    json_safe.write_json(output / 'pool_results.json', results)
    for r in items:
        if not complete_task(arm_folder(output, r['target_id'], r['arm']) / 'tasks' / r['task']):
            raise core.TrialError('PPC incompleta: ' + r['key'])
    if stop():
        raise core.TrialError('Interruzione richiesta')
    for relative in cfg['source_pins']:
        source_file(cfg, relative)
    for name in ('prior', 'mk1_options', 'posterior'):
        core.check(spec['inputs'][name]['path'], spec['inputs'][name]['sha256'])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--worker'); p.add_argument('--raw-worker')
    args = p.parse_args(argv)
    output = args.output.resolve()
    spec, cfg = configuration()
    if args.raw_worker:
        return compare_cohort.worker(output, args.raw_worker, spec)
    if args.worker:
        return worker(output, args.worker, spec)
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, cfg['name'])
    except run_lock.LockBusyError:
        return 75
    stopped = {'requested': False}
    for sig in {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}:
        signal.signal(sig, lambda *_: stopped.update(requested=True))
    start, rc, reason = time.time(), 2, None
    try:
        # Code is copied into each run. Resume only that exact immutable package.
        digest = core.sha(HERE / 'SHA256SUMS')
        old = core.read(output / 'run_identity.json')
        if old is not None and old != {'manifest_sha256': digest}:
            raise core.TrialError('Ripresa con codice differente')
        json_safe.write_json(output / 'run_identity.json', {'manifest_sha256': digest})
        json_safe.write_json(output / 'run_status.json', {'state': 'running', 'started_utc': core.utc()})
        execute(output, spec, cfg, lambda: stopped['requested'], start)
        rc = 0
    except Exception:
        reason = traceback.format_exc()
        traceback.print_exc()
        rc = 130 if stopped['requested'] else 2
    finally:
        json_safe.write_json(output / 'run_status.json', {'state': 'complete' if rc == 0 else 'failed_or_partial',
            'exit_code': rc, 'reason': reason, 'wall_seconds_before_report': time.time() - start,
            'finished_utc': core.utc(), 'arms': cfg['arms'], 'procedure': cfg['procedure']})
        import report5
        try:
            report5.generate(output, spec, cfg)
        except Exception:
            status = core.read(output / 'run_status.json')
            status.update(state='failed_or_partial', exit_code=2, report_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
            (output / 'APRI_QUI.html').write_text('<h1>Report incompleto</h1><p>Leggere run_status.json e i log.</p>', encoding='utf-8')
        try:
            status = core.read(output / 'run_status.json')
            status['wall_seconds_including_figures'] = time.time() - start
            json_safe.write_json(output / 'run_status.json', status)
            report5.archive(output, cfg)
        except Exception:
            status = core.read(output / 'run_status.json')
            status.update(state='failed_or_partial', exit_code=2, archive_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
            html = output / 'APRI_QUI.html'
            text = html.read_text(encoding='utf-8') if html.is_file() else ''
            html.write_text('<p style="background:#fde8e8;padding:20px">ARCHIVIO NON CREATO. '
                            'Job incompleto: leggere run_status.json.</p>' + text, encoding='utf-8')
            traceback.print_exc()
        finally:
            run_lock.release(output, lock['token'])
    return int(core.read(output / 'run_status.json')['exit_code'])


if __name__ == '__main__':
    raise SystemExit(main())
