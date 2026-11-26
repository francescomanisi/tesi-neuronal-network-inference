#!/usr/bin/env python3
"""Ablazione 4 contro 5 statistiche: staging, due training, campionamento Demo 2, 20 simulazioni per
braccio e bersaglio, galleria. Nessuna modifica di simulatore, prior, analisi o dati reali.

Fasi (riprendibili: una fase gia' conclusa con i suoi file non viene ripetuta):
 1 preflight   hash di ingressi, sorgenti fissati, moduli AutoMIND, contratto del simulatore, prova grafica
 2 staging     tabella di training degli autori -> stesse righe per i due bracci
 3 training    nsf4 e nsf5 in parallelo (8 thread ciascuno)
 4 bersagli    copia dei file reali fissati per hash (job 146611)
 5 campioni    ricetta Demo 2 per ogni braccio e bersaglio
 6 simulazioni 2 bersagli x 2 bracci x 20 candidati, un seme fissato, analisi originale
 7 report      censimento, gallerie top10, confronto fra bracci
"""
import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

import contratto5 as c5
import feature_contract as fc
import json_safe
import native_core as core
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent


def configuration():
    return core.read(HERE / 'PROTOCOLLO.json'), core.read(HERE / 'JOB_ALTEZZA.json')


def arm_folder(output, target_id, arm):
    if arm not in c5.ARMS:
        raise core.TrialError('Braccio non pianificato')
    return Path(output) / 'targets' / target_id / 'arms' / arm


def source_file(cfg, relative):
    root = Path(cfg['source_run']).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or relative not in cfg['source_pins']:
        raise core.TrialError('Sorgente non fissata: ' + relative)
    core.check(path, cfg['source_pins'][relative])
    return path


def preflight(output, spec, cfg):
    checks = {'package/' + p.name: core.check(p) for p in HERE.iterdir() if p.is_file()}
    for name, digest in cfg['source_pins'].items():
        checks['source/' + name] = core.check(source_file(cfg, name), digest)
    for name in ('prior', 'mk1_options'):
        item = spec['inputs'][name]
        checks[name] = core.check(item['path'], item['sha256'])
    t = cfg['training_table']
    checks['training_zip'] = core.check(t['zip'], t['sha256'])
    for name, digest in spec['author_module_sha256'].items():
        checks[name] = core.check(importlib.import_module(name).__file__, digest)
    import simulator_contract
    checks['native_model'] = simulator_contract.check_installed()
    checks['versions'] = {n: importlib.metadata.version(n) for n in
                          ('numpy', 'scipy', 'pandas', 'torch', 'sbi', 'brian2', 'matplotlib')}
    if checks['versions']['sbi'] != '0.22.0':
        raise core.TrialError('Addestramento verificato solo con sbi 0.22.0')
    import top10_figures
    top10_figures.smoke(output / 'plot_preflight')
    json_safe.write_json(output / 'input_checks.json', checks)


def phase_stage(output, cfg):
    staged = output / 'staged'
    if (staged / 'stage_report.json').is_file():
        return staged
    if staged.exists():
        shutil.rmtree(staged)
    import stage5
    t = cfg['training_table']
    stage5.stage(t['zip'], t['member'], staged, lambda n, k: print('staging righe', n, 'accettate', k, flush=True)
                 if n % 500000 == 0 else None)
    return staged


def phase_training(output, spec, cfg, staged, deadline):
    procs = {}
    for arm in cfg['arms']:
        out = output / 'models' / arm
        if (out / 'training_report.json').is_file():
            continue
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        log = (output / 'models' / (arm + '.log')).open('w')
        cmd = [sys.executable, '-B', '-u', str(HERE / 'trainer5.py'), '--staged', str(staged), '--out', str(out),
               '--arm', arm, '--prior', spec['inputs']['prior']['path'], '--prior-sha256', spec['inputs']['prior']['sha256'],
               '--deadline', str(deadline), '--threads', str(cfg['training']['threads_per_arm']),
               '--max-epochs', str(cfg['training']['max_epochs'])]
        env = dict(os.environ, OMP_NUM_THREADS=str(cfg['training']['threads_per_arm']),
                   MKL_NUM_THREADS=str(cfg['training']['threads_per_arm']))
        procs[arm] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
    failed = []
    for arm, (proc, log) in procs.items():
        rc = proc.wait(); log.close()
        if rc:
            failed.append(arm)
    if failed:
        raise core.TrialError('Addestramento fallito: ' + ', '.join(failed))


def phase_targets(output, spec, cfg):
    for target in spec['targets']:
        tid = target['id']
        for name in cfg['source_pins']:
            if name.startswith('targets/' + tid + '/real/'):
                dest = output / name; dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_file(cfg, name), dest)
        prefix = 'targets/' + tid + '/arms/originale/target/'
        for arm in cfg['arms']:
            folder = arm_folder(output, tid, arm) / 'target'; folder.mkdir(parents=True, exist_ok=True)
            for name in cfg['source_pins']:
                if name.startswith(prefix):
                    shutil.copyfile(source_file(cfg, name), folder / name[len(prefix):])
            core.check(folder / 'author_all_features.csv', cfg['source_pins'][prefix + 'author_all_features.csv'])


def arm_value(spec, cfg, target, arm):
    pair = target['seed_pairs'][cfg['simulation']['primary_seed_index']]
    return {'inputs': {k: spec['inputs'][k] for k in ('prior', 'mk1_options')},
            'sampling': {'simulated_rows': cfg['sampling']['keep'], 'num_samples': cfg['sampling']['keep']},
            'simulation_seed_pairs': [pair], 'n_simulations': cfg['sampling']['keep'],
            'conditioning_arm': arm, 'features': c5.ARMS[arm], 'target': target,
            'target_measurement': 'original_authors_Demo2'}


def phase_sampling(output, spec, cfg):
    import campiona5
    import pandas as pd
    items = []
    for ti, target in enumerate(spec['targets']):
        for arm in cfg['arms']:
            folder = arm_folder(output, target['id'], arm)
            value = arm_value(spec, cfg, target, arm)
            json_safe.write_json(folder / 'code/PROTOCOLLO.json', value)
            outcome = core.read(folder / 'sampling/sampling_outcome.json', {})
            if outcome.get('state') != 'sampled':
                outcome = campiona5.sample(output / 'models' / arm, output / 'staged', folder / 'target/author_all_features.csv',
                                           folder / 'sampling', n_keep=cfg['sampling']['keep'],
                                           oversample=cfg['sampling']['oversample'], seed=cfg['sampling']['seed_base'] + ti)
            if outcome.get('state') != 'sampled':
                json_safe.write_json(folder / 'arm_status.json', {'state': 'target_not_conditionable'})
                continue
            frame = pd.read_csv(folder / 'sampling/samples_physical.csv')
            plan = core.plan_tasks(value, frame)
            json_safe.write_json(folder / 'plan.json', plan)
            for item in plan:
                json_safe.write_json(folder / 'tasks' / item['task'] / 'identity.json', item['identity'])
                items.append(dict(item, target_id=target['id'], arm=arm, key=target['id'] + '__' + arm + '__' + item['task']))
            json_safe.write_json(folder / 'arm_status.json', {'state': 'sampled'})
    json_safe.write_json(output / 'plan.json', items)
    return items


def export_spikes(folder, spikes, duration):
    units = spikes.get('exc_spikes')
    if not isinstance(units, dict) or not units:
        raise core.TrialError('Nessuna unita eccitatoria nativa per il raster')
    np.savez_compressed(Path(folder) / 'spikes_native.npz',
                        **{'unit_%05d' % i: np.asarray(v, dtype=float) for i, v in enumerate(units.values())})


def worker(output, key):
    item = next((r for r in core.read(output / 'plan.json', []) if r['key'] == key), None)
    if item is None:
        raise core.TrialError('Worker non pianificato')
    folder = arm_folder(output, item['target_id'], item['arm'])
    rc = core.worker(folder, item['task'])
    if rc:
        return rc
    raw = folder / 'tasks' / item['task'] / 'simulation_raw.pickle'
    spikes, duration, _, excluded = observation.parse_simulation_raw(raw)
    if excluded is None:
        export_spikes(raw.parent, spikes, duration)
    return 0


def phase_simulations(output, cfg, items, deadline, stop):
    todo = [r for r in items if core.read(arm_folder(output, r['target_id'], r['arm']) / 'tasks' / r['task'] / 'status.json', {})
            .get('state') not in core.DEFINITIVE]
    print('Simulazioni da eseguire: %d / %d' % (len(todo), len(items)), flush=True)
    task_pool.run_pool([(r['key'], r) for r in todo], lambda key, item: [
        sys.executable, '-B', '-u', str(HERE / 'driver5.py'), '--output', str(output), '--worker', key],
        output / 'pool_logs', workers=min(cfg['workers'], int(os.environ.get('SLURM_CPUS_PER_TASK', cfg['workers']))),
        per_task_timeout=cfg['per_task_timeout_s'], deadline=deadline, stop=stop)


def execute(output, spec, cfg, stop, start):
    wall = cfg['soft_walltime_s'] - cfg['report_reserve_s']
    deadline = start + wall
    if os.environ.get('SLURM_JOB_END_TIME'):
        deadline = min(deadline, float(os.environ['SLURM_JOB_END_TIME']) - cfg['report_reserve_s'])
    phases = {}
    preflight(output, spec, cfg); phases['preflight'] = time.time() - start
    staged = phase_stage(output, cfg); phases['staging'] = time.time() - start
    train_deadline = start + cfg['training']['deadline_fraction_of_walltime'] * wall
    phase_training(output, spec, cfg, staged, train_deadline); phases['training'] = time.time() - start
    phase_targets(output, spec, cfg)
    items = phase_sampling(output, spec, cfg); phases['sampling'] = time.time() - start
    phase_simulations(output, cfg, items, deadline, stop); phases['simulations'] = time.time() - start
    json_safe.write_json(output / 'phase_times_s.json', phases)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker')
    args = parser.parse_args(argv)
    spec, cfg = configuration()
    output = args.output.resolve()
    if args.worker:
        return worker(output, args.worker)
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, cfg['name'])
    except run_lock.LockBusyError:
        return 75
    stopped = {'requested': False}
    for sig in {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}:
        signal.signal(sig, lambda s, f: stopped.update(requested=True, signal=s))
    start, rc, reason = time.time(), 2, None
    try:
        json_safe.write_json(output / 'run_status.json', {'state': 'running', 'started_utc': core.utc()})
        execute(output, spec, cfg, lambda: stopped['requested'], start)
        rc = 0
    except Exception:
        reason = traceback.format_exc(); traceback.print_exc()
        rc = 130 if stopped['requested'] else 2
    finally:
        json_safe.write_json(output / 'run_status.json', {
            'state': 'complete' if rc == 0 else 'failed_or_partial', 'exit_code': rc, 'reason': reason,
            'wall_seconds': time.time() - start, 'finished_utc': core.utc(), 'retraining': True,
            'arms': cfg['arms'], 'procedure': cfg['procedure']})
        try:
            import report5
            report5.generate(output, spec, cfg)
        except Exception:
            status = core.read(output / 'run_status.json', {})
            status.update(state='failed_or_partial', exit_code=rc or 2, report_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
        try:
            import report5
            report5.archive(output, cfg)
        finally:
            run_lock.release(output, lock['token'])
    return int(core.read(output / 'run_status.json', {}).get('exit_code', rc))


if __name__ == '__main__':
    raise SystemExit(main())
