#!/usr/bin/env python3
"""Two fixed real targets, original/v4.2 conditioning, unchanged native model."""
import argparse
from copy import deepcopy
import importlib
import importlib.metadata
import os
from pathlib import Path
import pickle
import signal
import sys
import time
import traceback
import numpy as np
import author_measure
import feature_contract as fc
import json_safe
import native_core as core
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent
ARMS = ('originale', 'v42')


def target_for(spec, target_id):
    return next(t for t in spec['targets'] if t['id'] == target_id)


def arm_folder(output, target_id, arm):
    if arm not in ARMS:
        raise core.TrialError('Unplanned arm')
    return Path(output) / 'targets' / target_id / 'arms' / arm


def arm_spec(spec, target):
    value = deepcopy(spec)
    value['target'] = deepcopy(target)
    value['sampling']['seed'] = target['sampling_seed']
    value['simulation_seed_pairs'] = deepcopy(target['seed_pairs'])
    return value


def make_plan(spec):
    rows = []
    for target in spec['targets']:
        for arm in ARMS:
            for item in core.plan_tasks(arm_spec(spec, target)):
                rows.append(dict(item, target_id=target['id'], arm=arm,
                                 key=target['id'] + '__' + arm + '__' + item['task']))
    return rows


def preflight(output, spec):
    checks = {}
    for name, item in spec['inputs'].items():
        checks[name] = core.check(item['path'], item['sha256'])
    for name, digest in spec['frozen_copied_sha256'].items():
        checks['frozen/' + name] = core.check(HERE / name, digest)
    for name, digest in spec['author_module_sha256'].items():
        checks[name] = core.check(importlib.import_module(name).__file__, digest)
    for target in spec['targets']:
        for name, item in target['raw_input_files'].items():
            checks[target['id'] + '/' + name] = core.check(item['path'], item['sha256'])
    import simulator_contract
    checks['native_clustered_contract'] = simulator_contract.check_installed()
    checks['versions'] = {n: importlib.metadata.version(n) for n in
                          ('numpy', 'scipy', 'pandas', 'torch', 'sbi', 'brian2', 'matplotlib')}
    json_safe.write_json(Path(output) / 'input_checks.json', checks)


def save_arm_status(folder, **fields):
    record = core.read(Path(folder) / 'arm_status.json', {})
    record.update(fields)
    json_safe.write_json(Path(folder) / 'arm_status.json', record)


def setup_arms(output, spec):
    for target in spec['targets']:
        for arm in ARMS:
            folder = arm_folder(output, target['id'], arm)
            value = arm_spec(spec, target)
            value['conditioning_arm'] = arm
            value['target_measurement'] = 'original_authors_Demo2' if arm == 'originale' else 'v42_MK1_frozen'
            json_safe.write_json(folder / 'code/PROTOCOLLO.json', value)
            json_safe.write_json(folder / 'protocol_identity.json', {
                'sha256': core.sha(folder / 'code/PROTOCOLLO.json')})
            json_safe.write_json(folder / 'plan.json', core.plan_tasks(value))
            save_arm_status(folder, state='not_started', target_id=target['id'], arm=arm)


def checked_arm(output, spec, target_id, arm):
    target_for(spec, target_id)
    folder = arm_folder(output, target_id, arm)
    identity = core.read(folder / 'protocol_identity.json')
    if identity is None:
        raise core.TrialError('Missing arm protocol identity')
    core.check(folder / 'code/PROTOCOLLO.json', identity['sha256'])
    value = core.read(folder / 'code/PROTOCOLLO.json')
    return folder, value


def prepare_real(output, spec, target):
    from mk1_backend import Backend
    tf = Path(output) / 'targets' / target['id']
    real = tf / 'real'
    real.mkdir(parents=True, exist_ok=True)
    trains, fs, duration, meta, info = observation.load_recording(Path(target['path']))
    if (fs != target['fs_hz'] or len(trains) != target['n_channels'] or
            not np.isclose(duration, target['recording_duration_s'], rtol=0, atol=1e-6) or
            target['start_s'] + target['duration_s'] > duration):
        raise core.TrialError('Recording metadata differ from selected target: ' + target['id'])
    channels = observation.segment_channels(trains, target['start_s'], target['duration_s'])
    np.savez_compressed(real / 'spikes_window.npz', **{
        'channel_%03d' % i: np.asarray(x, float) for i, x in enumerate(channels)})
    bins = int(round(target['duration_s'] / .1))
    edges = np.arange(bins + 1) * .1
    counts = np.vstack([np.histogram(x, bins=edges)[0] for x in channels])
    occupancy = (counts > 0).sum(axis=0)
    np.savez_compressed(real / 'occupancy.npz', t=np.arange(bins) * .1, active_channels=occupancy)
    json_safe.write_json(real / 'source.json', {'target': target, 'fs_hz': fs,
        'recording_duration_s': duration, 'n_channels': len(channels), 'spike_import': info,
        'exc_spikes_label': 'Demo2 software label, not a cell-type assignment',
        'occupancy_bin_s': .1, 'median_active_channels': float(np.median(occupancy)),
        'fraction_bins_with_at_most3_active_channels': float(np.mean(occupancy <= 3)),
        'quality_metrics_are_descriptive_not_a_new_burst_definition': True})
    options = spec['inputs']['mk1_options']['path']
    params = pickle.loads(Path(options).read_bytes())
    traces = {}
    for arm in ARMS:
        folder = arm_folder(output, target['id'], arm)
        out = folder / 'target'
        out.mkdir(exist_ok=True)
        try:
            if arm == 'originale':
                spikes = author_measure.real_spikes(channels, fs, target['duration_s'])
                record, trace = author_measure.measure(spikes, params, out)
            else:
                record, trace = Backend(options).extract(channels, fs, target['duration_s'])
                np.savez_compressed(out / 'rate_trace.npz', **trace)
            json_safe.write_json(out / 'target.json', record)
            traces[arm] = trace
            features = record.get('features') or {}
            ready = record['state'] == 'measured' and all(
                features.get(n) is not None and np.isfinite(features[n]) and features[n] > 0
                for n in fc.FEATURES_4)
            save_arm_status(folder, state='measured' if ready else 'target_not_conditionable',
                            measurement_state=record['state'], fallback=False)
        except Exception:
            save_arm_status(folder, state='technical_failure', reason=traceback.format_exc())
    if len(traces) == 2:
        a, b = traces['originale'], traces['v42']
        grid = a['t'].shape == b['t'].shape and np.array_equal(a['t'], b['t'])
        equal = grid and np.allclose(a['rate'], b['rate'], rtol=1e-8, atol=1e-10)
        json_safe.write_json(real / 'same_rate_check.json', {'same_grid': grid, 'same_rate': equal,
            'max_absolute_delta': float(np.max(np.abs(a['rate'] - b['rate']))) if grid else None})
        if not equal:
            for arm in ARMS:
                save_arm_status(arm_folder(output, target['id'], arm), state='technical_failure',
                                reason='Unexpected difference in real rate; no inference permitted')


def pool_command(output, mode, target_id, arm, task=None):
    command = [sys.executable, '-B', '-u', HERE / 'confronto_semplici.py', '--output', output,
               mode, target_id, arm]
    if task is not None:
        command.append(task)
    return command


def run_sampling(output, spec, target, arm, deadline, stopped):
    folder, value = checked_arm(output, spec, target['id'], arm)
    (folder / 'sampling').mkdir(exist_ok=True)
    result = task_pool.run_pool([('sampling', {})], lambda *args: pool_command(
        output, '--sample', target['id'], arm), folder / 'pool_logs', workers=1,
        per_task_timeout=spec['sampling_timeout_s'], deadline=deadline, stop=stopped)[0]
    json_safe.write_json(folder / 'sampling/pool_result.json', result)
    outcome = core.read(folder / 'sampling/sampling_outcome.json', {})
    if result['state'] != 'ok':
        save_arm_status(folder, state='technical_failure', sampling_pool=result)
        return
    if outcome.get('state') == 'target_not_conditionable':
        save_arm_status(folder, state='target_not_conditionable', reason=outcome.get('reason'), fallback=False)
        return
    if outcome.get('state') != 'sampled':
        save_arm_status(folder, state='technical_failure', reason='Missing sampling outcome')
        return
    import pandas as pd
    frame = pd.read_csv(folder / 'sampling/samples_physical.csv')
    if len(frame) != value['sampling']['num_samples']:
        raise core.TrialError('Unexpected posterior sample count')
    plan = core.plan_tasks(value, frame)
    for item in plan:
        json_safe.write_json(folder / 'tasks' / item['task'] / 'identity.json', item['identity'])
    json_safe.write_json(folder / 'plan.json', plan)
    save_arm_status(folder, state='sampled')


def verify_inputs_unchanged(output):
    changed = []
    for name, item in core.read(Path(output) / 'input_checks.json', {}).items():
        if isinstance(item, dict) and 'path' in item and 'sha256' in item:
            try:
                core.check(item['path'], item['sha256'])
            except Exception as exc:
                changed.append({'name': name, 'error': str(exc)})
    json_safe.write_json(Path(output) / 'inputs_unchanged.json', {'ok': not changed, 'changed': changed})
    if changed:
        raise core.TrialError('Input, source or checkpoint changed during experiment')


def execute(output, spec, deadline, stopped):
    preflight(output, spec)
    setup_arms(output, spec)
    for target in spec['targets']:
        if stopped() or time.time() >= deadline:
            raise core.TrialError('Stopped before target preparation')
        print('Preparing fixed real target: ' + target['id'], flush=True)
        try:
            prepare_real(output, spec, target)
        except Exception:
            for arm in ARMS:
                save_arm_status(arm_folder(output, target['id'], arm), state='technical_failure',
                                reason=traceback.format_exc())
    for target in spec['targets']:
        for arm in ARMS:
            folder = arm_folder(output, target['id'], arm)
            if core.read(folder / 'arm_status.json')['state'] == 'measured':
                print('Official posterior: ' + target['id'] + '/' + arm, flush=True)
                try:
                    run_sampling(output, spec, target, arm, deadline, stopped)
                except Exception:
                    save_arm_status(folder, state='technical_failure', reason=traceback.format_exc())
    planned = make_plan(spec)
    ready = [item for item in planned if core.read(arm_folder(output, item['target_id'], item['arm']) /
                                                  'arm_status.json')['state'] == 'sampled']
    mapping = {item['key']: item for item in ready}
    def event(key, result):
        item = mapping[key]
        folder = arm_folder(output, item['target_id'], item['arm']) / 'tasks' / item['task']
        json_safe.write_json(folder / 'pool_result.json', result)
        status = core.read(folder / 'status.json', {})
        if result['state'] != 'ok' or status.get('state') not in core.DEFINITIVE:
            core.cohort_task.update_status(folder, state='technical_failure', pool_failure=result)
        print(key + ': ' + result['state'], flush=True)
    print('Native simulations queued: ' + str(len(ready)), flush=True)
    results = task_pool.run_pool([(r['key'], r) for r in ready], lambda key, item: pool_command(
        output, '--worker', item['target_id'], item['arm'], item['task']), Path(output) / 'pool_logs',
        workers=min(spec['workers'], int(os.environ.get('SLURM_CPUS_PER_TASK', spec['workers']))),
        per_task_timeout=spec['per_task_timeout_s'], deadline=deadline, stop=stopped, on_event=event)
    for result in results:
        key = result['task']
        item = mapping[key]
        path = arm_folder(output, item['target_id'], item['arm']) / 'tasks' / item['task'] / 'pool_result.json'
        if not path.is_file():
            event(key, result)
    verify_inputs_unchanged(output)
    errors = []
    for target in spec['targets']:
        for arm in ARMS:
            folder = arm_folder(output, target['id'], arm)
            state = core.read(folder / 'arm_status.json')['state']
            if state == 'target_not_conditionable':
                continue
            if state != 'sampled':
                errors.append(target['id'] + '/' + arm + ': ' + state)
                continue
            for task in core.read(folder / 'plan.json'):
                status = core.read(folder / 'tasks' / task['task'] / 'status.json', {}).get('state')
                if status not in core.DEFINITIVE:
                    errors.append(target['id'] + '/' + arm + '/' + task['task'] + ': ' + str(status))
    if errors:
        raise core.TrialError('Technical or incomplete outcomes: ' + str(errors))
    return 'complete'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample', nargs=2, metavar=('TARGET', 'ARM'))
    parser.add_argument('--worker', nargs=3, metavar=('TARGET', 'ARM', 'TASK'))
    args = parser.parse_args(argv)
    spec = core.read(HERE / 'PROTOCOLLO.json')
    if args.sample:
        folder, value = checked_arm(args.output, spec, *args.sample)
        core.sample(folder, value)
        return 0
    if args.worker:
        target_id, arm, task = args.worker
        if Path(task).name != task:
            parser.error('Invalid worker task')
        folder, value = checked_arm(args.output, spec, target_id, arm)
        return core.worker(folder, task)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, spec['name'])
    except run_lock.LockBusyError as exc:
        print(str(exc), file=sys.stderr)
        return 75
    stop = {'requested': False, 'signal': None}
    def handler(signum, frame):
        stop.update(requested=True, signal=signum)
    for sig in {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}:
        signal.signal(sig, handler)
    start, rc, state, reason = time.time(), 2, 'failed_or_partial', None
    try:
        json_safe.write_json(output / 'plan.json', make_plan(spec))
        json_safe.write_json(output / 'run_status.json', {'state': 'running', 'started_utc': core.utc()})
        deadline = start + spec['soft_walltime_s'] - spec['report_reserve_s']
        if os.environ.get('SLURM_JOB_END_TIME'):
            deadline = min(deadline, float(os.environ['SLURM_JOB_END_TIME']) - spec['report_reserve_s'])
        state = execute(output, spec, deadline, lambda: stop['requested'])
        rc = 0
    except Exception:
        reason = traceback.format_exc()
        traceback.print_exc()
        rc = 130 if stop['requested'] else 2
    finally:
        status = {'state': state, 'exit_code': rc, 'reason': reason, 'stop': stop,
                  'wall_seconds': time.time() - start, 'finished_utc': core.utc(),
                  'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'retraining': False,
                  'planned_maximum': len(make_plan(spec)), 'targets_fixed_before_simulations': True}
        json_safe.write_json(output / 'run_status.json', status)
        try:
            import report_semplici
            report_semplici.generate(output, spec)
            rc = int(core.read(output / 'run_status.json', status).get('exit_code', rc))
        except Exception:
            rc = rc or 2
            status.update(state='failed_or_partial', exit_code=rc, report_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
        try:
            import report_semplici
            report_semplici.archive(output, spec)
        finally:
            run_lock.release(output, lock['token'])
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
