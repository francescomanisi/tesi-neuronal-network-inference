#!/usr/bin/env python3
"""Unchanged authors pipeline on Sara; previous v4.2 arm is read-only reference."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import sys
import time
import traceback
import numpy as np
import author_measure
import cohort_task
import feature_contract as fc
import json_safe
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent
DEFINITIVE = ('analyzed', 'no_bursts_legitimate', 'insufficient_bursts',
              'insufficient_statistic', 'excluded_feature_domain', 'early_stopped')


class TrialError(RuntimeError):
    pass


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check(path, expected=None):
    path = Path(path).resolve(strict=True)
    actual = sha(path)
    if expected and actual != expected:
        raise TrialError('SHA256 mismatch: ' + str(path))
    return {'path': str(path), 'sha256': actual, 'bytes': path.stat().st_size}


def preflight(output, spec):
    checks = {}
    for group in ('inputs', 'raw_input_files'):
        for name, info in spec[group].items():
            checks[group + '/' + name] = check(info['path'], info['sha256'])
    for name, digest in spec['frozen_copied_sha256'].items():
        checks['frozen/' + name] = check(HERE / name, digest)
    for name, digest in spec['author_module_sha256'].items():
        checks[name] = check(importlib.import_module(name).__file__, digest)
    for name, info in spec['reference_v42'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise TrialError('Unsafe reference path')
        checks['reference/' + name] = check(info['path'], info['sha256'])
        target = Path(output) / 'reference_v42' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(info['path'], target)
    import simulator_contract
    checks['native_clustered_contract'] = simulator_contract.check_installed()
    checks['versions'] = {name: importlib.metadata.version(name) for name in
                          ('numpy', 'scipy', 'pandas', 'torch', 'sbi', 'brian2', 'matplotlib')}
    json_safe.write_json(Path(output) / 'input_checks.json', checks)
    previous = read(Path(output) / 'reference_v42/code/PROTOCOLLO.json')
    for key in ('sampling', 'simulation_seed_pairs', 'feature_order'):
        if previous[key] != spec[key]:
            raise TrialError('Comparison protocol differs: ' + key)
    for key in ('path', 'start_s', 'duration_s'):
        if previous['target'][key] != spec['target'][key]:
            raise TrialError('Comparison target differs: ' + key)
    if previous['inputs'] != spec['inputs']:
        raise TrialError('Official checkpoints differ from previous experiment')
    previous_sampling = read(Path(output) / 'reference_v42/sampling/sampling_report.json')
    if previous_sampling['weights_before'] != previous_sampling['weights_after']:
        raise TrialError('Previous checkpoint fingerprint not stable')
    return checks


def prepare_target(output, spec):
    folder = Path(output) / 'target'
    folder.mkdir(exist_ok=True)
    target = spec['target']
    channels, fs, duration, meta, info = observation.load_recording(Path(target['path']))
    if target['start_s'] + target['duration_s'] > duration:
        raise TrialError('Recording shorter than fixed target window')
    segment = observation.segment_channels(channels, target['start_s'], target['duration_s'])
    with np.load(Path(output) / 'reference_v42/target/spikes_window.npz', allow_pickle=False) as previous:
        if len(previous.files) != len(segment) or any(
                not np.array_equal(previous['channel_%03d' % i], x) for i, x in enumerate(segment)):
            raise TrialError('Real spike arrays differ from previous experiment')
    np.savez_compressed(folder / 'spikes_window.npz', **{
        'channel_%03d' % i: np.asarray(x, dtype=float) for i, x in enumerate(segment)})
    json_safe.write_json(folder / 'source.json', {'target': target, 'fs_hz': fs,
        'recording_duration_s': duration, 'spike_import': info, 'n_channels': len(channels),
        'identical_real_spikes_to_previous': True,
        'exc_spikes_label': 'Demo2 software convention for channels; no cell-type classification'})
    params = pickle.loads(Path(spec['inputs']['mk1_options']['path']).read_bytes())
    json_safe.write_json(folder / 'original_options.json', params)
    spikes = author_measure.real_spikes(segment, fs, target['duration_s'])
    record, trace = author_measure.measure(spikes, params, folder)
    json_safe.write_json(folder / 'target.json', record)
    with np.load(Path(output) / 'reference_v42/target/rate_trace.npz', allow_pickle=False) as previous:
        same_grid = trace['t'].shape == previous['t'].shape and np.array_equal(trace['t'], previous['t'])
        same_rate = same_grid and np.allclose(trace['rate'], previous['rate'], rtol=1e-8, atol=1e-10)
        delta = float(np.max(np.abs(trace['rate'] - previous['rate']))) if same_grid else None
    json_safe.write_json(folder / 'comparison_checks.json', {
        'spike_arrays_identical': True, 'rate_grid_identical': same_grid,
        'rate_numerically_equal': same_rate, 'max_absolute_rate_delta': delta,
        'rate_difference_is_diagnostic_not_permission_to_change_analysis': True})
    return record


def sample(output, spec):
    import classic_inference
    import official_control as oc
    import prior_guard
    output = Path(output)
    folder = output / 'sampling'
    folder.mkdir(exist_ok=True)
    posterior_file = spec['inputs']['posterior']
    posterior, digest = oc.load_official(posterior_file['path'], posterior_file['sha256'])
    prior_file = spec['inputs']['prior']
    prior, _, _ = prior_guard.load_prior(prior_file['path'], prior_file['sha256'])
    target = read(output / 'target/target.json')
    oc.validate_official(posterior)
    order = list(posterior.x_bounds_and_transforms)
    raw = np.asarray([target['features'][name] for name in order], dtype=float)
    try:
        transformed = oc.apply_official_transform(raw, posterior.x_bounds_and_transforms, order)
        if not np.isfinite(transformed).all():
            raise oc.OfficialControlError('Nonfinite transformed target')
    except oc.OfficialControlError as exc:
        json_safe.write_json(folder / 'sampling_outcome.json', {
            'state': 'target_not_conditionable', 'reason': str(exc), 'fallback': False})
        return
    samples, report = classic_inference.classic_sample(posterior, target['features'], prior, spec)
    samples.to_csv(folder / 'samples_physical.csv', index=False)
    report.update(posterior_file_sha256=digest, selected_rows=len(samples),
                  conditioning_measurement='original_authors_Demo2')
    json_safe.write_json(folder / 'sampling_report.json', report)
    json_safe.write_json(folder / 'sampling_outcome.json', {'state': 'sampled'})
    check(posterior_file['path'], digest)


def plan_tasks(spec, frame=None):
    tasks = []
    for draw in range(spec['sampling']['simulated_rows']):
        for replicate, pair in enumerate(spec['simulation_seed_pairs']):
            item = {'task': 'circuito%02d_seme%d' % (draw + 1, replicate + 1),
                    'sample_row': draw, 'replicate': replicate,
                    'random_seed': int(pair[0]) + draw * 100,
                    'batch_seed': int(pair[1]) + draw * 100}
            if frame is not None:
                item['identity'] = {'row_id': draw, 'theta': frame.loc[draw, fc.THETA_NAMES].to_numpy(dtype=float).tolist(),
                    'random_seed': item['random_seed'], 'batch_seed': item['batch_seed'],
                    'mode': 'new', 'split': 'original_authors_PPC'}
            tasks.append(item)
    if len(tasks) != spec['n_simulations']:
        raise TrialError('Unexpected simulation plan size')
    return tasks


def worker(output, task):
    import brian2 as b2
    from automind.sim import b2_interface, runners
    from automind.utils import data_utils
    import prior_guard
    output = Path(output)
    spec = read(output / 'code/PROTOCOLLO.json', read(HERE / 'PROTOCOLLO.json'))
    if task not in {item['task'] for item in read(output / 'plan.json', [])}:
        raise TrialError('Unplanned task')
    folder = output / 'tasks' / task
    started = time.monotonic()
    cohort_task.update_status(folder, state='starting')
    try:
        identity = cohort_task.read_identity(folder)
        pi = spec['inputs']['prior']
        prior, _, _ = prior_guard.load_prior(pi['path'], pi['sha256'])
        params = pickle.loads(Path(spec['inputs']['mk1_options']['path']).read_bytes())
        expected = cohort_task.build_params(identity, params, prior, data_utils)
        with (folder / 'params_input.pickle').open('wb') as handle:
            pickle.dump(expected, handle, protocol=pickle.HIGHEST_PROTOCOL)
        cache = folder / 'cython_cache'
        cache.mkdir(exist_ok=True)
        b2.start_scope()
        b2_interface.set_b2_cache(str(cache), True)
        cohort_task.update_status(folder, state='simulating')
        result = runners.run_simulator(deepcopy(expected))
        if not isinstance(result, (tuple, list)) or len(result) != 3:
            raise TrialError('Unexpected run_simulator return format')
        with (folder / 'simulation_raw.pickle.tmp').open('wb') as handle:
            pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(folder / 'simulation_raw.pickle.tmp', folder / 'simulation_raw.pickle')
        spikes, duration, returned, excluded = observation.parse_simulation_raw(folder / 'simulation_raw.pickle')
        saved = pickle.loads((folder / 'params_input.pickle').read_bytes())
        ident = cohort_task.identity_report(expected, saved, returned)
        json_safe.write_json(folder / 'identity_report.json', ident)
        if not ident['ok']:
            raise TrialError('Returned simulator parameters differ from independent input')
        json_safe.write_json(folder / 'raw_provenance.json', {
            'raw': check(folder / 'simulation_raw.pickle'), 'input': check(folder / 'params_input.pickle')})
        if excluded:
            if excluded not in DEFINITIVE:
                raise TrialError('Raw excluded for technical reason: ' + excluded)
            state = excluded
        else:
            cohort_task.update_status(folder, state='extracting_native')
            record, trace = author_measure.measure(spikes, returned, folder, 'native_rate_trace.npz')
            record['identity_ok'] = True
            json_safe.write_json(folder / 'native_analysis.json', record)
            state = 'analyzed' if record['state'] == 'measured' else record['state']
            if record['detected'] == 0:
                state = 'no_bursts_legitimate'
        cohort_task.update_status(folder, state=state, finished_utc=utc(),
                                  wall_seconds=time.monotonic() - started)
        return 0
    except Exception:
        cohort_task.update_status(folder, state='technical_failure', reason=traceback.format_exc(),
                                  finished_utc=utc(), wall_seconds=time.monotonic() - started)
        traceback.print_exc()
        return 3


def check_unchanged(output):
    changed = []
    for name, info in read(Path(output) / 'input_checks.json', {}).items():
        if isinstance(info, dict) and 'path' in info and 'sha256' in info:
            try:
                check(info['path'], info['sha256'])
            except Exception as exc:
                changed.append({'name': name, 'error': str(exc)})
    json_safe.write_json(Path(output) / 'inputs_unchanged.json', {'ok': not changed, 'changed': changed})
    if changed:
        raise TrialError('Original inputs or installed sources changed during execution')


def execute(output, spec, deadline, stopped):
    preflight(output, spec)
    target = prepare_target(output, spec)
    if target['state'] != 'measured':
        check_unchanged(output)
        return 'target_not_conditionable'
    if stopped():
        raise TrialError('Stopped before inference')
    folder = Path(output) / 'sampling'
    folder.mkdir(exist_ok=True)
    result = task_pool.run_pool([('sampling', {})], lambda *args: [sys.executable, '-B', '-u',
        HERE / 'prova_originale.py', '--output', output, '--sample'], Path(output) / 'pool_logs',
        workers=1, per_task_timeout=spec['sampling_timeout_s'], deadline=deadline, stop=stopped)
    json_safe.write_json(folder / 'pool_result.json', result[0])
    if result[0]['state'] != 'ok':
        raise TrialError('Inference did not complete: see sampling log')
    sampling_state = read(folder / 'sampling_outcome.json', {}).get('state')
    if sampling_state == 'target_not_conditionable':
        check_unchanged(output)
        return 'target_not_conditionable'
    if sampling_state != 'sampled':
        raise TrialError('Missing inference outcome')
    import pandas as pd
    frame = pd.read_csv(folder / 'samples_physical.csv')
    if len(frame) != spec['sampling']['num_samples']:
        raise TrialError('Unexpected number of physical samples')
    plan = plan_tasks(spec, frame)
    for item in plan:
        task_folder = Path(output) / 'tasks' / item['task']
        task_folder.mkdir(parents=True, exist_ok=True)
        json_safe.write_json(task_folder / 'identity.json', item['identity'])
    json_safe.write_json(Path(output) / 'plan.json', plan)
    def event(task, result):
        task_folder = Path(output) / 'tasks' / task
        json_safe.write_json(task_folder / 'pool_result.json', result)
        status = read(task_folder / 'status.json', {})
        if result['state'] != 'ok' or status.get('state') not in DEFINITIVE:
            cohort_task.update_status(task_folder, state='technical_failure', pool_failure=result)
        print(task + ': ' + result['state'], flush=True)
    task_pool.run_pool([(x['task'], x) for x in plan], lambda name, item: [sys.executable, '-B', '-u',
        HERE / 'prova_originale.py', '--output', output, '--worker', name], Path(output) / 'pool_logs',
        workers=min(spec['workers'], int(os.environ.get('SLURM_CPUS_PER_TASK', spec['workers']))),
        per_task_timeout=spec['per_task_timeout_s'], deadline=deadline, stop=stopped, on_event=event)
    check_unchanged(output)
    if any(read(Path(output) / 'tasks' / x['task'] / 'status.json', {}).get('state') not in DEFINITIVE for x in plan):
        raise TrialError('Incomplete simulations or technical failures; all slots retained')
    return 'complete'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample', action='store_true')
    parser.add_argument('--worker')
    args = parser.parse_args(argv)
    spec = read(HERE / 'PROTOCOLLO.json')
    if args.sample:
        sample(args.output, spec)
        return 0
    if args.worker:
        if Path(args.worker).name != args.worker:
            parser.error('Invalid task name')
        return worker(args.output, args.worker)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, spec['name'])
    except run_lock.LockBusyError as exc:
        print(str(exc), file=sys.stderr)
        return 75
    started = time.time()
    rc, state, reason = 2, 'failed_or_partial', None
    stop = {'requested': False, 'signal': None}
    def handler(signum, frame):
        stop.update(requested=True, signal=signum)
    for sig in {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}:
        signal.signal(sig, handler)
    try:
        json_safe.write_json(output / 'plan.json', plan_tasks(spec))
        json_safe.write_json(output / 'run_status.json', {'state': 'running', 'started_utc': utc()})
        deadline = started + spec['soft_walltime_s'] - spec['report_reserve_s']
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
                  'wall_seconds': time.time() - started, 'finished_utc': utc(),
                  'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'retraining': False,
                  'custom_detector_used': False, 'target_measurement': 'original_authors_Demo2'}
        json_safe.write_json(output / 'run_status.json', status)
        try:
            import report_originale
            report_originale.generate(output, spec)
            rc = int(read(output / 'run_status.json', status).get('exit_code', rc))
        except Exception:
            rc = rc or 2
            status.update(state='failed_or_partial', exit_code=rc, report_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
        try:
            import report_originale
            report_originale.archive(output, spec)
        finally:
            run_lock.release(output, lock['token'])
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
