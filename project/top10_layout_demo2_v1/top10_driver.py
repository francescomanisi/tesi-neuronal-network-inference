"""Finish the fixed 20 candidates from job146611; never sample or retrain."""
import argparse
from copy import deepcopy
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
import cohort_task
import confronto_semplici as original
import feature_contract as fc
import json_safe
import native_core as core
import observation
import run_lock
import task_pool

HERE = Path(__file__).resolve().parent


def configuration():
    return core.read(HERE / 'PROTOCOLLO.json'), core.read(HERE / 'JOB_TOP10.json')


def source_file(cfg, relative):
    root = Path(cfg['source_run']).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or relative not in cfg['source_pins']:
        raise core.TrialError('Unpinned source path: ' + relative)
    core.check(path, cfg['source_pins'][relative])
    return path


def plan_value(spec, cfg, target, arm):
    value = original.arm_spec(spec, target)
    value['conditioning_arm'] = arm
    value['target_measurement'] = 'original_authors_Demo2' if arm == 'originale' else 'v42_MK1_frozen'
    value['sampling']['simulated_rows'] = cfg['candidates_per_arm']
    value['simulation_seed_pairs'] = [target['seed_pairs'][cfg['primary_seed_index']]]
    value['n_simulations'] = cfg['candidates_per_arm']
    return value


def preflight(output, spec, cfg):
    checks = {}
    # The package was checked against SHA256SUMS by the Slurm entry point;
    # retain every code/config hash here for the matching end-of-job check.
    for path in HERE.iterdir():
        if path.is_file():
            checks['package/' + path.name] = core.check(path)
    for name, digest in cfg['source_pins'].items():
        checks['source/' + name] = core.check(source_file(cfg, name), digest)
    source_state = core.read(Path(cfg['source_run']) / 'run_status.json')
    if source_state.get('state') != 'complete' or source_state.get('exit_code') != 0:
        raise core.TrialError('Source run not complete')
    for name, item in spec['inputs'].items():
        checks[name] = core.check(item['path'], item['sha256'])
    for name, digest in spec['frozen_copied_sha256'].items():
        checks['frozen/' + name] = core.check(HERE / name, digest)
    for name, digest in spec['author_module_sha256'].items():
        checks[name] = core.check(importlib.import_module(name).__file__, digest)
    import simulator_contract
    checks['native_model'] = simulator_contract.check_installed()
    checks['versions'] = {name: importlib.metadata.version(name) for name in
                          ('numpy', 'scipy', 'pandas', 'brian2', 'matplotlib')}
    # Actual plotting API check BEFORE spending simulation time.
    import top10_figures
    top10_figures.smoke(output / 'plot_preflight')
    json_safe.write_json(output / 'input_checks.json', checks)


def copy_pinned(cfg, relative, output):
    source = source_file(cfg, relative)
    dest = Path(output) / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    core.check(dest, cfg['source_pins'][relative])


def prepare(output, spec, cfg):
    import pandas as pd
    items = []
    for target in spec['targets']:
        tid = target['id']
        for name in cfg['source_pins']:
            if name.startswith('targets/' + tid + '/real/'):
                copy_pinned(cfg, name, output)
        for arm in original.ARMS:
            prefix = 'targets/' + tid + '/arms/' + arm + '/'
            for name in cfg['source_pins']:
                if name.startswith(prefix + 'target/') or name.startswith(prefix + 'sampling/'):
                    copy_pinned(cfg, name, output)
            folder = original.arm_folder(output, tid, arm)
            frame = pd.read_csv(folder / 'sampling/samples_physical.csv')
            if len(frame) != 20 or not np.isfinite(frame[fc.THETA_NAMES].to_numpy(float)).all():
                raise core.TrialError('Expected the pinned20 physical candidates')
            if frame[fc.THETA_NAMES].duplicated().any():
                raise core.TrialError('Repeated theta cannot represent20 distinct candidates')
            value = plan_value(spec, cfg, target, arm)
            json_safe.write_json(folder / 'code/PROTOCOLLO.json', value)
            json_safe.write_json(folder / 'protocol_identity.json', {'sha256': core.sha(folder / 'code/PROTOCOLLO.json')})
            plan = core.plan_tasks(value, frame)
            json_safe.write_json(folder / 'plan.json', plan)
            for item in plan:
                task_folder = folder / 'tasks' / item['task']
                json_safe.write_json(task_folder / 'identity.json', item['identity'])
                reuse = item['sample_row'] < cfg['reuse_first']
                if reuse:
                    source_identity = core.read(source_file(cfg, prefix + 'tasks/' + item['task'] + '/identity.json'))
                    if source_identity != item['identity']:
                        raise core.TrialError('Reuse does not match independently planned theta/seeds')
                row = dict(item, target_id=tid, arm=arm, reuse=reuse,
                           key=tid + '__' + arm + '__' + item['task'])
                items.append(row)
    if len(items) != 80 or sum(r['reuse'] for r in items) != 16:
        raise core.TrialError('Expected80 slots /16 reuses /64 new simulations')
    json_safe.write_json(output / 'plan.json', items)
    return items


def export_spikes(folder, spikes, duration):
    units = spikes.get('exc_spikes')
    if not isinstance(units, dict) or not units:
        raise core.TrialError('No native excitatory units for the raster')
    # Preserve empty units too; subsampling is exclusively in the figure renderer.
    arrays = {'unit_%05d' % i: np.asarray(v, dtype=float) for i, v in enumerate(units.values())}
    for values in arrays.values():
        if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any() or (values >= duration).any():
            raise core.TrialError('Invalid raster spike times')
    np.savez_compressed(Path(folder) / 'spikes_native.npz', **arrays)
    json_safe.write_json(Path(folder) / 'raster_info.json', {
        'population': 'exc_spikes', 'n_units': len(units), 'duration_s': duration,
        'empty_units': sum(len(v) == 0 for v in arrays.values()),
        'rate_is_full_native_author_rate': True, 'grouped_to_MEA': False})


def reuse_task(output, spec, cfg, item):
    """Validate native identity, then copy the pinned analysis, never resimulate."""
    from automind.utils import data_utils
    import prior_guard
    folder = original.arm_folder(output, item['target_id'], item['arm']) / 'tasks' / item['task']
    prefix = 'targets/' + item['target_id'] + '/arms/' + item['arm'] + '/tasks/' + item['task'] + '/'
    raw = source_file(cfg, prefix + 'simulation_raw.pickle')
    saved_path = source_file(cfg, prefix + 'params_input.pickle')
    # Both pickle hashes checked before deserialization, then expected params
    # independently rebuilt from the pinned CSV, prior, options, and primary seed.
    prior_item = spec['inputs']['prior']
    prior, _, _ = prior_guard.load_prior(prior_item['path'], prior_item['sha256'])
    options = spec['inputs']['mk1_options']
    core.check(options['path'], options['sha256'])
    params = pickle.loads(Path(options['path']).read_bytes())
    expected = cohort_task.build_params(item['identity'], params, prior, data_utils)
    spikes, duration, returned, excluded = observation.parse_simulation_raw(raw)
    saved = pickle.loads(saved_path.read_bytes())
    ident = cohort_task.identity_report(expected, saved, returned)
    if not ident['ok']:
        raise core.TrialError('Source native identity mismatch')
    source_status = core.read(source_file(cfg, prefix + 'status.json'))
    state = source_status.get('state')
    if state not in core.DEFINITIVE:
        raise core.TrialError('Source task is not a scientific terminal outcome')
    if (excluded is not None and excluded != state) or (excluded is None and state == 'early_stopped'):
        raise core.TrialError('Source status and raw outcome disagree')
    for name in cfg['source_pins']:
        if name.startswith(prefix) and not name.endswith('.pickle'):
            copy_pinned(cfg, name, output)
    json_safe.write_json(folder / 'identity_report.json', ident)
    if spikes is not None:
        export_spikes(folder, spikes, duration)
    if state == 'analyzed' and not (folder / 'native_rate_trace.npz').is_file():
        raise core.TrialError('Analyzed source without pinned rate')
    json_safe.write_json(folder / 'reuse.json', {'source_task': str(raw.parent),
        'source_raw_sha256': cfg['source_pins'][prefix + 'simulation_raw.pickle'],
        'source_params_sha256': cfg['source_pins'][prefix + 'params_input.pickle'],
        'revalidated_28_params_and_seeds': True, 'simulator_called': False,
        'copied_analysis_byte_identical': True, 'source_state_preserved': state})


def worker(output, spec, cfg, key):
    matches = [r for r in core.read(output / 'plan.json', []) if r['key'] == key]
    if len(matches) != 1:
        raise core.TrialError('Unplanned worker')
    item = matches[0]
    folder, value = original.checked_arm(output, spec, item['target_id'], item['arm'])
    task_folder = folder / 'tasks' / item['task']
    try:
        if item['reuse']:
            reuse_task(output, spec, cfg, item)
        else:
            rc = core.worker(folder, item['task'])
            if rc:
                return rc
            spikes, duration, _, excluded = observation.parse_simulation_raw(task_folder / 'simulation_raw.pickle')
            if excluded is None:
                export_spikes(task_folder, spikes, duration)
        return 0
    except Exception:
        cohort_task.update_status(task_folder, state='technical_failure', reason=traceback.format_exc())
        traceback.print_exc()
        return 3


def execute(output, spec, cfg, stop, deadline):
    preflight(output, spec, cfg)
    items = prepare(output, spec, cfg)
    mapping = {r['key']: r for r in items}
    def event(key, result):
        row = mapping[key]
        folder = original.arm_folder(output, row['target_id'], row['arm']) / 'tasks' / row['task']
        json_safe.write_json(folder / 'pool_result.json', result)
        status = core.read(folder / 'status.json', {}).get('state')
        if result['state'] != 'ok' or status not in core.DEFINITIVE:
            cohort_task.update_status(folder, state='technical_failure', pool_failure=result)
        print(key + ': ' + result['state'], flush=True)
    task_pool.run_pool([(r['key'], r) for r in items], lambda key, item: [
        sys.executable, '-B', '-u', HERE / 'top10_driver.py', '--output', output, '--worker', key],
        output / 'pool_logs', workers=min(cfg['workers'], int(os.environ.get('SLURM_CPUS_PER_TASK', cfg['workers']))),
        per_task_timeout=cfg['per_task_timeout_s'], deadline=deadline, stop=stop, on_event=event)
    # Includes raw reuse hashes and code/input hashes; no source is modified.
    original.verify_inputs_unchanged(output)
    states = [core.read(original.arm_folder(output, r['target_id'], r['arm']) /
                        'tasks' / r['task'] / 'status.json', {}).get('state') for r in items]
    if any(s not in core.DEFINITIVE for s in states):
        raise core.TrialError('Incomplete or technical outcomes; see all80 census rows')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worker')
    args = parser.parse_args(argv)
    spec, cfg = configuration()
    output = args.output.resolve()
    if args.worker:
        return worker(output, spec, cfg, args.worker)
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(output, cfg['name'])
    except run_lock.LockBusyError:
        return 75
    stopped = {'requested': False}
    def handler(signum, frame):
        stopped.update(requested=True, signal=signum)
    for sig in {signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM)}:
        signal.signal(sig, handler)
    start, rc, reason = time.time(), 2, None
    try:
        json_safe.write_json(output / 'run_status.json', {'state': 'running', 'started_utc': core.utc()})
        deadline = start + cfg['soft_walltime_s'] - cfg['report_reserve_s']
        if os.environ.get('SLURM_JOB_END_TIME'):
            deadline = min(deadline, float(os.environ['SLURM_JOB_END_TIME']) - cfg['report_reserve_s'])
        execute(output, spec, cfg, lambda: stopped['requested'], deadline)
        rc = 0
    except Exception:
        reason = traceback.format_exc()
        traceback.print_exc()
        rc = 130 if stopped['requested'] else 2
    finally:
        json_safe.write_json(output / 'run_status.json', {'state': 'complete' if rc == 0 else 'failed_or_partial',
            'exit_code': rc, 'reason': reason, 'wall_seconds': time.time() - start,
            'planned': 80, 'source_reuses': 16, 'new_simulations_max': 64,
            'retraining': False, 'resampling': False, 'finished_utc': core.utc()})
        try:
            import top10_report
            top10_report.generate(output, spec, cfg)
            rc=int(core.read(output/'run_status.json',{}).get('exit_code',rc))
        except Exception:
            rc = rc or 2
            status = core.read(output / 'run_status.json', {})
            status.update(state='failed_or_partial', exit_code=rc, report_error=traceback.format_exc())
            json_safe.write_json(output / 'run_status.json', status)
        try:
            import top10_report
            top10_report.archive(output, cfg)
        finally:
            run_lock.release(output, lock['token'])
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
