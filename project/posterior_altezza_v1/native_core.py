#!/usr/bin/env python3
"""Native inference/worker helpers reused from the verified original-control job."""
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
                  conditioning_measurement=spec['target_measurement'])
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
                    'mode': 'new', 'split': 'simple_targets_' + spec.get('conditioning_arm', 'unspecified')}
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
    spec = read(output / 'code/PROTOCOLLO.json')
    if spec is None:
        raise TrialError('Mandatory per-arm protocol missing')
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
