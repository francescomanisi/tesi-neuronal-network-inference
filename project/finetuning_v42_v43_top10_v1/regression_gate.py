"""Reproduce five pinned cases of job147844 before expensive training/PPC."""
from pathlib import Path
import pickle
import numpy as np
import compare_extractors
import contratto5 as c5
import json_safe
import native_core as core
import observation


def compare(record, expected):
    if record['state'] != expected['state'] or record['detected'] != expected['detected']:
        raise core.TrialError('Different regression state/count')
    for name in ('times_s', 'heights'):
        x, y = record['burst'][name], expected['burst'][name]
        if len(x) != len(y) or not np.allclose(x, y, rtol=1e-8, atol=1e-9):
            raise core.TrialError('Different regression peak values: ' + name)
    for name in c5.FEATURES_5:
        if not np.isclose(record['features'][name], expected['features'][name], rtol=1e-8, atol=1e-10):
            raise core.TrialError('Different regression feature: ' + name)
    for name in ('P_threshold_short', 'P_threshold_long'):
        if not np.isclose(record['detection'][name], expected['detection'][name], rtol=1e-8, atol=1e-10):
            raise core.TrialError('Different regression calibration: ' + name)


def run(output, spec, cfg):
    here = Path(__file__).resolve().parent
    cases = core.read(here / 'REGRESSION.json')
    options = spec['inputs']['mk1_options']
    core.check(options['path'], options['sha256'])
    params = pickle.loads(Path(options['path']).read_bytes())
    results = []
    for case in cases:
        if case['task'].startswith('reale_'):
            tid = {'reale_sara_glut':'sara_glut', 'reale_ipsc_div20':'ipsc_div20'}[case['task']]
            rel = 'targets/' + tid + '/real/spikes_window.npz'
            path = Path(cfg['source_run']) / rel
            if cfg['source_pins'][rel] != case['provenance']['sha256']:
                raise core.TrialError('Real regression reference differs from the selected target')
            core.check(path, cfg['source_pins'][rel])
            with np.load(path, allow_pickle=False) as z:
                trains = [np.asarray(z[k], float) for k in z.files]
            duration = case['duration_s']
        else:
            pin = case['provenance']
            path = Path(pin['path'])
            core.check(path, pin['sha256'])
            spikes, duration, returned, excluded = observation.parse_simulation_raw(path)
            if excluded:
                raise core.TrialError('Regression raw is incomplete: ' + str(excluded))
            seeds = observation.seeds_from_params(returned)
            if any(int(seeds[n]) != int(pin['seeds'][n]) for n in ('random_seed', 'batch_seed')):
                raise core.TrialError('Regression raw has different seeds')
            trains = list(spikes['exc_spikes'].values())
        if len(trains) != case['unit_count'] or not np.isclose(duration, case['duration_s']):
            raise core.TrialError('Different observation in regression case')
        records = compare_extractors.measure_all(trains, 25000., duration, params,
                    Path(output) / 'detector_regression' / case['task'], options['path'])
        for method in c5.STAGE_METHODS:
            compare(records[method], case['measurements'][method])
        results.append({'task':case['task'], 'v42_reproduced':True, 'v43_reproduced':True})
        json_safe.write_json(Path(output) / 'detector_regression/results.json', results)
        print('Regressione rilevatori: ' + case['task'] + ' OK', flush=True)
    return {'source_job':147844, 'cases':results, 'passed':True,
            'purpose':'technical reproduction, not new biological validation'}
