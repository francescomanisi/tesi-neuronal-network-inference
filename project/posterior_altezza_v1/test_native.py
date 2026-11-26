from copy import deepcopy
from contextlib import redirect_stderr
import io,json,pickle,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import author_measure as am
import native_core as core
import classic_inference as ci
import official_control as oc
import cohort_task
import feature_contract as fc
import json_safe
import prior_guard
import testfakes
import testsupport

class Quantity(np.ndarray):
    def __new__(cls, values, dim='s'):
        out = np.asarray(values).view(cls)
        out.dim = dim
        return out
    def __array_finalize__(self, obj):
        self.dim = getattr(obj, 'dim', None)
    def __reduce__(self):
        return Quantity, (np.asarray(self), self.dim)
    def tolist(self):
        raise AssertionError('Quantity.tolist recursion forbidden')

def parameters():
    params = {'params_settings': {'network_type': 'adex_clustered', 'random_seed': 19053,
        'batch_seed': 9384927, 'sim_time': Quantity(200.1)},
        'params_analysis': {'early_stopped': False, 't_early_stop': Quantity(5.1),
                            'min_burst_height': 10, 'min_burst_height_ratio': .8}}
    for name in fc.THETA_NAMES:
        group, key = name.split('.')
        params.setdefault(group, {})[key] = 1.
    params['params_net'].update(n_clusters=3., R_pe2e=5., R_Qe2e=1.021992)
    params['params_Epop'].update(C=Quantity(1e-10, 'F'), Q_ge=Quantity(1.91193e-9, 'S'))
    return params

def modules():
    return {name: ModuleType(name) for name in ('automind', 'automind.utils',
        'automind.utils.analysis_utils', 'automind.utils.data_utils', 'automind.sim',
        'automind.sim.runners', 'automind.sim.b2_interface', 'brian2')}

class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.params = parameters()
        self.corrupt = self.early = self.wrong_duration = False
        self.mods = modules()
        self.mods['brian2'].start_scope = lambda: None
        self.mods['automind.sim.b2_interface'].set_b2_cache = lambda *args: None
        self.mods['automind.utils.data_utils'].fill_params_dict = lambda p, *args: deepcopy(p)
        self.mods['automind.sim.runners'].run_simulator = self.simulate
        self.mods['automind.utils.analysis_utils'].compute_spike_burst_features = self.analyze
        self.module_patch = patch.dict(sys.modules, self.mods)
        self.module_patch.start()
        self.prior_patch = patch.object(prior_guard, 'load_prior', return_value=(SimpleNamespace(as_dict={}), 'sha', True))
        self.prior_patch.start()
        spec = core.read(core.HERE / 'PROTOCOLLO.json')
        opts = self.root / 'mk1.pickle'
        opts.write_bytes(pickle.dumps(self.params))
        spec['inputs']['mk1_options']['path'] = str(opts)
        json_safe.write_json(self.root / 'code/PROTOCOLLO.json', spec)
        self.plan = core.plan_tasks(spec)
        json_safe.write_json(self.root / 'plan.json', self.plan)
        self.folder = self.root / 'tasks' / self.plan[0]['task']
        json_safe.write_json(self.folder / 'identity.json', {'row_id': 0, 'theta': [1.] * 28,
            'random_seed': self.plan[0]['random_seed'], 'batch_seed': self.plan[0]['batch_seed'], 'mode': 'new'})
    def tearDown(self):
        self.prior_patch.stop()
        self.module_patch.stop()
        testsupport.cleanup(self.root)
    def simulate(self, params):
        pop = params['params_Epop']
        pop['Q_ge_out'] = pop['Q_ge']
        pop['Q_ge_in'] = pop['Q_ge'] * params['params_net']['R_Qe2e']
        if self.corrupt: pop['C'] *= 1.001
        if self.early:
            params['params_analysis']['early_stopped'] = True
            params['params_settings']['sim_time'] = Quantity(5.1)
        if self.wrong_duration: params['params_settings']['sim_time'] = Quantity(6.1)
        return params, {'exc_spikes': {i: np.array([1., 3., 5.]) for i in range(200)}}, {}
    def analyze(self, spikes, params):
        self.assertEqual(len(spikes['exc_spikes']), 200)  # no MEA60 grouping
        self.assertEqual(spikes['t_end'], 200.1)
        features = dict(zip(fc.FEATURES_4, [4.8, .1, .4, .3]))
        return pd.DataFrame([features]), {'t_ds': np.arange(6000) * .001, 'avgpop_rate': np.ones(6000)}, {
            'burst_times': np.array([2., 4.]), 'burst_heights': np.ones(2), 'burst_kernels': np.ones((2, 3))}
    def test_complete_native_worker_independent_quantity_input_and_28field_identity(self):
        with patch.object(cohort_task, 'run_task', side_effect=AssertionError('Custom cohort extraction forbidden')):
            self.assertEqual(core.worker(self.root, self.plan[0]['task']), 0)
        self.assertEqual(core.read(self.folder / 'status.json')['state'], 'analyzed')
        ident = core.read(self.folder / 'identity_report.json')
        self.assertTrue(ident['ok'], ident['problems'])
        self.assertEqual(ident['prior_fields_required'], 28)
        saved = pickle.loads((self.folder / 'params_input.pickle').read_bytes())
        self.assertNotIn('Q_ge_in', saved['params_Epop'])
        self.assertTrue((self.folder / 'native_rate_trace.npz').is_file())
        self.assertFalse((self.folder / 'rate_trace.npz').is_file())
    def test_real_parameter_mutation_is_technical_failure(self):
        self.corrupt = True
        with redirect_stderr(io.StringIO()):
            self.assertEqual(core.worker(self.root, self.plan[0]['task']), 3)
        self.assertFalse(core.read(self.folder / 'identity_report.json')['ok'])
    def test_early_stop_is_legitimate_before_duration_check_but_wrong_stop_is_not(self):
        self.early = True
        self.assertEqual(core.worker(self.root, self.plan[0]['task']), 0)
        self.assertEqual(core.read(self.folder / 'status.json')['state'], 'early_stopped')
        self.wrong_duration = True
        with redirect_stderr(io.StringIO()):
            self.assertEqual(core.worker(self.root, self.plan[0]['task']), 3)
