"""Contract tests with author API doubles, not scientific validation."""
from copy import deepcopy
from contextlib import redirect_stderr
import ast
import io
import json
from pathlib import Path
import pickle
import signal
import sys
import tarfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import author_measure as am
import classic_inference as ci
import cohort_task
import feature_contract as fc
import json_safe
import official_control as oc
import prior_guard
import prova_originale as core
import report_originale as report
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


class AuthorMeasurementTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.params = parameters()
        self.values = dict(zip(fc.FEATURES_4, [7., .23, .45, .27]))
        self.kernels = 3
        self.calls = []
        self.mods = modules()
        self.mods['automind.utils.data_utils'].convert_spike_array_to_dict = self.convert
        self.mods['automind.utils.analysis_utils'].compute_spike_burst_features = self.analyze
        self.mods['automind.utils.analysis_utils'].compute_summary_features = lambda *a: self.fail('Wrong author path')
        self.module_patch = patch.dict(sys.modules, self.mods)
        self.module_patch.start()
    def tearDown(self):
        self.module_patch.stop()
        testsupport.cleanup(self.root)
    def convert(self, arrays, fs, label):
        self.calls.append(('convert', arrays, fs, label))
        return {label: {i: np.asarray(x, dtype=float) / fs for i, x in enumerate(arrays)}}
    def analyze(self, spikes, params):
        self.calls.append(('analyze', deepcopy(spikes), deepcopy(params)))
        self.assertEqual(float(spikes.pop('t_end')), 200.1)
        params['params_analysis']['min_burst_height'] = -999
        t = np.arange(6000) * .001
        rate = np.cos(t) + 2
        rate[0] = -.001
        return pd.DataFrame([self.values]), {'t_ds': t, 'avgpop_rate': rate}, {
            'burst_times': np.array([2., 4., 5.]), 'burst_heights': np.array([2., 2., 2.]),
            'burst_kernels': [np.ones(3)] * self.kernels}
    def test_exact_author_converter_and_analysis_keep_empty_channel_and_params(self):
        channels = [np.array([1.00001, 2.]), np.array([])]
        spikes = am.real_spikes(channels, 25000., 200.1)
        before = pickle.dumps(self.params)
        record, trace = am.measure(spikes, self.params, self.root)
        self.assertEqual(record['features'], self.values)
        self.assertEqual([x[0] for x in self.calls], ['convert', 'analyze'])
        self.assertEqual(len(self.calls[1][1]['exc_spikes']), 2)
        self.assertEqual(len(self.calls[1][1]['exc_spikes'][1]), 0)
        self.assertEqual(pickle.dumps(self.params), before)
        self.assertIn('t_end', spikes)
        self.assertEqual(trace['rate'][0], -.001)
        self.assertEqual(record['kernels_used_by_author'], 3)
        self.assertTrue((self.root / 'author_all_features.csv').is_file())
    def test_missing_nonfinite_nonpositive_and_too_few_kernels_preserve_diagnostics(self):
        for mode in ('missing', 'nan', 'zero_cv', 'one_kernel'):
            self.values = dict(zip(fc.FEATURES_4, [7., .23, .45, .27]))
            self.kernels = 3
            if mode == 'missing': del self.values[fc.FEATURES_4[0]]
            if mode == 'nan': self.values[fc.FEATURES_4[0]] = np.nan
            if mode == 'zero_cv': self.values[fc.FEATURES_4[1]] = 0.
            if mode == 'one_kernel': self.kernels = 1
            with self.subTest(mode=mode):
                rec, trace = am.measure({'exc_spikes': {}, 't_end': 200.1}, self.params, self.root)
                self.assertNotEqual(rec['state'], 'measured')
                self.assertTrue((self.root / 'rate_trace.npz').is_file())
                self.assertFalse(core.read(self.root / 'analysis.json')['conditionable_before_saved_transform_check'])
    def test_target_uses_exact_same_spikes_and_author_feature_vector(self):
        spec = core.read(core.HERE / 'PROTOCOLLO.json')
        opts = self.root / 'mk1.pickle'
        opts.write_bytes(pickle.dumps(self.params))
        spec['inputs']['mk1_options']['path'] = str(opts)
        segment = [np.array([1., 2.])] * 60
        ref = self.root / 'reference_v42/target'
        ref.mkdir(parents=True)
        np.savez_compressed(ref / 'spikes_window.npz', **{'channel_%03d' % i: x for i, x in enumerate(segment)})
        t = np.arange(6000) * .001
        np.savez_compressed(ref / 'rate_trace.npz', t=t, rate=np.zeros(len(t)))
        with patch.object(core.observation, 'load_recording', return_value=(segment, 25000., 1800., {}, {})), \
             patch.object(core.observation, 'segment_channels', return_value=segment):
            rec = core.prepare_target(self.root, spec)
        self.assertEqual(rec['features'], self.values)
        self.assertNotEqual(rec['features']['burst_interval_mean'], 4.935435897435897)
        self.assertEqual(len(self.calls[1][1]['exc_spikes']), 60)
        self.assertTrue(core.read(self.root / 'target/source.json')['identical_real_spikes_to_previous'])
        self.assertFalse(core.read(self.root / 'target/comparison_checks.json')['rate_numerically_equal'])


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


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.spec = core.read(core.HERE / 'PROTOCOLLO.json')
    def tearDown(self):
        testsupport.cleanup(self.root)
    def test_plan_preserves_first_four_order_and_same_seed_pairs(self):
        frame = pd.DataFrame(np.arange(20 * 28).reshape(20, 28), columns=fc.THETA_NAMES)
        plan = core.plan_tasks(self.spec, frame)
        self.assertEqual([x['sample_row'] for x in plan], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(len({(x['random_seed'], x['batch_seed']) for x in plan}), 8)
        self.assertEqual(plan[0]['identity']['theta'], frame.iloc[0].tolist())
    def test_unconditionable_target_prohibits_inference_and_simulations(self):
        for state in ('insufficient_bursts', 'insufficient_statistic', 'excluded_feature_domain'):
            with self.subTest(state=state), patch.object(core, 'preflight'), \
                 patch.object(core, 'prepare_target', return_value={'state': state}), \
                 patch.object(core, 'check_unchanged'), patch.object(core.task_pool, 'run_pool') as pool:
                self.assertEqual(core.execute(self.root, self.spec, time.time() + 60, lambda: False), 'target_not_conditionable')
                pool.assert_not_called()
    def test_all_eight_native_tasks_are_retained_including_legitimate_early_stop(self):
        def pool(tasks, command, *args, **kwargs):
            if tasks[0][0] == 'sampling':
                folder = self.root / 'sampling'
                json_safe.write_json(folder / 'sampling_outcome.json', {'state': 'sampled'})
                pd.DataFrame(np.ones((20, 28)), columns=fc.THETA_NAMES).to_csv(folder / 'samples_physical.csv', index=False)
                return [{'state': 'ok'}]
            self.assertEqual(len(tasks), 8)
            for task, item in tasks:
                state = 'early_stopped' if item['replicate'] == 0 else 'analyzed'
                json_safe.write_json(self.root / 'tasks' / task / 'status.json', {'state': state})
                kwargs['on_event'](task, {'state': 'ok'})
            return []
        with patch.object(core, 'preflight'), patch.object(core, 'prepare_target', return_value={'state': 'measured'}), \
             patch.object(core.task_pool, 'run_pool', side_effect=pool):
            self.assertEqual(core.execute(self.root, self.spec, time.time() + 60, lambda: False), 'complete')
        rows = report.collect(self.root, self.spec)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r['state'] == 'early_stopped' for r in rows), 4)
    def test_transform_rejection_does_not_start_any_simulator_tasks(self):
        def pool(tasks, *args, **kwargs):
            self.assertEqual(tasks, [('sampling', {})])
            json_safe.write_json(self.root / 'sampling/sampling_outcome.json', {'state': 'target_not_conditionable'})
            return [{'state': 'ok'}]
        with patch.object(core, 'preflight'), patch.object(core, 'prepare_target', return_value={'state': 'measured'}), \
             patch.object(core.task_pool, 'run_pool', side_effect=pool) as tasks:
            self.assertEqual(core.execute(self.root, self.spec, time.time() + 60, lambda: False), 'target_not_conditionable')
            self.assertEqual(tasks.call_count, 1)
    def test_report_keeps_all_slots_on_target_block_and_archive_excludes_raw_pickle(self):
        json_safe.write_json(self.root / 'plan.json', core.plan_tasks(self.spec))
        json_safe.write_json(self.root / 'run_status.json', {'state': 'target_not_conditionable', 'exit_code': 0})
        (self.root / 'simulation_raw.pickle').write_bytes(b'rawnotshared')
        with patch.object(report, 'figures', return_value=[]):
            rows = report.generate(self.root, self.spec)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r['state'] == 'not_started_target_not_conditionable' for r in rows))
        self.assertEqual(core.read(self.root / 'run_status.json')['state'], 'science_complete_report_incomplete')
        with tarfile.open(report.archive(self.root, self.spec)) as archive:
            self.assertTrue(any(n.endswith('RISULTATI.csv') for n in archive.getnames()))
            self.assertFalse(any(n.endswith('.pickle') for n in archive.getnames()))
    def test_main_error_archives_and_unlocks(self):
        signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGUSR1', signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()), patch.object(core, 'execute', side_effect=RuntimeError('fixture')), \
                 patch.object(report, 'figures', return_value=[]):
                self.assertEqual(core.main(['--output', str(self.root)]), 2)
        finally:
            for s, h in signals.items(): signal.signal(s, h)
        self.assertTrue((self.root / self.spec['archive_name']).is_file())
        self.assertFalse((self.root / 'execution.lock').exists())
    def test_frozen_hashes_and_absence_of_custom_detector_modules(self):
        for name, digest in self.spec['frozen_copied_sha256'].items():
            self.assertEqual(core.sha(core.HERE / name), digest, name)
        self.assertFalse(list(core.HERE.glob('detector_v*.py')))
        self.assertFalse((core.HERE / 'mk1_backend.py').exists())
        for name in ('author_measure.py', 'prova_originale.py', 'classic_inference.py'):
            tree = ast.parse((core.HERE / name).read_text())
            attrs = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
            self.assertFalse(attrs & {'fit', 'train', 'append_simulations', 'backward', 'group_to_channels', 'run_task'})
    def test_conditioning_uses_author_values_and_saved_domain_rejection_has_no_fallback(self):
        target = dict(zip(fc.FEATURES_4, [7., .23, .45, .27]))
        json_safe.write_json(self.root / 'target/target.json', {'features': target})
        posterior = SimpleNamespace(x_bounds_and_transforms=testfakes.official_transforms())
        with patch.object(oc, 'load_official', return_value=(posterior, 'hash')), \
             patch.object(oc, 'validate_official'), patch.object(prior_guard, 'load_prior', return_value=(None, None, None)), \
             patch.object(ci, 'classic_sample', return_value=(pd.DataFrame({'one': [1]}), {})) as sample, \
             patch.object(core, 'check'):
            core.sample(self.root, self.spec)
            self.assertEqual(sample.call_args.args[1], target)
            self.assertEqual(core.read(self.root / 'sampling/sampling_outcome.json')['state'], 'sampled')
            target[fc.FEATURES_4[0]] = .0001
            json_safe.write_json(self.root / 'target/target.json', {'features': target})
            sample.reset_mock()
            core.sample(self.root, self.spec)
            sample.assert_not_called()
            self.assertEqual(core.read(self.root / 'sampling/sampling_outcome.json')['state'], 'target_not_conditionable')


class PlotContractTest(unittest.TestCase):
    def test_zoom_retains_all_original_samples_and_does_not_warp_or_normalize(self):
        calls = []
        axis = SimpleNamespace(transAxes=None)
        for name in ('set_title', 'text', 'scatter', 'axvline', 'set_ylabel', 'set_xlabel', 'grid', 'tick_params'):
            setattr(axis, name, lambda *a, **k: None)
        axis.plot = lambda x, y, **kw: calls.append((x, y))
        axis.set_xlim = lambda lo, hi: calls.append((lo, hi))
        t = np.arange(0, 22, .001)
        rate = 200 + np.sin(t)
        trace = {'t': t, 'rate': rate, 'burst_times': np.array([.1, 4., 9.]), 'burst_heights': np.array([200., 200., 200.])}
        report.plot_segment(axis, trace, 'real', 'blue')
        take = (t >= 1) & (t <= 21)
        np.testing.assert_array_equal(calls[0][0], t[take])
        np.testing.assert_array_equal(calls[0][1], rate[take])
        self.assertEqual(calls[-1], (1., 21.))
        calls.clear()
        report.plot_segment(axis, trace, 'real', 'blue', burst=True)
        self.assertEqual(report.first_anchor(trace), 4.)
        rel = t - 4.
        take = (rel >= -1) & (rel <= 1.5)
        np.testing.assert_array_equal(calls[0][0], rel[take])
        np.testing.assert_array_equal(calls[0][1], rate[take])
        self.assertEqual(calls[-1], (-1., 1.5))


if __name__ == '__main__':
    unittest.main(verbosity=2)
