"""Verifiche locali: logica di validazione/report e wrapper, non AutoMIND reale."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parent
if not (PACKAGE / 'benchmark_demo2.py').is_file():
    PACKAGE = Path(__file__).resolve().parents[1] / 'outputs' / 'benchmark_demo2_v1'
sys.path.insert(0, str(PACKAGE))
import benchmark_demo2 as bench
import collect_report as collector
import verifica_pacchetto as integrity


@contextmanager
def fake_simulator(result_factory):
    brian = types.ModuleType('brian2')
    brian.second = 1.0
    brian.start_scope = lambda: None
    automind = types.ModuleType('automind')
    sim = types.ModuleType('automind.sim')
    interface = types.SimpleNamespace(set_b2_cache=lambda path, lock: None)
    runner = types.SimpleNamespace(run_simulator=result_factory)
    sim.b2_interface, sim.runners = interface, runner
    with patch.dict(sys.modules, {'brian2': brian, 'automind': automind, 'automind.sim': sim}):
        yield


def candidate_folder(root, cid=1):
    folder = root / 'candidates' / f'{cid:03d}'
    folder.mkdir(parents=True)
    bench.save_json(folder / 'status.json', {'candidate_id': cid, 'state': 'queued', 'random_seed': 4, 'requested_sim_time_s': 200.1})
    bench.save_pickle(folder / 'params_input.pickle', {'params_settings': {'sim_time': 200.1}, 'params_analysis': {'early_stopped': False}})
    return folder


class FeatureTests(unittest.TestCase):
    def frame(self, values=None):
        return pd.DataFrame([bench.EXPECTED_RAW if values is None else values], columns=bench.FEATURES)

    def test_valid_reference(self):
        status, values = bench.feature_vector(self.frame())
        self.assertEqual(status, 'valid')
        self.assertEqual(bench.demo_distance(values, np.log10(values)), 0.)

    def test_schema_not_order_of_dataframe_controls_vector(self):
        frame = self.frame().loc[:, list(reversed(bench.FEATURES))]
        status, values = bench.feature_vector(frame)
        self.assertEqual(status, 'valid')
        np.testing.assert_array_equal(values, bench.EXPECTED_RAW)

    def test_known_distance(self):
        raw = np.array([10., .1, 1., 1.])
        self.assertAlmostEqual(bench.demo_distance(raw, np.array([0., -1., 0., 0.])), 1.)

    def test_absent_bursts(self):
        self.assertEqual(bench.feature_vector(pd.DataFrame(columns=bench.FEATURES))[0], 'insufficient_bursts')

    def test_none_bursts(self):
        self.assertEqual(bench.feature_vector(None)[0], 'insufficient_bursts')

    def test_missing_feature(self):
        self.assertEqual(bench.feature_vector(self.frame().drop(columns=bench.FEATURES[-1]))[0], 'invalid_feature_schema')

    def test_multiple_rows_are_not_silently_selected(self):
        self.assertEqual(bench.feature_vector(pd.concat([self.frame(), self.frame()]))[0], 'invalid_feature_schema')

    def test_nan_and_inf_not_ranked(self):
        for bad in (np.nan, np.inf, -np.inf):
            status, values = bench.feature_vector(self.frame([10, bad, 1, 1]))
            self.assertEqual(status, 'nonfinite_features')
            self.assertIsNone(bench.demo_distance(values, np.zeros(4)))

    def test_zero_cv_and_negative_not_ranked(self):
        for bad in (0., -.1):
            status, values = bench.feature_vector(self.frame([10, bad, 1, 1]))
            self.assertEqual(status, 'nonpositive_log_features')
            self.assertIsNone(bench.demo_distance(values, np.zeros(4)))

    def test_non_numeric(self):
        self.assertEqual(bench.feature_vector(self.frame([1, 'bad', 1, 1]))[0], 'non_numeric_features')

    def test_target_shape_and_nonfinite_guard(self):
        self.assertIsNone(bench.demo_distance(np.ones(4), np.ones(3)))
        self.assertIsNone(bench.demo_distance(np.ones(4), [1, 2, 3, np.nan]))


class PersistenceTests(unittest.TestCase):
    def test_json_nonfinite_and_numpy_types(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'state.json'
            bench.save_json(path, {'x': np.array([np.nan, np.inf, 3]), 'seed': np.int64(7)})
            self.assertEqual(json.loads(path.read_text()), {'x': [None, None, 3.0], 'seed': 7})
            self.assertFalse(list(Path(td).glob('*.tmp')))

    def test_pickle_keeps_full_precision(self):
        values = np.array([np.nextafter(1., 2.), 1.234567891234567])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'raw.pickle'
            bench.save_pickle(path, values)
            np.testing.assert_array_equal(bench.load_pickle(path), values)

    def test_run_guard_prevents_login_simulation_and_overwrite(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            run = Path(td)
            args = types.SimpleNamespace(output=run)
            self.assertEqual(bench.execute(args), 2)
            status = json.loads((run / 'run_status.json').read_text())
            self.assertIn('SLURM', status['error'])
            before = (run / 'run_status.json').read_bytes()
            with self.assertRaises(FileExistsError):
                bench.execute(args)
            self.assertEqual(before, (run / 'run_status.json').read_bytes())


class SimulatorWrapperTests(unittest.TestCase):
    def run_case(self, factory):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = candidate_folder(root)
            old_cwd = Path.cwd()
            try:
                with fake_simulator(factory):
                    cid, state = bench.simulate_one((1, str(folder)))
            finally:
                os.chdir(old_cwd)
            status = json.loads((folder / 'status.json').read_text())
            return state, status, (folder / 'simulation_raw.pickle').exists(), (folder / 'simulator.log').read_text()

    def test_swallowed_library_error_is_not_no_bursts(self):
        def factory(params):
            print('Example library caught exception')
            return params, {}, {}
        state, status, saved, log = self.run_case(factory)
        self.assertEqual(state, 'simulator_empty_return')
        self.assertTrue(saved)
        self.assertIn('caught exception', log)

    def test_valid_silent_population_is_not_simulator_error(self):
        state, status, saved, _ = self.run_case(lambda p: (p, {'exc_spikes': {0: np.array([])}}, {}))
        self.assertEqual(state, 'simulated')
        self.assertEqual(status['spike_count'], 0)
        self.assertTrue(saved)

    def test_early_stop_preserved(self):
        def factory(p):
            p['params_analysis']['early_stopped'] = True
            p['params_settings']['sim_time'] = 10.1
            return p, {'exc_spikes': {0: np.array([1., 2.])}}, {}
        state, status, saved, _ = self.run_case(factory)
        self.assertTrue(status['early_stopped'])
        self.assertEqual(status['actual_sim_time_s'], 10.1)
        self.assertEqual(status['spike_count'], 2)

    def test_unhandled_exception_saved(self):
        def factory(p):
            raise RuntimeError('Deliberate mock failure')
        state, status, saved, log = self.run_case(factory)
        self.assertEqual(state, 'simulation_error')
        self.assertIn('Deliberate mock failure', status['reason'])
        self.assertIn('Deliberate mock failure', log)
        self.assertFalse(saved)

    def test_bad_result_shape_preserves_evidence(self):
        state, status, saved, _ = self.run_case(lambda p: ('bad',))
        self.assertEqual(state, 'simulation_error')
        self.assertTrue(saved)


class ReportTests(unittest.TestCase):
    def test_zero_valid_no_fake_best_and_no_raw_in_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = candidate_folder(root)
            bench.save_pickle(folder / 'simulation_raw.pickle', np.zeros(10))
            (folder / 'simulator.log').write_text('no valid model')
            bench.save_json(root / 'run_status.json', {'state': 'completed_no_eligible_models', 'n_samples': 20})
            archive = collector.collect(root)
            report = (root / 'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('Nessun candidato completo valutabile', report)
            self.assertNotIn('Candidato completo con distanza minore', report)
            with tarfile.open(archive) as tar:
                self.assertTrue('REPORT.md' in tar.getnames())
                self.assertFalse(any('pickle' in n or 'cache' in n for n in tar.getnames()))

    def test_early_stopped_is_not_eligible(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = candidate_folder(root)
            bench.save_json(folder / 'status.json', {'candidate_id': 1, 'state': 'early_stopped',
                'distance_demo_log_l1': 0., 'eligible_complete_simulation': False})
            collector.collect(root)
            self.assertIn('Nessun candidato completo valutabile', (root / 'REPORT.md').read_text(encoding='utf-8'))

    def test_partial_run_is_visible(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            candidate_folder(root)
            collector.collect(root)
            text = (root / 'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('1/20', text)
            self.assertIn('non ancora analizzati: [1]', text)

    def test_best_candidate_is_selected_by_distance_not_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for cid, distance in ((1, 5.), (2, .5)):
                folder = candidate_folder(root, cid)
                bench.save_json(folder / 'status.json', {'candidate_id': cid, 'state': 'valid',
                    'distance_demo_log_l1': distance, 'eligible_complete_simulation': True})
            collector.collect(root)
            self.assertIn('distanza minore: **002**', (root / 'REPORT.md').read_text(encoding='utf-8'))


class IntegrityTests(unittest.TestCase):
    def test_modified_package_rejected(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / 'file.py'
            path.write_text('original')
            (root / 'SHA256SUMS').write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  file.py\n')
            integrity.verify(root)
            path.write_text('changed')
            with self.assertRaises(ValueError):
                integrity.verify(root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
