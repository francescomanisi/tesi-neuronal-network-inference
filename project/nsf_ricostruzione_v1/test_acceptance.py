"""Regression checks for errors found during acceptance; no scientific claims."""
import tempfile
import pickle
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import nsf_builder
import nsf_training
import pool_runner
import ppc_worker
import ppc_run
import target_recompute


class Acceptance(unittest.TestCase):
    def test_pca_failure_is_removed_only_from_shared_analysis_copy(self):
        original = {'params_analysis': {'analysis_window': [5.1, None],
                                        'do_bursts': True, 'do_pca': True,
                                        'n_pcs': 100, 'smooth_std': .1},
                    'params_settings': {'label': 'fixture'}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'params.pickle')
            path.write_bytes(pickle.dumps(original))
            with patch.object(target_recompute, 'sha256',
                              return_value=target_recompute.PARAMS_SHA256):
                used, report = target_recompute.analysis_configuration(path)
            self.assertFalse(used['params_analysis']['do_pca'])
            self.assertEqual(used['params_analysis']['analysis_window'], [5.1, 200.1])
            self.assertEqual(used['params_analysis']['n_pcs'], 100)
            self.assertEqual(used['params_analysis']['smooth_std'], .1)
            self.assertEqual(report['changed_analysis_keys'],
                             ['analysis_window', 'do_pca'])
            self.assertTrue(pickle.loads(path.read_bytes())['params_analysis']['do_pca'])
            shared = Path(folder, 'analysis_options.pickle')
            shared.write_bytes(pickle.dumps(used))
            self.assertFalse(pickle.loads(shared.read_bytes())['params_analysis']['do_pca'])

    def test_builder_semantic_dimensions(self):
        def builder(batch_theta, batch_x):
            self.assertEqual(batch_theta.shape, (2, 28))
            self.assertEqual(batch_x.shape, (2, 6))
            return 'network'
        torch = SimpleNamespace(zeros=lambda *shape: np.zeros(shape))
        net, record = nsf_builder.build_probe_net(builder, 6, torch)
        self.assertEqual(net, 'network')

    def test_single_training_call_and_actual_epoch(self):
        class Net:
            def state_dict(self): return {}
            def eval(self): pass
        class Inference:
            calls = 0
            summary = {'validation_log_probs': [-4., -3.]}
            def train(self, training_batch_size, learning_rate, validation_fraction,
                      stop_after_epochs, max_num_epochs, show_train_summary):
                self.calls += 1
                self.epoch = 2
                return Net()
        inference = Inference()
        torch = SimpleNamespace(save=lambda payload, path: Path(path).write_bytes(b'fixture'))
        with tempfile.TemporaryDirectory() as folder:
            _, record = nsf_training.train_once(inference,
                dict(batch_size=8, learning_rate=.001, validation_fraction=.2,
                     patience=30, max_epochs=200), Path(folder)/'new', torch)
        self.assertEqual(inference.calls, 1)
        self.assertEqual(record['epochs_run_reported_by_sbi'], 2)

    def test_dynamic_deadline_prevents_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            results = pool_runner.run_pool([('a', None)],
                lambda *args: self.fail('expired task launched'), folder,
                deadline_epoch=lambda: 0)
        self.assertEqual(results[0]['state'], 'not_run_deadline')

    def test_technical_failure_not_success(self):
        self.assertNotEqual(ppc_worker.exit_code_for_state('simulation_error'), 0)
        result = ppc_run.summarize_outcomes({'one': 'simulation_error'})
        self.assertNotEqual(ppc_run.aggregate_exit_code(result), 0)

    def test_rate_retained_without_bursts(self):
        with tempfile.TemporaryDirectory() as folder:
            computed = {'pop_rates': {'t_ds': np.arange(200100) / 1000,
                                      'avgpop_rate': np.ones(200100)}}
            state, record = ppc_worker.analyze_and_store(folder, computed, {}, 'fixture')
            self.assertEqual(state, 'insufficient_bursts')
            self.assertTrue(Path(folder, 'rate_trace.npz').is_file())
