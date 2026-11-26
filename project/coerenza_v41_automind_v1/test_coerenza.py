import copy
import hashlib
import importlib.util
import unittest
from pathlib import Path

import numpy as np

import coherence as co
from core import FEATURES

HERE = Path(__file__).parent
HAS_RUNTIME = bool(importlib.util.find_spec('scipy') and importlib.util.find_spec('brian2'))


def record(off, cand, n_off=5, n_cand=5, state='measured', ctrl=0.):
    return dict(state='analyzed', self_control_max_abs_diff=ctrl,
                official=dict(state='measured', n_peaks=n_off, features=dict(zip(FEATURES, off))),
                m=dict(state=state, n_peaks=n_cand, features=dict(zip(FEATURES, cand))))


class PureTests(unittest.TestCase):
    def test_anchor_is_max_inside_event_not_nearest_local_max(self):
        rate = np.zeros(3000); rate[1000] = 5; rate[1400] = 50; rate[1395] = 7
        k, why = co.anchor_indices([dict(start_s=.9, end_s=1.5, peak_s=1.0)], rate, 1000.)
        self.assertEqual(k, [1400]); self.assertFalse(why)

    def test_duplicate_anchor_reported(self):
        rate = np.zeros(3000); rate[1500] = 9
        k, why = co.anchor_indices([dict(start_s=1.2, end_s=1.6), dict(start_s=1.4, end_s=1.8)], rate, 1000.)
        self.assertEqual(k, [1500]); self.assertEqual(why[0]['reason'], 'duplicate_anchor')

    def test_initial_rule(self):
        k, extra = co.add_initial([5000], [0.4, 5.0, 30.], [dict(start_s=4.8)], 1000.)
        self.assertEqual(extra, [400]); self.assertEqual(k, [400, 5000])
        k, extra = co.add_initial([300], [0.4], [dict(start_s=0.2)], 1000.)
        self.assertEqual(extra, [])

    def test_match_one_to_one(self):
        m = co.match([1., 2., 10.], [1.1, 1.2, 2.4, 20.])
        self.assertEqual((m['matched'], m['only_official'], m['only_candidate']), (2, 1, 2))

    def test_noise_reproduces_official_draw(self):
        a = co.analysis_noise(10); np.random.seed(co.ANALYSIS_SEED)
        np.testing.assert_array_equal(a, np.random.normal(0, 1e-7, size=10))

    def test_evaluate_verdicts(self):
        base = [1., .5, .2, .1]
        same = [record(base, base) for _ in range(40)]
        self.assertEqual(co.evaluate(same, 'm')['verdict'], 'COERENTE')
        off = [record(base, [2., .5, .2, .1]) for _ in range(40)]
        e = co.evaluate(off, 'm')
        self.assertEqual(e['verdict'], 'NON_COERENTE'); self.assertFalse(e['checks']['feature_burst_interval_mean'])
        self.assertEqual(co.evaluate(same[:5], 'm')['verdict'], 'INCONCLUSIVO_poche_simulazioni_misurabili')
        bad = copy.deepcopy(same); bad[0]['self_control_max_abs_diff'] = 1e-3
        self.assertEqual(co.evaluate(bad, 'm')['verdict'], 'NON_VALIDO_controllo_interno_fallito')
        counts = [record(base, base, n_cand=6) for _ in range(40)]
        self.assertFalse(co.evaluate(counts, 'm')['checks']['counts'])

    def test_missing_is_not_zero(self):
        self.assertIsNone(co.abs_log10(None, 1.)); self.assertIsNone(co.abs_log10(0., 1.))

    def test_frozen_detector(self):
        h = hashlib.sha256((HERE / 'detector_v4.py').read_bytes()).hexdigest()
        self.assertEqual(h, '119d928f0aaf9b67e4d7f8286368690fa9286ec0bbf06aca99254c06b486f5c9')
        h = hashlib.sha256((HERE / 'detector_v41.py').read_bytes()).hexdigest()
        self.assertEqual(h, '48b5c79be4929e843d978d2efaf4fe70415a1aeafbe630aace0a51dea60c2820')


@unittest.skipUnless(HAS_RUNTIME, 'Richiede scipy/brian2 HPC')
class OfficialTests(unittest.TestCase):
    def setUp(self):
        import ast
        import pandas as pd
        import brian2 as b2
        from run import official
        self.ss = official()
        self.opts = {'params_analysis': dict(dt_poprate=.001 * b2.second, smooth_std=.005,
                     pop_sampler={'exc': None}, do_spikes=False, do_psd=False, do_bursts=True, do_pca=False,
                     min_burst_height=10, min_burst_height_ratio=.8, min_burst_distance=.5,
                     burst_win=[-1, 3], use_burst_prominence=True, burst_wlen=20,
                     burst_rel_height=.95, burst_max_window=[20, None])}
        tree = ast.parse((HERE / 'analysis_utils_official.py').read_text())
        sel = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in ('compute_burst_features', 'compute_summary_features')]
        self.env = dict(np=np, pd=pd, second=b2.second, spikes_summary=self.ss)
        exec(compile(ast.Module(body=sel, type_ignores=[]), 'official_ast', 'exec'), self.env)
        train = np.concatenate([p + np.arange(0, .15, .005) for p in range(25, 90, 10)])
        self.spikes = {'exc_spikes': {i: train + i * .0001 for i in range(12)}, 't_end': 100.}

    def test_rate_and_official_features_equal_original(self):
        from run import source_rates, frame
        np.random.seed(co.ANALYSIS_SEED)
        actual = self.env['compute_summary_features'](self.spikes, copy.deepcopy(self.opts))
        t, rate, burst, kw = source_rates(self.spikes, self.opts, self.ss)
        np.testing.assert_array_equal(rate, actual['pop_rates']['avgpop_rate'])
        f = frame(burst, self.ss)['features']
        for k, v in f.items(): self.assertAlmostEqual(v, actual['summary_bursts'].iloc[0][k])

    def test_imposed_official_peaks_reproduce_exactly(self):
        from run import source_rates, frame, max_diff
        t, rate, burst, kw = source_rates(self.spikes, self.opts, self.ss)
        idx = np.round(burst['burst_times'] * 1000).astype(int)
        mine = co.burst_from_indices(rate, 1000., idx, kw, self.ss, co.analysis_noise(len(rate)))
        self.assertEqual(max_diff(frame(burst, self.ss)['features'], frame(mine, self.ss)['features']), 0.)


@unittest.skipUnless(HAS_RUNTIME, 'Richiede scipy/brian2 HPC')
class SyntheticV41(OfficialTests):
    """Diagnostico non bloccante: v4.1 su burst sintetici puliti."""
    test_rate_and_official_features_equal_original = None
    test_imposed_official_peaks_reproduce_exactly = None

    def test_v41_anchored_on_clean_bursts(self):
        import detector_v41
        from run import source_rates, frame
        t, rate, burst, kw = source_rates(self.spikes, self.opts, self.ss)
        det = detector_v41.detect(list(self.spikes['exc_spikes'].values()), 100.)
        k, _ = co.anchor_indices(det['events'], rate, 1000.)
        mine = frame(co.burst_from_indices(rate, 1000., k, kw, self.ss, co.analysis_noise(len(rate))), self.ss)
        off = frame(burst, self.ss)
        self.assertEqual(mine['n_peaks'], off['n_peaks'])
        for key in FEATURES: self.assertAlmostEqual(mine['features'][key], off['features'][key], places=6)


if __name__ == '__main__':
    unittest.main()
