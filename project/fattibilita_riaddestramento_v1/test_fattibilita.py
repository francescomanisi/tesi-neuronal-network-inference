import copy
import hashlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

import procedura as pr
from core import FEATURES

HERE = Path(__file__).parent
HAS_SCIPY = bool(importlib.util.find_spec('scipy'))
HAS_RUNTIME = HAS_SCIPY and bool(importlib.util.find_spec('brian2'))


def official_module():
    """Modulo ufficiale; numba/sklearn sostituiti solo se assenti (test locali)."""
    if 'numba' not in sys.modules and not importlib.util.find_spec('numba'):
        m = types.ModuleType('numba'); m.jit = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
        sys.modules['numba'] = m
    if 'sklearn' not in sys.modules and not importlib.util.find_spec('sklearn'):
        s = types.ModuleType('sklearn'); d = types.ModuleType('sklearn.decomposition'); d.PCA = object
        sys.modules['sklearn'] = s; sys.modules['sklearn.decomposition'] = d
    spec = importlib.util.spec_from_file_location('ss_test', HERE / 'spikes_summary_official.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


class PureTests(unittest.TestCase):
    def test_mea_view_groups_distinct_units(self):
        spikes = {'exc_spikes': {i: np.array([i + .5]) for i in range(150)},
                  'inh_spikes': {i: np.array([200 + i + .5]) for i in range(50)}, 't_end': 200.1}
        view, info = pr.mea_view(spikes, seed=7)
        self.assertEqual((info['k'], info['channels'], info['units']), (3, 60, 200))
        allspikes = np.concatenate(list(view['exc_spikes'].values()))
        self.assertEqual(len(allspikes), 180); self.assertEqual(len(np.unique(allspikes)), 180)
        again, _ = pr.mea_view(spikes, seed=7)
        for c in view['exc_spikes']: np.testing.assert_array_equal(view['exc_spikes'][c], again['exc_spikes'][c])

    def test_mea_view_few_units(self):
        spikes = {'exc_spikes': {i: np.array([1.]) for i in range(20)}, 't_end': 200.1}
        _, info = pr.mea_view(spikes, seed=1)
        self.assertEqual((info['k'], info['channels']), (1, 20))

    def test_choose_rows_random_deterministic(self):
        import run
        staged = dict(row_id=np.arange(1000) * 3, split=np.array(['train'] * 1000), theta=np.zeros((1000, 2)),
                      batch_seed=np.ones(1000), random_seed=np.arange(1000.), features=np.ones((1000, 6)))
        a = run.choose_rows(staged, 50); b = run.choose_rows(staged, 50)
        self.assertEqual([x['row_id'] for x in a], [x['row_id'] for x in b])
        self.assertEqual(len({x['row_id'] for x in a}), 50)

    def test_cost_estimate(self):
        import run
        chosen = [dict(task=str(i)) for i in range(10)]
        repro = [dict(state='analyzed', wall_seconds=180., exact=True, within_5pct=True) for _ in range(10)]
        recs = [dict(view='mea60', state='analyzed', analysis_seconds=20.,
                     v41_v2=dict(state='measured' if i < 5 else 'insufficient_complete_epochs'),
                     official=dict(state='measured')) for i in range(10)]
        s = run.summary_B(chosen, repro, recs, [], 8)
        self.assertAlmostEqual(s['usable_fraction'], .5)
        self.assertEqual(s['cost_estimate']['10000']['simulations'], 20000)
        self.assertAlmostEqual(s['cost_estimate']['10000']['cpu_hours'], 20000 * 200 / 3600)

    def test_frozen_detectors(self):
        self.assertEqual(hashlib.sha256((HERE / 'detector_v41.py').read_bytes()).hexdigest(),
                         '48b5c79be4929e843d978d2efaf4fe70415a1aeafbe630aace0a51dea60c2820')


@unittest.skipUnless(HAS_SCIPY, 'Richiede scipy')
class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.ss = official_module()
        self.kw = dict(min_burst_height=10, min_burst_height_ratio=.8, min_burst_distance=.5, burst_win=[-1, 3],
                       use_burst_prominence=True, burst_wlen=20, burst_rel_height=.95, burst_max_window=[0, None],
                       verbose=False)

    def official_and_anchor(self, rate, events):
        import coherence as co
        np.random.seed(co.ANALYSIS_SEED)
        off = self.ss.get_popburst_peaks(rate, fs=1000., **self.kw)
        noise = co.analysis_noise(len(rate))
        k, why = pr.anchor_indices_v2(events, rate, 1000., 20, noise)
        mine = co.burst_from_indices(rate, 1000., k, self.kw, self.ss, noise)
        return off, mine, k, why

    def test_flat_top_ties_reproduce_official_width(self):
        """Caso del job 145197: valori uguali al massimo -> il vecchio argmax dava larghezza ~0."""
        rate = np.zeros(40000)
        for c in (10000, 25000):
            rate[c - 1000:c + 1500] = 20.; rate[c + 200:c + 260] = 50.; rate[c + 400:c + 420] = 50.
        ev = [dict(start_s=9.0, end_s=11.5), dict(start_s=24.0, end_s=26.5)]
        off, mine, k, why = self.official_and_anchor(rate, ev)
        self.assertFalse(why)
        np.testing.assert_array_equal(off['burst_times'], mine['burst_times'])
        np.testing.assert_allclose(off['burst_widths'], mine['burst_widths'])
        self.assertGreater(min(mine['burst_widths']), 2.)

    def test_jagged_long_burst(self):
        t = np.arange(0, 60, .001); rate = np.zeros_like(t)
        for c in (15., 35.):
            m = (t > c) & (t < c + 2.7)
            rate[m] = 30 * np.exp(-(t[m] - c) / 1.5) * (1 + .4 * np.sin(2 * np.pi * 25 * t[m]))
        ev = [dict(start_s=15.0, end_s=16.2), dict(start_s=35.0, end_s=36.2)]
        off, mine, _, _ = self.official_and_anchor(rate, ev)
        np.testing.assert_array_equal(off['burst_times'], mine['burst_times'])
        np.testing.assert_allclose(off['burst_widths'], mine['burst_widths'])


@unittest.skipUnless(HAS_RUNTIME, 'Richiede scipy/brian2 HPC')
class OfficialTests(unittest.TestCase):
    def test_imposed_official_peaks_reproduce_exactly(self):
        import brian2 as b2
        import coherence as co
        from run import official, source_rates, frame, max_diff
        ss = official()
        opts = {'params_analysis': dict(dt_poprate=.001 * b2.second, smooth_std=.005, pop_sampler={'exc': None},
                min_burst_height=10, min_burst_height_ratio=.8, min_burst_distance=.5, burst_win=[-1, 3],
                use_burst_prominence=True, burst_wlen=20, burst_rel_height=.95, burst_max_window=[20, None])}
        train = np.concatenate([p + np.arange(0, .15, .005) for p in range(25, 90, 10)])
        spikes = {'exc_spikes': {i: train + i * .0001 for i in range(12)}, 't_end': 100.}
        t, rate, burst, kw = source_rates(spikes, opts, ss)
        idx = np.round(burst['burst_times'] * 1000).astype(int)
        mine = co.burst_from_indices(rate, 1000., idx, kw, ss, co.analysis_noise(len(rate)))
        self.assertEqual(max_diff(frame(burst, ss)['features'], frame(mine, ss)['features']), 0.)


if __name__ == '__main__':
    unittest.main()
