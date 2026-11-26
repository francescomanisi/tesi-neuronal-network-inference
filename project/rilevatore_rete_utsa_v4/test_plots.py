"""Resa reale dei pannelli su dati sintetici. Saltato se Matplotlib manca
(ambiente locale); sull'HPC viene eseguito prima dell'analisi, non fatale."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import candidate_v1
import detector_v2
import detector_v4
import plots

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


@unittest.skipUnless(HAVE_MPL, 'Matplotlib assente: resa verificata solo sull HPC')
class PlotTests(unittest.TestCase):
    def test_all_panels_render(self):
        rng = np.random.default_rng(0)
        dur = 120.
        trains = [np.sort(np.r_[rng.uniform(0, dur, 100), np.arange(10.02, dur, 5.)]) for _ in range(12)]
        v4 = detector_v4.detect_counts(detector_v2.bin_counts(trains, dur, .1), dur)
        v1 = candidate_v1.segment(trains, dur)
        ev = [dict(start_s=e['start_s'], end_s=e['end_s'], peak_s=e['peak_s']) for e in v4['events']]
        by_method = {'v4': ev, 'v4_union_v2': ev, 'v3': [], 'v2': [], 'v1': v1['events']}
        t = np.arange(0, dur, .01)
        rate = np.sin(t) - .1
        controls = [dict(method='global_official', peak_s='10.02'), dict(method='local_r05', peak_s='15.02')]
        window = dict(window_id='T', start_s=5., end_s=25., events=[{'peak_s': 10.}, {'peak_s': None}],
                      uncertain_regions=[[20., 21.]])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            plots.dev_panel(p / 'dev', t, rate, trains, v4, by_method, controls, window, 'test')
            plots.blind_panel(p / 'blind', t, rate, trains, v1['t'], v1['occupancy'], 5., 25., 'U00')
            plots.recording_summary(p / 'summary', v4, by_method, controls, dur, 'test')
            for stem in ['dev', 'blind', 'summary']:
                self.assertGreater((p / (stem + '.png')).stat().st_size, 5000)
                self.assertGreater((p / (stem + '.svg')).stat().st_size, 5000)


if __name__ == '__main__':
    unittest.main()
