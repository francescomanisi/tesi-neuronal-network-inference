import hashlib
import unittest
from pathlib import Path

import numpy as np

import detector_v41, detector_v42, sintetici

HERE = Path(__file__).parent


class V42Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = sintetici.cases()

    def test_v41_frozen(self):
        self.assertEqual(hashlib.sha256((HERE / 'detector_v41.py').read_bytes()).hexdigest(),
                         '48b5c79be4929e843d978d2efaf4fe70415a1aeafbe630aace0a51dea60c2820')

    def test_long_bursts_recovered(self):
        trains, expected = self.cases['burst_lunghi_5s']
        self.assertLessEqual(len(detector_v41.detect(trains, sintetici.T)['events']), 1)
        self.assertEqual(len(detector_v42.detect(trains, sintetici.T)['events']), expected)

    def test_short_bursts_identical_to_v41(self):
        trains, _ = self.cases['burst_brevi']
        a = detector_v41.detect(trains, sintetici.T)['events']; b = detector_v42.detect(trains, sintetici.T)['events']
        self.assertEqual([e['peak_s'] for e in a], [e['peak_s'] for e in b])

    def test_noise_only_no_events(self):
        trains, _ = self.cases['solo_rumore']
        self.assertEqual(len(detector_v42.detect(trains, sintetici.T)['events']), 0)

    def test_weak_slow_wave_not_added(self):
        """Lenta fluttuazione di pochi canali (come Baclofen UTSA) non e un burst lungo."""
        rng = np.random.default_rng(9)
        trains = sintetici.channels(rng, 1., [(t, 6., 2.) for t in (40, 120)], p_join=.08)
        r = detector_v42.detect(trains, sintetici.T)
        self.assertEqual(r['summary']['long_added'], 0)


if __name__ == '__main__':
    unittest.main()
