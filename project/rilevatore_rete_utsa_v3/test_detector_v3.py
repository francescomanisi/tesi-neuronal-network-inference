"""Test SINTETICI di v3: comportamento previsto dal progetto, non accuratezza su dati reali."""
import unittest
import numpy as np
import detector_v2 as d2
import detector_v3 as d3

DUR = 300.


def poisson_train(rng, rate, duration=DUR):
    return np.sort(rng.uniform(0, duration, rng.poisson(rate * duration)))


def inject(train, times):
    return np.sort(np.r_[train, np.asarray(times, float)])


def hits(events, peaks, tol=.3):
    return sum(any(e['start_s'] - tol <= p <= e['end_s'] + tol for e in events) for p in peaks)


def strip(events):
    return [(e['start_s'], e['end_s'], e['peak_s'], e['excess_area']) for e in events]


class V3Tests(unittest.TestCase):
    def test_one_bin_window_reproduces_v2(self):
        rng = np.random.default_rng(1)
        trains = [poisson_train(rng, r) for r in rng.uniform(.3, 10, 40)]
        for p in np.arange(20, DUR - 20, 7.):
            for ch in rng.choice(40, 15, replace=False):
                trains[ch] = inject(trains[ch], p + rng.uniform(0, .2, 2))
        a = d2.detect(trains, DUR)
        b = d3.detect(trains, DUR, dict(d3.CONFIG, recruit_window_s=.1, local_area_s=0.))
        self.assertEqual(strip(a['events']), strip(b['events']))
        self.assertEqual(a['summary']['area_threshold'], b['summary']['area_threshold'])

    def test_recruit_window(self):
        x = np.zeros((2, 10), bool)
        x[0, 4] = True
        x[1, 0] = True
        r = d3.recruit(x, 3)
        np.testing.assert_array_equal(r[0], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(r[1], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(d3.recruit(x, 1), x.astype(int))
        self.assertEqual(d3.window_bins(dict(bin_s=.1, recruit_window_s=.3)), 3)
        self.assertEqual(d3.window_bins(dict(bin_s=.1, recruit_window_s=.4)), 5)

    def test_regime_mask(self):
        m = d3.regime_mask([0, 50, 100, 200], [40, 90], 60, 2)
        np.testing.assert_array_equal(m, [False, True, True, False])

    def test_burst_regime_replace_and_union_monotone(self):
        """Burst deboli sfasati entro 300 ms dentro una registrazione con burst forti
        che aprono il regime: regime attivo, unione monotona rispetto a v2."""
        rng = np.random.default_rng(2)
        trains = [poisson_train(rng, .3) for _ in range(60)]
        strong = np.arange(10., DUR - 10, 20.)
        weak = strong + 10.
        for p in strong:
            for ch in range(40):
                trains[ch] = inject(trains[ch], p + rng.uniform(0, .15, 3))
        for p in weak:
            for k, ch in enumerate(rng.choice(60, 14, replace=False)):
                trains[ch] = inject(trains[ch], [p + .1 * (k % 3) + .02])
        counts = d2.bin_counts(trains, DUR, .1)
        hy = d3.detect_hybrid(counts, DUR)
        self.assertGreaterEqual(hits(hy['events'], strong), len(strong) - 1)
        self.assertEqual(hy['summary']['burst_regime_fraction'], 1.)
        # Limite noto della sostituzione (primaria): nel regime di burst puo' perdere eventi
        # che v2 aveva accettato. Qui viene solo misurato, non nascosto.
        self.assertIn('events_from_sensitive', hy['summary'])
        # Unione (secondaria): monotona, nessun evento v2 viene tolto.
        cfg = dict(d3.CONFIG, false_episode_rate_per_min=d3.SECONDARY['false_episode_rate_per_min'])
        un = d3.detect_hybrid(counts, DUR, config=cfg, hybrid=d3.SECONDARY['hybrid'])
        strict_peaks = {e['peak_s'] for e in un['strict']['events']}
        self.assertTrue(strict_peaks <= {e['peak_s'] for e in un['events']})
        self.assertGreaterEqual(hits(un['events'], weak), hits(un['strict']['events'], weak))

    def test_quiet_recording_stays_strict(self):
        rng = np.random.default_rng(3)
        trains = [poisson_train(rng, r) for r in rng.uniform(.2, 5, 60)]
        hy = d3.detect_hybrid(d2.bin_counts(trains, DUR, .1), DUR)
        self.assertEqual(hy['summary']['events_from_sensitive'], 0)
        self.assertLessEqual(hy['summary']['burst_regime_fraction'], .5)
        self.assertLessEqual(len(hy['events']), 3)

    def test_events_sorted_and_sources(self):
        rng = np.random.default_rng(4)
        trains = [poisson_train(rng, .5) for _ in range(50)]
        for p in np.arange(10., DUR - 10, 15.):
            for ch in range(30):
                trains[ch] = inject(trains[ch], p + rng.uniform(0, .2, 3))
        hy = d3.detect_hybrid(d2.bin_counts(trains, DUR, .1), DUR)
        peaks = [e['peak_s'] for e in hy['events']]
        self.assertEqual(peaks, sorted(peaks))
        self.assertTrue(all(e['source'] in ('v2', 'sensitive_300ms') for e in hy['events']))
        self.assertGreater(hy['summary']['events_from_sensitive'], 0)


if __name__ == '__main__':
    unittest.main()
