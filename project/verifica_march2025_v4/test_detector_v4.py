"""Test SINTETICI di v4: comportamento previsto dal progetto, non accuratezza su dati reali."""
import unittest
import numpy as np
import detector_v2 as d2
import detector_v4 as d4

DUR = 300.


def poisson_train(rng, rate, duration=DUR):
    return np.sort(rng.uniform(0, duration, rng.poisson(rate * duration)))


def inject(train, times, duration=DUR):
    t = np.asarray(times, float)
    t = t[(t >= 0) & (t < duration)]
    return np.sort(np.r_[train, t])


def run(trains, config=None):
    return d4.detect_counts(d2.bin_counts(trains, DUR, .1), DUR, config)


def hits(events, peaks, tol=.3):
    return sum(any(e['start_s'] - tol <= p <= e['end_s'] + tol for e in events) for p in peaks)


def humps(rng, trains, peaks, channels, sd=.3, spikes=2):
    for p in peaks:
        for ch in rng.choice(len(trains), channels, replace=False):
            trains[ch] = inject(trains[ch], rng.normal(p, sd, spikes))
    return trains


class V4Tests(unittest.TestCase):
    def test_gauss_preserves_constant_and_mass(self):
        x = np.full(200, 3.)
        np.testing.assert_allclose(d4.gauss(x, .3, .1), x)
        y = np.zeros(200)
        y[100] = 1.
        self.assertAlmostEqual(float(d4.gauss(y, .3, .1).sum()), 1., places=6)

    def test_empty(self):
        r = run([np.array([])] * 30)
        self.assertEqual(r['events'], [])

    def test_gradual_bursts_detected(self):
        """Gobbe graduali chiare: 30 canali su 50, 4 spike ciascuno sparsi su ~0.5 s
        (prominenza mediana ~3 rumori). Gobbe con prominenza < ~1.5 rumori restano sotto la
        soglia calibrata: e' il limite di sensibilita' dichiarato, non verificato qui."""
        rng = np.random.default_rng(1)
        trains = [poisson_train(rng, 2.) for _ in range(50)]
        peaks = np.arange(10., DUR - 10, 2.5)
        trains = humps(rng, trains, peaks, 30, sd=.25, spikes=4)
        r = run(trains)
        self.assertGreaterEqual(hits(r['events'], peaks), .9 * len(peaks))
        self.assertLessEqual(len(r['events']), len(peaks) + 3)

    def test_independent_population_few_events(self):
        rng = np.random.default_rng(2)
        trains = [poisson_train(rng, r) for r in rng.uniform(.5, 15, 60)]
        r = run(trains)
        self.assertLessEqual(len(r['events']), 3)
        self.assertLessEqual(r['summary']['check_false_rate_per_min'], .3)

    def test_humps_over_high_tonic_background(self):
        rng = np.random.default_rng(3)
        trains = [poisson_train(rng, 20.) for _ in range(20)] + [poisson_train(rng, .3) for _ in range(40)]
        peaks = np.arange(10., DUR - 10, 3.)
        for p in peaks:
            for ch in 20 + rng.choice(40, 18, replace=False):
                trains[ch] = inject(trains[ch], rng.normal(p, .25, 3))
        r = run(trains)
        self.assertGreaterEqual(hits(r['events'], peaks), .9 * len(peaks))

    def test_min_separation(self):
        rng = np.random.default_rng(4)
        trains = [poisson_train(rng, .5) for _ in range(50)]
        trains = humps(rng, trains, [100., 100.3], 30, sd=.1, spikes=1)
        r = run(trains)
        near = [e for e in r['events'] if 99. <= e['peak_s'] <= 101.5]
        self.assertEqual(len(near), 1)

    def test_interval_contains_peak_and_flags(self):
        rng = np.random.default_rng(5)
        trains = [poisson_train(rng, 1.) for _ in range(50)]
        trains = humps(rng, trains, [60., 150., 240.], 30)
        r = run(trains)
        self.assertGreaterEqual(len(r['events']), 3)
        for e in r['events']:
            self.assertLessEqual(e['start_s'], e['peak_s'])
            self.assertLessEqual(e['peak_s'], e['end_s'])
            self.assertFalse(e['left_censored'] or e['right_censored'])
            self.assertGreater(e['P'], r['summary']['P_threshold'])

    def test_deterministic(self):
        rng = np.random.default_rng(6)
        trains = humps(rng, [poisson_train(rng, 2.) for _ in range(30)], [50., 120.], 15)
        a, b = run(trains), run(trains)
        self.assertEqual(a['events'], b['events'])
        self.assertEqual(a['summary'], b['summary'])

    def test_surrogates_preserve_channel_activity(self):
        rng = np.random.default_rng(7)
        fired = rng.random((10, 3000)) < .1
        null = d4.surrogate_occupancy(fired, d4.CONFIG, 1, 4)
        self.assertEqual(int(null.sum()), 4 * int(fired.sum()))

    def test_p_threshold(self):
        self.assertEqual(d4.p_threshold([5, 4, 3, 2, 1], 10, .1), 4.)
        self.assertEqual(d4.p_threshold([1], 10, .5), 0.)

    def test_shape_option(self):
        rng = np.random.default_rng(8)
        trains = humps(rng, [poisson_train(rng, 2.) for _ in range(40)], np.arange(20., 280., 20.), 18)
        r = run(trains, dict(d4.CONFIG, shape_min_corr=.5))
        self.assertTrue(all(e['shape_corr'] is not None and e['shape_corr'] >= .5 for e in r['events']))


if __name__ == '__main__':
    unittest.main()
