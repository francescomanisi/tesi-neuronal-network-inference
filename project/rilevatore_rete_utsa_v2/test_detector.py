"""Test SINTETICI del rilevatore v2: verificano il comportamento previsto dal
progetto, non la correttezza biologica ne' l'accuratezza sui dati reali."""
import unittest
import numpy as np
import detector_v2 as d

DUR = 300.


def poisson_train(rng, rate, duration=DUR):
    n = rng.poisson(rate * duration)
    return np.sort(rng.uniform(0, duration, n))


def inject(train, times):
    return np.sort(np.r_[train, np.asarray(times, float)])


def hits(events, peaks, tol=.3):
    return sum(any(e['start_s'] - tol <= p <= e['end_s'] + tol for e in events) for p in peaks)


class DetectorTests(unittest.TestCase):
    def test_empty(self):
        r = d.detect([np.array([])] * 60, DUR)
        self.assertEqual(r['events'], [])
        self.assertEqual(r['summary']['active_channels'], 0)

    def test_single_channel_bursting_is_not_population(self):
        train = np.concatenate([np.arange(a, a + .3, .01) for a in np.arange(5, DUR - 5, 3.)])
        r = d.detect([train] + [np.array([])] * 59, DUR)
        self.assertEqual(r['events'], [])
        self.assertLessEqual(int(r['E'].max()), 1)

    def test_independent_tonic_population_has_few_events(self):
        rng = np.random.default_rng(1)
        trains = [poisson_train(rng, rate) for rate in rng.uniform(.5, 20, 60)]
        r = d.detect(trains, DUR)
        # tasso nominale 0.1/min; margine per variabilita' su 5 minuti
        self.assertLessEqual(len(r['events']), 3)

    def test_weak_bursts_over_high_tonic_background(self):
        """Caso W06: 20 canali tonici a 20 Hz, burst che reclutano 22 canali sparsi."""
        rng = np.random.default_rng(2)
        trains = [poisson_train(rng, 20.) for _ in range(20)]
        sparse = [poisson_train(rng, .3) for _ in range(40)]
        peaks = np.arange(10., DUR - 10, 1.5)
        for p in peaks:
            for ch in rng.choice(40, 22, replace=False):
                sparse[ch] = inject(sparse[ch], p + rng.uniform(-.12, .12, 3))
        r = d.detect(trains + sparse, DUR)
        found = hits(r['events'], peaks)
        self.assertGreaterEqual(found, .9 * len(peaks))
        self.assertLessEqual(len(r['events']), len(peaks) + 3)

    def test_single_bin_moderate_coincidence_rejected_strong_brief_accepted(self):
        rng = np.random.default_rng(3)
        trains = [poisson_train(rng, 3.) for _ in range(60)]
        weak, strong = 150.05, 220.05
        for ch in rng.choice(60, 12, replace=False):
            trains[ch] = inject(trains[ch], [weak])
        for ch in rng.choice(60, 40, replace=False):
            trains[ch] = inject(trains[ch], strong + rng.uniform(-.04, .04, 4))
        r = d.detect(trains, DUR)
        self.assertEqual(hits(r['events'], [weak], tol=.1), 0)
        self.assertEqual(hits(r['events'], [strong], tol=.1), 1)
        brief = [e for e in r['events'] if e['start_s'] - .1 <= strong <= e['end_s'] + .1]
        # evento iniettato di 80 ms: accettato senza durata minima; la segmentazione
        # puo' unire bin di fondo adiacenti sopra la soglia di prosecuzione
        self.assertLessEqual(brief[0]['duration_bins'], 5)

    def test_separated_bursts_not_merged_and_doublet_reported(self):
        rng = np.random.default_rng(4)
        trains = [poisson_train(rng, .5) for _ in range(60)]
        for ch in range(30):
            trains[ch] = inject(trains[ch], np.r_[100 + rng.uniform(0, .2, 4), 100.9 + rng.uniform(0, .2, 4)])
        r = d.detect(trains, DUR)
        pair = [e for e in r['events'] if 99.5 <= e['peak_s'] <= 101.5]
        self.assertEqual(len(pair), 2)
        self.assertIn('dip_ratio_from_previous', pair[1])

    def test_short_gap_merged(self):
        rng = np.random.default_rng(5)
        trains = [poisson_train(rng, .5) for _ in range(60)]
        for ch in range(30):
            trains[ch] = inject(trains[ch], np.r_[100.02 + rng.uniform(0, .15, 3), 100.42 + rng.uniform(0, .15, 3)])
        r = d.detect(trains, DUR)
        self.assertEqual(len([e for e in r['events'] if 99.5 <= e['peak_s'] <= 101]), 1)

    def test_boundary_flags(self):
        rng = np.random.default_rng(6)
        trains = [inject(poisson_train(rng, .5), [.01, .05, DUR - .05, DUR - .02]) for _ in range(40)]
        trains += [poisson_train(rng, .5) for _ in range(20)]
        r = d.detect(trains, DUR)
        self.assertTrue(r['events'][0]['left_censored'])
        self.assertTrue(r['events'][-1]['right_censored'])

    def test_deterministic(self):
        rng = np.random.default_rng(7)
        trains = [poisson_train(rng, 2.) for _ in range(30)]
        a, b = d.detect(trains, DUR), d.detect(trains, DUR)
        self.assertEqual(a['events'], b['events'])
        self.assertEqual(a['summary'], b['summary'])

    def test_surrogate_preserves_each_channel(self):
        rng = np.random.default_rng(8)
        engaged = rng.random((10, 3000)) < .1
        null, shifts = d.surrogate_engagement(engaged, d.CONFIG, 1, 3)
        self.assertEqual(int(null.sum()), 3 * int(engaged.sum()))
        steps = np.abs(shifts)
        self.assertTrue(((steps >= 20) & (steps <= 300)).all())
        # una sola surrogata e un solo canale: E coincide con il canale spostato
        one, sh = d.surrogate_engagement(engaged[:1], d.CONFIG, 2, 1)
        np.testing.assert_array_equal(one[0], np.roll(engaged[0], sh[0, 0]))

    def test_critical_counts(self):
        mu = np.array([.01, .05, .2, 1., 2.])
        np.testing.assert_array_equal(d.critical_counts(mu, .05), [1, 1, 2, 4, 6])

    def test_baseline_ignores_coordinated_bursts(self):
        rng = np.random.default_rng(9)
        trains = [poisson_train(rng, .2) for _ in range(60)]
        for p in np.arange(5, DUR - 5, 1.5):
            for ch in range(40):
                trains[ch] = inject(trains[ch], p + rng.uniform(0, .2, 3))
        counts = d.bin_counts(trains, DUR, .1)
        mu, rate = d.channel_baseline(counts, .1, d.CONFIG)
        self.assertLess(float(np.median(rate[:40])), 1.)

    def test_invalid_time(self):
        for t in [-1, DUR, float('nan')]:
            with self.assertRaises(ValueError):
                d.detect([[t]], DUR)

    def test_area_threshold(self):
        self.assertEqual(d.area_threshold([5, 4, 3, 2, 1], 10, .1), 4.)
        self.assertEqual(d.area_threshold([1], 10, .5), 0.)


if __name__ == '__main__':
    unittest.main()
