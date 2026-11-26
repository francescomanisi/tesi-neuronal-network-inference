"""Test numerici delle feature nuove (forma, bande, riverberazioni).

Nessun AutoMIND, nessun simulatore: le tracce sono sintetiche e la risposta e'
nota a priori (identificabilita' del profilo, riverberazioni lente contro
sottopicchi rapidi, dati mancanti mai zeri).
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import legacy_core
import quality_core
import round_protocol as rp
import shape_features as sf

DT = 0.001
T = np.round(np.arange(0, 200.1, DT), 6)
PEAKS = np.arange(20.0, 190.0, 25.0)


def rate_trace(tau, peaks=PEAKS, amplitude=40.0, baseline=0.5):
    """Rate sintetico: picchi istantanei con decadimento esponenziale di costante tau."""
    env = np.full(len(T), baseline)
    for peak in peaks:
        rel = T - peak
        select = rel >= 0
        env[select] += amplitude * np.exp(-rel[select] / tau)
    return env


def shape_of(rate, peaks=PEAKS):
    heights = np.full(len(peaks), 40.0 + 0.5)
    record = sf.compute_new_features(T, rate, np.asarray(peaks, dtype=float), heights,
                                     "sintetico")
    return record


class TestShapeIdentifiability(unittest.TestCase):
    def test_exponential_decay_is_recovered(self):
        fast = shape_of(rate_trace(0.2))
        slow = shape_of(rate_trace(1.0))
        for record in (fast, slow):
            self.assertEqual(record["state"], "evaluated", record["reasons"])
        expected_fast = 0.2 * np.log(9.0)
        expected_slow = 1.0 * np.log(9.0)
        self.assertAlmostEqual(fast["shape"]["decay_90_10_s"], expected_fast, delta=0.01)
        self.assertAlmostEqual(slow["shape"]["decay_90_10_s"], expected_slow, delta=0.02)
        self.assertGreater(slow["shape"]["decay_90_10_s"], fast["shape"]["decay_90_10_s"])
        self.assertGreater(slow["shape"]["width_50_s"], fast["shape"]["width_50_s"])
        self.assertGreater(slow["shape"]["late_area_fraction"],
                           fast["shape"]["late_area_fraction"])
        self.assertGreater(slow["shape"]["tail_level_2p5_3"],
                           fast["shape"]["tail_level_2p5_3"])
        self.assertLess(fast["shape"]["tail_level_2p5_3"], 0.01)
        # Il fronte di salita e' un gradino di un campione: 10-90 resta sub-ms.
        self.assertLess(fast["shape"]["rise_10_90_s"], 0.005)
        self.assertEqual(fast["profile_samples"], len(legacy_core.GRID))

    def test_profile_grid_matches_the_saved_contract(self):
        """La griglia dei profili deve restare -1..+3 s (4001 campioni)."""
        record = shape_of(rate_trace(0.3))
        self.assertTrue(record["profile_available"])
        grid = sf.trace_utils.profile_grid()
        self.assertEqual(len(grid), 4001)
        self.assertAlmostEqual(float(grid[0]), -1.0)
        self.assertAlmostEqual(float(grid[-1]), 3.0)

    def test_missing_data_is_null_with_a_reason_not_zero(self):
        record = sf.compute_new_features(T, np.zeros(len(T)), PEAKS,
                                         np.full(len(PEAKS), 0.5), "zero")
        self.assertEqual(record["state"], "partial")
        self.assertTrue(record["reasons"])
        for key in rp.SHAPE_KEYS:
            self.assertIsNone(record["shape"][key], key)
        for key in rp.BAND_KEYS:
            self.assertIsNone(record["bands"][key], key)
        self.assertIsNone(record["reverb"]["count"])
        flat = sf.flatten_new_features(record)
        self.assertIsNone(flat["reverb_max_height"])
        self.assertNotEqual(flat["reverb_max_height"], 0.0)

    def test_missing_trace_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(sf.ShapeFeatureError):
                sf.features_from_folder(Path(tmp), "vuoto")

    def test_no_qc_median_profile_means_null_reverb_with_a_reason(self):
        """Nessun ripiego su una singola epoca: la metrica resta definita."""
        dense = np.arange(20.0, 180.0, 1.0)  # picchi nella stessa epoca: 0 accettate
        record = sf.compute_new_features(T, rate_trace(0.3, peaks=dense),
                                         dense, np.full(len(dense), 40.5), "denso")
        self.assertEqual(record["qc_accepted_epochs"], 0)
        self.assertTrue(record["reasons"], record)
        self.assertIsNone(record["reverb"]["count"])
        self.assertFalse(record["profile_available"])
        self.assertIsNone(record["profile_source"])
        self.assertTrue(any("profilo mediano QC" in reason
                            for reason in record["reasons"]), record["reasons"])
        # le bande non dipendono dal profilo QC: restano calcolabili
        self.assertIsNotNone(record["bands"]["relpow_2_4Hz"])
        flat = sf.flatten_new_features(record)
        self.assertIsNone(flat["reverb_count"])

    def test_stored_profile_is_only_a_consistency_check(self):
        clean = shape_of(rate_trace(0.3))
        grid = sf.trace_utils.profile_grid()
        wrong = {"normalized_median": np.zeros(len(grid))}
        with_hint = sf.compute_new_features(
            T, rate_trace(0.3), PEAKS, np.full(len(PEAKS), 40.5), "hint",
            stored_profiles=wrong)
        self.assertEqual(with_hint["stored_profile_mismatch"]["state"], "values_differ")
        self.assertGreater(with_hint["stored_profile_mismatch"]["max_abs_diff"], 0.1)
        # il valore usato e' quello ricalcolato, non quello salvato
        self.assertEqual(with_hint["reverb"]["count"], clean["reverb"]["count"])
        self.assertEqual(with_hint["profile_source"],
                         "computed_quality_core.normalized_median")
        short = {"normalized_median": np.zeros(10)}
        mismatch = sf.compute_new_features(
            T, rate_trace(0.3), PEAKS, np.full(len(PEAKS), 40.5), "hint2",
            stored_profiles=short)
        self.assertEqual(mismatch["stored_profile_mismatch"]["state"], "shape_mismatch")


class TestReverberations(unittest.TestCase):
    def setUp(self):
        self.grid = np.asarray(legacy_core.GRID, dtype=float)

    def _profile(self, bumps):
        profile = np.full(len(self.grid), -0.02)
        select = self.grid >= 0
        profile[select] = np.exp(-self.grid[select] / 0.12)
        for center, height, width in bumps:
            profile += height * np.exp(-0.5 * ((self.grid - center) / width) ** 2)
        return profile

    def test_slow_bumps_are_counted_with_positions_and_spacings(self):
        profile = self._profile([(1.0, 0.45, 0.20), (1.75, 0.40, 0.20)])
        found = sf.find_reverberations(self.grid, profile)
        self.assertGreaterEqual(found["count"], 2)
        self.assertTrue(all(0.6 <= value <= 2.5 for value in found["positions_s"]))
        self.assertTrue(all(value > 0.3 for value in found["heights"]))
        if found["count"] >= 2:
            self.assertGreaterEqual(min(found["spacings_s"]),
                                    rp.REVERB["min_separation_s"] - 1e-9)

    def test_fast_subpeaks_are_not_reverberations(self):
        ripples = np.full(len(self.grid), -0.02)
        select = self.grid >= 0
        rel = self.grid[select]
        ripples[select] = np.exp(-rel / 0.06) * (1.0 + 0.3 * np.cos(2 * np.pi * 8 * rel))
        found = sf.find_reverberations(self.grid, ripples)
        self.assertEqual(found["count"], 0)

    def test_minimum_separation_filters_close_peaks(self):
        profile = self._profile([(1.0, 0.5, 0.03), (1.10, 0.45, 0.03)])
        found = sf.find_reverberations(self.grid, profile)
        self.assertLessEqual(found["count"], 1)


class TestSpectralBands(unittest.TestCase):
    def test_three_hertz_sine_lands_in_the_two_to_four_band(self):
        rate = 2.0 + np.sin(2 * np.pi * 3.0 * T)
        bands, denominator, error = sf.spectral_features(T, rate)
        self.assertIsNone(error)
        self.assertGreater(denominator, 0)
        self.assertGreater(bands["relpow_2_4Hz"], 0.9)
        self.assertLess(bands["relpow_0.5_1Hz"], 0.05)
        self.assertAlmostEqual(sum(bands.values()), 1.0, delta=1e-9)

    def test_dc_offset_is_removed_by_detrend_and_excluded_from_the_denominator(self):
        sine = np.sin(2 * np.pi * 3.0 * T)
        plain, plain_total, _ = sf.spectral_features(T, sine)
        offset, offset_total, _ = sf.spectral_features(T, sine + 1000.0)
        for key in rp.BAND_KEYS:
            self.assertAlmostEqual(plain[key], offset[key], places=6, msg=key)
        self.assertAlmostEqual(plain_total, offset_total, places=4)
        freqs, _psd = sf.welch_psd(sine)
        self.assertGreaterEqual(float(freqs[1]), 0.0)  # DC incluso nell'asse, escluso dalla banda

    def test_zero_rate_has_no_positive_denominator(self):
        bands, denominator, error = sf.spectral_features(T, np.zeros(len(T)))
        self.assertIsNone(denominator)
        self.assertIsNotNone(error)
        self.assertIn("denominatore", error)
        self.assertTrue(all(value is None for value in bands.values()))

    def test_welch_uses_the_frozen_settings(self):
        spec = rp.SPECTRAL
        freqs, psd = sf.welch_psd(np.random.default_rng(0).normal(size=len(T)))
        self.assertEqual(len(freqs), len(psd))
        self.assertAlmostEqual(float(freqs[1]), 1.0 / spec["segment_s"], places=6)
        self.assertTrue(np.isfinite(psd).all())

    def test_sampling_step_must_match_the_declared_rate(self):
        rate = np.sin(2 * np.pi * 3.0 * T)
        # passo 2 ms invece di 1 ms: la banda NON viene calcolata a occhi chiusi
        t_bad = np.round(np.arange(0, 200.1, 0.002), 6)
        bands, denominator, error = sf.spectral_features(t_bad, rate[:len(t_bad)])
        self.assertIsNone(denominator)
        self.assertIn("passo di campionamento", error)
        self.assertTrue(all(value is None for value in bands.values()))
        # tempi assenti o non uniformi: stesso rifiuto esplicito
        self.assertIn("tempi", sf.spectral_features(None, rate)[2])
        t_gap = T.copy()
        t_gap[1000:] += 0.01
        self.assertIn("passo di campionamento",
                      sf.spectral_features(t_gap, rate)[2])
        # lunghezze incoerenti
        self.assertIn("lunghezze", sf.spectral_features(T[:-10], rate)[2])
        # la traccia valida continua a passare
        good, total, problem = sf.spectral_features(T, rate)
        self.assertIsNone(problem)
        self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
