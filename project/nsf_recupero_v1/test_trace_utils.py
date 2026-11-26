"""Primitive di traccia: troncamento, scelta del picco per rango, finestre."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trace_utils as tu


class TestTruncate(unittest.TestCase):
    def test_spikes_after_the_limit_are_dropped_and_t_end_is_set(self):
        spikes = {"exc_spikes": {0: np.array([1.0, 100.0, 250.0]),
                                 1: np.array([199.0, 200.5])}, "t_end": 250.0}
        clipped = tu.truncate_spikes(spikes, 200.1)
        self.assertEqual(clipped["t_end"], 200.1)
        np.testing.assert_allclose(clipped["exc_spikes"][0], [1.0, 100.0])
        np.testing.assert_allclose(clipped["exc_spikes"][1], [199.0])

    def test_malformed_input_is_rejected(self):
        with self.assertRaises(tu.TraceError):
            tu.truncate_spikes([1, 2, 3], 200.1)
        with self.assertRaises(tu.TraceError):
            tu.truncate_spikes({"exc_spikes": None}, 200.1)


class TestBurstSelection(unittest.TestCase):
    def test_median_and_max_rank(self):
        peaks = np.array([10.0, 20.0, 30.0])
        heights = np.array([5.0, 9.0, 7.0])
        # Altezza mediana = 7.0 (picco a 30 s); altezza massima = 9.0 (picco a 20 s).
        self.assertEqual(tu.rank_peak(peaks, heights, "median"), 30.0)
        self.assertEqual(tu.rank_peak(peaks, heights, "max"), 20.0)
        self.assertIsNone(tu.rank_peak([], [], "median"))

    def test_rank_ignores_non_finite_entries(self):
        peaks = np.array([1.0, np.nan, 3.0])
        heights = np.array([1.0, 5.0, np.inf])
        self.assertEqual(tu.rank_peak(peaks, heights, "median"), 1.0)

    def test_window_requires_the_burst_to_be_fully_covered(self):
        t = np.arange(0.0, 10.0, 0.001)
        rate = np.ones_like(t)
        rel, window = tu.window_around(t, rate, 5.0)
        self.assertEqual(len(rel), len(window))
        self.assertAlmostEqual(float(window[0]), 1.0)
        rel_none, window_none = tu.window_around(t, rate, 0.2)
        self.assertIsNone(rel_none)
        self.assertIsNone(window_none)


class TestProfileBand(unittest.TestCase):
    def test_complete_and_incomplete_bands(self):
        complete = {"normalized_q25": np.zeros(3), "normalized_median": np.ones(3),
                    "normalized_q75": np.full(3, 2.0)}
        band = tu.profile_band(complete)
        self.assertEqual(len(band), 3)
        self.assertIsNone(tu.profile_band({"normalized_median": np.ones(3)}))
        self.assertIsNone(tu.profile_band({}))


class TestTraceValidation(unittest.TestCase):
    def test_regular_grid_is_required(self):
        t = np.arange(0.0, 200.1, 0.001)
        rate = np.zeros_like(t)
        tu.validate_trace(t, rate)
        with self.assertRaises(tu.TraceError):
            tu.validate_trace(t[:1000], rate[:1000])
        with self.assertRaises(tu.TraceError):
            tu.validate_trace(t, np.full_like(t, -1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
