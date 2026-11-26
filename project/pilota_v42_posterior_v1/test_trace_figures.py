#!/usr/bin/env python3
"""Test di tracce e figure: selezione per rango, zoom, ripiego dichiarato senza matplotlib."""
import importlib.util
import unittest

import numpy as np

import trace_utils


def _has(module):
    return importlib.util.find_spec(module) is not None


HAS_MATPLOTLIB = _has("matplotlib")


class TraceTest(unittest.TestCase):
    def test_rank_peak_uses_the_median_height_never_the_target(self):
        peaks = np.asarray([10.0, 20.0, 30.0])
        heights = np.asarray([1.0, 5.0, 2.0])
        # altezza mediana = 2.0 -> picco 30 s; nessun confronto con un bersaglio
        self.assertEqual(trace_utils.rank_peak(peaks, heights), 30.0)
        self.assertEqual(trace_utils.rank_peak(peaks, heights, rank="max"), 20.0)
        self.assertIsNone(trace_utils.rank_peak(np.zeros(0), np.zeros(0)))

    def test_rank_peak_rejects_unknown_rank(self):
        with self.assertRaises(trace_utils.TraceError):
            trace_utils.rank_peak(np.asarray([1.0]), np.asarray([1.0]), rank="best")

    def test_window_around_interpolates_on_the_common_grid(self):
        t = np.arange(0.0, 10.0, 0.001)
        rate = np.sin(t)
        relative, values = trace_utils.window_around(t, rate, 5.0)
        self.assertEqual(len(relative), len(values))
        self.assertAlmostEqual(float(relative[0]), -1.0, places=6)
        self.assertAlmostEqual(float(relative[-1]), 1.0, places=6)

    def test_window_outside_the_trace_returns_nothing(self):
        t = np.arange(0.0, 10.0, 0.001)
        self.assertEqual(trace_utils.window_around(t, np.sin(t), 0.2), (None, None))

    def test_downsample_only_shortens_long_traces(self):
        t = np.arange(10000, dtype=float)
        short_t, _ = trace_utils.downsample_for_plot(t, t, max_points=100)
        self.assertLessEqual(len(short_t), 100)
        small_t, small_y = trace_utils.downsample_for_plot(t[:10], t[:10], max_points=100)
        self.assertEqual(len(small_t), 10)
        self.assertEqual(len(small_y), 10)


class FigureFallbackTest(unittest.TestCase):
    def test_generate_all_declares_the_skip_without_matplotlib(self):
        import plot_figures
        import testsupport

        if HAS_MATPLOTLIB:
            self.skipTest("matplotlib presente: il ripiego dichiarato non si applica")
        root = testsupport.temporary_directory()
        try:
            result = plot_figures.generate_all(root / "ppc", [], [], root / "real")
            self.assertEqual(result["rendered"], 0)
            self.assertIsNone(result["backend"])
            self.assertIn("matplotlib", result["reason"])
        finally:
            testsupport.cleanup(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
