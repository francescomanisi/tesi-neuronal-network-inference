"""Audit del background: burst a basso fondo, oscillazioni persistenti, invalidita'."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import trace_audit


def oscillation(amplitude=50.0, offset=100.0, noise=0.5, frequency=2.0):
    t = np.arange(0.0, 200.1, 0.001)
    rate = offset + amplitude * np.sin(2.0 * np.pi * frequency * t)
    rng = np.random.default_rng(7)
    return t, np.maximum(rate + rng.normal(0.0, noise, size=t.shape), 0.0)


class TestBackground(unittest.TestCase):
    def test_sparse_bursts_have_low_duty_and_full_gap(self):
        bursts = [float(value) for value in np.arange(10.0, 191.0, 20.0)]
        t, rate = fx.make_trace(bursts, amplitude=600.0, noise=1.0,
                                rng=np.random.default_rng(3))
        metrics = trace_audit.background_metrics(t, rate, bursts, label="sparse")
        self.assertEqual(metrics["state"], "ok")
        self.assertEqual(metrics["gap_metrics_state"], "ok")
        self.assertLess(metrics["duty_fraction"], 0.3)
        self.assertGreater(metrics["gap_duration_s"], 100.0)
        self.assertGreater(metrics["gap_fraction_below_low_threshold"], 0.9)
        self.assertLess(metrics["gap_median_over_peak"], 0.1)

    def test_persistent_oscillation_is_not_low_background(self):
        bursts = [float(value) for value in np.arange(10.0, 191.0, 20.0)]
        t, rate = oscillation()
        metrics = trace_audit.background_metrics(t, rate, bursts, label="osc")
        self.assertEqual(metrics["state"], "ok")
        self.assertGreater(metrics["duty_fraction"], 0.5)
        self.assertLess(metrics["gap_fraction_below_low_threshold"], 0.4)
        self.assertGreater(metrics["gap_median_over_peak"], 0.5)

    def test_constant_trace_is_invalid_and_gap_is_null_not_zero(self):
        t = np.arange(0.0, 200.1, 0.001)
        rate = np.full(t.shape, 3.0)
        metrics = trace_audit.background_metrics(t, rate, [], label="flat")
        self.assertEqual(metrics["state"], "invalid_excursion")
        self.assertEqual(metrics["gap_metrics_state"], "invalid_excursion")
        self.assertIsNone(metrics["gap_median_over_peak"])
        self.assertIsNone(metrics["gap_fraction_below_low_threshold"])
        self.assertIn("non positiva", " ".join(metrics["reasons"]))

    def test_all_bursts_overlapping_leaves_no_gap(self):
        bursts = [float(value) for value in np.arange(6.0, 199.0, 2.0)]
        t, rate = fx.make_trace(bursts, amplitude=400.0, noise=0.5,
                                rng=np.random.default_rng(4))
        metrics = trace_audit.background_metrics(t, rate, bursts, label="dense")
        self.assertEqual(metrics["gap_metrics_state"], "insufficient_gap")
        self.assertLess(metrics["gap_duration_s"], 5.0)
        self.assertIsNone(metrics["gap_median_over_peak"])
        self.assertIsNotNone(metrics["gap_metrics_reason"])

    def test_no_peaks_gives_full_window_gap(self):
        t, rate = fx.make_trace([20.0, 60.0], amplitude=300.0, noise=0.5,
                                rng=np.random.default_rng(5))
        metrics = trace_audit.background_metrics(t, rate, [], label="nopeaks")
        self.assertEqual(metrics["state"], "ok")
        self.assertEqual(metrics["n_peaks_used_in_mask"], 0)
        self.assertAlmostEqual(metrics["gap_coverage"], 1.0, places=6)
        self.assertEqual(metrics["gap_metrics_state"], "ok")

    def test_invalid_traces_are_reported(self):
        t = np.arange(0.0, 200.1, 0.001)
        rate = np.full(t.shape, 1.0)
        bad_dt = trace_audit.background_metrics(t[::2], rate[:-1], [], label="dt")
        self.assertEqual(bad_dt["state"], "invalid_trace")
        negative = rate.copy()
        negative[10] = -1.0
        self.assertEqual(trace_audit.background_metrics(t, negative, [],
                                                        label="neg")["state"],
                         "invalid_trace")
        non_finite = rate.copy()
        non_finite[10] = np.nan
        self.assertEqual(trace_audit.background_metrics(t, non_finite, [],
                                                        label="nan")["state"],
                         "invalid_trace")

    def test_missing_and_corrupt_trace_files(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "task"
            folder.mkdir()
            missing = trace_audit.audit_task_trace(folder, label="t")
            self.assertEqual(missing["state"], "missing_or_corrupt_trace")
            (folder / "rate_trace.npz").write_bytes(b"garbage")
            corrupt = trace_audit.audit_task_trace(folder, label="t")
            self.assertEqual(corrupt["state"], "missing_or_corrupt_trace")

    def test_same_function_for_reference_and_candidate(self):
        bursts = [20.0, 60.0, 100.0, 140.0, 180.0]
        t, rate = fx.make_trace(bursts, amplitude=500.0, noise=0.5,
                                rng=np.random.default_rng(6))
        one = trace_audit.background_metrics(t, rate, bursts, label="reference")
        two = trace_audit.background_metrics(t, rate, bursts, label="candidate")
        for key in ("duty_fraction", "floor", "peak", "excursion",
                    "gap_median_over_peak", "gap_fraction_below_low_threshold"):
            self.assertEqual(one[key], two[key], key)

    def test_discrepancy_and_json_view(self):
        bursts = [20.0, 60.0, 100.0, 140.0, 180.0]
        t, rate = fx.make_trace(bursts, amplitude=500.0, noise=0.5,
                                rng=np.random.default_rng(8))
        left = trace_audit.background_metrics(t, rate, bursts, label="a")
        right = trace_audit.background_metrics(t, rate * 1.1, bursts, label="b")
        out = trace_audit.discrepancy(left, right)
        self.assertEqual(out["state"], "computed")
        self.assertGreaterEqual(out["max_abs_difference"], 0.0)
        view = trace_audit.json_view(left)
        for key in trace_audit.ARRAY_KEYS:
            self.assertNotIn(key, view)
        self.assertIn("duty_fraction", view)
        self.assertIsNone(trace_audit.discrepancy({"duty_fraction": None},
                                                  {"duty_fraction": None})[
                                                      "max_abs_difference"])


if __name__ == "__main__":
    unittest.main()
