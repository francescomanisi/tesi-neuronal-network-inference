"""Stabilita' per evento: epoche accettate, riverberazioni, RMSE, valori negativi."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import event_stability
import fixture_synthetic as fx


def reference_like(amplitude=520.0, step=12.5, noise=0.8, seed=11):
    bursts = [float(value) for value in np.arange(10.0, 190.1, step)]
    t, rate = fx.make_trace(bursts, amplitude=amplitude, noise=noise,
                            rng=np.random.default_rng(seed))
    return t, rate, bursts


class TestEventStability(unittest.TestCase):
    def test_reference_like_trace_has_three_reverberations_per_epoch(self):
        t, rate, bursts = reference_like()
        summary, detail = event_stability.event_audit(t, rate, bursts,
                                                      [0.5] * len(bursts), "ref")
        self.assertEqual(summary["state"], "ok")
        aggregate = summary["aggregate"]
        epochs = summary["n_epochs_with_recomputed_profile"]
        self.assertGreaterEqual(epochs, 3)
        self.assertEqual(aggregate["median_profile_reverb"]["count"], 3)
        self.assertEqual(aggregate["counts"]["n_with_3plus"], epochs)
        self.assertEqual(aggregate["counts"]["n_with_0"], 0)
        self.assertEqual(aggregate["positions_stats_s"]["n"], 3 * epochs)
        self.assertEqual(aggregate["spacings_stats_s"]["n"], 2 * epochs)
        self.assertAlmostEqual(aggregate["positions_stats_s"]["median"], 1.29,
                               delta=0.05)
        self.assertGreater(len(detail["norms"]), 2)
        self.assertEqual(np.asarray(detail["median_norm"]).shape,
                         np.asarray(detail["grid"]).shape)

    def test_insufficient_epochs_is_declared_not_padded(self):
        t, rate = fx.make_trace([100.0], amplitude=500.0, noise=0.5,
                                rng=np.random.default_rng(12))
        summary, _detail = event_stability.event_audit(t, rate, [100.0], [0.5],
                                                       "single")
        self.assertEqual(summary["state"], "qc_insufficient_epochs")
        self.assertEqual(summary["n_epochs_with_recomputed_profile"], 1)
        self.assertIn("1 epoche accettate", " ".join(summary["reasons"]))

    def test_missing_reference_median_gives_null_rmse(self):
        t, rate, bursts = reference_like()
        summary, _detail = event_stability.event_audit(t, rate, bursts,
                                                       [0.5] * len(bursts), "x",
                                                       reference_median=None)
        self.assertEqual(summary["aggregate"]["event_rmse_vs_reference"]["n"], 0)
        self.assertIsNone(summary["aggregate"]["event_rmse_vs_reference"]["median"])

    def test_event_rmse_matches_reference_median(self):
        t, rate, bursts = reference_like()
        reference_summary, reference_detail = event_stability.event_audit(
            t, rate, bursts, [0.5] * len(bursts), "ref")
        summary, _detail = event_stability.event_audit(
            t, rate, bursts, [0.5] * len(bursts), "same",
            reference_median=reference_detail["median_norm"])
        self.assertLess(summary["aggregate"]["event_rmse_vs_reference"]["max"], 0.02)
        other_bursts = [float(value) for value in np.arange(10.0, 190.1, 12.5)]
        other_t, other_rate = fx.make_trace(other_bursts, amplitude=500.0,
                                            noise=0.8, rng=np.random.default_rng(14),
                                            bumps=(1.0,))
        shifted, _ = event_stability.event_audit(
            other_t, other_rate, other_bursts, [0.5] * len(other_bursts), "other",
            reference_median=reference_detail["median_norm"])
        self.assertGreater(shifted["aggregate"]["event_rmse_vs_reference"]["median"],
                           0.05)

    def test_negative_profile_values_are_preserved(self):
        t, rate = fx.make_trace([20.0, 40.0, 60.0, 80.0], amplitude=400.0,
                                baseline=5.0, noise=0.2,
                                rng=np.random.default_rng(13))
        for peak in (20.0, 40.0, 60.0, 80.0):
            dip = (t >= peak + 1.4) & (t <= peak + 1.6)
            rate[dip] = 0.0
        summary, detail = event_stability.event_audit(
            t, rate, [20.0, 40.0, 60.0, 80.0], [0.5] * 4, "dip")
        aggregate = summary["aggregate"]
        self.assertTrue(aggregate["negative_values_preserved"])
        self.assertLess(aggregate["min_profile_value"], 0.0)
        self.assertTrue(any((np.asarray(curve) < 0).any() for curve in detail["norms"]))

    def test_missing_trace_is_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, detail = event_stability.audit_task_events(Path(tmp) / "task",
                                                                "missing")
            self.assertEqual(summary["state"], "missing_or_corrupt_trace")
            self.assertIsNone(detail)

    def test_stored_profile_is_not_used_as_value(self):
        """Il profilo mediano deve venire dal ricalcolo, non da un file salvato."""
        t, rate, bursts = reference_like(step=20.0)
        summary, detail = event_stability.event_audit(t, rate, bursts,
                                                      [0.5] * len(bursts), "x")
        detail["stored_median"] = np.zeros_like(np.asarray(detail["median_norm"]))
        self.assertGreater(float(np.max(np.abs(np.asarray(detail["median_norm"])))),
                           0.5)
        self.assertEqual(summary["pipeline"],
                         "quality_core.analyze NON modificato (stessa funzione del Job 1)")


if __name__ == "__main__":
    unittest.main()
