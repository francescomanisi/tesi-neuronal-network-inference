"""Focused checks for timing, censoring, and agreement with the published analysis."""
import unittest

import numpy as np

import onset_analysis as audit
import shape_features as historical


def make_trace():
    t = np.arange(200100) * .001
    rate = np.full_like(t, 2.0)
    peaks = np.array([22.2, 42.2, 62.2, 82.2, 102.2])
    for peak in peaks:
        onset = peak - 1.3
        rate += np.interp(t, [onset, onset + .06, peak, peak + .25, peak + .65],
                          [0, 65, 80, 78, 0], left=0, right=0)
        for offset in (.95, 1.65, 2.2):
            rate += 32 * np.exp(-((t - peak - offset) / .05)**2)
    return t, rate, peaks


class SensitivityTest(unittest.TestCase):
    def test_late_peak_marks_baseline_and_matches_original_shape(self):
        t, rate, peaks = make_trace()
        summary, profiles, events, _ = audit.analyze(t, rate, peaks, "fixture")
        original = historical.compute_new_features(t, rate, peaks, rate[np.searchsorted(t, peaks)], "fixture")
        self.assertEqual(original["qc_accepted_epochs"], summary["historical"]["epochs_used"])
        historical_flat = historical.flatten_new_features(original)
        for key in audit.rp.DISTANCE["scales"]:
            a, b = historical_flat[key], summary["historical"]["flat"][key]
            if a is None:
                self.assertIsNone(b, key)
            else:
                self.assertAlmostEqual(a, b, places=12, msg=key)
        self.assertTrue(all(e["baseline_relative_to_onset"] == "full" for e in events))
        self.assertTrue(all(1.28 < e["delay_s"] < 1.32 for e in events))
        self.assertTrue(all(e["quiet_baseline"] == 2 for e in events))
        self.assertGreater(summary["onset_quiet"]["per_feature_n"]["rise_10_90_s"], 0)
        self.assertEqual(summary["peak_quiet"]["per_feature_n"]["rise_10_90_s"], 0)
        self.assertEqual(len(profiles["onset_quiet"]), 4001)

    def test_no_demonstrable_quiet(self):
        t = np.arange(20000) * .001
        rate = np.ones_like(t)
        result, reason = audit.estimate_onset(t, rate, rate, 15.0, -np.inf, 5.1)
        self.assertIsNone(result)
        self.assertEqual(reason, "no_positive_excursion")

    def test_adjacent_event_and_edge_are_excluded(self):
        t, rate, _ = make_trace()
        peaks = np.array([5.5, 8.0, 9.0])
        self.assertEqual(audit.window(t, rate, peaks, 5.5, 5.5)[1], "incomplete_epoch")
        self.assertEqual(audit.window(t, rate, peaks, 8.0, 8.0)[1], "other_detected_peak_in_epoch")

    def test_primary_peak_is_not_a_reverberation(self):
        x = audit.GRID
        profile = np.exp(-((x - 1.1) / .08)**2) + .6 * np.exp(-((x - 1.8) / .08)**2)
        self.assertEqual(audit.onset_reverberations(profile)["positions_s"], [1.8])


if __name__ == "__main__":
    unittest.main()
