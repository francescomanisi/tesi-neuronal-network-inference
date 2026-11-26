"""Test matematici su segnali costruiti appositamente; nessun dato sperimentale."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import diagnostica_burst as d


def triangle(height=100, rise=.5, decay=1, baseline=10, peaks=(30, 60)):
    t = np.arange(0, 200, d.DT)
    y = np.full_like(t, baseline, dtype=float)
    for peak in peaks:
        delta = t - peak
        y += height * np.where(delta < 0, np.maximum(1+delta/rise, 0), np.maximum(1-delta/decay, 0))
    return {"t_ds": t, "avgpop_rate": y}, {"burst_times": np.asarray(peaks)}


class DiagnosticTests(unittest.TestCase):
    def test_triangle_known_times(self):
        row, events, profiles = d.describe(*triangle(), "test", "saved")
        self.assertEqual(row["usable_epochs"], 2)
        self.assertAlmostEqual(row["peak_rate_median"], 110)
        self.assertAlmostEqual(row["rise_10_90_s_median"], .4)
        self.assertAlmostEqual(row["decay_90_10_s_median"], .8)
        self.assertAlmostEqual(row["normalized_positive_area_s_median"], .75)
        self.assertAlmostEqual(profiles["normalized_median"][1000], 1)

    def test_height_changes_without_shape_change(self):
        ref, _, pref = d.describe(*triangle(baseline=0), "reference", "saved")
        row, _, profile = d.describe(*triangle(height=200, baseline=0), "candidate", "saved")
        d.compare(row, profile, ref, pref)
        self.assertAlmostEqual(row["peak_rate_relative_error_pct"], 100)
        self.assertAlmostEqual(row["normalized_profile_rmse"], 0)
        self.assertGreater(row["raw_profile_rmse"], 1)

    def test_shape_changes_without_height_change(self):
        ref, _, pref = d.describe(*triangle(), "reference", "saved")
        row, _, profile = d.describe(*triangle(decay=2), "candidate", "saved")
        d.compare(row, profile, ref, pref)
        self.assertAlmostEqual(row["peak_rate_relative_error_pct"], 0)
        self.assertGreater(row["normalized_profile_rmse"], .1)
        self.assertAlmostEqual(row["decay_90_10_s_median"], 1.6)

    def test_window_and_overlapping_peaks(self):
        row, ev, pr = d.describe(*triangle(peaks=(4, 5.5, 30, 31, 60, 198, 205)), "test", "saved")
        self.assertEqual(row["peaks_common_window"], 5)
        self.assertEqual(row["usable_epochs"], 1)
        self.assertEqual([x["epoch_state"] for x in ev].count("incomplete_window"), 2)
        self.assertEqual([x["epoch_state"] for x in ev].count("other_detected_peak_in_window"), 2)

    def test_no_bursts_is_not_zero_error(self):
        row, _, pr = d.describe(*triangle(peaks=()), "test", "saved")
        self.assertEqual(row["usable_epochs"], 0)
        self.assertTrue(np.isnan(row["peak_rate_median"]))
        self.assertFalse(pr)
        text = json.dumps(d.clean(row), allow_nan=False)
        self.assertIn('"peak_rate_median": null', text)

    def test_missing_decay_is_not_zero(self):
        profile = np.where(d.GRID < 0, np.maximum(1+d.GRID/.5, 0), 1)
        self.assertTrue(np.isnan(d.crossing(d.GRID, profile, .1, "right")))

    def test_partial_duration_rejected(self):
        rates, bursts = triangle()
        rates = {k: v[:10100] for k, v in rates.items()}
        with self.assertRaises(ValueError):
            d.describe(rates, bursts, "partial", "saved")

    def test_nan_rate_rejected(self):
        rates, bursts = triangle()
        rates["avgpop_rate"][10] = np.nan
        with self.assertRaises(ValueError):
            d.describe(rates, bursts, "invalid", "saved")

    def test_no_writes_to_source(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                d.execute(Path(folder), Path(folder)/"new")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_hash_ledger_readonly(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"input.json"
            p.write_text('{"x": 1}', encoding="utf-8")
            original = p.read_bytes()
            ledger = {}
            self.assertEqual(d.load_recorded(p, ledger, "json"), {"x": 1})
            self.assertEqual(p.read_bytes(), original)
            self.assertEqual(ledger[str(p.resolve())], d.sha256(p))


if __name__ == "__main__":
    unittest.main(verbosity=2)
