"""Audit di riproduzione: denominatore esplicito, vicino-zero, contratto, aggregati."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import reproduction_audit as ra
import round_protocol as rp


class TestFeatureRow(unittest.TestCase):
    def test_near_zero_ratio_change_is_flagged_and_absolute_stays_small(self):
        row = ra.feature_row("burst_interval_cv", 0.0012, 0.0119)
        self.assertTrue(row["near_zero_original"])
        self.assertLess(row["abs_error"], 0.02)
        self.assertGreater(row["relative_error"], 5.0)
        self.assertEqual(row["relative_error_denominator"], 0.0012)
        # Il contratto congela per burst_interval_cv una scala ASSOLUTA: il
        # rapporto esploso non va letto come scostamento sulla scala del contratto.
        self.assertEqual(row["screening_scale"], "abs_0.1")
        ratio = ra.feature_row("burst_width_mean", 0.0012, 0.0119)
        self.assertEqual(ratio["screening_scale"], "ratio_log_1.25")
        self.assertTrue(ratio["near_zero_original"])

    def test_large_ratio_change_is_not_near_zero(self):
        row = ra.feature_row("burst_interval_mean", 25.4, 9.75)
        self.assertFalse(row["near_zero_original"])
        self.assertGreater(row["abs_error"], 15.0)
        self.assertLess(row["relative_error"], 1.0)

    def test_zero_denominator_produces_null_relative_error(self):
        row = ra.feature_row("burst_numsubpeaks_mean", 0.0, 0.0)
        self.assertIsNone(row["relative_error"])
        self.assertEqual(row["relative_error_denominator"], 0.0)
        self.assertIn("denominatore nullo", row["note"])
        self.assertTrue(row["near_zero_original"])
        self.assertEqual(row["abs_error"], 0.0)

    def test_missing_observed_is_declared(self):
        row = ra.feature_row("burst_width_mean", 1.2, None)
        self.assertIsNone(row["observed"])
        self.assertIn("mancante", row["note"])

    def test_contract_screening_error_reuses_feature_contract(self):
        names = list(fc.FEATURES_6)
        observed = {"burst_interval_mean": 9.75, "burst_interval_cv": 0.5,
                    "burst_width_mean": 4.1, "burst_offset_time_mean": 2.2,
                    "burst_mean_fr_mean": 0.63, "burst_numsubpeaks_mean": 3.8}
        original = {"burst_interval_mean": 25.4, "burst_interval_cv": 0.2,
                    "burst_width_mean": 1.55, "burst_offset_time_mean": 1.46,
                    "burst_mean_fr_mean": 0.48, "burst_numsubpeaks_mean": 1.86}
        values = np.asarray([[observed[name] for name in names]])
        target = np.asarray([original[name] for name in names])
        expected = np.asarray(fc.screening_error(values, names, target)).reshape(-1)
        errors, reasons = ra.contract_screening_error(observed, original, names)
        self.assertEqual(reasons, {})
        for name, value in zip(names, expected):
            self.assertAlmostEqual(errors[name], float(value), places=12)

    def test_contract_rejection_is_declared_per_feature(self):
        errors, reasons = ra.contract_screening_error(
            {"burst_interval_mean": -1.0}, {"burst_interval_mean": 25.0},
            ["burst_interval_mean"])
        self.assertIsNone(errors["burst_interval_mean"])
        self.assertIn("burst_interval_mean", reasons)


class TestJob1Style(unittest.TestCase):
    ORIGINAL = {"burst_interval_mean": 25.0, "burst_interval_cv": 0.2,
                "burst_width_mean": 1.5, "burst_offset_time_mean": 1.4,
                "burst_mean_fr_mean": 0.5, "burst_numsubpeaks_mean": 0.0}

    def test_exact_reproduction_flags(self):
        same = dict(self.ORIGINAL)
        result = ra.job1_style_relative_diff(self.ORIGINAL, same)
        self.assertTrue(result["reproduced_exact"])
        self.assertTrue(result["within_5pct"])
        self.assertEqual(result["n_features"], 6)

    def test_five_percent_boundary_and_missing_feature(self):
        changed = dict(self.ORIGINAL)
        changed["burst_width_mean"] = 1.5 * 1.06
        result = ra.job1_style_relative_diff(self.ORIGINAL, changed)
        self.assertFalse(result["within_5pct"])
        del changed["burst_width_mean"]
        self.assertIsNone(ra.job1_style_relative_diff(self.ORIGINAL, changed))

    def test_zero_original_uses_job1_floor(self):
        changed = dict(self.ORIGINAL)
        changed["burst_numsubpeaks_mean"] = 1e-9
        result = ra.job1_style_relative_diff(self.ORIGINAL, changed)
        self.assertAlmostEqual(result["max_relative_diff"], 1.0, places=6)


class TestTemporalCompatibility(unittest.TestCase):
    REFERENCE = {"burst_interval_mean": 25.4, "burst_interval_cv": 0.2,
                 "burst_width_mean": 1.55, "burst_offset_time_mean": 1.46}

    def test_original_and_observed_flags_and_agreement(self):
        original = dict(self.REFERENCE)
        observed = dict(self.REFERENCE)
        observed["burst_width_mean"] = 4.0
        result = ra.temporal_compatibility(original, observed, self.REFERENCE)
        self.assertTrue(result["original"]["temporal_compatible"])
        self.assertFalse(result["observed"]["temporal_compatible"])
        self.assertFalse(result["agreement"])

    def test_missing_reference_gives_null(self):
        result = ra.temporal_compatibility({}, {}, {})
        self.assertIsNone(result["original"])
        self.assertIsNone(result["observed"])


class TestAggregate(unittest.TestCase):
    def _record(self, task, group_label, stratum, original_ok, job1_style):
        temporal = {"original": {"temporal_compatible": True},
                    "observed": {"temporal_compatible": True},
                    "agreement": True}
        if not original_ok:
            temporal["original"] = {"temporal_compatible": None,
                                    "reason": "nessuna feature originale"}
            temporal["agreement"] = None
        return {
            "task": task, "group_label": group_label, "stratum": stratum,
            "has_original_features": original_ok,
            "n_features_compared": 6 if original_ok else 0,
            "explicit_exact": original_ok, "explicit_within_5pct": original_ok,
            "job1_style": job1_style, "seeds": {"seed_mismatches": [],
                                                "missing_seed_records": [],
                                                "theta_checked": True,
                                                "theta_matches": True},
            "temporal": temporal,
            "features": [], "state": "analyzed",
        }

    def test_counts_and_prior_comparison(self):
        style_ok = {"reproduced_exact": True, "within_5pct": True}
        style_no = {"reproduced_exact": False, "within_5pct": False}
        records = [
            self._record("t1", "training_with_subpeaks", "with_subpeaks", True, style_ok),
            self._record("t2", "training_with_subpeaks", "with_subpeaks", True, style_no),
            self._record("p1", "perturbazione_sigma_005", "sigma_005", False, None),
        ]
        summary = ra.aggregate(records)
        self.assertEqual(summary["n_tasks"], 3)
        self.assertEqual(summary["n_with_observed"], 2)
        self.assertEqual(summary["n_no_original_features"], 1)
        self.assertEqual(summary["n_job1_style_compared"], 2)
        self.assertEqual(summary["n_exact_job1_style"], 1)
        self.assertEqual(summary["temporal_original"], 2)
        self.assertEqual(summary["temporal_observed"], 2)
        prior = {"n_compared": 2, "n_reproduced_exact": 1, "n_within_5pct": 1}
        check = ra.compare_with_prior(summary, prior)
        self.assertTrue(check["all_match"])
        prior["n_compared"] = 99
        self.assertFalse(ra.compare_with_prior(summary, prior)["all_match"])

    def test_top_examples_separates_measures(self):
        records = []
        for index in range(3):
            row_big = ra.feature_row("burst_interval_mean", 25.0 + index, 9.0)
            row_small = ra.feature_row("burst_interval_cv", 0.0012, 0.0013)
            records.append({"task": "t%d" % index,
                            "group_label": "training_with_subpeaks",
                            "stratum": "with_subpeaks", "state": "analyzed",
                            "n_features_compared": 6, "features": [row_big, row_small]})
        examples = ra.top_examples(records, limit=2)
        self.assertEqual(len(examples["by_absolute_error"]), 2)
        self.assertTrue(all(item["worst_feature_absolute"]["feature"]
                            == "burst_interval_mean"
                            for item in examples["by_absolute_error"]))


if __name__ == "__main__":
    unittest.main()
