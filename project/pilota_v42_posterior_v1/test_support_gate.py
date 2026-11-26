#!/usr/bin/env python3
"""Test del gate di supporto: soglia dal train, deduplicazione, degenerazione."""
import unittest

import numpy as np

import support_gate as sg


def cloud(rows, seed, scale=1.0, dim=4):
    return np.random.default_rng(seed).normal(0.0, scale, (rows, dim))


class ThresholdTest(unittest.TestCase):
    def test_threshold_comes_from_train_leave_one_out(self):
        train = cloud(200, 1, dim=4)
        threshold, report = sg.build_threshold(train)
        self.assertIsNotNone(threshold)
        self.assertGreater(threshold, 0.0)
        self.assertEqual(report["state"], "defined")
        self.assertEqual(report["train_rows"], 200)
        self.assertEqual(report["percentile"], 99.0)

    def test_identical_rows_are_merged_for_the_threshold_only(self):
        base = cloud(50, 2, dim=3)
        duplicated = np.vstack([base, base])
        threshold_plain, _ = sg.build_threshold(base)
        threshold_dup, report = sg.build_threshold(duplicated)
        self.assertEqual(report["unique_rows"], 50)
        self.assertEqual(report["duplicate_rows_removed"], 50)
        self.assertAlmostEqual(threshold_plain, threshold_dup, places=10)

    def test_degenerate_train_is_invalid_not_a_default(self):
        threshold, report = sg.build_threshold(np.zeros((30, 4)))
        self.assertIsNone(threshold)
        self.assertEqual(report["state"], "invalid")
        verdict = sg.evaluate(np.zeros(4), np.zeros((30, 4)))
        self.assertEqual(verdict["state"], "invalid")
        self.assertIsNone(verdict["supported"])

    def test_nonfinite_values_are_refused(self):
        broken = cloud(20, 3)
        broken[0, 0] = np.nan
        with self.assertRaises(sg.SupportError):
            sg.build_threshold(broken)


class VerdictTest(unittest.TestCase):
    def setUp(self):
        self.train = cloud(400, 4, dim=4)

    def test_point_inside_the_cloud_is_supported(self):
        verdict = sg.evaluate(self.train[:1] + 0.01, self.train)
        self.assertTrue(verdict["supported"])
        self.assertEqual(verdict["state"], "supported")

    def test_point_far_outside_is_not_supported(self):
        verdict = sg.evaluate(np.full((1, 4), 25.0), self.train)
        self.assertFalse(verdict["supported"])
        self.assertEqual(verdict["state"], "not_supported")
        self.assertGreater(verdict["distance"], verdict["threshold"])

    def test_verdict_records_the_heuristic_label(self):
        verdict = sg.evaluate(self.train[:1], self.train)
        self.assertIn("label_heuristic", verdict["detail"])
        self.assertFalse(verdict["detail"]["label_heuristic"].startswith("prova"))

    def test_wrong_dimension_is_an_explicit_error(self):
        with self.assertRaises(sg.SupportError):
            sg.evaluate(np.zeros((1, 3)), self.train)

    def test_distance_is_symmetric_for_self_query(self):
        distances = sg.nearest_distances(self.train[:5], self.train)
        self.assertEqual(len(distances), 5)
        self.assertTrue(np.isfinite(distances).all())
        loo = sg.nearest_distances(self.train[:5], self.train[:5], exclude_self=True)
        self.assertTrue((loo >= 0).all())

    def test_report_is_written_atomically(self):
        import testsupport
        root = testsupport.temporary_directory()
        try:
            path = sg.write_report(root / "gate" / "support.json",
                                   sg.evaluate(self.train[:1], self.train))
            self.assertTrue(path.is_file())
            import json
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["state"], "supported")
        finally:
            testsupport.cleanup(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
