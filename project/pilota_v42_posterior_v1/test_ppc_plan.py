#!/usr/bin/env python3
"""Test del PPC: piano <= 48, semi accoppiati, ordine di estrazione, variabilita."""
import unittest

import numpy as np
import pandas as pd

import feature_contract as fc
import ppc_run
import testsupport


def write_samples(root, fit, target, rows=1000):
    folder = root / fit / target
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(np.random.default_rng(4).random((rows, fc.THETA_DIM)),
                         columns=fc.THETA_NAMES)
    frame.insert(0, "sample_index", np.arange(rows))
    frame.to_csv(folder / "samples_physical.csv", index=False)
    return folder


class PlanTest(unittest.TestCase):
    def test_plan_maximum_is_48_and_covers_two_fits(self):
        plan = ppc_run.build_plan(["fit1", "fit2"], ["UTSA05", "UTSA06", "UTSA00"],
                                  4, ppc_run.SIM_SEED_PAIRS)
        self.assertEqual(len(plan), 48)
        self.assertLessEqual(len(plan), ppc_run.MAX_TASKS)
        fits = {item["fit"] for item in plan}
        self.assertEqual(fits, {"fit1", "fit2"})
        draws = sorted({item["draw_index"] for item in plan})
        self.assertEqual(draws, [1, 2, 3, 4])

    def test_plan_scales_with_the_number_of_eligible_conditions(self):
        plan = ppc_run.build_plan(["fit1", "fit2"], ["UTSA05"], 4, ppc_run.SIM_SEED_PAIRS)
        self.assertEqual(len(plan), 16)
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.build_plan(["fit1", "fit2", "fit3", "fit4", "fit5", "fit6", "fit7"],
                               ["UTSA05", "UTSA06", "UTSA00"], 4, ppc_run.SIM_SEED_PAIRS)

    def test_task_identifiers_are_unique(self):
        plan = ppc_run.build_plan(["fit1", "fit2"], ["UTSA05", "UTSA06"],
                                  4, ppc_run.SIM_SEED_PAIRS)
        identifiers = [item["task"] for item in plan]
        self.assertEqual(len(set(identifiers)), len(identifiers))

    def test_seeds_are_paired_across_fits(self):
        plan = ppc_run.build_plan(["fit1", "fit2"], ["UTSA05"], 4, ppc_run.SIM_SEED_PAIRS)
        pairing = ppc_run.pairing_report(plan, ppc_run.SIM_SEED_PAIRS)
        self.assertTrue(pairing["paired"])
        self.assertEqual(pairing["mismatched"], [])

    def test_unpaired_seeds_are_detected(self):
        plan = ppc_run.build_plan(["fit1", "fit2"], ["UTSA05"], 2, ((11,21), (12,22)))
        for item in plan:
            if item["fit"] == "fit2":
                item["seed"] = 99
        pairing = ppc_run.pairing_report(plan, ((11,21), (12,22)))
        self.assertFalse(pairing["paired"])
        self.assertTrue(pairing["mismatched"])


class SamplesTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_first_rows_are_taken_in_extraction_order(self):
        write_samples(self.root, "fit1", "UTSA05")
        frame = ppc_run.load_fit_samples(self.root, "fit1", "UTSA05", 4)
        self.assertEqual(list(frame["sample_index"]), [0, 1, 2, 3])

    def test_a_reordered_csv_is_refused(self):
        folder = write_samples(self.root, "fit1", "UTSA05", rows=10)
        frame = pd.read_csv(folder / "samples_physical.csv")
        frame["sample_index"] = np.arange(10)[::-1]
        frame.to_csv(folder / "samples_physical.csv", index=False)
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.load_fit_samples(self.root, "fit1", "UTSA05", 4)

    def test_missing_or_short_samples_are_refused(self):
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.load_fit_samples(self.root, "fit1", "UTSA05", 4)
        write_samples(self.root, "fit1", "UTSA06", rows=3)
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.load_fit_samples(self.root, "fit1", "UTSA06", 4)

    def test_nonfinite_samples_are_refused(self):
        folder = write_samples(self.root, "fit1", "UTSA05", rows=10)
        frame = pd.read_csv(folder / "samples_physical.csv")
        frame.loc[0, fc.THETA_NAMES[3]] = np.nan
        frame.to_csv(folder / "samples_physical.csv", index=False)
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.load_fit_samples(self.root, "fit1", "UTSA05", 4)


class PredictiveVariationTest(unittest.TestCase):
    def records(self):
        rows = []
        for fit in ("fit1", "fit2"):
            for target in ("UTSA05",):
                for draw in range(1, 5):
                    for replicate in range(2):
                        measured = not (draw == 4 and replicate == 1)
                        row = {"task": "%s_%s_d%d_s%d" % (fit, target, draw, replicate),
                               "fit": fit, "target": target, "draw_index": draw,
                               "replicate": replicate, "seed": 11 + replicate,
                               "state": "analyzed" if measured else "no_bursts_legitimate",
                               "definitive": True, "technical_failure": False}
                        for index, name in enumerate(fc.FEATURES_4):
                            row["feature." + name] = (float(index + draw * 0.1)
                                                      if measured else None)
                        rows.append(row)
        rows.append({"task": "broken", "fit": "fit1", "target": "UTSA05",
                     "draw_index": 1, "replicate": 0, "seed": 11,
                     "state": "simulation_error", "definitive": False,
                     "technical_failure": True, **{"feature." + name: None
                                                   for name in fc.FEATURES_4}})
        return rows

    def test_spread_counts_every_task_including_failures(self):
        spread = ppc_run.feature_spread(self.records())
        self.assertEqual(len(spread["groups"]), 2)
        first = spread["groups"][0]
        self.assertEqual(first["tasks"], 9)
        self.assertEqual(first["analyzed"], 7)
        self.assertEqual(first["technical_failures"], 1)
        self.assertEqual(first["legitimate_exclusions"], 1)
        stats = first["feature_summary"]["burst_interval_mean"]
        self.assertEqual(stats["n"], 7)
        self.assertGreater(stats["spread"], 0.0)
        self.assertIn("significativita", spread["interpretation"])

    def test_features_without_values_stay_null(self):
        spread = ppc_run.feature_spread(self.records())
        all_null = [record for record in self.records()
                    if record["state"] == "simulation_error"]
        self.assertTrue(all_null)
        for group in spread["groups"]:
            for name, stats in group["feature_summary"].items():
                if stats["n"] == 0:
                    self.assertIsNone(stats["median"])
                del name


if __name__ == "__main__":
    unittest.main(verbosity=2)
