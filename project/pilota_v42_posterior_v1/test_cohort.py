#!/usr/bin/env python3
"""Test della coorte: prefisso annidato, identita del run B, censimento, guardie.

Solo numpy: nessuno stack scientifico richiesto (scipy/torch/matplotlib non
servono qui, e i test che li richiedono sono altrove con skip esplicito).
"""
import json
from pathlib import Path
import shutil
import unittest

import numpy as np

import cohort
import feature_contract as fc
import testsupport


def synthetic_pool(rows=4096, seed=7):
    """Piscina QC finta: theta, feature, semi e split come nello staging reale."""
    rng = np.random.default_rng(seed)
    theta = rng.random((rows, fc.THETA_DIM))
    features = np.empty((rows, len(fc.FEATURES_6)))
    features[:, 0] = 20.0 + 30.0 * rng.random(rows)
    features[:, 1] = 0.05 + 0.5 * rng.random(rows)
    features[:, 2] = 0.2 + 2.0 * rng.random(rows)
    features[:, 3] = 0.1 + 1.0 * rng.random(rows)
    features[:, 4] = 0.02 + 0.9 * rng.random(rows)
    features[:, 5] = rng.integers(0, 4, rows).astype(float)
    splits = np.asarray([fc.split_of(row) for row in theta])
    return {
        "theta": theta, "features": features,
        "row_id": np.arange(1, rows + 1, dtype=np.int64),
        "batch_seed": rng.integers(1, 10 ** 6, rows).astype(float),
        "random_seed": rng.integers(1, 10 ** 6, rows).astype(float),
        "group_id": np.asarray([int.from_bytes(fc.group_key(row)[:8], "big")
                                for row in theta], dtype=np.uint64),
        "split": splits,
    }


def write_b_run(root, chosen, rows=320):
    """Run B finto: B_selection.json + params_input.pickle per ogni task."""
    root = Path(root)
    simulations = root / cohort.SIMULATION_DIR
    simulations.mkdir(parents=True, exist_ok=True)
    payload = {"accepted_rows": 4096, "seed": cohort.SELECTION_SEED,
               "chosen": [cohort.identity(entry, with_theta=False)
                          for entry in chosen[:rows]]}
    (root / cohort.SELECTION_FILE).write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for entry in chosen[:rows]:
        folder = simulations / entry["task"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "params_input.pickle").write_bytes(b"synthetic")
    return root


class NestedPrefixTest(unittest.TestCase):
    def setUp(self):
        self.staged = synthetic_pool()
        self.cohort = cohort.choose_rows(self.staged, cohort.N_COHORT)
        self.b_run = cohort.choose_rows(self.staged, cohort.N_REUSE)

    def test_prefix_is_the_permutation_prefix_not_the_smallest_row_ids(self):
        order = cohort.permutation_order(len(self.staged["row_id"]),
                                         cohort.SELECTION_SEED)
        prefix_ids = [int(self.staged["row_id"][index]) for index in order[:320]]
        recorded = [entry for entry in self.cohort
                    if entry["permutation_position"] < 320]
        self.assertEqual(sorted(entry["row_id"] for entry in recorded),
                         sorted(prefix_ids))
        smallest = sorted(entry["row_id"] for entry in self.cohort)[:320]
        # le due interpretazioni devono essere confrontabili e distinte qui
        self.assertTrue(set(smallest) - set(prefix_ids))

    def test_choose_rows_is_deterministic_and_ordered_by_row_id(self):
        again = cohort.choose_rows(self.staged, cohort.N_COHORT)
        self.assertEqual([entry["row_id"] for entry in again],
                         [entry["row_id"] for entry in self.cohort])
        ids = [entry["row_id"] for entry in self.cohort]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), len(ids))

    def test_short_prefix_is_nested_without_reordering(self):
        self.assertEqual([entry["row_id"] for entry in self.b_run],
                         sorted(entry["row_id"] for entry in self.cohort
                                if entry["permutation_position"] < cohort.N_REUSE))

    def test_verification_accepts_matching_selection(self):
        payload = {"accepted_rows": 4096, "seed": cohort.SELECTION_SEED,
                   "chosen": [cohort.identity(entry, with_theta=False)
                              for entry in self.b_run]}
        report = cohort.verify_prefix_against_b_selection(self.cohort, payload,
                                                         cohort.N_REUSE)
        self.assertEqual(report["verified_rows"], 320)
        self.assertEqual(report["prefix_permutation_positions"], list(range(320)))
        self.assertTrue(report["nested_in_cohort_permutation"])
        alternative = report["alternative_interpretation"]
        self.assertGreater(alternative["rows_differing_from_prefix"], 0)
        self.assertFalse(alternative["is_the_same_set"])

    def test_verification_rejects_a_shifted_selection(self):
        payload = {"accepted_rows": 4096, "seed": cohort.SELECTION_SEED,
                   "chosen": [cohort.identity(entry, with_theta=False)
                              for entry in self.cohort[320:640]]}
        with self.assertRaises(cohort.CohortError):
            cohort.verify_prefix_against_b_selection(self.cohort, payload,
                                                    cohort.N_REUSE)

    def test_verification_rejects_a_selection_biased_on_features(self):
        ranked = sorted(self.cohort,
                        key=lambda entry: entry["features_csv"]["burst_interval_mean"],
                        reverse=True)[:320]
        payload = {"accepted_rows": 4096, "seed": cohort.SELECTION_SEED,
                   "chosen": [cohort.identity(entry, with_theta=False)
                              for entry in ranked]}
        with self.assertRaises(cohort.CohortError):
            cohort.verify_prefix_against_b_selection(self.cohort, payload,
                                                    cohort.N_REUSE)

    def test_verification_rejects_wrong_seed(self):
        payload = {"accepted_rows": 4096, "seed": 1,
                   "chosen": [cohort.identity(entry, with_theta=False)
                              for entry in self.b_run]}
        with self.assertRaises(cohort.CohortError):
            cohort.verify_prefix_against_b_selection(self.cohort, payload,
                                                    cohort.N_REUSE)

    def test_missing_row_in_selection_file_is_an_error(self):
        with self.assertRaises(cohort.CohortError):
            cohort.verify_prefix_against_b_selection(
                self.cohort, {"chosen": []}, cohort.N_REUSE)


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.staged = synthetic_pool()
        self.cohort = cohort.choose_rows(self.staged, cohort.N_COHORT)

    def test_census_counts_splits_and_groups(self):
        report = cohort.census(self.cohort, self.staged)
        self.assertEqual(report["rows"], cohort.N_COHORT)
        self.assertEqual(sum(report["split_counts"].values()), cohort.N_COHORT)
        self.assertEqual(report["group_split_overlap"], 0)
        self.assertEqual(report["pool_rows"], 4096)
        self.assertIn("permutazione", report["prefix_rule"])

    def test_group_split_overlap_is_rejected(self):
        broken = [dict(entry) for entry in self.cohort]
        broken[1]["theta"] = list(broken[0]["theta"])
        broken[1]["group_id"] = broken[0]["group_id"]
        broken[1]["split"] = "train" if broken[0]["split"] != "train" else "test"
        with self.assertRaises(cohort.CohortError):
            cohort.census(broken, self.staged)

    def test_same_theta_keeps_same_split(self):
        theta = np.asarray(self.staged["theta"][0], dtype=np.float64)
        self.assertEqual(fc.split_of(theta), fc.split_of(theta.copy()))


class FindBRunTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.staged = synthetic_pool()
        self.cohort = cohort.choose_rows(self.staged, cohort.N_COHORT)
        self.prefix = [entry for entry in self.cohort if entry["permutation_position"] < 320]
        self.prefix.sort(key=lambda entry: entry["row_id"])
        write_b_run(self.root / "good", self.prefix)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_discovery_requires_exactly_one_valid_candidate(self):
        run, description = cohort.find_b_run(self.root)
        self.assertEqual(description["rows"], 320)
        self.assertEqual(Path(run), (self.root / "good").resolve())

    def test_two_candidates_are_an_explicit_blocker(self):
        write_b_run(self.root / "other", self.prefix)
        with self.assertRaises(cohort.CohortError):
            cohort.find_b_run(self.root)

    def test_incomplete_candidate_is_not_valid(self):
        shutil.rmtree(self.root / "good" / cohort.SIMULATION_DIR /
                      self.prefix[0]["task"])
        with self.assertRaises(cohort.CohortError):
            cohort.find_b_run(self.root)

    def test_explicit_candidate_must_have_selection_file(self):
        with self.assertRaises(cohort.CohortError):
            cohort.find_b_run(self.root, explicit=self.root / "missing")

    def test_selection_written_by_write_selection_is_rereadable(self):
        payload = cohort.write_selection(self.root / "selection.json", self.cohort,
                                         self.staged, 320)
        again = json.loads((self.root / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(again["n_cohort"], payload["n_cohort"])
        self.assertEqual(len(again["chosen"]), len(self.cohort))
        self.assertIn("permutation_position", again["chosen"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
