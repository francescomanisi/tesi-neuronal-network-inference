"""Piano 20 x 3 x 2: ordine di estrazione, semi accoppiati, nessun ranking."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import ppc_run


def sample_table(rows=25, seed=2026093002, start_index=0):
    rng = np.random.default_rng(seed)
    data = {"x_o": ["demo2_reference_200.1s"] * rows,
            "arm": ["x"] * rows,
            "inference.type": ["x_samples"] * rows,
            "sample_index": np.arange(start_index, start_index + rows),
            "infer.log_prob": rng.normal(size=rows)}
    for index, name in enumerate(fc.THETA_NAMES):
        data[name] = rng.uniform(-1.0, 1.0, rows)
    return pd.DataFrame(data)


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.seeds = (2026093011, 2026093012, 2026093013)
        self.plan = ppc_run.build_plan({arm: None for arm in ppc_run.ARMS}, 20, self.seeds)

    def test_one_hundred_twenty_tasks(self):
        self.assertEqual(len(self.plan), 120)
        self.assertEqual(len({item["task"] for item in self.plan}), 120)

    def test_arms_circuits_and_replicates_are_complete(self):
        for arm in ppc_run.ARMS:
            group = [item for item in self.plan if item["arm"] == arm]
            self.assertEqual(len(group), 60)
            self.assertEqual({item["circuit"] for item in group}, set(range(1, 21)))
            self.assertEqual({item["replicate"] for item in group}, {0, 1, 2})

    def test_seeds_are_paired_between_arms(self):
        report = ppc_run.pairing_report(self.plan)
        self.assertTrue(report["paired"])
        self.assertEqual(report["mismatched_seeds"], [])
        self.assertEqual(report["paired_keys"], 60)
        for item in self.plan:
            if item["arm"] != ppc_run.ARMS[0]:
                continue
            twin = [other for other in self.plan
                    if other["arm"] == ppc_run.ARMS[1]
                    and other["circuit"] == item["circuit"]
                    and other["replicate"] == item["replicate"]]
            self.assertEqual(len(twin), 1)
            self.assertEqual(twin[0]["seed"], item["seed"])

    def test_order_is_plan_order_not_fit_order(self):
        first_three = [item["task"] for item in self.plan[:3]]
        self.assertEqual(first_three, ["controllo_ufficiale_c001_s0",
                                       "controllo_ufficiale_c001_s1",
                                       "controllo_ufficiale_c001_s2"])

    def test_the_plan_never_sorts_candidates_by_score(self):
        source = Path(ppc_run.__file__).read_text(encoding="utf-8")
        for needle in ("sort_values", "sort_index", "argsort", "nlargest"):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, source)
        self.assertIn("primi 20 campioni nell'ordine di estrazione", source)


class TestArmSamples(unittest.TestCase):
    def test_first_twenty_rows_in_file_order_are_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            table = sample_table(25, start_index=0)
            table.to_csv(path, index=False)
            head = ppc_run.load_arm_samples(path, 20, "controllo_ufficiale")
            self.assertEqual(len(head), 20)
            np.testing.assert_array_equal(head["sample_index"].to_numpy(), np.arange(20))
            np.testing.assert_allclose(head[fc.THETA_NAMES].to_numpy(),
                                       table[fc.THETA_NAMES].to_numpy()[:20])

    def test_reordered_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            table = sample_table(25, start_index=0)
            table = table.iloc[::-1].reset_index(drop=True)
            table.to_csv(path, index=False)
            with self.assertRaises(ppc_run.PpcError):
                ppc_run.load_arm_samples(path, 20, "controllo_ufficiale")

    def test_too_few_samples_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            sample_table(5).to_csv(path, index=False)
            with self.assertRaises(ppc_run.PpcError):
                ppc_run.load_arm_samples(path, 20, "nsf6_ricostruito")

    def test_missing_parameter_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            sample_table(25).drop(columns=[fc.THETA_NAMES[0]]).to_csv(path, index=False)
            with self.assertRaises(ppc_run.PpcError):
                ppc_run.load_arm_samples(path, 20, "nsf6_ricostruito")


class TestSamplingCli(unittest.TestCase):
    def test_samples_argument_requires_arm_equals_path(self):
        parsed = ppc_run.parse_samples(["controllo_ufficiale=/tmp/a.csv",
                                        "nsf6_ricostruito=/tmp/b.csv"])
        self.assertEqual(set(parsed), set(ppc_run.ARMS))
        with self.assertRaises(ppc_run.PpcError):
            ppc_run.parse_samples(["/tmp/a.csv"])

    def test_default_simulation_seeds_are_three_and_distinct(self):
        self.assertEqual(len(ppc_run.DEFAULT_SIM_SEEDS), 3)
        self.assertEqual(len(set(ppc_run.DEFAULT_SIM_SEEDS)), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
