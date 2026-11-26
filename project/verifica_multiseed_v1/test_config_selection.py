"""Selezione per ID esatto: univocita', 28 nomi/ordine theta, bounds del prior."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_selection as cs
import feature_contract as fc
import fixture_synthetic as fx


class TestConfigSelection(unittest.TestCase):
    def setUp(self):
        self.plan = fx.source_plan_to_memory()

    def test_three_configs_by_exact_id_with_28_theta_values(self):
        configs, provenance = cs.select_configurations(self.plan)
        self.assertEqual([config["task"] for config in configs],
                         ["pert_c05_s005_0013", "pert_c06_s010_0018",
                          "tr_row0887497"])
        for config in configs:
            self.assertEqual(len(config["theta"]), len(fc.THETA_NAMES))
            self.assertEqual(list(config["theta_named"].keys()),
                             list(fc.THETA_NAMES))
            self.assertIsInstance(config["random_seed"], int)
        self.assertEqual(provenance["theta_dim"], 28)
        self.assertEqual(len(provenance["selected_ids"]), 3)

    def test_missing_id_is_an_error_not_a_substitution(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"] = [item for item in plan["tasks"]
                         if item["task"] != "pert_c06_s010_0018"]
        with self.assertRaises(cs.ConfigSelectionError) as context:
            cs.select_configurations(plan)
        self.assertIn("pert_c06_s010_0018", str(context.exception))

    def test_duplicate_id_is_an_error(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"].append(copy.deepcopy(plan["tasks"][0]))
        with self.assertRaises(cs.ConfigSelectionError):
            cs.select_configurations(plan)

    def test_wrong_theta_length_is_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"][0]["theta"] = plan["tasks"][0]["theta"][:-1]
        with self.assertRaises(cs.ConfigSelectionError):
            cs.select_configurations(plan)

    def test_prior_bounds_check_detects_outside_theta(self):
        configs, _ = cs.select_configurations(self.plan)
        bounds = fx.fixture_bounds()
        self.assertTrue(cs.verify_prior_bounds(configs, bounds)["all_inside"])
        tight = bounds.copy()
        tight[0] = [0.0, 0.1]
        report = cs.verify_prior_bounds(configs, tight)
        self.assertFalse(report["all_inside"])
        self.assertGreater(report["n_outside"], 0)

    def test_seeds_come_from_the_plan_metadata(self):
        configs, _ = cs.select_configurations(self.plan)
        by_id = {config["task"]: config for config in configs}
        self.assertEqual(by_id["pert_c05_s005_0013"]["random_seed"], 1173050653)
        self.assertEqual(by_id["pert_c05_s005_0013"]["batch_seed"], 1938797052)
        self.assertEqual(by_id["tr_row0887497"]["random_seed"], 1251094)
        self.assertEqual(by_id["tr_row0887497"]["batch_seed"], 3613128)


if __name__ == "__main__":
    unittest.main()
