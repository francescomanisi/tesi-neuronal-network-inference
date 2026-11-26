"""Piano OAT: centro esatto, passi +/-, clamp, omissioni, semi congelati."""
import copy
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import fixture_synthetic as fx
import locale_protocol as lp
import oat_plan as op
import source_guard as sg


class TestCenterSelection(unittest.TestCase):
    def setUp(self):
        self.plan = fx.source_plan_to_memory(None)

    def test_center_by_exact_id_with_28_theta_values(self):
        center, provenance = sg.select_center(self.plan)
        self.assertEqual(center["task"], "pert_c06_s010_0018")
        self.assertEqual(len(center["theta"]), len(fc.THETA_NAMES))
        self.assertEqual(list(center["theta_named"].keys()), list(fc.THETA_NAMES))
        self.assertEqual(provenance["theta_dim"], 28)
        self.assertEqual(center["random_seed"], 161177840)
        self.assertEqual(center["batch_seed"], 1439034059)

    def test_missing_center_is_an_error_not_a_substitution(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"] = [item for item in plan["tasks"]
                         if item["task"] != "pert_c06_s010_0018"]
        with self.assertRaises(sg.SourceGuardError):
            sg.select_center(plan)

    def test_duplicate_center_id_is_an_error(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"].append(copy.deepcopy(plan["tasks"][0]))
        with self.assertRaises(sg.SourceGuardError):
            sg.select_center(plan)

    def test_wrong_theta_length_is_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["tasks"][0]["theta"] = plan["tasks"][0]["theta"][:-1]
        with self.assertRaises(sg.SourceGuardError):
            sg.select_center(plan)


class TestOatConfigs(unittest.TestCase):
    def setUp(self):
        self.center, _ = sg.select_center(fx.source_plan_to_memory(None))
        self.bounds = fx.fixture_bounds()

    def test_two_variants_per_dimension_and_expected_total(self):
        oat = op.build_configs(self.center, self.bounds)
        self.assertEqual(oat["counts"]["requested_variants"], 56)
        self.assertEqual(oat["counts"]["kept_variants"], 56)
        self.assertEqual(oat["counts"]["configs"], 57)
        self.assertEqual(len(oat["variants"]), 56)
        for variant in oat["variants"]:
            self.assertEqual(len(variant["theta"]), 28)
            self.assertEqual(variant["kind"], "variant")
            self.assertIn(variant["direction"], ("minus", "plus"))

    def test_only_one_dimension_changed_and_step_is_prior_width_fraction(self):
        oat = op.build_configs(self.center, self.bounds)
        center_theta = np.asarray(self.center["theta"], dtype=float)
        for variant in oat["variants"]:
            index = variant["dimension_index"] - 1
            theta = np.asarray(variant["theta"], dtype=float)
            changed = np.flatnonzero(theta != center_theta)
            self.assertEqual(changed.tolist(), [index])
            width = self.bounds[index, 1] - self.bounds[index, 0]
            sign = -1.0 if variant["direction"] == "minus" else 1.0
            self.assertAlmostEqual(variant["requested_delta"],
                                   sign * 0.025 * width, places=9)
            self.assertFalse(variant["clamped"])
            self.assertAlmostEqual(variant["actual_delta"],
                                   variant["requested_delta"], places=9)

    def test_center_at_a_bound_omits_the_outward_variant(self):
        bounds = np.tile(np.asarray([-1.0, 1.0]), (28, 1))
        theta = np.zeros(28, dtype=float)
        theta[0] = 1.0     # gia' al bound superiore -> il passo "+" e' nullo
        theta[1] = -1.0    # gia' al bound inferiore -> il passo "-" e' nullo
        center = {"task": "pert_c06_s010_0018", "theta": theta.tolist(),
                  "theta_sha256": sg.theta_sha256(theta), "group": None,
                  "stratum": None, "sigma": None, "center_rank": None,
                  "center_row_id": None, "split_group_key": None,
                  "circuit": 1, "replicate": 1, "features_csv": None}
        oat = op.build_configs(center, bounds)
        omitted = {item["config_id"] for item in oat["shortfalls"]}
        self.assertIn("oat_d01_plus", omitted)
        self.assertIn("oat_d02_minus", omitted)
        self.assertEqual(oat["counts"]["configs"], 55)
        for item in oat["shortfalls"]:
            self.assertEqual(item["actual_delta"], 0.0)
            self.assertIn("clamp", item["reason"])

    def test_no_duplicate_theta_survives_in_the_kept_configs(self):
        # La regola di deduplica (theta duplicata -> variante omessa con motivo)
        # deve lasciare configurazioni con theta tutte distinte.
        oat = op.build_configs(self.center, self.bounds)
        keys = [tuple(config["theta"]) for config in oat["configs"]]
        self.assertEqual(len(keys), len(set(keys)))
        ids = [config["config_id"] for config in oat["configs"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_prior_bounds_check_detects_outside_center(self):
        report = sg.verify_prior_bounds([(self.center["task"], self.center["theta"])],
                                        self.bounds)
        self.assertTrue(report["all_inside"])
        tight = self.bounds.copy()
        tight[0] = [0.0, 0.1]
        self.assertFalse(sg.verify_prior_bounds(
            [(self.center["task"], self.center["theta"])], tight)["all_inside"])


class TestSeedPlans(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        fx.build_reference_run(root / "reference")
        self.source = fx.build_source_plan(root / "source", root / "reference")
        self.multiseed = fx.build_multiseed_run(root / "multiseed",
                                                self.source["plan"])
        self.center, _ = sg.select_center(self.source["plan"])

    def tearDown(self):
        self.tmp.cleanup()

    def _tasks(self):
        oat = op.build_configs(self.center, fx.fixture_bounds())
        source_pairs = sg.source_seed_pairs(self.source["plan"])
        previous = op.previous_multiseed_pairs(self.multiseed["root"],
                                              self.source["plan"])
        forbidden = set(source_pairs) | set(previous["pairs"])
        screening = op.choose_seed_pairs(lp.SCREEN_DESIGN["generator_seed"],
                                         lp.SCREEN_DESIGN["n_pairs"],
                                         forbidden_pairs=forbidden)
        validation_forbidden = forbidden | {
            (pair["random_seed"], pair["batch_seed"]) for pair in screening}
        validation = op.choose_seed_pairs(lp.VALIDATION_DESIGN["generator_seed"],
                                          lp.VALIDATION_DESIGN["n_pairs"],
                                          forbidden_pairs=validation_forbidden)
        return oat, screening, validation, source_pairs, previous

    def test_screening_and_validation_counts_are_within_the_limits(self):
        oat, screening, validation, _source_pairs, _previous = self._tasks()
        tasks = op.build_screening_tasks(oat["configs"], screening)
        counts = op.validate_screening(tasks, oat["configs"], screening)
        self.assertEqual(counts["total"], 57 * 3)
        self.assertLessEqual(counts["total"], 171)
        validation_tasks = op.build_validation_tasks(
            [oat["center"]] + oat["variants"][:3], validation)
        vcounts = op.validate_validation(validation_tasks,
                                         [oat["center"]] + oat["variants"][:3],
                                         validation)
        self.assertEqual(vcounts["total"], 4 * 7)
        self.assertLessEqual(vcounts["total"], 28)
        self.assertLessEqual(counts["total"] + 28, 199)

    def test_pairs_are_deterministic_and_disjoint(self):
        oat, screening, validation, source_pairs, previous = self._tasks()
        again = op.choose_seed_pairs(lp.SCREEN_DESIGN["generator_seed"],
                                     lp.SCREEN_DESIGN["n_pairs"],
                                     forbidden_pairs=set(source_pairs)
                                     | set(previous["pairs"]))
        self.assertEqual(screening, again)
        screening_set = {(pair["random_seed"], pair["batch_seed"])
                         for pair in screening}
        validation_set = {(pair["random_seed"], pair["batch_seed"])
                          for pair in validation}
        self.assertEqual(len(screening_set), 3)
        self.assertEqual(len(validation_set), 7)
        self.assertFalse(screening_set & source_pairs)
        self.assertFalse(screening_set & set(previous["pairs"]))
        self.assertFalse(validation_set & screening_set)
        self.assertFalse(validation_set & source_pairs)

    def test_both_seeds_are_in_every_task_metadata(self):
        oat, screening, _validation, _source_pairs, _previous = self._tasks()
        tasks = op.build_screening_tasks(oat["configs"], screening)
        for item in tasks:
            self.assertIsInstance(item["random_seed"], int)
            self.assertIsInstance(item["batch_seed"], int)

    def test_previous_multiseed_provenance_mismatch_is_rejected(self):
        import json
        from pathlib import Path
        path = Path(self.multiseed["root"]) / "seed_pairs.json"
        payload = json.loads(path.read_text())
        payload["pairs"][0]["random_seed"] = int(payload["pairs"][0]["random_seed"]) + 1
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(op.OatPlanError):
            op.previous_multiseed_pairs(self.multiseed["root"], self.source["plan"])


if __name__ == "__main__":
    unittest.main()
