"""Piano dose-risposta: centro esatto, passi dichiarati, prior, omissioni, semi."""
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


def real_prior_bounds():
    """Bounds reali del prior letti dal contratto documentato del pacchetto."""
    import json
    import re
    from pathlib import Path
    contract = json.loads((Path(__file__).parent / "PRIOR_CONTRACT.json").read_text())
    pairs = re.findall(r"Uniform\(low: ([-0-9.e]+), high: ([-0-9.e]+)\)",
                       contract["distribution"])
    bounds = np.asarray([[float(low), float(high)] for low, high in pairs])
    assert bounds.shape == (28, 2)
    return bounds


def center_like_0018(bounds):
    """Centro a meta' del prior, con `a` GIA' al limite superiore e b come in 0018."""
    theta = bounds.mean(axis=1)
    theta[16] = bounds[16, 1]
    theta[17] = 78.401
    return {"task": "pert_c06_s010_0018", "theta": theta.tolist(),
            "theta_sha256": sg.theta_sha256(theta), "group": None, "stratum": None,
            "sigma": None, "center_rank": None, "center_row_id": None,
            "split_group_key": None, "circuit": 1, "replicate": 1,
            "features_csv": None}


class TestDoseConfigs(unittest.TestCase):
    def setUp(self):
        self.bounds = real_prior_bounds()
        self.center = center_like_0018(self.bounds)

    def test_declared_doses_and_counts(self):
        oat = op.build_configs(self.center, self.bounds)
        self.assertEqual(oat["counts"]["requested_variants"], len(lp.DOSE_CONFIGS))
        self.assertEqual(oat["counts"]["kept_variants"], 15)
        self.assertEqual(oat["counts"]["configs"], 16)
        self.assertEqual(oat["counts"]["outside_prior"], 2)
        self.assertEqual([config["config_id"] for config in oat["variants"]],
                         [item["config_id"] for item in lp.DOSE_CONFIGS])
        for variant in oat["variants"]:
            self.assertEqual(len(variant["theta"]), 28)
            self.assertEqual(variant["kind"], "variant")
            self.assertFalse(variant["clamped"])

    def test_only_declared_dimensions_change_by_prior_width_fractions(self):
        oat = op.build_configs(self.center, self.bounds)
        center_theta = np.asarray(self.center["theta"], dtype=float)
        width = self.bounds[:, 1] - self.bounds[:, 0]
        declared = {item["config_id"]: item for item in lp.DOSE_CONFIGS}
        for variant in oat["variants"]:
            steps = declared[variant["config_id"]]["steps"]
            theta = np.asarray(variant["theta"], dtype=float)
            changed = np.flatnonzero(theta != center_theta).tolist()
            self.assertEqual(changed, sorted(int(dim) - 1 for dim, _ in steps))
            for dim, fraction in steps:
                self.assertAlmostEqual(theta[dim - 1] - center_theta[dim - 1],
                                       fraction * width[dim - 1], places=9)

    def test_outside_prior_only_where_declared(self):
        oat = op.build_configs(self.center, self.bounds)
        for variant in oat["variants"]:
            declared = variant["config_id"].startswith("dose_a_")
            self.assertEqual(variant["outside_prior"], declared, variant["config_id"])
            for step in variant["steps"]:
                inside = (step["prior_bounds"][0] <= step["new_value"]
                          <= step["prior_bounds"][1])
                self.assertEqual(step["outside_prior"], not inside)

    def test_undeclared_exit_from_prior_is_an_error(self):
        bad = [{"config_id": "dose_b_p90", "family": "b", "label": "b +90%",
                "steps": [[18, 0.90]], "outside_prior": False}]
        with self.assertRaises(op.OatPlanError):
            op.build_configs(self.center, self.bounds, dose_configs=bad)
        # una dichiarazione "oltre il prior" che resta dentro non e' un errore,
        # ma l'esito reale resta registrato separatamente dalla dichiarazione
        inside = [{"config_id": "dose_b_p05x", "family": "b", "label": "b +5%",
                   "steps": [[18, 0.05]], "outside_prior": True}]
        variant = op.build_configs(self.center, self.bounds,
                                   dose_configs=inside)["variants"][0]
        self.assertTrue(variant["declared_outside_prior"])
        self.assertFalse(variant["outside_prior"])

    def test_no_duplicate_theta_survives_in_the_kept_configs(self):
        oat = op.build_configs(self.center, self.bounds)
        keys = [tuple(config["theta"]) for config in oat["configs"]]
        self.assertEqual(len(keys), len(set(keys)))
        ids = [config["config_id"] for config in oat["configs"]]
        self.assertEqual(len(ids), len(set(ids)))
        zero = [{"config_id": "dose_b_p00", "family": "b", "label": "b +0%",
                 "steps": [[18, 0.0]], "outside_prior": False}]
        oat = op.build_configs(self.center, self.bounds, dose_configs=zero)
        self.assertEqual([item["config_id"] for item in oat["shortfalls"]],
                         ["dose_b_p00"])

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
        bounds = real_prior_bounds()
        oat = op.build_configs(center_like_0018(bounds), bounds)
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
        self.assertEqual(counts["total"], 16 * 7)
        self.assertLessEqual(counts["total"], lp.SCREEN_DESIGN["max_tasks"])
        validation_tasks = op.build_validation_tasks(
            [oat["center"]] + oat["variants"][:3], validation)
        vcounts = op.validate_validation(validation_tasks,
                                         [oat["center"]] + oat["variants"][:3],
                                         validation)
        self.assertEqual(vcounts["total"], 4 * 7)
        self.assertLessEqual(vcounts["total"], 28)
        self.assertLessEqual(counts["total"] + 28, lp.as_dict()["n_tasks_max"])

    def test_phase_a_pairs_are_the_local_round_validation_pairs(self):
        _oat, screening, _validation, _source_pairs, _previous = self._tasks()
        self.assertEqual([[pair["random_seed"], pair["batch_seed"]]
                          for pair in screening],
                         [list(pair) for pair in lp.SCREEN_DESIGN["expected_pairs"]])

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
        self.assertEqual(len(screening_set), 7)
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
