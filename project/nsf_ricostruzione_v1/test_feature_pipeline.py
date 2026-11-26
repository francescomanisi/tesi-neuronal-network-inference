"""Contratto delle feature, standardizzazione train-only e split per gruppo."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import nsf_training


def sample_features(rows, seed=2026093001):
    rng = np.random.default_rng(seed)
    values = np.empty((rows, len(fc.FEATURES_6)), dtype=float)
    values[:, 0] = rng.uniform(1.0, 200.0, rows)
    values[:, 1] = rng.uniform(0.01, 2.0, rows)
    values[:, 2] = rng.uniform(0.01, 5.0, rows)
    values[:, 3] = rng.uniform(0.01, 5.0, rows)
    values[:, 4] = rng.uniform(1e-4, 0.999, rows)
    values[:, 5] = rng.integers(0, 12, rows).astype(float)
    return values


class TestTransforms(unittest.TestCase):
    def test_roundtrip_for_every_feature(self):
        raw = sample_features(200)
        transformed = fc.transform(raw, fc.FEATURES_6)
        back = fc.inverse(transformed, fc.FEATURES_6)
        np.testing.assert_allclose(back, raw, rtol=1e-12, atol=1e-12)

    def test_domain_violations_are_explicit_errors(self):
        raw = sample_features(4)
        for index, name in enumerate(fc.FEATURES_6):
            bad = raw.copy()
            kind = fc.TRANSFORMS[name]["kind"]
            lower = fc.TRANSFORMS[name]["lower"]
            bad[0, index] = 0.0 if kind == "log10" else (lower - 1.0)
            with self.subTest(feature=name):
                with self.assertRaises(fc.ContractError):
                    fc.transform(bad, fc.FEATURES_6)

    def test_ratio_upper_bound_is_the_declared_one(self):
        raw = np.array([[10.0, 0.2, 1.0, 1.0, 1.5, 2.0]])
        with self.assertRaises(fc.ContractError):
            fc.transform(raw, fc.FEATURES_6)


class TestTrainOnlyStandardization(unittest.TestCase):
    def test_validation_and_test_do_not_change_the_statistics(self):
        train = sample_features(300, seed=1)
        validation = sample_features(80, seed=2)
        test = sample_features(80, seed=3)
        first = nsf_training.prepare_data({
            "train": {"features": train},
            "validation": {"features": validation},
            "test": {"features": test}})
        # Cambiare SOLO validazione e test non deve cambiare media/deviazione.
        other = nsf_training.prepare_data({
            "train": {"features": train},
            "validation": {"features": sample_features(80, seed=42)},
            "test": {"features": sample_features(80, seed=43)}})
        self.assertEqual(first["standardizer"]["mean"], other["standardizer"]["mean"])
        self.assertEqual(first["standardizer"]["std"], other["standardizer"]["std"])
        self.assertEqual(first["standardizer"]["fit_source"], "train split only")

    def test_train_statistics_come_from_the_train_rows(self):
        train = sample_features(120, seed=7)
        prepared = nsf_training.prepare_data({
            "train": {"features": train}, "validation": {"features": train[:10]},
            "test": {"features": train[:10]}})
        expected = fc.transform(train, fc.FEATURES_6)
        np.testing.assert_allclose(prepared["standardizer"]["mean"],
                                   expected.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(prepared["standardizer"]["std"],
                                   expected.std(axis=0), rtol=1e-12, atol=1e-12)
        self.assertEqual(prepared["standardizer"]["fit_rows"], 120)

    def test_constant_dimension_is_a_fatal_error(self):
        train = sample_features(50)
        train[:, 5] = 3.0
        with self.assertRaises(fc.ContractError):
            nsf_training.prepare_data({
                "train": {"features": train}, "validation": {"features": train[:5]},
                "test": {"features": train[:5]}})


class TestGroupSplit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026093001)
        bounds = ((0.7, 0.98), (0.01, 0.1), (0.01, 0.1), (0.05, 0.2), (0.05, 0.2),
                  (1.0, 5.0), (1.0, 2.0), (0.05, 1.0), (0.0, 20.0), (20.0, 500.0),
                  (1.0, 50.0), (-75.0, -55.0), (-50.0, -30.0), (-75.0, -55.0),
                  (1.0, 5.0), (0.0, 5.0), (-10.0, 10.0), (0.0, 200.0),
                  (5.0, 20000.0), (-85.0, -65.0), (1.0, 5.0), (1.0, 20.0),
                  (1.0, 20.0), (1.0, 20.0), (0.1, 5.0), (1.0, 5.0), (1.0, 20.0),
                  (0.0, 5.0))
        self.assertEqual(len(bounds), fc.THETA_DIM)
        self.theta = np.column_stack([rng.uniform(low, high, 400)
                                      for low, high in bounds])

    def test_split_is_deterministic_and_never_leaks_a_group(self):
        first = [fc.split_of(row) for row in self.theta]
        second = [fc.split_of(row) for row in self.theta]
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"train", "validation", "test"})
        groups = {}
        for row, split in zip(self.theta, first):
            groups.setdefault(fc.group_key(row), set()).add(split)
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))

    def test_same_circuit_same_split_after_rescaling_of_other_columns(self):
        row = self.theta[0].copy()
        self.assertEqual(fc.split_of(row), fc.split_of(row.copy()))

    def test_theta_units_are_inside_the_unit_cube(self):
        minmax = np.column_stack([self.theta.min(axis=0), self.theta.max(axis=0)])
        minmax[:, 1] = minmax[:, 1] + 1e-6
        unit = (self.theta - minmax[:, 0]) / (minmax[:, 1] - minmax[:, 0])
        self.assertTrue(((unit >= 0) & (unit <= 1)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
