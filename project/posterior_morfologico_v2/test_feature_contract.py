"""Test del contratto congelato: ordine, domini, trasformazioni, split."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402


class TestContract(unittest.TestCase):
    def test_theta_and_feature_order(self):
        self.assertEqual(fc.THETA_DIM, 28)
        self.assertEqual(len(fc.FEATURES_6), 6)
        self.assertEqual(fc.FEATURES_6[:4], fc.FEATURES_4)
        self.assertEqual(fc.FEATURES_6[4:], fc.FEATURES_MORPH)
        self.assertEqual(list(fc.TRANSFORMS), fc.FEATURES_6)

    def test_transform_inverse_roundtrip(self):
        raw = np.array([[24.4, 0.201, 1.52, 1.42, 0.31, 1.7],
                        [10.0, 0.001, 0.9, 0.2, 0.0001, 0.0]])
        transformed = fc.transform(raw, fc.FEATURES_6)
        back = fc.inverse(transformed, fc.FEATURES_6)
        self.assertTrue(np.allclose(back, raw, rtol=1e-12, atol=1e-12))
        self.assertAlmostEqual(transformed[0, 0], math.log10(24.4), places=12)
        self.assertEqual(transformed[1, 5], 0.0)  # identity sui sottopicchi

    def test_domain_rejection(self):
        good = np.array([[24.4, 0.2, 1.5, 1.4, 0.3, 2.0]])
        self.assertTrue(fc.valid_mask(good, fc.FEATURES_6)[0])
        cases = {
            "zero_cv": [[24.4, 0.0, 1.5, 1.4, 0.3, 2.0]],
            "small_interval": [[0.005, 0.2, 1.5, 1.4, 0.3, 2.0]],
            "ratio_above_one": [[24.4, 0.2, 1.5, 1.4, 1.5, 2.0]],
            "negative_subpeaks": [[24.4, 0.2, 1.5, 1.4, 0.3, -0.1]],
            "nan": [[24.4, 0.2, 1.5, 1.4, np.nan, 2.0]],
        }
        for name, row in cases.items():
            with self.subTest(name=name):
                self.assertFalse(fc.valid_mask(np.asarray(row, dtype=float),
                                               fc.FEATURES_6)[0])
                with self.assertRaises(fc.ContractError):
                    fc.transform(np.asarray(row, dtype=float), fc.FEATURES_6)

    def test_standardizer_fails_on_constant_dimension(self):
        constant = np.ones((10, 3))
        with self.assertRaises(fc.ContractError):
            fc.fit_standardizer(constant)
        varying = np.vstack([np.zeros(3), np.ones(3), np.full(3, 2.0)])
        mean, std = fc.fit_standardizer(varying)
        self.assertTrue(np.allclose(mean, 1.0))
        self.assertTrue(np.isfinite(std).all() and (std > 0).all())

    def test_split_is_deterministic_and_grouped(self):
        rng = np.random.default_rng(7)
        theta = rng.normal(size=(200, fc.THETA_DIM))
        first = [fc.split_of(row) for row in theta]
        second = [fc.split_of(row) for row in theta]
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"train", "validation", "test"})
        # la stessa riga ripetuta cade sempre nello stesso split
        self.assertEqual(fc.split_of(theta[3]), fc.split_of(theta[3].copy()))
        # perturbare un parametro cambia gruppo potenzialmente, ma la chiave resta stabile
        digests = {fc.group_key(row) for row in theta}
        self.assertEqual(len(digests), len(theta))
        with self.assertRaises(fc.ContractError):
            fc.split_of(np.full(fc.THETA_DIM, np.nan))

    def test_screening_error_scales(self):
        target = np.array([24.4, 0.2, 1.5, 1.4, 0.3, 2.0])
        same = fc.screening_error(target[None, :], fc.FEATURES_6, target)
        self.assertTrue(np.allclose(same, 0.0))
        doubled = target.copy()
        doubled[0] *= 1.25
        value = fc.screening_error(doubled[None, :], fc.FEATURES_6, target)[0, 0]
        self.assertAlmostEqual(value, 1.0, places=12)
        shifted = target.copy()
        shifted[4] += 0.1
        self.assertAlmostEqual(
            fc.screening_error(shifted[None, :], fc.FEATURES_6, target)[0, 4], 1.0, places=12)
        shifted = target.copy()
        shifted[5] += 1.0
        self.assertAlmostEqual(
            fc.screening_error(shifted[None, :], fc.FEATURES_6, target)[0, 5], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
