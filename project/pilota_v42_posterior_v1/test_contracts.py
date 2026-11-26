#!/usr/bin/env python3
"""Contratti numerici: dominio, standardizzazione train-only, split, reiezione.

I test che richiedono lo stack scientifico (torch/sbi per la reiezione vera,
scipy per il backend MK1) sono dichiarati con `skipUnless`: localmente non
possono girare, sull'HPC sono obbligatori e vengono eseguiti dal launcher.
"""
import importlib.util
import unittest

import numpy as np

import feature_contract as fc
import prior_guard


def _has(module):
    return importlib.util.find_spec(module) is not None


HAS_SCIPY = _has("scipy")
HAS_TORCH = _has("torch") and _has("sbi")
HAS_MATPLOTLIB = _has("matplotlib")


def in_domain_features(rows=32, seed=3):
    rng = np.random.default_rng(seed)
    values = np.empty((rows, len(fc.FEATURES_4)))
    values[:, 0] = 10.0 + 40.0 * rng.random(rows)
    values[:, 1] = 0.05 + 0.9 * rng.random(rows)
    values[:, 2] = 0.1 + 3.0 * rng.random(rows)
    values[:, 3] = 0.05 + 1.0 * rng.random(rows)
    return values


class FeatureDomainTest(unittest.TestCase):
    def test_features_are_the_four_temporal_ones(self):
        self.assertEqual(fc.FEATURES_4, ["burst_interval_mean", "burst_interval_cv",
                                        "burst_width_mean", "burst_offset_time_mean"])
        self.assertEqual(fc.FEATURES_6[:4], fc.FEATURES_4)

    def test_valid_mask_rejects_zero_and_nonfinite(self):
        values = in_domain_features()
        self.assertTrue(fc.valid_mask(values, fc.FEATURES_4).all())
        broken = values.copy()
        broken[0, 0] = 0.0
        broken[1, 2] = np.nan
        mask = fc.valid_mask(broken, fc.FEATURES_4)
        self.assertFalse(mask[0])
        self.assertFalse(mask[1])
        self.assertTrue(mask[2:].all())

    def test_transform_inverse_roundtrip(self):
        values = in_domain_features()
        transformed = fc.transform(values, fc.FEATURES_4)
        back = fc.inverse(transformed, fc.FEATURES_4)
        np.testing.assert_allclose(back, values, rtol=1e-12, atol=1e-12)

    def test_transform_out_of_domain_is_explicit(self):
        values = in_domain_features()
        values[0, 0] = -1.0
        with self.assertRaises(fc.ContractError):
            fc.transform(values, fc.FEATURES_4)


class TrainOnlyStandardizerTest(unittest.TestCase):
    """La standardizzazione deve dipendere SOLO dal train: nessuna perdita."""

    def test_statistics_do_not_change_when_other_splits_change(self):
        train = in_domain_features(rows=64, seed=11)
        other = in_domain_features(rows=16, seed=12) * 3.0
        mean_a, std_a = fc.fit_standardizer(fc.transform(train, fc.FEATURES_4))
        mean_b, std_b = fc.fit_standardizer(fc.transform(train, fc.FEATURES_4))
        np.testing.assert_allclose(mean_a, mean_b)
        np.testing.assert_allclose(std_a, std_b)
        scaled_train = fc.standardize(fc.transform(train, fc.FEATURES_4), mean_a, std_a)
        scaled_other = fc.standardize(fc.transform(other, fc.FEATURES_4), mean_a, std_a)
        self.assertAlmostEqual(float(scaled_train.mean()), 0.0, places=10)
        self.assertGreater(float(np.abs(scaled_other).max()), 1.0)

    def test_constant_column_is_an_explicit_error(self):
        train = in_domain_features(rows=8)
        train[:, 1] = 0.5
        with self.assertRaises(fc.ContractError):
            fc.fit_standardizer(fc.transform(train, fc.FEATURES_4))


class SplitTest(unittest.TestCase):
    def test_split_is_stable_and_from_theta_bits(self):
        theta = np.random.default_rng(5).random(fc.THETA_DIM)
        same = np.asarray(theta, dtype=np.float64).copy()
        self.assertEqual(fc.split_of(theta), fc.split_of(same))
        digest = fc.group_key(theta)
        self.assertEqual(len(digest), 32)

    def test_different_theta_can_land_in_different_splits(self):
        rng = np.random.default_rng(9)
        splits = {fc.split_of(rng.random(fc.THETA_DIM)) for _ in range(200)}
        self.assertGreater(len(splits), 1)


class PriorGuardContractTest(unittest.TestCase):
    def test_hash_is_mandatory(self):
        with self.assertRaises(prior_guard.PriorError):
            prior_guard.load_prior(__file__, expected_sha256=None, require_match=True)

    def test_wrong_hash_is_refused(self):
        with self.assertRaises(prior_guard.PriorError):
            prior_guard.load_prior(__file__, expected_sha256="0" * 64,
                                   require_match=True)

    def test_theta_names_are_frozen(self):
        self.assertEqual(len(fc.THETA_NAMES), 28)
        self.assertIn("params_net.exc_prop", fc.THETA_NAMES)
        self.assertEqual(len(set(fc.THETA_NAMES)), 28)


@unittest.skipUnless(HAS_TORCH, "torch/sbi assenti: la reiezione vera e HPC-only")
class BoxRejectionContractTest(unittest.TestCase):
    """Sull'HPC: la reiezione non deve mai tagliare un campione."""

    def test_rejection_fails_instead_of_clipping(self):
        import torch

        import sample_export

        class FrozenEstimator:
            """Proposal che esce sempre dal cubo: nessun campione accettabile."""

            def sample(self, num_samples, context=None):  # noqa: D401
                return torch.full((1, int(num_samples), fc.THETA_DIM), 5.0)

        with self.assertRaises(sample_export.ExportError):
            sample_export.draw_box_rejected(FrozenEstimator(),
                                           torch.zeros(1, len(fc.FEATURES_4)), 4, 1,
                                           torch, max_proposals=64, batch=16)

    def test_rejection_accepts_only_inside_unit_cube(self):
        import torch

        import sample_export

        class MixedEstimator:
            def __init__(self):
                self.toggle = False

            def sample(self, num_samples, context=None):
                self.toggle = not self.toggle
                value = 0.5 if self.toggle else 2.0
                return torch.full((1, int(num_samples), fc.THETA_DIM), value)

        unit, detail = sample_export.draw_box_rejected(
            MixedEstimator(), torch.zeros(1, len(fc.FEATURES_4)), 6, 1, torch,
            max_proposals=64, batch=8)
        self.assertTrue(((unit >= 0.0) & (unit <= 1.0)).all())
        self.assertFalse(detail["clipping_applied"])
        self.assertTrue(detail["rejection_sampling"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
