"""Regressioni sulle forme del protocollo, senza torch/sbi.

Bloccano in particolare l'errore per cui la dimensione dei campioni theta veniva
confrontata con la dimensione di x (4 o 6) invece che con i 28 parametri fisici.
"""
import inspect
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import sbi_adapter  # noqa: E402


def fake_signature(*names):
    return inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          default=None if position else inspect.Parameter.empty)
        for position, name in enumerate(names)])


class TestSampleShape(unittest.TestCase):
    def test_theta_dim_is_28_not_x_dim(self):
        good = np.zeros((10, fc.THETA_DIM))
        self.assertTrue(sbi_adapter.validate_sample_shape(good, 10, fc.THETA_DIM))
        for wrong in (4, 6):
            with self.subTest(x_dim=wrong):
                with self.assertRaises(sbi_adapter.ShapeContractError) as context:
                    sbi_adapter.validate_sample_shape(np.zeros((10, wrong)), 10, fc.THETA_DIM)
                self.assertIn("Dimensione theta inattesa", str(context.exception))

    def test_sample_count_and_rank(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.validate_sample_shape(np.zeros((9, fc.THETA_DIM)), 10, fc.THETA_DIM)
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.validate_sample_shape(np.zeros(fc.THETA_DIM), 1, fc.THETA_DIM)

    def test_paired_x_requires_matching_rows(self):
        theta = np.zeros((10, fc.THETA_DIM))
        self.assertTrue(sbi_adapter.validate_paired_x(theta, np.zeros((10, 6))))
        self.assertTrue(sbi_adapter.validate_paired_x(theta, np.zeros((10, 4))))
        with self.assertRaises(sbi_adapter.ShapeContractError) as context:
            sbi_adapter.validate_paired_x(theta, np.zeros((11, 6)))
        self.assertIn("non allineate", str(context.exception))
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.validate_paired_x(theta, np.zeros(6))


class TestSignatureAdaptation(unittest.TestCase):
    def test_condition_kwarg_resolution(self):
        self.assertEqual(sbi_adapter.resolve_condition_kwarg(
            {"input": None, "condition": None}), "condition")
        self.assertEqual(sbi_adapter.resolve_condition_kwarg(
            {"inputs": None, "context": None}), "context")
        self.assertEqual(sbi_adapter.resolve_condition_kwarg({"x": None}), "x")
        self.assertIsNone(sbi_adapter.resolve_condition_kwarg({"input": None}))

    def test_kwargs_are_filtered_by_signature(self):
        signature = fake_signature("training_batch_size", "validation_fraction")
        accepted, dropped = sbi_adapter.filter_supported_kwargs(
            signature, {"training_batch_size": 32, "validation_fraction": 0.1,
                        "not_in_signature": 1})
        self.assertEqual(sorted(accepted), ["training_batch_size", "validation_fraction"])
        self.assertEqual(dropped, ["not_in_signature"])

    def test_subset_indices_deterministic_and_bounded(self):
        first = sbi_adapter.subset_indices(1000, 50, 7)
        second = sbi_adapter.subset_indices(1000, 50, 7)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(len(first), 50)
        self.assertEqual(len(set(first.tolist())), 50)
        self.assertTrue(np.all(np.diff(first) > 0))
        self.assertEqual(len(sbi_adapter.subset_indices(10, 999, 1)), 10)
        self.assertEqual(len(sbi_adapter.subset_indices(10, 0, 1)), 0)

    def test_chunked_estimator_call_shape_is_validated_before_torch(self):
        """Senza sbi la validazione delle coppie scatta prima di qualunque import."""
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.conditional_log_prob_chunked(object(), np.zeros((5, 28)),
                                                     np.zeros((4, 6)))


class TestModelSchema(unittest.TestCase):
    def test_flat_schema_roundtrip(self):
        """Regressione: 'meta' non deve piu essere annidato in model.json."""
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "model"
            payload = {"posterior": {"fake": True}, "prior": None, "density_estimator": None,
                       "name": "prova", "features": fc.FEATURES_6,
                       "theta_order": fc.THETA_NAMES, "standardizer": {"mean": [0.0]},
                       "n_features": 6, "seed": 1}
            meta = sbi_adapter.save_model(directory, payload)
            self.assertEqual(meta["features"], fc.FEATURES_6)
            self.assertNotIn("meta", meta)
            on_disk = json.loads((directory / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["features"], fc.FEATURES_6)
            self.assertEqual(on_disk["name"], "prova")
            self.assertEqual(on_disk["schema_version"], "posterior_morfologico_1")
            self.assertEqual(sbi_adapter.load_meta(directory), on_disk)
            import pickle
            with (directory / "posterior.pickle").open("rb") as handle:
                stored = pickle.load(handle)
            self.assertEqual(sorted(stored), ["posterior", "prior", "schema_version"])

    def test_save_model_skips_weights_without_estimator(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "model"
            sbi_adapter.save_model(directory, {"posterior": 1, "prior": None,
                                               "density_estimator": None,
                                               "features": fc.FEATURES_4})
            self.assertFalse((directory / "density_estimator_state.pt").exists())
            self.assertFalse((directory / "density_estimator.pickle").exists())


if __name__ == "__main__":
    unittest.main()
