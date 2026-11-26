"""Controllo ufficiale: immutabile, con il PROPRIO preprocessing, mappa unit-cube.

Nessun torch reale: il modulo `testfakes.py` fornisce un doppio tensoriale, cosi la
logica vera di `official_control` viene esercitata senza installare torch.
"""
import os
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import official_control as oc
import testfakes
import testsupport

PACKAGE = Path(__file__).resolve().parent


class TestHashGate(unittest.TestCase):
    def test_hash_is_mandatory_and_mismatch_blocks_unpickling(self):
        import hashlib
        import tempfile
        with tempfile.TemporaryDirectory(dir=testsupport.base_directory()) as tmp:
            target = Path(tmp) / "official.pickle"
            target.write_bytes(pickle.dumps({"names": fc.THETA_NAMES}))
            good = hashlib.sha256(target.read_bytes()).hexdigest()
            with self.assertRaises(oc.OfficialControlError):
                oc.load_official(target, None)
            with self.assertRaises(oc.OfficialControlError):
                oc.load_official(target, "0" * 64)
            payload, observed = oc.load_official(target, good)
            self.assertEqual(observed, good)
            self.assertEqual(payload["names"], fc.THETA_NAMES)

    def test_real_pickle_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=testsupport.base_directory()) as tmp:
            path = Path(tmp) / "posterior.pickle"
            path.write_bytes(pickle.dumps({"names": fc.THETA_NAMES}))
            import hashlib
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            payload, observed = oc.load_official(path, digest)
            self.assertEqual(observed, digest)
            self.assertEqual(payload["names"], fc.THETA_NAMES)


class TestOfficialPreprocessing(unittest.TestCase):
    def test_log10_and_out_of_domain_nan(self):
        transforms = testfakes.official_transforms()
        raw = np.array([24.393750, 0.201014, 1.524269, 1.421244])
        out = oc.apply_official_transform(raw, transforms, fc.FEATURES_4)
        np.testing.assert_allclose(out, np.log10(raw), rtol=0, atol=1e-12)
        below = oc.apply_official_transform(np.array([0.001, 0.2, 1.5, 1.4]), transforms,
                                            fc.FEATURES_4)
        self.assertTrue(np.isnan(below[0]))
        self.assertTrue(np.isfinite(below[1:]).all())

    def test_none_upper_bound_excludes_nothing(self):
        transforms = {"f": [[0.01, None], True]}
        out = oc.apply_official_transform([1e9], transforms, ["f"])
        self.assertAlmostEqual(float(out[0]), 9.0, places=10)

    def test_conditioning_uses_the_models_own_standardizer(self):
        posterior = testfakes.StubPosterior(
            fc.THETA_NAMES, testfakes.official_transforms(),
            mean=np.array([1.0, 2.0, 3.0, 4.0]), std=np.array([2.0, 2.0, 2.0, 2.0]),
            unit_samples=np.zeros((20, fc.THETA_DIM)))
        target = dict(zip(fc.FEATURES_4, [24.393750, 0.201014, 1.524269, 1.421244]))
        with patch.dict(sys.modules, {"torch": testfakes.FakeTorch()}):
            result = oc.condition_official(posterior, target)
        # Lo standardizzatore registrato ha ricevuto ESATTAMENTE i valori trasformati.
        seen = posterior.x_standardizing_func.seen
        self.assertEqual(len(seen), 1)
        # Il doppio tensoriale lavora in float32, come torch reale: tolleranza 1e-6.
        np.testing.assert_allclose(seen[0][0], np.log10(list(target.values())),
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(result["standardized"],
                                   (np.log10(list(target.values())) -
                                    np.array([1.0, 2.0, 3.0, 4.0])) / 2.0)

    def test_out_of_domain_reference_is_an_explicit_error(self):
        posterior = testfakes.StubPosterior(
            fc.THETA_NAMES, testfakes.official_transforms(),
            mean=np.zeros(4), std=np.ones(4), unit_samples=np.zeros((2, fc.THETA_DIM)))
        target = dict(zip(fc.FEATURES_4, [0.001, 0.2, 1.5, 1.4]))
        with patch.dict(sys.modules, {"torch": testfakes.FakeTorch()}):
            with self.assertRaises(oc.OfficialControlError):
                oc.condition_official(posterior, target)


class TestUnitCubeMapping(unittest.TestCase):
    def test_roundtrip_and_bounds(self):
        rng = np.random.default_rng(2026093001)
        minmax = np.column_stack([rng.uniform(-50, 0, fc.THETA_DIM),
                                  rng.uniform(1, 100, fc.THETA_DIM)])
        theta = minmax[:, 0] + (minmax[:, 1] - minmax[:, 0]) * rng.random(
            (50, fc.THETA_DIM))
        unit = oc.physical_to_unit(theta, minmax)
        self.assertTrue(((unit >= 0) & (unit <= 1)).all())
        np.testing.assert_allclose(oc.unit_to_physical(unit, minmax), theta, rtol=1e-12)

    def test_invalid_bounds_are_rejected(self):
        bad = np.zeros((fc.THETA_DIM, 2))
        with self.assertRaises(oc.OfficialControlError):
            oc.physical_to_unit(np.zeros((1, fc.THETA_DIM)), bad)


class TestControlIsImmutable(unittest.TestCase):
    def test_module_never_builds_an_inference_object(self):
        text = (PACKAGE / "official_control.py").read_text(encoding="utf-8")
        for needle in ("import sbi", "SNPE(", "SNLE(", "SNRE(", "optimizer", "backward("):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, text)

    def test_sampling_never_ranks_or_oversamples(self):
        posterior = testfakes.StubPosterior(
            fc.THETA_NAMES, testfakes.official_transforms(),
            mean=np.zeros(4), std=np.ones(4),
            unit_samples=np.linspace(0, 1, 20 * fc.THETA_DIM).reshape(20, fc.THETA_DIM))
        with patch.dict(sys.modules, {"torch": testfakes.FakeTorch()}):
            physical, api = oc.sample_official(posterior, np.zeros((1, 4)), 20,
                                               2026093002)
        self.assertEqual(api["oversample_factor"], 1)
        self.assertIn("nessun ranking", api["ordering"])
        # Ordine di estrazione conservato: nessun riordino per densita o distanza.
        expected = np.linspace(0, 1, 20 * fc.THETA_DIM).reshape(20, fc.THETA_DIM)
        np.testing.assert_allclose(physical, expected)
        self.assertEqual(len(posterior.sample_calls), 1)
        self.assertEqual(posterior.sample_calls[0]["sample_shape"], (20,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
