#!/usr/bin/env python3
"""Test del backend MK1: guardia sull'hash, conversioni di unita, estrazione reale.

L'estrazione vera richiede scipy (rate, prominenze, larghezze) e viene eseguita
dal launcher HPC: qui il test e dichiarato con `skipUnless`.
"""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

import feature_contract as fc
import mk1_backend
import observation
import testsupport

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
PROJECT = Path(__file__).resolve().parent


def synthetic_options(path, **overrides):
    """Dizionario di analisi minimo ma con la stessa struttura di quello reale."""
    settings = {
        "dt_poprate": 0.001, "smooth_std": 0.005, "pop_sampler": {"exc": None},
        "min_burst_height": 1.0, "min_burst_height_ratio": 0.8,
        "min_burst_distance": 0.5, "burst_win": [-0.5, 2.5],
        "burst_wlen": 2.0, "burst_rel_height": 0.95,
    }
    settings.update(overrides)
    payload = {"params_analysis": settings, "params_settings": {"dt": 0.0001}}
    path = Path(path)
    import pickle
    path.write_bytes(pickle.dumps(payload))
    return path


class BackendGuardTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_hash_is_mandatory_and_checked(self):
        options = synthetic_options(self.root / "options.pickle")
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=None)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha="0" * 64)

    def test_unexpected_sampler_is_refused(self):
        options = synthetic_options(self.root / "options.pickle",
                                   pop_sampler={"exc": None, "inh": None})
        digest = mk1_backend.sha256(options)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=digest)

    def test_missing_burst_keys_are_refused(self):
        options = synthetic_options(self.root / "options.pickle")
        import pickle
        payload = pickle.loads(options.read_bytes())
        payload["params_analysis"].pop("burst_wlen")
        options.write_bytes(pickle.dumps(payload))
        digest = mk1_backend.sha256(options)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=digest)

    def test_author_artifact_hash_is_the_documented_one(self):
        self.assertEqual(mk1_backend.AUTHOR_MK1_SHA,
                         "fed9705649ad395e495491f534a94977368fdbc7759495f318f13bc83420f38f")
        self.assertTrue(mk1_backend.AUTHOR_MK1_PATH.endswith(
            "5065886_MK1_params_dict_analysis_updated.pickle"))

    def test_actual_author_key_names_do_not_require_an_invented_alias(self):
        from types import SimpleNamespace
        options = synthetic_options(self.root / "author_keys.pickle")
        backend = mk1_backend.Backend(options,
                                     expected_sha=mk1_backend.sha256(options),
                                     ss=SimpleNamespace())
        self.assertEqual(backend.kwargs["min_burst_distance"], 0.5)
        self.assertNotIn("burst_min_distance", backend.kwargs)

    def test_author_detector_distance_is_not_needed_for_v42_measurements(self):
        import pickle
        from types import SimpleNamespace
        options = synthetic_options(self.root / "measurement_only.pickle")
        payload = pickle.loads(options.read_bytes())
        del payload["params_analysis"]["min_burst_distance"]
        options.write_bytes(pickle.dumps(payload))
        backend = mk1_backend.Backend(options,
                                     expected_sha=mk1_backend.sha256(options),
                                     ss=SimpleNamespace())
        self.assertNotIn("min_burst_distance", backend.kwargs)

    def test_fixture_names_match_the_frozen_author_function_signature(self):
        import ast, pickle
        options = synthetic_options(self.root / "signature.pickle")
        params = pickle.loads(options.read_bytes())["params_analysis"]
        tree = ast.parse((PROJECT / "spikes_summary_official.py").read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "get_popburst_peaks")
        required = [arg.arg for arg in func.args.args[:-len(func.args.defaults)]]
        self.assertTrue(set(required) - {"pop_rate", "fs"} <= set(params))

    def test_frozen_source_hash_matches_the_recorded_manifest(self):
        manifest = json.loads((PROJECT / "FROZEN_SOURCES.json").read_text(
            encoding="utf-8"))
        expected = manifest["copied_verbatim"][mk1_backend.MK1_SOURCE_FILE]["sha256"]
        self.assertEqual(mk1_backend.sha256(PROJECT / mk1_backend.MK1_SOURCE_FILE),
                         expected)

    def test_units_are_normalised_to_seconds(self):
        self.assertEqual(mk1_backend.as_seconds(0.001), 0.001)
        self.assertEqual(mk1_backend.as_seconds(2), 2.0)
        self.assertIsNone(mk1_backend.as_seconds(None))

    def test_millisecond_like_dt_is_refused_instead_of_silently_used(self):
        """dt=1.0 (millisecondi scambiati per secondi) deve essere un errore."""
        options = synthetic_options(self.root / "ms.pickle", dt_poprate=1.0)
        digest = mk1_backend.sha256(options)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=digest)

    def test_millisecond_like_smoothing_is_refused(self):
        options = synthetic_options(self.root / "smooth.pickle", smooth_std=5.0)
        digest = mk1_backend.sha256(options)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=digest)

    def test_non_integer_downsample_is_refused(self):
        options = synthetic_options(self.root / "ratio.pickle", dt_poprate=0.001)
        import pickle
        payload = pickle.loads(options.read_bytes())
        payload["params_settings"]["dt"] = 0.0003
        options.write_bytes(pickle.dumps(payload))
        digest = mk1_backend.sha256(options)
        with self.assertRaises(mk1_backend.BackendError):
            mk1_backend.Backend(options, expected_sha=digest)

    def test_seed_constants_are_declared(self):
        self.assertEqual(mk1_backend.DETECTION_SEED, 20241121)
        self.assertEqual(mk1_backend.MEASURE_SEED, 20261013)

    def test_analysis_noise_is_deterministic(self):
        first = mk1_backend.analysis_noise(16, 7)
        second = mk1_backend.analysis_noise(16, 7)
        np.testing.assert_allclose(first, second)
        self.assertAlmostEqual(float(np.abs(first).max()), 1e-7, delta=1e-7)


class ObservationContractTest(unittest.TestCase):
    def test_simulated_spike_grid_is_declared(self):
        self.assertEqual(observation.SIM_SPIKE_FS, 25000.0)
        self.assertEqual(observation.OBSERVATION_SEED, 20261015)
        self.assertEqual(observation.N_CHANNELS, 60)

    def test_eight_fixed_utsa_inputs_in_order(self):
        entries, source = observation.load_utsa_inputs()
        self.assertEqual(len(entries), 8)
        self.assertTrue(Path(source).name == "UTSA_INPUTS.json")
        self.assertTrue(entries[5]["id"].endswith("Base-04182025-1125_141fb275"))
        self.assertTrue("CGP" in entries[6]["id"])
        self.assertTrue("Bic" in entries[0]["id"])
        self.assertEqual(observation.condition_label(entries[5]["id"]), "Base")
        self.assertEqual(observation.condition_label(entries[6]["id"]), "CGP")
        self.assertEqual(observation.condition_label(entries[0]["id"]), "Bic")

    def test_identity_signature_ignores_seeds_and_sim_time(self):
        params = {"params_settings": {"random_seed": 1, "batch_seed": 2,
                                      "sim_time": 200.1},
                  "params_analysis": {"early_stopped": False},
                  "params_Epop": {"C": 100.0, "g_L": 10.0}}
        other = json.loads(json.dumps(params))
        other["params_settings"]["random_seed"] = 99
        other["params_settings"]["sim_time"] = 200.1
        self.assertEqual(observation.compare_physics(
            observation.identity_signature(params),
            observation.identity_signature(other)), [])
        other["params_Epop"]["g_L"] = 11.0
        self.assertTrue(observation.compare_physics(
            observation.identity_signature(params),
            observation.identity_signature(other)))


@unittest.skipUnless(HAS_SCIPY, "scipy assente: l'estrazione MK1 e HPC-only")
class BackendExtractionTest(unittest.TestCase):
    """Sull'HPC: canali sincronizzati producono feature, canali tonici no."""

    def _channels(self, kind, seed=5):
        rng = np.random.default_rng(seed)
        duration = observation.BENCHMARK_DURATION_S
        trains = []
        for channel in range(60):
            if kind == "synchronized":
                centers = np.arange(5.0, duration - 5.0, 10.0)
                times = np.concatenate([center + rng.normal(0, 0.03, 3)
                                        for center in centers])
            else:
                times = rng.uniform(0, duration, int(3.0 * duration))
            trains.append(np.sort(np.clip(times, 0.0, duration - 1e-9)))
        return trains

    def test_synchronized_channels_are_measured(self):
        options = synthetic_options(testsupport.temporary_directory() / "o.pickle")
        backend = mk1_backend.Backend(options,
                                     expected_sha=mk1_backend.sha256(options))
        record, trace = backend.extract(self._channels("synchronized"),
                                        observation.SIM_SPIKE_FS,
                                        observation.BENCHMARK_DURATION_S)
        self.assertEqual(record["state"], "measured", record["outcome"])
        self.assertTrue(record["detection"]["v42_total"] > 0)
        self.assertEqual(len(trace["rate"]), len(trace["t"]))
        for name in fc.FEATURES_4:
            self.assertIn(name, record["features"])

    def test_tonic_channels_are_a_legitimate_exclusion(self):
        options = synthetic_options(testsupport.temporary_directory() / "o.pickle")
        backend = mk1_backend.Backend(options,
                                     expected_sha=mk1_backend.sha256(options))
        record, _trace = backend.extract(self._channels("tonic"),
                                         observation.SIM_SPIKE_FS,
                                         observation.BENCHMARK_DURATION_S)
        self.assertIn(record["state"], ("no_bursts_legitimate", "insufficient_bursts"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
