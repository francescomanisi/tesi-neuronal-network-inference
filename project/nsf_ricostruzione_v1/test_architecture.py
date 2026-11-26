"""Architettura NSF: cio che e osservato, cio che e derivato, cio che e scelto."""
import inspect
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import nsf_builder as nb

PACKAGE = Path(__file__).resolve().parent
AUDIT = PACKAGE.parents[1] / "outputs" / "allineamento_v2_review" / "audit.json"


class TestNumBinsDerivation(unittest.TestCase):
    def test_406_means_ten_bins_for_28_parameters(self):
        self.assertEqual(nb.infer_num_bins(406, 28), 10)

    def test_implausible_widths_are_rejected(self):
        with self.assertRaises(nb.ArchitectureError):
            nb.infer_num_bins(400, 28)
        with self.assertRaises(nb.ArchitectureError):
            nb.infer_num_bins(406, 27)

    def test_real_audit_repr_is_the_source(self):
        if not AUDIT.is_file():
            self.skipTest("audit.json non presente in questo ambiente")
        text = AUDIT.read_text(encoding="utf-8")
        derived = nb.architecture_from_audit(text)
        self.assertEqual(derived["num_transforms"], 5)
        self.assertEqual(derived["num_lu_blocks"], 5)
        self.assertEqual(derived["coupling_final_layer_out_features"], 406)
        self.assertEqual(derived["coupling_final_layer_in_features"], 50)
        self.assertEqual(derived["embedding_input_dim"], 4)
        self.assertEqual(derived["embedding_first_hidden"], 100)
        self.assertEqual(derived["num_bins"], 10)
        self.assertEqual(derived["theta_dim"], fc.THETA_DIM)

    def test_missing_repr_is_not_silently_accepted(self):
        with self.assertRaises(nb.ArchitectureError):
            nb.architecture_from_audit("Flow() senza dettagli")


class TestPlan(unittest.TestCase):
    def test_plan_matches_the_observed_checkpoint_and_the_six_inputs(self):
        plan = nb.architecture_plan()
        self.assertEqual(plan["model"], "nsf")
        self.assertEqual(plan["hidden_features"], 50)
        self.assertEqual(plan["num_transforms"], 5)
        self.assertEqual(plan["num_bins"], 10)
        self.assertEqual(plan["z_score_theta"], "none")
        self.assertEqual(plan["z_score_x"], "none")
        self.assertEqual(plan["embedding_net_kwargs"],
                         {"input_dim": 6, "output_dim": 25, "num_layers": 2,
                          "num_hiddens": 100})
        self.assertNotIn("sigmoid_theta", plan)

    def test_unknown_arguments_are_dropped_and_reported_not_ignored(self):
        def fake_posterior_nn(model, z_score_theta=None, z_score_x=None,
                              hidden_features=50, num_transforms=5, num_bins=10,
                              embedding_net=None, num_components=10):
            return None

        plan = nb.architecture_plan()
        desired = dict(plan, sigmoid_theta=True)
        record = nb.builder_signature_record(desired, fake_posterior_nn)
        self.assertEqual(record["dropped"], ["sigmoid_theta"])
        self.assertFalse(record["all_plan_arguments_supported"])
        record_ok = nb.builder_signature_record(plan, fake_posterior_nn)
        self.assertEqual(record_ok["dropped"], [])
        self.assertTrue(record_ok["all_plan_arguments_supported"])

    def test_expected_final_layer_width_follows_from_the_plan(self):
        plan = nb.architecture_plan()
        expected = (fc.THETA_DIM // 2) * (3 * plan["num_bins"] - 1)
        self.assertEqual(expected, 406)


class TestContractCheck(unittest.TestCase):
    def summary(self, **overrides):
        summary = {"coupling_transforms": 5, "lu_transforms": 5,
                   "coupling_final_layer_in_features": 50, "coupling_final_layer_out_features": 406,
                   "coupling_initial_layer_in_features": 39,
                   "embedding_modules": 1, "embedding_output_dim": 25,
                   "embedding_input_dim": 6, "embedding_first_hidden": 100,
                   "residual_blocks": 10, "repr": "Linear(in_features=100, "
                   "out_features=25)"}
        summary.update(overrides)
        return summary

    def test_matching_summary_passes(self):
        expected = nb.assert_flow_contract(self.summary(), 6)
        self.assertEqual(expected["coupling_final_layer_out_features"], 406)

    def test_shape_mismatch_is_an_error(self):
        for key, value in (("coupling_transforms", 4), ("coupling_final_layer_out_features", 400),
                           ("embedding_input_dim", 4), ("residual_blocks", 8),
                           ("lu_transforms", 9)):
            with self.subTest(key=key):
                with self.assertRaises(nb.ArchitectureError):
                    nb.assert_flow_contract(self.summary(**{key: value}), 6)

    def test_embedding_width_of_six_features_is_required(self):
        with self.assertRaises(nb.ArchitectureError):
            nb.assert_flow_contract(self.summary(embedding_input_dim=4), 6)


class TestBuilderCall(unittest.TestCase):
    """La chiamata reale a `posterior_nn` e verificata con un doppio di sbi."""

    def fake_modules(self, recorded):
        class FakeEmbedding:
            def __init__(self, **kwargs):
                recorded["embedding"] = kwargs

        def posterior_nn(model, z_score_theta=None, z_score_x=None, hidden_features=50,
                         num_transforms=5, num_bins=10, embedding_net=None,
                         num_components=10):
            recorded["call"] = {"model": model, "z_score_theta": z_score_theta,
                                "z_score_x": z_score_x,
                                "hidden_features": hidden_features,
                                "num_transforms": num_transforms, "num_bins": num_bins,
                                "embedding_net": embedding_net}
            return "builder"

        sbi = types.ModuleType("sbi")
        utils = types.ModuleType("sbi.utils")
        utils.get_nn_models = types.SimpleNamespace(posterior_nn=posterior_nn)
        neural = types.ModuleType("sbi.neural_nets")
        embedding_nets = types.ModuleType("sbi.neural_nets.embedding_nets")
        embedding_nets.FCEmbedding = FakeEmbedding
        return {"torch": types.SimpleNamespace(float32="float32"), "sbi": sbi,
                "sbi.utils": utils, "sbi.neural_nets": neural,
                "sbi.neural_nets.embedding_nets": embedding_nets}

    def test_posterior_nn_is_called_without_undocumented_arguments(self):
        recorded = {}
        with patch.dict(sys.modules, self.fake_modules(recorded)):
            builder, record = nb.build_posterior_nn()
        self.assertEqual(builder, "builder")
        self.assertEqual(recorded["embedding"],
                         {"input_dim": 6, "output_dim": 25, "num_layers": 2,
                          "num_hiddens": 100})
        self.assertEqual(recorded["call"]["model"], "nsf")
        self.assertEqual(recorded["call"]["z_score_theta"], "none")
        self.assertEqual(recorded["call"]["z_score_x"], "none")
        self.assertEqual(recorded["call"]["hidden_features"], 50)
        self.assertEqual(recorded["call"]["num_transforms"], 5)
        self.assertEqual(recorded["call"]["num_bins"], 10)
        self.assertIn("embedding_net", recorded["call"])
        self.assertFalse(record["prior_passed_to_posterior_nn"])
        self.assertEqual(record["dropped"], [])

    def test_plan_arguments_missing_from_the_signature_are_a_hard_error(self):
        def narrow_posterior_nn(model):
            return "builder"

        modules = self.fake_modules({})
        modules["sbi.utils"].get_nn_models = types.SimpleNamespace(
            posterior_nn=narrow_posterior_nn)
        with patch.dict(sys.modules, modules):
            with self.assertRaises(nb.ArchitectureError):
                nb.build_posterior_nn()


if __name__ == "__main__":
    unittest.main(verbosity=2)
