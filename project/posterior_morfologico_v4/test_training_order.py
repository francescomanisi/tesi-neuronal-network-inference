"""Il training non campiona e salva i pesi PRIMA dei diagnostici.

Regressioni su due comportamenti del v1: `train_variant` campionava 2000 theta
senza limiti e poi li scartava, e i diagnostici giravano prima del salvataggio.
Qui l'adattatore e' finto: il test non richiede sbi/torch e verifica il comportamento
reale di `train_variant` (ordine di salvataggio, nessun campionamento, metriche
dichiarate).
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import prior_guard  # noqa: E402
import sbi_adapter  # noqa: E402
import test_pipeline_report as helpers  # noqa: E402
import test_prior_guard as fake_prior  # noqa: E402
import train_posterior  # noqa: E402

VARIANT = {"name": "posterior_temporal_4feat", "label": "4 feature temporali",
           "features": fc.FEATURES_4, "seed_offset": 0}


def config_for(out, **overrides):
    values = {"out": out, "seed": 1, "threads": 1, "device": "cpu", "batch_size": 8,
              "chunk_epochs": 1, "max_rounds": 1, "early_stopping_patience": 1,
              "validation_fraction": 0.2, "sample_count": 2000, "score_chunk": 64,
              "proper_subset": 0, "density_estimator": "maf", "progress": None}
    values.update(overrides)
    return values


def fake_train_result(*args, **kwargs):
    return {"posterior": {"fake": "posterior"}, "density_estimator": None,
            "curves": {"best_value": -1.0, "external_declared_split": True},
            "attempt": {"class": "SNPE"}, "sbi_version": "0.22.0-fake",
            "api": {"train": "fake"}}


def zeros_scores(estimator, theta, x, chunk=4096):
    return np.zeros(len(theta)), {"estimator_log_prob_signature": "fake"}


def zeros_prior_log_prob(prior, theta):
    return np.zeros(len(theta))


class TestTrainingOrder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        staged = helpers.write_staged(self.root / "staged")
        self.splits = {}
        for name in ("train", "validation", "test"):
            with np.load(staged / (name + ".npz")) as data:
                self.splits[name] = {key: data[key] for key in data.files}
        self.prior = fake_prior.contract_prior()

    def _patches(self, log_prob_side_effect=zeros_scores):
        return [
            mock.patch.object(sbi_adapter, "train_snpe_external",
                              side_effect=fake_train_result),
            mock.patch.object(sbi_adapter, "conditional_log_prob_chunked",
                              side_effect=log_prob_side_effect),
            mock.patch.object(prior_guard, "prior_log_prob",
                              side_effect=zeros_prior_log_prob),
        ]

    def test_variant_saves_model_and_never_samples(self):
        out = self.root / "models"
        patches = self._patches()
        patches.append(mock.patch.object(
            sbi_adapter, "sample_posterior",
            side_effect=AssertionError("campionamento durante il training")))
        with patches[0], patches[1], patches[2], patches[3]:
            meta = train_posterior.train_variant(VARIANT, self.splits, self.prior,
                                                 config_for(out))
        model_dir = out / VARIANT["name"]
        self.assertTrue((model_dir / "model.json").is_file())
        self.assertTrue((model_dir / "posterior.pickle").is_file())
        metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["proper_posterior_status"], "not_computed")
        self.assertIn("not_computed", metrics["sampling_smoke"])
        self.assertEqual(metrics["sample_count_requested_for_export"], 2000)
        self.assertTrue(metrics["model_saved_before_diagnostics"])
        on_disk = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["metrics"], metrics)
        self.assertTrue(on_disk["diagnostics"]["model_saved_before_diagnostics"])
        self.assertEqual(on_disk["sampling"]["status"], "deferred_to_bounded_export")
        self.assertEqual(meta["metrics"], metrics)

    def test_model_survives_a_failing_diagnostic(self):
        out = self.root / "models_fail"

        def boom(estimator, theta, x, chunk=4096):
            raise RuntimeError("diagnostico fallito")

        patches = self._patches(log_prob_side_effect=boom)
        with patches[0], patches[1], patches[2]:
            with self.assertRaises(RuntimeError):
                train_posterior.train_variant(VARIANT, self.splits, self.prior,
                                              config_for(out))
        model_dir = out / VARIANT["name"]
        self.assertTrue((model_dir / "model.json").is_file(),
                        "i pesi appresi non devono andare persi se un diagnostico fallisce")
        self.assertTrue((model_dir / "posterior.pickle").is_file())
        on_disk = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["metrics"]["status"], "deferred_before_diagnostics")
        self.assertFalse((model_dir / "metrics.json").exists())

    def test_progress_reports_model_saved_before_diagnostics(self):
        out = self.root / "models_progress"
        events = []

        def progress(stage, name=None):
            events.append(stage)

        patches = self._patches()
        with patches[0], patches[1], patches[2]:
            train_posterior.train_variant(VARIANT, self.splits, self.prior,
                                          config_for(out, progress=progress))
        self.assertIn("variant_model_saved", events)
        self.assertIn("variant_diagnostics_done", events)
        self.assertLess(events.index("variant_model_saved"),
                        events.index("variant_diagnostics_done"))


if __name__ == "__main__":
    unittest.main()
