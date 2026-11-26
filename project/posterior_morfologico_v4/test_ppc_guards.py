"""Il PPC deve rifiutarsi di girare senza prerequisiti: niente stadio finto-pronto."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import simulate_ppc  # noqa: E402


def build_prerequisites(root, with_target=True, with_model=True, with_samples=True):
    root = Path(root)
    samples = root / "samples.csv"
    if with_samples:
        frame = pd.DataFrame([[0.05] * fc.THETA_DIM], columns=fc.THETA_NAMES)
        frame.to_csv(samples, index=False)
    model = root / "models" / "posterior_temporal_4feat"
    model.mkdir(parents=True, exist_ok=True)
    if with_model:
        (model / "posterior.pickle").write_bytes(b"x")
        (model / "density_estimator.pickle").write_bytes(b"x")
    target = root / "target"
    target.mkdir(parents=True, exist_ok=True)
    if with_target:
        for name in ("target.json", "analysis_options.pickle", "pop_rates.pickle",
                     "burst_stats.pickle", "quality_profiles.npz", "quality_summary.json"):
            (target / name).write_bytes(b"x")
    params = root / "params.pickle"
    params.write_bytes(b"x")
    return samples, model, target, params


class TestPpcGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_preflight_reports_every_missing_prerequisite(self):
        samples, model, target, params = build_prerequisites(self.root, with_target=False,
                                                             with_model=False,
                                                             with_samples=False)
        with self.assertRaises(simulate_ppc.PpcUnavailable) as context:
            simulate_ppc.preflight(samples, model, target, params, require_slurm=False)
        message = str(context.exception)
        for token in ("samples_csv", "model_posterior_pickle", "target_target.json"):
            self.assertIn(token, message)

    def test_preflight_accepts_complete_prerequisites_without_simulating(self):
        samples, model, target, params = build_prerequisites(self.root)
        report = simulate_ppc.preflight(samples, model, target, params, require_slurm=False)
        self.assertTrue(report["ok"])
        self.assertFalse(report["simulated"])
        self.assertTrue(report["checks"]["samples_csv_columns_ok"])
        self.assertTrue(report["checks"]["target_quality_profiles.npz"])

    def test_preflight_detects_missing_sample_columns(self):
        samples, model, target, params = build_prerequisites(self.root)
        pd.DataFrame([[1, 2]], columns=["a", "b"]).to_csv(samples, index=False)
        with self.assertRaises(simulate_ppc.PpcUnavailable) as context:
            simulate_ppc.preflight(samples, model, target, params, require_slurm=False)
        self.assertIn("samples_csv_columns", str(context.exception))

    def test_preflight_requires_slurm_inside_the_job(self):
        samples, model, target, params = build_prerequisites(self.root)
        previous = os.environ.pop("SLURM_JOB_ID", None)
        try:
            with self.assertRaises(simulate_ppc.PpcUnavailable) as context:
                simulate_ppc.preflight(samples, model, target, params, require_slurm=True)
        finally:
            if previous is not None:
                os.environ["SLURM_JOB_ID"] = previous
        self.assertIn("slurm_job", str(context.exception))

    def test_run_refuses_outside_slurm(self):
        samples, model, target, params = build_prerequisites(self.root)
        previous = os.environ.pop("SLURM_JOB_ID", None)
        try:
            with self.assertRaises(simulate_ppc.PpcUnavailable):
                simulate_ppc.run(samples, model, target, params, self.root / "ppc", 2, 1,
                                 require_slurm=True)
        finally:
            if previous is not None:
                os.environ["SLURM_JOB_ID"] = previous
        self.assertFalse((self.root / "ppc" / "ppc_report.json").exists())

    def test_seed_key_is_random_seed_not_seed(self):
        """Evidenza dallo schema AutoMIND: params_settings usa random_seed."""
        provenance = (Path(__file__).parent.parent.parent /
                      "outputs/analisi_benchmark_demo2_20260920/report_hpc/provenance/"
                      "params_loaded.txt")
        if provenance.is_file():
            text = provenance.read_text(encoding="utf-8", errors="ignore")
            self.assertIn("'random_seed'", text)
            self.assertNotIn("'params_settings': {'seed'", text)


if __name__ == "__main__":
    unittest.main()
