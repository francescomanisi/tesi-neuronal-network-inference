"""Test di gating, ordine dei controlli, gestione errori e contenuto del report."""
import json
import os
import pickle
import sys
import tarfile
import tempfile
import unittest
import zipfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import preflight_posterior  # noqa: E402
import prior_guard  # noqa: E402
import report_posterior  # noqa: E402
import run_pipeline  # noqa: E402
import test_dataset_stage as synthetic  # noqa: E402
import test_prior_guard as fake  # noqa: E402
import train_posterior  # noqa: E402

FEATURES_OK = np.array([24.4, 0.2, 1.5, 1.4, 0.31, 2.0])


def pipeline_args(root, **overrides):
    values = dict(base=root, output=root / "run", archives=root / "ARCHIVES.json",
                  prior=root / "prior.pickle", prior_sha256="0" * 64, spikes=None,
                  chunk_epochs=1, max_rounds=1, early_stopping_patience=1,
                  validation_fraction=0.2, batch_size=8, sample_count=4, sample_seed=1,
                  score_chunk=64, proper_subset=4, selftest_seed=1, seed=1, threads=1,
                  device="cpu", density_estimator="maf", min_train_rows=1,
                  allow_interactive=False, selftest_walltime=300.0, export_walltime=600.0,
                  report_reserve=900.0, stage_min_seconds=60.0)
    values.update(overrides)
    return Namespace(**values)


def write_staged(directory, rows=(40, 12, 12), theta_value=0.5):
    """Split sintetici completi: servono per esercitare i gate prima di sbi."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for name, count in zip(("train", "validation", "test"), rows):
        theta = np.full((count, fc.THETA_DIM), float(theta_value))
        theta += rng.normal(0, 1e-3, theta.shape)
        features = np.tile(FEATURES_OK, (count, 1)) + rng.normal(0, 1e-3, (count, 6))
        np.savez_compressed(directory / (name + ".npz"), theta=theta, features=features,
                            row_id=np.arange(count), batch_seed=np.zeros(count),
                            random_seed=np.zeros(count),
                            group_id=np.zeros(count, dtype=np.uint64))
    return directory


class TestPipelineReport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def make_archives(self):
        payload = b"not-a-real-archive"
        path = self.root / "training.zip"
        path.write_bytes(payload)
        manifest = self.root / "ARCHIVES.json"
        manifest.write_text(json.dumps({
            "training.zip": {"sha256": prior_guard.sha256(path), "bytes": len(payload),
                             "csv": "x.csv", "csv_bytes": 1}}), encoding="utf-8")
        return path, manifest

    # ---------------------------------------------------------------- archivi
    def test_archive_hash_mismatch_is_fatal(self):
        path, manifest = self.make_archives()
        manifest.write_text(json.dumps({
            "training.zip": {"sha256": "0" * 64, "bytes": path.stat().st_size,
                             "csv": "x.csv", "csv_bytes": 1}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            run_pipeline.verify_archives(self.root, manifest)
        manifest.write_text(json.dumps({
            "training.zip": {"sha256": prior_guard.sha256(path), "bytes": path.stat().st_size,
                             "csv": "x.csv", "csv_bytes": 1}}), encoding="utf-8")
        _, ledger = run_pipeline.verify_archives(self.root, manifest)
        self.assertEqual(len(ledger), 1)

    # ---------------------------------------------------------------- ordine
    def test_selftest_gate_precedes_staging(self):
        """Con sbi assente il job si ferma PRIMA dello staging, con codice dedicato."""
        csv_path = self.root / "synthetic.csv"
        synthetic.build_csv(csv_path)
        archive = self.root / "training.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.write(csv_path, "training/synthetic.csv")
        (self.root / "ARCHIVES.json").write_text(json.dumps({
            "training.zip": {"sha256": prior_guard.sha256(archive),
                             "bytes": archive.stat().st_size,
                             "csv": "training/synthetic.csv",
                             "csv_bytes": csv_path.stat().st_size}}), encoding="utf-8")
        prior = self.root / "prior.pickle"
        prior.write_bytes(pickle.dumps(fake.contract_prior()))
        args = pipeline_args(self.root, prior=prior,
                             prior_sha256=prior_guard.sha256(prior), allow_interactive=True)
        code = run_pipeline.execute(args)
        self.assertEqual(code, run_pipeline.EXIT_SELFTEST_FAILED)
        status = json.loads((args.output / "run_status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "failed")
        self.assertIn("sbi", status["exception"].lower())
        self.assertFalse((args.output / "staged").exists(),
                         "lo staging non deve avvenire prima dello smoke test")
        self.assertTrue((args.output / "RAPPORTO.md").is_file())
        self.assertTrue((args.output / "stages" / "selftest.json").is_file(),
                        "lo stadio figlio del selftest deve lasciare uno stato durabile")
        child = json.loads((args.output / "stages" / "selftest.json").read_text(
            encoding="utf-8"))
        self.assertFalse(child["ok"])
        self.assertFalse(child["timed_out"])
        exit_state = json.loads((args.output / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(exit_state["exit_code"], run_pipeline.EXIT_SELFTEST_FAILED)
        self.assertTrue(exit_state["incomplete"])

    def test_failure_without_slurm_is_recorded_and_reported(self):
        _, manifest = self.make_archives()
        args = pipeline_args(self.root, archives=manifest)
        previous = os.environ.pop("SLURM_JOB_ID", None)
        try:
            code = run_pipeline.execute(args)
        finally:
            if previous is not None:
                os.environ["SLURM_JOB_ID"] = previous
        self.assertEqual(code, run_pipeline.EXIT_ERROR)
        status = json.loads((args.output / "run_status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "failed")
        self.assertIn("SLURM", status["exception"])
        exit_state = json.loads((args.output / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(exit_state["exit_code"], run_pipeline.EXIT_ERROR)
        self.assertNotEqual(exit_state["exit_code"], 0)
        self.assertTrue(exit_state["incomplete"])
        self.assertTrue((args.output / "traceback.txt").is_file())
        self.assertTrue((args.output / "RAPPORTO.md").is_file())
        with tarfile.open(args.output /
                          "report_posterior_morfologico_da_condividere.tar.gz") as tar:
            names = tar.getnames()
        self.assertTrue(any(name.endswith("run_status.json") for name in names))

    # ---------------------------------------------------------------- gate
    def test_training_gates_hash_then_support_then_sbi(self):
        staged = write_staged(self.root / "staged")
        prior = self.root / "prior.pickle"
        prior.write_bytes(pickle.dumps(fake.contract_prior()))
        digest = prior_guard.sha256(prior)
        out = self.root / "models"
        common = dict(staged=staged, prior=prior, out=out, chunk_epochs=1, max_rounds=1,
                      early_stopping_patience=1, validation_fraction=0.2, batch_size=8,
                      sample_count=4, score_chunk=64, proper_subset=4, seed=1, threads=1,
                      device="cpu", density_estimator="maf", min_train_rows=1)

        with self.assertRaises(train_posterior.TrainingError) as context:
            train_posterior.execute(Namespace(prior_sha256="0" * 64, **common))
        message = str(context.exception).lower()
        self.assertTrue("hash" in message or "prior" in message, message)
        self.assertFalse((out / "posterior_temporal_4feat").exists())

        (out / "execution.lock").unlink(missing_ok=True)
        with self.assertRaises(train_posterior.TrainingError) as context:
            train_posterior.execute(Namespace(prior_sha256=digest, **common))
        self.assertIn("supporto", str(context.exception).lower())

        wide = fake.FakePrior(fc.THETA_NAMES,
                              [fake.FakeUniform(0.4, 0.6) for _ in fc.THETA_NAMES])
        wide_path = self.root / "wide.pickle"
        wide_path.write_bytes(pickle.dumps(wide))
        (out / "execution.lock").unlink(missing_ok=True)
        with self.assertRaises(Exception) as context:
            train_posterior.execute(Namespace(prior_sha256=prior_guard.sha256(wide_path),
                                              **{**common, "prior": wide_path}))
        self.assertIn("sbi", str(context.exception).lower())
        self.assertFalse((out / "posterior_temporal_4feat" / "posterior.pickle").exists())

    # ---------------------------------------------------------------- report
    def test_report_handles_missing_run_status(self):
        run = self.root / "no_status"
        (run / "provenance").mkdir(parents=True)
        (run / "provenance" / "protected_inputs.json").write_text("{}", encoding="utf-8")
        result = report_posterior.collect(run)
        self.assertTrue(result["run_status_missing"])
        text = (run / "RAPPORTO.md").read_text(encoding="utf-8")
        self.assertIn("unknown_missing_run_status", text)
        self.assertTrue(Path(result["archive"]).is_file())

    def test_heavy_files_are_excluded_from_archive(self):
        run = self.root / "heavy"
        (run / "models" / "posterior_temporal_4feat").mkdir(parents=True)
        (run / "staged").mkdir()
        (run / "run_status.json").write_text(json.dumps({"state": "completed_for_review",
                                                         "exit_code": 0}), encoding="utf-8")
        (run / "models" / "posterior_temporal_4feat" / "posterior.pickle").write_bytes(b"x" * 10)
        (run / "models" / "posterior_temporal_4feat" / "model.json").write_text(
            "{}", encoding="utf-8")
        (run / "staged" / "train.npz").write_bytes(b"x" * 10)
        (run / "models" / "prior_report.json").write_text("{}", encoding="utf-8")
        result = report_posterior.collect(run)
        with tarfile.open(result["archive"]) as tar:
            names = tar.getnames()
        self.assertFalse(any(name.endswith(".pickle") for name in names))
        self.assertFalse(any(name.endswith(".npz") for name in names))
        self.assertTrue(any(name.endswith("model.json") for name in names))
        self.assertIn("esplorativo", (run / "RAPPORTO.md").read_text(encoding="utf-8"))
        self.assertIn("non e un posterior condizionato", (run / "RAPPORTO.md").read_text(
            encoding="utf-8"))

    def test_report_lists_ppc_pending(self):
        run = self.root / "ppc_pending"
        (run / "provenance").mkdir(parents=True)
        (run / "run_status.json").write_text(json.dumps({"state": "completed_for_review",
                                                         "exit_code": 0}), encoding="utf-8")
        report_posterior.collect(run)
        self.assertIn("PPC non eseguito", (run / "RAPPORTO.md").read_text(encoding="utf-8"))

    def test_second_execution_on_same_directory_is_refused(self):
        run = self.root / "locked"
        run.mkdir()
        (run / "execution.lock").write_text("existing\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            run_pipeline.execute(pipeline_args(self.root, output=run))

    # ---------------------------------------------------------------- preflight
    def test_preflight_checks_schema_size_and_target_paths(self):
        base = self.root / "hpc"
        package = base / "pkg"
        package.mkdir(parents=True)
        csv_path = base / "synthetic.csv"
        synthetic.build_csv(csv_path)
        archive = base / "training.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.write(csv_path, "training/synthetic.csv")
        with zipfile.ZipFile(base / "heldout.zip", "w") as handle:
            for member in preflight_posterior.HELDOUT_MEMBERS:
                handle.writestr(member, b"x")
        (package / "ARCHIVES.json").write_text(json.dumps({
            "training.zip": {"sha256": prior_guard.sha256(archive),
                             "bytes": archive.stat().st_size,
                             "csv": "training/synthetic.csv",
                             "csv_bytes": csv_path.stat().st_size}}), encoding="utf-8")
        (package / "SHA256SUMS").write_text("", encoding="utf-8")
        prior = base / "prior.pickle"
        prior.write_bytes(b"prior")
        digest = prior_guard.sha256(prior)

        with self.assertRaises(ValueError):
            preflight_posterior.check(base, package, prior, "0" * 64, check_imports=False,
                                      check_target=False)
        report = preflight_posterior.check(base, package, prior, digest, check_imports=False,
                                           check_target=False)
        self.assertTrue(report["ok"])
        self.assertTrue(report["checks"]["training.zip"]["schema_ok"])

        # percorso del target mancante => rifiuto prima del job
        with self.assertRaises(FileNotFoundError):
            preflight_posterior.check(base, package, prior, digest, check_imports=False,
                                      check_target=True)

        # schema sorgente incompleto => rifiuto prima del job
        broken = base / "broken.csv"
        broken.write_text("burst_interval_mean,other\n1,2\n", encoding="utf-8")
        with zipfile.ZipFile(archive, "w") as handle:
            handle.write(broken, "training/synthetic.csv")
        (package / "ARCHIVES.json").write_text(json.dumps({
            "training.zip": {"sha256": prior_guard.sha256(archive),
                             "bytes": archive.stat().st_size,
                             "csv": "training/synthetic.csv",
                             "csv_bytes": broken.stat().st_size}}), encoding="utf-8")
        with self.assertRaises(ValueError) as context:
            preflight_posterior.check(base, package, prior, digest, check_imports=False,
                                      check_target=False)
        self.assertIn("Schema sorgente incompleto", str(context.exception))


if __name__ == "__main__":
    unittest.main()
