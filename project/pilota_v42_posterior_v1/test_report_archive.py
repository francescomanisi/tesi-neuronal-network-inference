#!/usr/bin/env python3
"""Test del report e dell'archivio: lista di permesso, niente raw, niente pesi."""
import json
from pathlib import Path
import tarfile
import unittest

import report_pilota
import testsupport


def build_run(root):
    root = Path(root)
    (root / "code").mkdir(parents=True, exist_ok=True)
    (root / "code" / "example.py").write_text("x = 1\n", encoding="utf-8")
    (root / "phases").mkdir(exist_ok=True)
    (root / "phases" / "training.json").write_text('{"state": "completed"}\n',
                                                  encoding="utf-8")
    (root / "run_status.json").write_text(
        json.dumps({"state": "completed_for_review", "exit_code": 0}) + "\n",
        encoding="utf-8")
    (root / "job_exit.json").write_text(
        json.dumps({"exit_code": 0, "state": "completed_for_review"}) + "\n",
        encoding="utf-8")
    (root / "cohort").mkdir(exist_ok=True)
    (root / "cohort" / "selection.json").write_text(
        json.dumps({"n_cohort": 1024, "n_reuse": 320, "seed": 20261015}) + "\n",
        encoding="utf-8")
    (root / "cohort" / "census.json").write_text(
        json.dumps({"states": {"analyzed": 1000}, "technical_failures": 0}) + "\n",
        encoding="utf-8")
    # roba pesante che NON deve finire nell'archivio
    (root / "cohort" / "riga_0000001").mkdir(parents=True, exist_ok=True)
    (root / "cohort" / "riga_0000001" / "simulation_raw.pickle").write_bytes(b"raw")
    (root / "cohort" / "riga_0000001" / "analysis.json").write_text("{}", encoding="utf-8")
    (root / "models").mkdir(exist_ok=True)
    (root / "models" / "fit1").mkdir(exist_ok=True)
    (root / "models" / "fit1" / "density_estimator.pickle").write_bytes(b"weights")
    (root / "models" / "fit1" / "checkpoints").mkdir(exist_ok=True)
    (root / "models" / "fit1" / "checkpoints" / "state.pt").write_bytes(b"torch")
    (root / "models" / "fit1" / "model.json").write_text("{}", encoding="utf-8")
    (root / "staged").mkdir(exist_ok=True)
    (root / "staged" / "train.npz").write_bytes(b"npz")
    (root / "staged" / "stage_report.json").write_text("{}", encoding="utf-8")
    (root / "brian2_cache").mkdir(exist_ok=True)
    (root / "brian2_cache" / "x.json").write_text("{}", encoding="utf-8")
    return root


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.root = build_run(testsupport.temporary_directory())

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_allow_list_excludes_raw_weights_and_npz(self):
        included, excluded = report_pilota.archive_members(self.root)
        names = [path.as_posix() for path in included]
        self.assertIn("run_status.json", names)
        self.assertIn("cohort/selection.json", names)
        self.assertIn("staged/stage_report.json", names)
        self.assertIn("code/example.py", names)
        for bad in ("simulation_raw.pickle", "density_estimator.pickle", "state.pt",
                    "train.npz", "brian2_cache/x.json",
                    "cohort/riga_0000001/analysis.json"):
            self.assertFalse(any(name.endswith(bad) or bad in name for name in names),
                             bad + " non deve essere incluso")
        reasons = " ".join(item["reason"] for item in excluded)
        self.assertIn("lista di permesso", reasons)

    def test_collect_writes_report_html_and_archive(self):
        result = report_pilota.collect(self.root)
        archive = Path(result["archive"])
        self.assertTrue(archive.is_file())
        self.assertTrue((self.root / "RAPPORTO.md").is_file())
        self.assertTrue((self.root / report_pilota.HTML_NAME).is_file())
        with tarfile.open(archive) as tar:
            members = tar.getnames()
        self.assertFalse(any(name.endswith((".pickle", ".npz", ".pt"))
                             for name in members))
        self.assertFalse(any(name.endswith(report_pilota.ARCHIVE_NAME)
                             for name in members))
        self.assertTrue(any(name.endswith("RAPPORTO.md") for name in members))

    def test_early_failure_exports_worker_diagnostics_without_census(self):
        (self.root / "cohort" / "census.json").unlink()
        folder = self.root / "cohort" / "riga_0000212"
        folder.mkdir()
        for name, content in (("status.json", '{"state":"simulation_error"}'),
                              ("identity_report.json", '{"ok":true}'),
                              ("worker.log", "RecursionError: original traceback")):
            (folder / name).write_text(content, encoding="utf-8")
        logs = self.root / "cohort" / "_logs"
        logs.mkdir()
        (logs / "riga_0000212.log").write_text("worker stderr", encoding="utf-8")
        result = report_pilota.collect(self.root)
        with tarfile.open(result["archive"]) as tar:
            names = tar.getnames()
            for name in ("cohort/riga_0000212/status.json",
                         "cohort/riga_0000212/identity_report.json",
                         "cohort/riga_0000212/worker.log",
                         "cohort/_logs/riga_0000212.log"):
                self.assertIn(report_pilota.ARCHIVE_ROOT + "/" + name, names)
            log = tar.extractfile(report_pilota.ARCHIVE_ROOT +
                                  "/cohort/riga_0000212/worker.log").read()
            self.assertIn(b"RecursionError", log)

    def test_code_cache_is_not_exported(self):
        cache = self.root / "code" / "__pycache__"
        cache.mkdir()
        (cache / "example.pyc").write_bytes(b"cache")
        included, _ = report_pilota.archive_members(self.root)
        self.assertFalse(any("__pycache__" in path.parts for path in included))

    def test_archive_never_contains_itself_when_rerun(self):
        report_pilota.collect(self.root)
        result = report_pilota.collect(self.root)
        with tarfile.open(result["archive"]) as tar:
            members = tar.getnames()
        self.assertEqual([name for name in members
                          if name.endswith(report_pilota.ARCHIVE_NAME)], [])

    def test_report_declares_missing_results(self):
        report_pilota.collect(self.root)
        text = (self.root / "RAPPORTO.md").read_text(encoding="utf-8")
        self.assertIn("Addestramento NSF4", text)
        self.assertIn("PPC", text)
        self.assertIn("blocchi indipendenti di 200.1 s", text)
        self.assertIn("non si trasferisce automaticamente", text)

    def test_missing_run_status_is_declared(self):
        (self.root / "run_status.json").unlink()
        result = report_pilota.collect(self.root)
        self.assertTrue(result["run_status_missing"])
        text = (self.root / "RAPPORTO.md").read_text(encoding="utf-8")
        self.assertIn("unknown_missing_run_status", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
