"""End-to-end con file sintetici: stato finale, archivio, figure, guardie.

La fixture non esegue NESSUNA simulazione: costruisce tracce di rate a mano e la
stessa struttura di file del Job 1. I numeri della fixture non sono misure reali.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in os.sys.path:
    os.sys.path.insert(0, sys_path)

import fixture_synthetic as fx
import run_audit_1b


def digest_tree(root):
    root = Path(root)
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    return out


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, fixture, out_name="out", **kwargs):
        out = self.root / out_name
        rc = run_audit_1b.main([
            "--round-run", str(fixture["round_run"]),
            "--reference-run", str(fixture["reference_run"]),
            "--output", str(out), "--synthetic-fixture"] +
            [item for key, value in kwargs.items()
             for item in ("--" + key.replace("_", "-"), str(value))])
        return rc, out

    def test_clean_fixture_writes_status_report_archive_and_figures(self):
        fixture = fx.build_fixture(self.root / "fixture")
        before = digest_tree(fixture["round_run"])
        real_make_all = run_audit_1b.plots_audit.make_all
        observed = {"non_representative": 0, "representative": 0}

        def inspect_retained_arrays(out, records, joint, reference, examples,
                                    histograms=None):
            for record in records:
                background = record.get("background") or {}
                if record["task"] in examples:
                    observed["representative"] += 1
                    self.assertIsInstance(background.get("window_t"), np.ndarray)
                else:
                    observed["non_representative"] += 1
                    self.assertFalse(any(isinstance(value, np.ndarray)
                                         for value in background.values()))
            return real_make_all(out, records, joint, reference, examples,
                                 histograms=histograms)

        with patch.object(run_audit_1b.plots_audit, "make_all",
                          side_effect=inspect_retained_arrays):
            rc, out = self._run(fixture)
        self.assertGreater(observed["non_representative"], 0)
        self.assertGreater(observed["representative"], 0)
        self.assertIn(rc, (0, 3))
        status = json.loads((out / "audit_status.json").read_text(encoding="utf-8"))
        job_exit = json.loads((out / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "completed_for_review")
        self.assertEqual(job_exit["exit_code"], rc)
        self.assertEqual(job_exit["state"], "completed_for_review")
        self.assertTrue((out / "report_1b_da_condividere.tar.gz").is_file())
        report = (out / "AUDIT_1B.md").read_text(encoding="utf-8")
        self.assertIn("FIXTURE SINTETICA", report)
        self.assertIn("## 1. Audit di riproduzione", report)
        self.assertIn("## 4. Compromessi forma/tempi", report)
        index = json.loads((out / "figures_index.json").read_text(encoding="utf-8"))
        self.assertTrue(index["figures"])
        self.assertEqual(index["spec_problem_count"], 0)
        if index["renderer_available"] == "pillow_fallback":
            self.assertEqual(sorted(index["missing_mandatory"]),
                             ["background_tracce", "pareto_compromessi"])
            self.assertTrue(status["partial"])
        else:
            self.assertEqual(index["missing_mandatory"], [])
        for task in fixture["tasks"][:-1]:
            self.assertTrue((out / "tasks" / task / "audit.json").is_file(), task)
        for name in ("per_task_audit.csv", "joint_rows.csv", "reproduction_rows.csv",
                     "integrity_report.json", "manifest_paths.json",
                     "representatives.json"):
            self.assertTrue((out / name).is_file(), name)
        self.assertEqual(before, digest_tree(fixture["round_run"]),
                         "gli input del run mirato non devono essere modificati")
        summary = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["inputs"]["synthetic_fixture"])
        self.assertEqual(summary["counts"]["processed"], len(fixture["tasks"]))
        self.assertTrue(summary["joint"]["representatives"])

    def test_corrupt_trace_is_recorded_and_other_tasks_still_run(self):
        fixture = fx.build_fixture(self.root / "fixture", corrupt_task="tr_row0001003")
        rc, out = self._run(fixture)
        self.assertEqual(rc, 3)
        integrity = json.loads((out / "integrity_report.json").read_text(
            encoding="utf-8"))
        self.assertEqual(integrity["counts"].get("corrupt"), 1)
        status = json.loads((out / "audit_status.json").read_text(encoding="utf-8"))
        self.assertTrue(any("corrupt" in reason for reason in status["partial_reasons"]))
        summary = json.loads((out / "audit_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["counts"]["processed"], len(fixture["tasks"]))

    def test_output_folder_must_be_disjoint_from_inputs(self):
        fixture = fx.build_fixture(self.root / "fixture")
        rc = run_audit_1b.main(["--round-run", str(fixture["round_run"]),
                                "--reference-run", str(fixture["reference_run"]),
                                "--output", str(fixture["round_run"]),
                                "--synthetic-fixture"])
        self.assertEqual(rc, 2)
        self.assertFalse((fixture["round_run"] / "audit_status.json").exists())

    def test_existing_lock_is_not_clobbered(self):
        fixture = fx.build_fixture(self.root / "fixture")
        out = self.root / "locked"
        out.mkdir()
        lock = out / run_audit_1b.LOCK_NAME
        payload = {"host": "un-altro-host", "pid": 424242, "token": "x", "utc": "now"}
        lock.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        rc = run_audit_1b.main(["--round-run", str(fixture["round_run"]),
                                "--reference-run", str(fixture["reference_run"]),
                                "--output", str(out), "--synthetic-fixture"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(lock.read_text(encoding="utf-8")), payload)
        self.assertFalse((out / "audit_status.json").exists())

    def test_recover_stale_lock_only_same_host_and_dead_pid(self):
        out = self.root / "stale"
        out.mkdir()
        lock = out / run_audit_1b.LOCK_NAME
        lock.write_text(json.dumps({"host": socket.gethostname(), "pid": 999999999,
                                    "token": "y"}) + "\n", encoding="utf-8")
        token = run_audit_1b.acquire_lock(out, recover_stale=True)
        self.assertTrue(token)
        self.assertTrue(lock.is_file())
        self.assertTrue(run_audit_1b.release_lock(out, token))
        self.assertFalse(lock.exists())
        lock.write_text(json.dumps({"host": "un-altro-host", "pid": 1,
                                    "token": "z"}) + "\n", encoding="utf-8")
        with self.assertRaises(run_audit_1b.LockContention):
            run_audit_1b.acquire_lock(out, recover_stale=True)

    def test_soft_deadline_finalizes_a_partial_durable_run(self):
        fixture = fx.build_fixture(self.root / "fixture")
        rc, out = self._run(fixture, deadline_minutes=0)
        self.assertEqual(rc, 3)
        status = json.loads((out / "audit_status.json").read_text(encoding="utf-8"))
        self.assertTrue(any("deadline morbida" in reason
                            for reason in status["partial_reasons"]))
        self.assertEqual(status["state"], "completed_for_review")
        self.assertTrue((out / "report_1b_da_condividere.tar.gz").is_file())
        self.assertEqual(status["archive_state"], "built")

    def test_archive_contains_final_status_before_report(self):
        import tarfile
        fixture = fx.build_fixture(self.root / "fixture")
        _rc, out = self._run(fixture)
        with tarfile.open(out / "report_1b_da_condividere.tar.gz") as tar:
            names = tar.getnames()
        self.assertTrue(any(name.endswith("audit_status.json") for name in names))
        self.assertTrue(any(name.endswith("AUDIT_1B.md") for name in names))
        self.assertTrue(any("/figure/" in name for name in names))

    def test_signal_handler_requests_a_durable_stop(self):
        import signal as signal_module
        out = self.root / "signal_run"
        out.mkdir()
        handler = run_audit_1b.install_signal_handlers(out)
        run_audit_1b._STOP["requested"] = False
        run_audit_1b._STOP["signal"] = None
        handler(signal_module.SIGTERM, None)
        self.assertTrue(run_audit_1b._STOP["requested"])
        self.assertEqual(run_audit_1b._STOP["signal"], "SIGTERM")
        self.assertTrue((out / "signal" / "signal_SIGTERM.json").is_file())
        run_audit_1b._STOP["requested"] = False
        run_audit_1b._STOP["signal"] = None
        signal_module.signal(signal_module.SIGTERM, signal_module.SIG_DFL)


if __name__ == "__main__":
    unittest.main()
