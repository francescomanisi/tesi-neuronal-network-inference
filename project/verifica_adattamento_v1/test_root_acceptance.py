"""Accettazione: provenienza fallisce chiusa e nessun risultato finito e' toccato."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import oat_selection as sel
import run_locale
import source_guard as sg
import test_local_e2e as tle


class OriginalSettings(unittest.TestCase):
    def test_original_params_match_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            params = root / "params.pickle"
            params.write_bytes(b"original-settings")
            with self.assertRaises(RuntimeError):
                run_locale.verify_original_params(root, params)
            (root / "resume_fingerprint.json").write_text(json.dumps({
                "params": {"sha256": hashlib.sha256(params.read_bytes()).hexdigest()}}))
            self.assertTrue(run_locale.verify_original_params(root, params)["match"])
            params.write_bytes(b"changed-settings")
            with self.assertRaises(RuntimeError):
                run_locale.verify_original_params(root, params)

    def test_retry_preserves_previous_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / "tasks" / "test"
            task.mkdir(parents=True)
            (task / "rate_trace.npz").write_bytes(b"partial-trace")
            entries = run_locale.archive_previous_attempts([{"task": "test"}],
                                                           root / "tasks", root)
            self.assertFalse((task / "rate_trace.npz").exists())
            self.assertEqual((Path(entries[0]["archive"]) / "rate_trace.npz").read_bytes(),
                             b"partial-trace")


class SourceMismatchFailsBeforeSimulation(unittest.TestCase):
    def test_reference_fingerprint_mismatch_stops_before_any_task(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            plan_path = case["source"]["path"]
            plan = json.loads(plan_path.read_text())
            plan["reference_run_fingerprint_sha256"] = "0" * 64
            plan["sha256"] = sg.plan_selfhash(plan)
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            modules = tle.load_fake_modules(case["fake"])
            with self.assertRaises(RuntimeError):
                run_locale.execute(case["args"], modules=modules,
                                   bounds=case["bounds"], env=case["env"],
                                   configs_override=case["configs"])
            self.assertFalse((case["args"].run / "tasks").is_dir())


class SelectionTamperRefusesResume(unittest.TestCase):
    def test_tampered_selection_stops_the_run(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            code = run_locale.execute(args, modules=modules, bounds=case["bounds"],
                                      env=case["env"],
                                      configs_override=case["configs"])
            self.assertEqual(code, 0)
            path = args.run / "selection.json"
            payload = json.loads(path.read_text())
            payload["selected"] = ["oat_d01_minus", "oat_d02_minus", "oat_d01_plus"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            args.resume = True
            with self.assertRaises(sel.SelectionError):
                run_locale.execute(args, modules=modules, bounds=case["bounds"],
                                   env=case["env"],
                                   configs_override=case["configs"])


if __name__ == "__main__":
    unittest.main()
