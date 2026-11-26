"""Percorsi di fallimento: timeout reale, early/missing, guardie di resume, JSON."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json_safe
import pool_runner
import run_multiseed


class TestTimeout(unittest.TestCase):
    def test_pool_timeout_is_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)

            def command(task_id, payload):
                return [sys.executable, "-c", "import time; time.sleep(30)"]

            results = pool_runner.run_pool([("task_timeout", {})], command,
                                           tmp / "logs", workers=1,
                                           per_task_timeout=1.0, grace_s=1.0)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["state"], "timeout")
            self.assertEqual(results[0]["task"], "task_timeout")


class TestTaskClassification(unittest.TestCase):
    def test_early_missing_and_failed_are_split_without_silent_skip(self):
        with tempfile.TemporaryDirectory() as name:
            tasks_dir = Path(name)
            (tasks_dir / "early").mkdir(parents=True)
            (tasks_dir / "early" / "analysis.json").write_text(
                json.dumps({"state": "early_stopped"}), encoding="utf-8")
            (tasks_dir / "early" / "status.json").write_text(
                json.dumps({"state": "early_stopped"}), encoding="utf-8")
            (tasks_dir / "failed").mkdir(parents=True)
            (tasks_dir / "failed" / "status.json").write_text(
                json.dumps({"state": "simulation_error"}), encoding="utf-8")
            (tasks_dir / "missing").mkdir(parents=True)
            tasks = [{"task": "early"}, {"task": "failed"}, {"task": "missing"}]
            done, pending = run_multiseed.completed_tasks(tasks, tasks_dir)
            self.assertEqual(done, [("early", "early_stopped")])
            self.assertEqual([item["task"] for item in pending], ["failed", "missing"])

    def test_analysis_state_takes_precedence_over_status(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "task"
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"state": "analyzing"}),
                                                encoding="utf-8")
            (folder / "analysis.json").write_text(json.dumps({"state": "analyzed"}),
                                                  encoding="utf-8")
            state, _status, _analysis = run_multiseed.task_state(folder)
            self.assertEqual(state, "analyzed")


class TestResumeGuard(unittest.TestCase):
    def test_changed_plan_sha_refuses_resume_without_touching_state(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            (run / "plan.json").write_text(json.dumps({"sha256": "aaa"}) + "\n",
                                           encoding="utf-8")
            (run / "run_status.json").write_text(
                json.dumps({"state": "finished"}) + "\n", encoding="utf-8")
            before = (run / "run_status.json").read_text(encoding="utf-8")
            with self.assertRaises(run_multiseed.ResumeRefused):
                run_multiseed.verify_resume(
                    run, {"sha256": "bbb"}, {"sha256": "ref"},
                    {"sha256": "fp", "reference_inputs_sha256": "ref"})
            self.assertEqual((run / "run_status.json").read_text(encoding="utf-8"),
                             before)

    def test_disjoint_guard_rejects_output_inside_inputs(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            reference = tmp / "reference"
            reference.mkdir()
            with self.assertRaises(ValueError):
                run_multiseed.assert_run_disjoint(reference / "run", reference)


class TestJsonRegistry(unittest.TestCase):
    def test_non_finite_becomes_null_with_registry(self):
        with tempfile.TemporaryDirectory() as name:
            path = json_safe.write_json(Path(name) / "payload.json",
                                        {"zero": 0.0, "nan": float("nan"),
                                         "list": [1.0, None]})
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["zero"], 0.0)
            self.assertIsNone(payload["nan"])
            self.assertGreaterEqual(payload["non_finite_fields"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
