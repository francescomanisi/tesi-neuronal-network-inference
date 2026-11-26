"""Ciclo di vita: limiti di tempo per task, limiti globali, exit code riconciliato.

La regola che questi test difendono e quella che ha fatto fallire il job 143342
del pacchetto precedente: un run incompleto NON puo dichiarare exit 0.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import finalize_run
import pool_runner
import run_state
import timeout_guard


def python_command(body):
    return [sys.executable, "-u", "-c", body]


class TestPool(unittest.TestCase):
    def test_timeout_failure_and_success_are_distinguished(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = [("ok", python_command("print('ok')")),
                     ("bad", python_command("import sys; sys.exit(3)")),
                     ("hang", python_command("import time; time.sleep(60)"))]
            results = pool_runner.run_pool(tasks, lambda task_id, payload: payload,
                                           Path(tmp) / "logs", workers=2,
                                           per_task_timeout=1.0, grace_s=1.0,
                                           poll_s=0.05)
            by_task = {item["task"]: item for item in results}
            self.assertEqual(by_task["ok"]["state"], "ok")
            self.assertEqual(by_task["bad"]["state"], "failed")
            self.assertEqual(by_task["bad"]["returncode"], 3)
            self.assertEqual(by_task["hang"]["state"], "timeout")
            for item in results:
                self.assertTrue(Path(item["log"]).is_file())
            # Il figlio bloccato non deve sopravvivere al pool.
            self.assertEqual(list((Path(tmp) / "logs").glob("*.log")).__len__(), 3)

    def test_global_deadline_marks_remaining_tasks_as_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = [("a", python_command("print('a')")),
                     ("b", python_command("print('b')"))]
            results = pool_runner.run_pool(
                tasks, lambda task_id, payload: payload, Path(tmp) / "logs",
                workers=1, per_task_timeout=5.0,
                deadline_epoch=time.time() - 1.0, poll_s=0.05)
            self.assertTrue(all(item["state"] == "not_run_deadline" for item in results))

    def test_worker_count_is_bounded_by_the_number_of_tasks(self):
        self.assertEqual(pool_runner.plan_workers(8, [1, 2]), 2)
        self.assertEqual(pool_runner.plan_workers(0, [1, 2, 3]), 1)
        with self.assertRaises(pool_runner.PoolError):
            pool_runner.plan_workers(-1, [1])


class TestBoundedChild(unittest.TestCase):
    def test_run_bounded_kills_a_hung_child_and_reports_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "child.log"
            result = timeout_guard.run_bounded(
                python_command("import time; print('alive', flush=True); time.sleep(60)"),
                1.0, log, grace_s=1.0)
            self.assertTrue(result["timed_out"])
            self.assertEqual(result["exit_status"], "timeout")
            self.assertEqual(result["exit_code_effective"], timeout_guard.TIMEOUT_EXIT_CODE)
            self.assertIn("alive", log.read_text(encoding="utf-8"))

    def test_run_bounded_reports_a_real_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "child.log"
            result = timeout_guard.run_bounded(
                python_command("import sys; sys.exit(4)"), 10.0, log)
            self.assertEqual(result["exit_status"], "failed")
            self.assertEqual(result["exit_code_effective"], 4)
            self.assertEqual(result["returncode"], 4)


class TestExitCodeReconciliation(unittest.TestCase):
    def test_incomplete_state_can_never_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cases = [
                ({}, 0, run_state.EXIT_INCOMPLETE),
                ({"state": "started"}, 0, run_state.EXIT_INCOMPLETE),
                ({"state": "selftest"}, 0, run_state.EXIT_INCOMPLETE),
                ({"state": "completed_for_review"}, 0, 0),
                ({"state": "failed"}, 2, 2),
                ({"state": "completed_for_review"}, 5, 5),
            ]
            for status, code, expected in cases:
                with self.subTest(status=status, code=code):
                    run_state.write_json(run / "run_status.json", status)
                    self.assertEqual(run_state.reconcile_exit_code(run, code), expected)

    def test_signal_termination_maps_to_128_plus_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            run_state.write_json(run / "run_status.json", {"state": "terminated_by_signal"})
            self.assertEqual(run_state.reconcile_exit_code(run, -15), 143)

    def test_finalizer_without_reconciliation_keeps_the_real_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            run_state.write_json(run / "run_status.json",
                                 {"state": "completed_for_review"})
            code = finalize_run.main([str(run), "7", "--no-reconcile", "--no-report",
                                      "--exit-file", "ppc/job_exit_ppc.json"])
            self.assertEqual(code, 7)
            payload = json.loads((run / "ppc" / "job_exit_ppc.json").read_text(
                encoding="utf-8"))
            self.assertEqual(payload["exit_code"], 7)
            self.assertFalse(payload["reconciled"])

    def test_finalizer_reconciles_when_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            run_state.write_json(run / "run_status.json", {"state": "started"})
            code = finalize_run.main([str(run), "0", "--no-report"])
            self.assertEqual(code, run_state.EXIT_INCOMPLETE)
            payload = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["exit_code"], run_state.EXIT_INCOMPLETE)
            self.assertTrue(payload["incomplete"])

    def test_stop_request_is_durable_after_a_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            run_state.write_json(run / "run_status.json", {"state": "started"})
            run_state.record_signal(run, "USR1", detail="test")
            self.assertTrue((run / "signal" / "signal_USR1.json").is_file())
            self.assertIsNotNone(run_state.stop_request(run))
            self.assertEqual(run_state.read_status(run).get("state"), "started")
            run_state.record_signal(run, "TERM", detail="test")
            self.assertEqual(run_state.read_status(run).get("state"),
                             "terminated_by_signal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
