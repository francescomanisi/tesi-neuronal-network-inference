"""Regressioni sul ciclo di vita: limiti di tempo, stato durabile, segnali.

Il job v1 e' stato cancellato dal limite di tempo lasciando `run_status.json` a
`started`/`selftest` e `job_exit.json` a 0. Questi test bloccano il ritorno di
quel comportamento: un limite scaduto e' un fallimento esplicito e un run
incompleto non puo' uscire con codice 0.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import finalize_run  # noqa: E402
import run_state  # noqa: E402
import timeout_guard  # noqa: E402


def pid_alive(pid):
    """True se il processo esiste ancora (per verificare che il kill sia reale)."""
    pid = int(pid)
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    try:
        output = subprocess.run(["tasklist", "/FI", "PID eq " + str(pid)],
                                capture_output=True, text=True).stdout
    except OSError:
        return False
    return str(pid) in output


class TestTimeoutGuard(unittest.TestCase):
    def setUp(self):
        timeout_guard.reset_stop()
        # I figli uccisi possono trattenere per un istante l'handle del log su
        # Windows: la pulizia della cartella temporanea non deve far fallire il test.
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_stage_is_bounded_logged_and_recorded(self):
        run = self.root / "run"
        run.mkdir()
        result = timeout_guard.run_stage(
            run, "slow", [sys.executable, "-u", "-c", "import time; time.sleep(30)"],
            timeout_s=2.0)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["exit_status"], "timeout")
        self.assertEqual(result["exit_code_effective"], timeout_guard.TIMEOUT_EXIT_CODE)
        self.assertLess(result["elapsed_s"], 25.0, "il figlio non e' stato ucciso in tempo")
        status = run_state.read_stage_status(run, "slow")
        self.assertFalse(status["ok"])
        self.assertTrue(status["timed_out"])
        self.assertEqual(status["timeout_s"], 2.0)
        self.assertTrue((run / "stages" / "slow.log").is_file())
        self.assertTrue(status["log"].endswith("slow.log"))

    def test_successful_stage_is_recorded(self):
        run = self.root / "run_ok"
        result = timeout_guard.run_stage(
            run, "quick", [sys.executable, "-u", "-c", "print('ciao')"], 30.0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["returncode"], 0)
        status = run_state.read_stage_status(run, "quick")
        self.assertTrue(status["ok"])
        self.assertFalse(status["timed_out"])
        self.assertIn("ciao", (run / "stages" / "quick.log").read_text(encoding="utf-8"))

    def test_failing_stage_is_recorded_not_hidden(self):
        run = self.root / "run_fail"
        result = timeout_guard.run_stage(
            run, "boom", [sys.executable, "-u", "-c", "import sys; sys.exit(7)"], 30.0)
        self.assertFalse(result["ok"])
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(result["exit_code_effective"], 7)
        self.assertFalse(result["timed_out"])

    def test_zero_or_negative_timeout_is_refused(self):
        with self.assertRaises(ValueError):
            timeout_guard.run_bounded([sys.executable, "-c", "pass"], 0,
                                      self.root / "zero.log")

    def test_stopwatch_reports_availability(self):
        with timeout_guard.stopwatch(0, "nessuno") as armed:
            self.assertFalse(armed)
        # Con setitimer assente (Windows) il limite in-process non e armabile:
        # deve dichiararlo invece di fingere un limite attivo.
        with timeout_guard.stopwatch(5, "prova") as armed:
            if hasattr(__import__("signal"), "setitimer"):
                self.assertTrue(armed)
            else:
                self.assertFalse(armed)

    def test_stopwatch_raises_on_pure_python_overrun(self):
        import signal
        if not hasattr(signal, "setitimer"):
            self.skipTest("setitimer assente: limite in-process non armabile su questa "
                          "piattaforma, il limite duro del processo figlio resta")
        with self.assertRaises(timeout_guard.TimeoutExceeded):
            with timeout_guard.stopwatch(0.3, "loop"):
                while True:
                    time.sleep(0.05)

    def test_stop_request_interrupts_active_child_and_records_it(self):
        run = self.root / "stop"
        outcome = {}

        def worker():
            outcome.update(timeout_guard.run_bounded(
                [sys.executable, "-u", "-c", "import time; time.sleep(300)"], 120.0,
                run / "stages" / "attivo.log", run=run, stage="attivo"))

        thread = threading.Thread(target=worker)
        thread.start()
        deadline = time.time() + 30
        while time.time() < deadline and timeout_guard._ACTIVE["process"] is None:
            time.sleep(0.05)
        self.assertIsNotNone(timeout_guard._ACTIVE["process"], "figlio non avviato")
        timeout_guard.request_stop("USR1", run=run, reason="test di interruzione")
        thread.join(90)
        self.assertFalse(thread.is_alive(), "run_bounded non e' tornato dopo lo stop")
        self.assertTrue(outcome["interrupted"])
        self.assertEqual(outcome["exit_status"], "interrupted")
        self.assertEqual(outcome["exit_code_effective"], timeout_guard.STOP_EXIT_CODE_USR1)
        self.assertEqual(outcome["stop_signal"], "USR1")
        record = run_state.read_json(run / "stages" / "attivo_interrupted.json", {})
        self.assertEqual(record.get("signal"), "USR1")
        self.assertEqual(record.get("stage"), "attivo")

    def test_timeout_kills_descendants_while_leader_is_alive(self):
        run = self.root / "albero"
        child_code = (
            "import subprocess, sys, time\n"
            "grandchild = subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(600)'])\n"
            "print(grandchild.pid, flush=True)\n"
            "time.sleep(600)\n")
        result = timeout_guard.run_stage(
            run, "albero", [sys.executable, "-u", "-c", child_code], 4.0)
        self.assertTrue(result["timed_out"])
        log = (run / "stages" / "albero.log").read_text(encoding="utf-8")
        pids = [int(token) for token in log.split() if token.isdigit()]
        self.assertTrue(pids, "pid del discendente non registrato nel log")
        deadline = time.time() + 30
        while time.time() < deadline and any(pid_alive(pid) for pid in pids):
            time.sleep(0.2)
        self.assertFalse([pid for pid in pids if pid_alive(pid)],
                         "discendente sopravvissuto alla chiusura dell'albero")

    @unittest.skipUnless(os.name == "posix",
                         "il recupero del gruppo dopo la morte del leader e POSIX-only")
    def test_descendant_orphaned_after_leader_exit_is_killed(self):
        run = self.root / "orfano"
        child_code = (
            "import subprocess, sys\n"
            "grandchild = subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(600)'])\n"
            "print(grandchild.pid, flush=True)\n")
        result = timeout_guard.run_bounded([sys.executable, "-u", "-c", child_code],
                                          30.0, run / "orfano.log", run=run, stage="orfano")
        self.assertEqual(result["returncode"], 0)
        self.assertTrue(result["descendants_killed_after_leader_exit"])
        pid = int((run / "orfano.log").read_text(encoding="utf-8").split()[0])
        deadline = time.time() + 30
        while time.time() < deadline and pid_alive(pid):
            time.sleep(0.2)
        self.assertFalse(pid_alive(pid), "discendente orfano ancora vivo")


class TestRunState(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_started_state_cannot_claim_exit_zero(self):
        run = self.root / "started"
        run_state.update_status(run, state="started", stage="selftest")
        code = run_state.reconcile_exit_code(run, 0)
        self.assertEqual(code, run_state.EXIT_INCOMPLETE)
        self.assertNotEqual(code, 0)
        payload = run_state.write_job_exit(run, code, "started")
        self.assertEqual(payload["exit_code"], run_state.EXIT_INCOMPLETE)
        self.assertTrue(payload["incomplete"])

    def test_missing_status_is_incomplete(self):
        run = self.root / "vuoto"
        run.mkdir()
        self.assertEqual(run_state.reconcile_exit_code(run, 0), run_state.EXIT_INCOMPLETE)
        self.assertTrue(run_state.incomplete(run))

    def test_failed_state_keeps_its_nonzero_code(self):
        run = self.root / "failed"
        run_state.update_status(run, state="failed", exit_code=6)
        self.assertEqual(run_state.reconcile_exit_code(run, 6), 6)
        self.assertNotEqual(run_state.reconcile_exit_code(run, 0), 0)

    def test_completed_state_allows_zero(self):
        run = self.root / "done"
        run_state.update_status(run, state="completed_for_review", finished_utc="2026-09-29T00:00:00Z")
        self.assertEqual(run_state.reconcile_exit_code(run, 0), 0)
        self.assertFalse(run_state.incomplete(run))

    def test_nonzero_exit_is_never_rewritten_to_zero(self):
        """Nessuna 'assoluzione' via JSON: un segnale reale resta reale."""
        run = self.root / "done_race"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        for code in (143, 130, 8, 20, 2):
            with self.subTest(code=code):
                self.assertEqual(run_state.reconcile_exit_code(run, code), code)
        self.assertEqual(run_state.reconcile_exit_code(run, 0), 0)

    def test_negative_signal_code_keeps_its_signal_value(self):
        run = self.root / "neg_done"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        self.assertEqual(run_state.reconcile_exit_code(run, -15), 143)

    def test_completed_state_with_recorded_signal_stays_nonzero(self):
        run = self.root / "done_signal"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        run_state.update_status(run, signal={"signal": "TERM"})
        self.assertEqual(run_state.reconcile_exit_code(run, 143), 143)

    def test_negative_exit_code_becomes_signal_code(self):
        run = self.root / "neg"
        run_state.update_status(run, state="started")
        self.assertEqual(run_state.reconcile_exit_code(run, -15), 143)

    def test_terminate_signal_marks_incomplete_state(self):
        run = self.root / "term"
        run_state.update_status(run, state="started", stage="training")
        run_state.record_signal(run, "TERM", detail="test")
        status = run_state.read_status(run)
        self.assertEqual(status["state"], "terminated_by_signal")
        self.assertNotEqual(status["state"], "completed_for_review")
        self.assertEqual(run_state.reconcile_exit_code(run, 0), run_state.EXIT_INCOMPLETE)
        self.assertEqual(run_state.reconcile_exit_code(run, 143), 143)

    def test_advance_signal_requests_stop_without_killing_state(self):
        run = self.root / "usr1"
        run_state.update_status(run, state="started", stage="training")
        run_state.record_signal(run, "USR1")
        status = run_state.read_status(run)
        self.assertEqual(status["state"], "started")
        self.assertIn("advance_signal", status)
        request = run_state.stop_request(run)
        self.assertIsNotNone(request)
        self.assertIn("USR1", request["reason"])

    def test_signal_does_not_downgrade_a_completed_run(self):
        run = self.root / "done_usr1"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        run_state.record_signal(run, "TERM")
        self.assertEqual(run_state.read_status(run)["state"], "completed_for_review")


class TestFinalizer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_finalize_reconciles_incomplete_run(self):
        run = self.root / "started"
        run_state.update_status(run, state="started", stage="selftest")
        code = finalize_run.finalize(run, 0, run_report=False)
        self.assertEqual(code, run_state.EXIT_INCOMPLETE)
        payload = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["exit_code"], run_state.EXIT_INCOMPLETE)
        self.assertTrue(payload["incomplete"])
        self.assertEqual(payload["state"], "started")

    def test_finalize_completed_run_exits_zero(self):
        run = self.root / "done"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        self.assertEqual(finalize_run.finalize(run, 0, run_report=False), 0)
        payload = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["exit_code"], 0)
        self.assertFalse(payload["incomplete"])

    def test_finalize_writes_report_when_asked(self):
        run = self.root / "report"
        run_state.update_status(run, state="completed_for_review",
                                finished_utc="2026-09-29T00:00:00Z")
        code = finalize_run.finalize(run, 0, run_report=True)
        self.assertEqual(code, 0)
        self.assertTrue((run / "RAPPORTO.md").is_file())

    def test_signal_mode_records_and_returns_zero(self):
        run = self.root / "signal"
        run_state.update_status(run, state="started")
        self.assertEqual(finalize_run.main(["--signal", "USR1", str(run)]), 0)
        self.assertIsNotNone(run_state.stop_request(run))

    def test_exit_file_override_creates_parent_directories(self):
        run = self.root / "ppc"
        run_state.update_status(run, state="started")
        code = finalize_run.finalize(run, 0, exit_file="ppc/job_exit_ppc.json",
                                     run_report=False)
        self.assertEqual(code, run_state.EXIT_INCOMPLETE)
        payload = json.loads((run / "ppc" / "job_exit_ppc.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["exit_code"], run_state.EXIT_INCOMPLETE)

    def test_missing_run_status_is_incomplete(self):
        run = self.root / "mai_partito"
        run.mkdir()
        code = finalize_run.finalize(run, 0, run_report=False)
        self.assertEqual(code, run_state.EXIT_INCOMPLETE)
        payload = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["state_source"], "run_status.json assente")

    def test_fail_mode_records_a_durable_prerequisite_failure(self):
        run = self.root / "prereq"
        code = finalize_run.main(["--fail", "test locali falliti", "--exit-code", "2",
                                  "--no-report", str(run)])
        self.assertEqual(code, 2)
        status = run_state.read_status(run)
        self.assertEqual(status["state"], "failed_prerequisites")
        self.assertIn("test locali", status["exception"])
        payload = json.loads((run / "job_exit.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["exit_code"], 2)
        self.assertTrue(payload["incomplete"])

    def test_fail_mode_cannot_claim_zero(self):
        run = self.root / "prereq_zero"
        code = finalize_run.main(["--fail", "integrity", "--exit-code", "0",
                                  "--no-report", str(run)])
        self.assertNotEqual(code, 0)
        self.assertEqual(code, run_state.EXIT_INCOMPLETE)


if __name__ == "__main__":
    unittest.main()
