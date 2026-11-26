"""Stop long in-process work while preserving bounded-child and finalizer cleanup."""
import tempfile
import unittest
from unittest.mock import patch

import run_pipeline
import timeout_guard


class InProcessStopTests(unittest.TestCase):
    def setUp(self):
        timeout_guard.reset_stop()

    def tearDown(self):
        timeout_guard.reset_stop()

    def test_training_signal_unwinds_instead_of_waiting_for_next_stage(self):
        with tempfile.TemporaryDirectory() as run:
            with patch.dict(timeout_guard._ACTIVE, {"process": None, "run": None}):
                handler = run_pipeline._make_signal_handler(run, "USR1")
                with self.assertRaises(run_pipeline.StopRequested):
                    handler(None, None)
                self.assertTrue(timeout_guard.stop_requested())
                # A second signal must not throw while the first is unwinding.
                handler(None, None)

    def test_child_poll_loop_owns_child_cancellation(self):
        with tempfile.TemporaryDirectory() as run:
            with patch.dict(timeout_guard._ACTIVE, {"process": object(), "stage": None}):
                run_pipeline._make_signal_handler(run, "TERM")(None, None)
                self.assertTrue(timeout_guard.stop_requested())

    def test_finalization_is_not_interrupted_but_success_is_revoked(self):
        with tempfile.TemporaryDirectory() as run:
            control = {"finalizing": True}
            run_pipeline._make_signal_handler(run, "USR1", control)(None, None)
            state = {"state": "completed_for_review"}
            code = run_pipeline.apply_stop_rule(state, 0)
            self.assertNotEqual(code, 0)
            self.assertEqual(state["state"], "failed_stop_requested")
