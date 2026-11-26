"""Il selftest non deve tornare a richiedere il rejection sampling.

Il job 143342 si e' bloccato perche' il prerequisito del training (selftest)
dipendeva dall'efficienza del rejection di `DirectPosterior` in 28 dimensioni.
Questi test sono una regressione esplicita: il selftest deve usare la proposal
grezza e dichiarare cosa non copre.
"""
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc  # noqa: E402
import sample_export  # noqa: E402
import sbi_adapter  # noqa: E402
import selftest_sbi  # noqa: E402


class FakeTensor:
    """Interfaccia tensoriale minima: solo detach/cpu/numpy/shape, come nel codice reale."""

    def __init__(self, array):
        self._array = np.asarray(array, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array

    @property
    def shape(self):
        return self._array.shape


class FakeTorchModule:
    """Sostituto minimale di torch: serve solo `as_tensor` e il dtype."""

    float32 = "float32"

    def as_tensor(self, array, dtype=None):
        return FakeTensor(array)


class FakeNflowsFlow:
    """pyknos.nflows: `sample(num_samples: int, context=None, batch_size=None)`."""

    def __init__(self, shape=None):
        self.shape = shape
        self.calls = []

    def sample(self, num_samples, context=None, batch_size=None):
        self.calls.append({
            "num_samples": num_samples,
            "num_samples_type": type(num_samples).__name__,
            "context_shape": tuple(context.shape) if context is not None else None})
        shape = self.shape or (1, int(num_samples), fc.THETA_DIM)
        return FakeTensor(np.zeros(shape))


class FakeModernEstimator:
    """API moderna sbi: `sample(sample_shape, condition=None)`."""

    def __init__(self, shape=None):
        self.shape = shape
        self.calls = []

    def sample(self, sample_shape, condition=None):
        self.calls.append({
            "sample_shape": tuple(sample_shape),
            "condition_shape": tuple(condition.shape) if condition is not None else None})
        shape = self.shape or (int(sample_shape[0]), fc.THETA_DIM)
        return FakeTensor(np.zeros(shape))


class FakeUnconditionalFlow:
    def sample(self, num_samples, batch_size=None):
        return FakeTensor(np.zeros((1, int(num_samples), fc.THETA_DIM)))


class TestProposalApi(unittest.TestCase):
    """La proposal deve seguire la firma installata e le forme documentate."""

    def test_nflows_plan_uses_integer_num_samples(self):
        plan = sbi_adapter.proposal_call_plan(["num_samples", "context", "batch_size"], 32, 1)
        self.assertEqual(plan["mode"], sbi_adapter.PROPOSAL_MODE_NFLOWS)
        self.assertEqual(plan["num_samples"], 32)
        self.assertIsInstance(plan["num_samples"], int)
        self.assertEqual(plan["context_kwarg"], "context")
        self.assertTrue(plan["squeeze_leading_singleton"])

    def test_modern_plan_uses_sample_shape(self):
        plan = sbi_adapter.proposal_call_plan(["sample_shape", "condition"], 32, 1)
        self.assertEqual(plan["mode"], sbi_adapter.PROPOSAL_MODE_SAMPLE_SHAPE)
        self.assertEqual(plan["sample_shape_kwarg"], "sample_shape")
        self.assertFalse(plan["squeeze_leading_singleton"])

    def test_plan_rejects_unconditional_and_multicontext(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_call_plan(["num_samples", "batch_size"], 8, 1)
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_call_plan(["num_samples", "context"], 8, 3)
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_call_plan(["altro"], 8, 1)
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_call_plan(["num_samples", "context"], 0, 1)

    def test_normalize_accepts_only_documented_shapes(self):
        array, info = sbi_adapter.normalize_proposal_array(np.zeros((4, 28)), 4, 28)
        self.assertEqual(array.shape, (4, 28))
        self.assertFalse(info["leading_singleton_squeezed"])
        array, info = sbi_adapter.normalize_proposal_array(
            np.zeros((1, 4, 28)), 4, 28, {"squeeze_leading_singleton": True})
        self.assertEqual(array.shape, (4, 28))
        self.assertTrue(info["leading_singleton_squeezed"])
        for bad in ((4,), (2, 4, 28), (4, 1, 28), (1, 4, 28, 1), (1, 3, 28), (4, 27)):
            with self.subTest(shape=bad):
                with self.assertRaises(sbi_adapter.ShapeContractError):
                    sbi_adapter.normalize_proposal_array(
                        np.zeros(bad), 4, 28, {"squeeze_leading_singleton": True})

    def test_modern_mode_rejects_three_dimensional_output(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.normalize_proposal_array(
                np.zeros((1, 4, 28)), 4, 28, {"squeeze_leading_singleton": False})

    def test_nflows_call_is_authentic_and_singleton_is_squeezed(self):
        estimator = FakeNflowsFlow()
        array, meta = sbi_adapter.proposal_samples_from_estimator(
            estimator, np.zeros((1, 6)), 16, fc.THETA_DIM, FakeTorchModule())
        self.assertEqual(array.shape, (16, fc.THETA_DIM))
        self.assertEqual(estimator.calls[0]["num_samples"], 16)
        self.assertEqual(estimator.calls[0]["num_samples_type"], "int")
        self.assertEqual(estimator.calls[0]["context_shape"], (1, 6))
        self.assertEqual(meta["raw_shape"], [1, 16, fc.THETA_DIM])
        self.assertTrue(meta["leading_singleton_squeezed"])
        self.assertEqual(meta["num_samples_passed_as"], "int")
        self.assertNotIn("sample_shape", meta["kwargs_passed"])

    def test_one_dimensional_context_is_a_single_observation(self):
        estimator = FakeNflowsFlow()
        array, meta = sbi_adapter.proposal_samples_from_estimator(
            estimator, np.zeros(6), 8, fc.THETA_DIM, FakeTorchModule())
        self.assertEqual(array.shape, (8, fc.THETA_DIM))
        self.assertTrue(meta["context_was_1d"])
        self.assertEqual(estimator.calls[0]["context_shape"], (1, 6))

    def test_modern_call_uses_sample_shape_tuple(self):
        estimator = FakeModernEstimator()
        array, meta = sbi_adapter.proposal_samples_from_estimator(
            estimator, np.zeros((1, 4)), 12, fc.THETA_DIM, FakeTorchModule())
        self.assertEqual(array.shape, (12, fc.THETA_DIM))
        self.assertEqual(estimator.calls[0]["sample_shape"], (12,))
        self.assertEqual(meta["num_samples_passed_as"], "sample_shape_tuple")
        self.assertFalse(meta["leading_singleton_squeezed"])

    def test_non_singleton_batch_is_rejected(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_samples_from_estimator(
                FakeNflowsFlow(shape=(2, 8, fc.THETA_DIM)), np.zeros((1, 6)), 8,
                fc.THETA_DIM, FakeTorchModule())

    def test_unconditional_estimator_is_rejected(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_samples_from_estimator(
                FakeUnconditionalFlow(), np.zeros((1, 6)), 4, fc.THETA_DIM,
                FakeTorchModule())

    def test_wrong_theta_dimension_is_rejected(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_samples_from_estimator(
                FakeNflowsFlow(shape=(1, 4, 4)), np.zeros((1, 6)), 4, fc.THETA_DIM,
                FakeTorchModule())

    def test_real_dependency_signature_when_available(self):
        """Con sbi/torch reali la firma del density estimator deve risolversi.

        Senza dipendenze il test e' saltato in modo esplicito (nessun verde finto).
        L'API reale viene comunque esercitata dal selftest sul nodo di calcolo.
        """
        try:
            sbi_adapter.require_sbi()
        except sbi_adapter.SbiUnavailable as exc:
            self.skipTest("sbi/torch assenti: " + str(exc))
        try:
            import torch
            from sbi.neural_nets import flow as sbi_flow
            build = getattr(sbi_flow, "build_maf", None)
            self.assertIsNotNone(build, "build_maf assente: API sbi inattesa")
            estimator = build(batch_x=torch.zeros(2, 6), batch_y=torch.zeros(2, fc.THETA_DIM))
        except Exception as exc:
            self.skipTest("build_maf non introspettabile in questo ambiente: " +
                          type(exc).__name__ + ": " + str(exc))
        parameters = list(inspect.signature(estimator.sample).parameters)
        plan = sbi_adapter.proposal_call_plan(parameters, 4, 1)
        self.assertIn(plan["mode"], (sbi_adapter.PROPOSAL_MODE_NFLOWS,
                                    sbi_adapter.PROPOSAL_MODE_SAMPLE_SHAPE))


class TestSelftestContract(unittest.TestCase):
    def test_source_never_invokes_rejection_or_scientific_export(self):
        text = inspect.getsource(selftest_sbi)
        for forbidden in ("sample_export.export(", "sample_posterior(",
                          "posterior.sample(", "proper_posterior_log_prob_subset("):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, text)
        self.assertIn("raw_proposal_sample(", text)
        self.assertIn("rejection_sampling_invoked", text)

    def test_selftest_report_declares_tested_and_untested(self):
        tested = " ".join(selftest_sbi.TESTED).lower()
        untested = " ".join(selftest_sbi.NOT_TESTED).lower()
        self.assertIn("proposal", tested)
        self.assertIn("rejection", untested)
        self.assertIn("normalizzata", untested)
        self.assertIn("posterior.log_prob", untested)
        self.assertIn("stadio predittivo", untested)

    def test_synthetic_proposals_are_labelled_not_scientific(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SELFTEST_SYNTHETIC_proposals_6feat.csv"
            proposals = np.zeros((3, fc.THETA_DIM))
            scores = np.array([-1.0, -2.0, -3.0])
            selftest_sbi._write_synthetic_proposals(
                path, "6", fc.THETA_NAMES, proposals, scores)
            text = path.read_text(encoding="utf-8").splitlines()
        self.assertIn("SELFTEST_SYNTHETIC_RAW_PROPOSAL_NOT_SCIENTIFIC", text[1])
        self.assertEqual(len(text), 4)  # header + 3 proposal
        self.assertIn("selftest_label", text[0])

    def test_raw_proposal_api_refuses_without_sbi(self):
        # Il contratto di assenza dipendenze va verificato anche sul cluster,
        # dove sbi e torch sono installati: forziamo solo questo confine.
        with patch.object(sbi_adapter, "require_sbi",
                          side_effect=sbi_adapter.SbiUnavailable("sbi/torch non disponibili")):
            with self.assertRaises(sbi_adapter.SbiUnavailable):
                sbi_adapter.raw_proposal_sample(object(), None, 4, 1, fc.THETA_DIM)

    def test_raw_proposal_rejects_missing_context_with_sbi_available(self):
        with self.assertRaises(sbi_adapter.ShapeContractError):
            sbi_adapter.proposal_samples_from_estimator(
                FakeNflowsFlow(), None, 4, fc.THETA_DIM, FakeTorchModule())

    def test_selftest_fails_explicitly_without_sbi_and_keeps_walltime_argument(self):
        try:
            sbi_adapter.require_sbi()
        except sbi_adapter.SbiUnavailable:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(sbi_adapter.SbiUnavailable) as context:
                    selftest_sbi.run_selftest(folder, "nonexistent.pickle", "0" * 64,
                                              walltime_s=300.0)
                self.assertIn("sbi/torch non disponibili", str(context.exception))
                self.assertFalse((Path(folder) / "selftest_report.json").exists())
            self.skipTest("sbi/torch assenti: smoke test reale rimandato al job HPC, "
                          "dichiarato come dipendenza non verificata localmente.")


class TestBoundedDiagnostics(unittest.TestCase):
    def test_proper_subset_plan_is_disabled_by_default(self):
        plan = sbi_adapter.proper_subset_plan(0)
        self.assertFalse(plan["enabled"])
        self.assertEqual(plan["status"], "not_computed")
        self.assertEqual(plan["size"], 0)
        self.assertIsNone(plan["walltime_s"])
        self.assertEqual(sbi_adapter.PROPER_SUBSET_DEFAULT, 0)

    def test_requested_proper_subset_is_bounded(self):
        plan = sbi_adapter.proper_subset_plan(32)
        self.assertTrue(plan["enabled"])
        self.assertEqual(plan["status"], "requested")
        self.assertGreater(plan["walltime_s"], 0)
        explicit = sbi_adapter.proper_subset_plan(32, walltime_s=12.5)
        self.assertEqual(explicit["walltime_s"], 12.5)

    def test_zero_subset_makes_no_posterior_call(self):
        # Senza sbi installato questa chiamata deve tornare subito: con subset 0
        # non e' previsto nessun import di torch ne' alcuna chiamata a log_prob.
        values, api = sbi_adapter.proper_posterior_log_prob_subset(
            object(), np.zeros((5, fc.THETA_DIM)), np.zeros((5, 6)), 0, 1)
        self.assertEqual(len(values), 0)
        self.assertFalse(api["computed"])
        self.assertEqual(api["subset_size"], 0)

    def test_export_default_disables_costly_diagnostics(self):
        signature = inspect.signature(sample_export.export)
        self.assertEqual(signature.parameters["proper_subset"].default, 0)
        self.assertEqual(sample_export.PROPER_SUBSET_DEFAULT, 0)

    def test_export_writes_substage_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "samples"
            sample_export._progress(out, "sampling_started", model="prova")
            import json
            payload = json.loads((out / "_progress.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["substage"], "sampling_started")
            self.assertEqual(payload["model"], "prova")
            self.assertEqual(payload["history"], ["sampling_started"])
            sample_export._progress(out, "sampling_finished", model="prova")
            payload = json.loads((out / "_progress.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["substage"], "sampling_finished")
            self.assertEqual(payload["history"],
                             ["sampling_started", "sampling_finished"])


class TestPipelineTimeoutWiring(unittest.TestCase):
    def test_defaults_are_bounded(self):
        import run_pipeline
        self.assertEqual(run_pipeline.DEFAULT_TIMEOUTS["selftest_walltime"], 300.0)
        self.assertEqual(run_pipeline.DEFAULT_TIMEOUTS["export_walltime"], 600.0)
        self.assertEqual(run_pipeline.DEFAULT_TIMEOUTS["report_reserve"], 900.0)
        self.assertTrue(hasattr(run_pipeline, "gate"))
        self.assertTrue(hasattr(run_pipeline, "deadline_epoch"))

    def test_deadline_uses_slurm_end_time_minus_reserve(self):
        import run_pipeline
        self.assertIsNone(run_pipeline.deadline_epoch(900.0, env={}))
        self.assertIsNone(run_pipeline.deadline_epoch(900.0, env={"SLURM_JOB_END_TIME": "x"}))
        self.assertEqual(
            run_pipeline.deadline_epoch(900.0, env={"SLURM_JOB_END_TIME": "10000"}),
            9100)

    def test_gate_stops_on_stop_request(self):
        import json
        import run_pipeline
        import run_state
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            run_state.update_status(run, state="started")
            run_state.record_signal(run, "USR1")
            with self.assertRaises(run_pipeline.StopRequested):
                run_pipeline.gate(run, "training", 10.0, None)
            json.loads((run / "signal" / "stop_request.json").read_text(encoding="utf-8"))

    def test_gate_stops_when_time_is_short(self):
        import run_pipeline
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            with self.assertRaises(run_pipeline.DeadlineStop):
                run_pipeline.gate(run, "export", 600.0, deadline=__import__("time").time() + 5,
                                  min_s=60.0)
            budget = run_pipeline.gate(run, "export", 600.0,
                                       deadline=__import__("time").time() + 300, min_s=60.0)
            self.assertLessEqual(budget, 300)
            self.assertGreater(budget, 0)

    def test_stop_request_prevents_completed_state(self):
        import run_pipeline
        import timeout_guard
        timeout_guard.reset_stop()
        try:
            state = {"state": "completed_for_review"}
            self.assertEqual(run_pipeline.apply_stop_rule(state, 0), 0)
            self.assertEqual(state["state"], "completed_for_review")

            timeout_guard.request_stop("TERM", reason="test")
            state = {"state": "completed_for_review"}
            code = run_pipeline.apply_stop_rule(state, 0)
            self.assertNotEqual(code, 0)
            self.assertEqual(code, 128 + int(__import__("signal").SIGTERM))
            self.assertEqual(state["state"], "terminated_by_signal")
            self.assertIn("stop richiesto", state["exception"])

            timeout_guard.reset_stop()
            timeout_guard.request_stop("USR1", reason="test")
            state = {"state": "completed_for_review"}
            code = run_pipeline.apply_stop_rule(state, 0)
            self.assertEqual(code, timeout_guard.STOP_EXIT_CODE_USR1)
            self.assertEqual(state["state"], "failed_stop_requested")
        finally:
            timeout_guard.reset_stop()


if __name__ == "__main__":
    unittest.main()
