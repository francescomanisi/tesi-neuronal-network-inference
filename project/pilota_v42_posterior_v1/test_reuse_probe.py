"""Regressioni: un guasto comune nel riuso non avvia centinaia di task."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cohort_pipeline
import json_safe
import run_pipeline_pilota as pipeline
import testsupport


class ReuseProbeTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.sims = self.root / "cohort"
        self.sims.mkdir()
        self.tasks = [{"task": "riga_%07d" % index, "row_id": index,
                       "split": "train", "mode": "reuse" if index < 3 else "new"}
                      for index in range(1, 4)]

    def tearDown(self):
        testsupport.cleanup(self.root)

    def write_outcome(self, item, state, verified=True):
        folder = self.sims / item["task"]
        json_safe.write_json(folder / "status.json", {"state": state})
        if item["mode"] == "reuse" and verified:
            json_safe.write_json(folder / "identity_report.json", {"ok": True})

    def run_cohort(self, worker):
        with patch.object(cohort_pipeline, "_run_group", side_effect=worker):
            return cohort_pipeline.run_cohort(
                self.root, self.tasks, self.sims, SimpleNamespace(),
                workers=4, deadline=lambda: 3600, stop=lambda: False)

    def test_failed_probe_stops_before_other_reuses_and_new_simulations(self):
        calls = []
        def worker(code, group, sims, args, workers, deadline, stop, event):
            calls.append([item["task"] for item in group])
            self.write_outcome(group[0], "simulation_error", verified=False)
            return [{"task": group[0]["task"], "state": "failed", "returncode": 3}]
        with self.assertRaises(cohort_pipeline.CohortPipelineError):
            self.run_cohort(worker)
        self.assertEqual(calls, [["riga_0000001"]])

    def test_legitimate_no_burst_probe_continues_without_censoring(self):
        calls = []
        def worker(code, group, sims, args, workers, deadline, stop, event):
            calls.append(([item["task"] for item in group], workers))
            results = []
            for item in group:
                state = "no_bursts_legitimate" if item["row_id"] == 1 else "analyzed"
                self.write_outcome(item, state)
                results.append({"task": item["task"], "state": "ok", "returncode": 0})
            return results
        self.assertEqual(len(self.run_cohort(worker)), 3)
        self.assertEqual(calls, [(["riga_0000001"], 1),
                                 (["riga_0000002"], 4), (["riga_0000003"], 1)])

    def test_failed_first_new_simulation_stops_the_remaining_new_tasks(self):
        for item in self.tasks[:2]:
            self.write_outcome(item, "analyzed")
        self.tasks.append({"task": "riga_0000004", "row_id": 4,
                           "split": "train", "mode": "new"})
        calls = []
        def worker(code, group, sims, args, workers, deadline, stop, event):
            calls.append([item["task"] for item in group])
            self.write_outcome(group[0], "simulation_error", verified=False)
            return [{"task": group[0]["task"], "state": "failed", "returncode": 3}]
        with self.assertRaises(cohort_pipeline.CohortPipelineError):
            self.run_cohort(worker)
        self.assertEqual(calls, [["riga_0000003"]])

    def test_resume_with_terminal_failed_reuse_never_starts_pool(self):
        self.write_outcome(self.tasks[0], "simulation_error", verified=False)
        with patch.object(cohort_pipeline, "_run_group") as worker:
            with self.assertRaises(cohort_pipeline.CohortPipelineError):
                cohort_pipeline.run_cohort(self.root, self.tasks, self.sims,
                                           SimpleNamespace(), 4, lambda: 3600)
            worker.assert_not_called()

    def test_completed_reuse_without_identity_evidence_blocks_pool(self):
        self.write_outcome(self.tasks[0], "analyzed", verified=False)
        with patch.object(cohort_pipeline, "_run_group") as worker:
            with self.assertRaises(cohort_pipeline.CohortPipelineError):
                cohort_pipeline.run_cohort(self.root, self.tasks, self.sims,
                                           SimpleNamespace(), 4, lambda: 3600)
            worker.assert_not_called()

    def test_probe_deadline_returns_operational_stop_without_new_work(self):
        calls = []
        def worker(code, group, sims, args, workers, deadline, stop, event):
            calls.append([item["task"] for item in group])
            return [{"task": group[0]["task"], "state": "not_run_deadline"}]
        results = self.run_cohort(worker)
        self.assertEqual(results[0]["state"], "not_run_deadline")
        self.assertEqual(calls, [["riga_0000001"]])

    def test_raised_worker_error_still_persists_census_and_original_exception(self):
        self.write_outcome(self.tasks[0], "simulation_error", verified=False)
        args = SimpleNamespace(n_reuse=2, workers=4)
        control = SimpleNamespace(should_stop=lambda: False)
        error = cohort_pipeline.CohortPipelineError("Original failure")
        with patch.object(pipeline, "chosen_with_theta", return_value=[]), \
             patch.object(cohort_pipeline, "plan_tasks", return_value=self.tasks), \
             patch.object(cohort_pipeline, "run_cohort", side_effect=error):
            with self.assertRaises(cohort_pipeline.CohortPipelineError) as caught:
                pipeline.phase_cohort_completion(self.root, args, control)
        self.assertIs(caught.exception, error)
        census = json.loads((self.sims / "census.json").read_text(encoding="utf-8"))
        self.assertEqual(census["technical_failures"], 1)
        rows = (self.sims / "candidates.csv").read_text(encoding="utf-8")
        self.assertIn("simulation_error", rows)
        self.assertIn("riga_0000003", rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
