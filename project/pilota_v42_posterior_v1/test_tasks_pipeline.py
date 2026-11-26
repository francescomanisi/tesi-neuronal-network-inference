#!/usr/bin/env python3
"""Test operativi: censimento degli esiti, blocchi, lock di ripresa, gate di tempo."""
import json
import os
from pathlib import Path
import time
import unittest

import numpy as np

import cohort_pipeline
import feature_contract as fc
import cohort_task
import observation
import run_pipeline_pilota as pipeline
import run_state
import testsupport


FEATURES = {"burst_interval_mean": 30.0, "burst_interval_cv": 0.3,
            "burst_width_mean": 0.7, "burst_offset_time_mean": 0.2}


def write_task(sims, task, state, features=True, bursts=5):
    folder = Path(sims) / task
    folder.mkdir(parents=True, exist_ok=True)
    run_state.write_json(folder / "status.json",
                         {"state": state, "wall_seconds": 400.0})
    if state in cohort_task.TERMINAL_STATES:
        analysis = {"state": state, "trace_saved": True,
                    "burst": {"anchored": bursts, "times_s": [1.0] * bursts,
                              "heights": [1.0] * bursts},
                    "rate": {"negative_samples": 3, "min": -0.001},
                    "features": FEATURES if features else None,
                    "observation": {"channels": 60}}
        run_state.write_json(folder / "analysis.json", analysis)
    return folder


class OutcomeCensusTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.sims = self.root / "cohort"
        self.tasks = [
            {"task": "riga_0000001", "row_id": 1, "split": "train", "group_id": 1,
             "mode": "new"},
            {"task": "riga_0000002", "row_id": 2, "split": "validation", "group_id": 2,
             "mode": "reuse"},
            {"task": "riga_0000003", "row_id": 3, "split": "test", "group_id": 3,
             "mode": "new"},
            {"task": "riga_0000004", "row_id": 4, "split": "train", "group_id": 4,
             "mode": "new"},
            {"task": "riga_0000005", "row_id": 5, "split": "train", "group_id": 5,
             "mode": "new"},
        ]
        write_task(self.sims, "riga_0000001", "analyzed")
        write_task(self.sims, "riga_0000002", "analyzed")
        write_task(self.sims, "riga_0000003", "no_bursts_legitimate", features=False,
                   bursts=0)
        write_task(self.sims, "riga_0000004", "insufficient_bursts", features=False,
                   bursts=1)
        write_task(self.sims, "riga_0000005", "simulation_error", features=False)

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_terminal_states_and_census(self):
        census = cohort_pipeline.collect(self.sims, self.tasks)
        self.assertEqual(census["definitive"], 4)
        self.assertEqual(census["technical_failures"], 1)
        self.assertEqual(census["unfinished"], 0)
        self.assertEqual(census["no_bursts"], 1)
        self.assertEqual(census["measured_features"], 2)
        self.assertEqual(census["states"]["simulation_error"], 1)
        self.assertIn("riga_0000005", census["technical_tasks"])

    def test_technical_failure_blocks_fitting(self):
        census = cohort_pipeline.collect(self.sims, self.tasks)
        blockers = cohort_pipeline.fitting_blockers(census)
        self.assertTrue(blockers)
        self.assertIn("guasti tecnici", blockers[0])

    def test_fitting_allowed_when_only_legitimate_exclusions_remain(self):
        write_task(self.sims, "riga_0000005", "analyzed")
        census = cohort_pipeline.collect(self.sims, self.tasks)
        self.assertEqual(cohort_pipeline.fitting_blockers(census), [])

    def test_unfinished_task_is_counted_and_blocking(self):
        write_task(self.sims, "riga_0000006", "prepared")
        self.tasks.append({"task": "riga_0000006", "row_id": 6, "split": "train",
                           "group_id": 6, "mode": "new"})
        census = cohort_pipeline.collect(self.sims, self.tasks)
        self.assertEqual(census["unfinished"], 1)

    def test_pending_tasks_skip_completed_ones(self):
        pending = cohort_pipeline.pending_tasks(self.tasks, self.sims)
        self.assertEqual(pending, [])

    def test_exit_codes_separate_definitive_from_technical(self):
        self.assertEqual(cohort_task.exit_code_for_state("analyzed"), 0)
        self.assertEqual(cohort_task.exit_code_for_state("no_bursts_legitimate"), 0)
        self.assertEqual(cohort_task.exit_code_for_state("simulation_error"), 3)
        self.assertEqual(cohort_task.exit_code_for_state("unknown_state"), 2)

    def test_reuse_identity_report_flags_mismatched_physics(self):
        base = {"params_settings": {"random_seed": 1, "batch_seed": 2, "sim_time": 200.1},
                "params_analysis": {"early_stopped": False},
                "params_Epop": {"C": 100.0}, "params_net": {"exc_prop": 0.8},
                "params_Ipop": {"Q_ge": 2.0}}
        for name in fc.THETA_NAMES:
            group,key=name.split(".")
            base.setdefault(group,{}).setdefault(key,1.0)
        same = json.loads(json.dumps(base))
        self.assertTrue(cohort_task.identity_report(base, same, same)["ok"])
        broken = json.loads(json.dumps(base))
        broken["params_Epop"]["C"] = 101.0
        report = cohort_task.identity_report(base, broken, broken)
        self.assertFalse(report["ok"])
        self.assertEqual(report["problems"][0]["check"], "params_input_physics")
        seeds = json.loads(json.dumps(base))
        seeds["params_settings"]["random_seed"] = 7
        self.assertFalse(cohort_task.identity_report(base, seeds, seeds)["ok"])


class BlockSemanticsTest(unittest.TestCase):
    def test_primary_window_is_fixed(self):
        self.assertEqual(observation.PRIMARY_BLOCK_INDEX, 4)
        self.assertEqual(observation.primary_block_window(4), [800.4, 1000.5])
        self.assertEqual(observation.BENCHMARK_DURATION_S, 200.1)

    def test_blocks_are_nonoverlapping_and_complete_only(self):
        starts = observation.block_starts(1000.5)
        np.testing.assert_allclose(starts, [0.0, 200.1, 400.2, 600.3, 800.4],
                                   rtol=0, atol=1e-9)
        self.assertEqual(len(observation.block_starts(1000.4)), 4)
        self.assertEqual(len(observation.block_starts(200.0)), 0)

    def test_segment_offsets_spikes_to_block_start(self):
        trains = [np.asarray([1.0, 210.0, 400.5, 999.0])]
        segment = observation.segment_channels(trains, 400.2, 200.1)
        np.testing.assert_allclose(segment[0], [0.3], rtol=0, atol=1e-9)


class ResumeLockTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_existing_lock_is_never_taken_over_silently(self):
        import run_lock
        run_state.write_json(self.root / "execution.lock", {"pid":999999,"hostname":"other"})
        with self.assertRaises(run_lock.LockBusyError): run_lock.acquire(self.root,"new")

    def test_live_pid_lock_refuses_a_second_resume(self):
        import run_lock
        lock=run_lock.acquire(self.root,"owner")
        try:
            with self.assertRaises(run_lock.LockBusyError): run_lock.acquire(self.root,"other")
        finally: run_lock.release(self.root,lock["token"])

    def test_phase_checkpoints_are_durable(self):
        self.assertFalse(pipeline.phase_done(self.root, "training"))
        pipeline.mark_phase(self.root, "training", "completed", seconds=1.0)
        self.assertTrue(pipeline.phase_done(self.root, "training"))

    def test_deadline_gate_refuses_new_work_too_late(self):
        import lifecycle
        control=lifecycle.Control(self.root,time.time()+30.)
        with self.assertRaises(pipeline.DeadlineStop): pipeline.gate(control,"training")
        control.deadline=time.time()+3600.
        self.assertIsNotNone(pipeline.gate(control,"report"))

    def test_minimum_remaining_table_covers_every_phase(self):
        self.assertEqual(set(pipeline.MIN_REMAINING), set(pipeline.PHASES))
        self.assertEqual(pipeline.PHASES[-1], "report")


class FittingPrerequisiteTest(unittest.TestCase):
    def test_two_fits_with_declared_seeds(self):
        self.assertEqual([seed for _fit, seed in pipeline.FITS],
                         [202610171, 202610172])
        self.assertEqual([fit for fit, _seed in pipeline.FITS], ["fit1", "fit2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
