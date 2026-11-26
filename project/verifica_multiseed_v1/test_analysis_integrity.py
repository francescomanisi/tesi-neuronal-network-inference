"""Integrita' dei denominatori, del replay, della provenance e delle gallerie."""
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_selection as cs
import feature_contract as fc
import fixture_synthetic as fx
import multiseed_analysis as ma
import plots_multiseed
import run_multiseed
import seed_plan as sp


def _write(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def _plan_tasks():
    configs, _ = cs.select_configurations(fx.source_plan_to_memory())
    pairs = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs))
    return sp.build_tasks(configs, pairs)


def _valid_trace(bursts):
    t, rate = fx.make_trace(bursts, 420.0, np.random.default_rng(7), reverb=True)
    return t, rate, np.asarray(bursts, dtype=float), np.ones(len(bursts))


class TestAnalyzeRunIntegrity(unittest.TestCase):
    def test_all_planned_tasks_get_a_record_even_without_trace(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            tasks = _plan_tasks()
            bursts = [float(value) for value in np.arange(10.0, 190.0, 20.0)]
            with_trace = tasks[:5]
            early = tasks[5:7]
            official_only = tasks[7:9]
            sim_killed = tasks[9:11]
            for item in with_trace:
                folder = run / "tasks" / item["task"]
                folder.mkdir(parents=True, exist_ok=True)
                t, rate, peaks, heights = _valid_trace(bursts)
                np.savez(folder / "rate_trace.npz", t=t, rate=rate,
                         burst_times=peaks, burst_heights=heights)
                _write(folder / "status.json", {"state": "analyzed"})
            for item in early:
                folder = run / "tasks" / item["task"]
                folder.mkdir(parents=True, exist_ok=True)
                _write(folder / "status.json", {"state": "early_stopped"})
                _write(folder / "analysis.json", {"state": "early_stopped"})
            for item in official_only:
                folder = run / "tasks" / item["task"]
                folder.mkdir(parents=True, exist_ok=True)
                _write(folder / "status.json", {"state": "analyzed"})
                _write(run / "features" / (item["task"] + ".json"), {
                    "task": item["task"], "state": "analyzed",
                    "official": {name2: 1.0 for name2 in fc.FEATURES_6},
                    "flat": {}, "screening_error": {
                        name2: 0.5 for name2 in fc.FEATURES_4}})
            for item in sim_killed:
                folder = run / "tasks" / item["task"]
                folder.mkdir(parents=True, exist_ok=True)
                _write(folder / "status.json", {"state": "simulating"})
            records, errors = ma.analyze_run(run, tasks, {"flat": {}, "detail": None,
                                                          "background": {}})
            self.assertEqual(len(records), 33)
            by_task = {record["task"]: record for record in records}
            for item in with_trace:
                self.assertTrue(by_task[item["task"]]["trace_available"])
            for item in early:
                self.assertEqual(by_task[item["task"]]["state"], "early_stopped")
            for item in official_only:
                record = by_task[item["task"]]
                self.assertFalse(record["trace_available"])
                self.assertEqual(record["state"], "analyzed")
                self.assertEqual(record["official"]["burst_interval_mean"], 1.0)
                self.assertTrue(record["axes"]["temporal"])
                self.assertFalse(record["axes"]["shape"])
            for item in sim_killed:
                self.assertTrue(by_task[item["task"]]["timeout"])
            untouched = [record for record in records
                         if record["state"] == "not_attempted"]
            self.assertEqual(len(untouched), 33 - 11)

    def test_temporal_fraction_independent_from_shape_availability(self):
        records = []
        for index in range(1, 11):
            records.append({
                "task": "c__new%02d" % index, "config_task": "c", "label": "new",
                "seed_index": index, "prepared": True, "worker_attempted": True,
                "timeout": False, "state": "analyzed",
                "official": {name: 1.0 for name in fc.FEATURES_6},
                "screening_error": {name: 0.5 for name in fc.FEATURES_4},
                "shape_distance": (None if index <= 5 else 0.4),
                "temporal_max": 0.5,
                "flags": {"temporal_compatible": True, "shape_close": True,
                          "joint_compatible": None if index <= 5 else True,
                          "evaluable": index > 5},
                "axes": {"temporal": True, "shape": index > 5,
                         "joint": index > 5, "event_qc": False,
                         "background_gap": False},
                "background": {}, "event": {}, "flat": {}})
        summary = ma.summarize_configuration(records, {"event": {}, "background": {}})
        temporal = summary["fractions"]["temporal_compatible"]
        shape = summary["fractions"]["shape_close"]
        self.assertEqual(temporal["denominator"], 10)
        self.assertEqual(shape["denominator"], 5)
        self.assertEqual(summary["axis_evaluable"]["temporal"], 10)
        self.assertEqual(summary["axis_evaluable"]["shape"], 5)
        self.assertEqual(summary["denominators"]["planned"], 10)
        self.assertEqual(summary["primary_success"]["n_analyzed"], 10)

    def test_event_statistics_are_per_seed_and_pooled_is_secondary(self):
        records = []
        for index in range(1, 4):
            counts = [0] * (index * 2) + [2]
            records.append({
                "task": "c__new%02d" % index, "config_task": "c", "label": "new",
                "seed_index": index, "axes": {"temporal": True, "shape": True,
                                              "joint": True, "event_qc": True,
                                              "background_gap": False},
                "event": {"state": "ok", "qc_state": "qc_comparable",
                          "n_epochs_with_recomputed_profile": len(counts),
                          "aggregate": {"count_values": counts,
                                        "median_profile_reverb": {"count": 1},
                                        "event_rmse_vs_reference": {"median": 0.2},
                                        "positions_stats_s": {"median": 1.0},
                                        "spacings_stats_s": {"median": 0.5}}},
                "background": {}, "flat": {}, "official": {}, "screening_error": {},
                "prepared": True, "worker_attempted": True, "timeout": False,
                "state": "analyzed", "temporal_max": 0.5, "shape_distance": 0.3,
                "flags": {}})
        summary = ma.summarize_configuration(records, {"event": {}, "background": {}})
        per_seed = summary["event_per_seed"]["per_seed_median_event_count"]
        self.assertEqual(per_seed["n"], 3)
        pooled = summary["event_pooled_secondary"]
        self.assertEqual(pooled["n_epochs"], 3 + 5 + 7)
        self.assertIn("SECONDARIO", pooled["note"])
        self.assertEqual(summary["denominators"]["qc_comparable"], 3)


class TestProvenanceAndResume(unittest.TestCase):
    def test_source_validation_detects_tampered_plan(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            fx.build_reference_run(tmp / "reference")
            plan = fx.source_plan_to_memory(tmp / "reference")
            good = cs.validate_source(plan, tmp / "reference")
            self.assertTrue(good["ok"], good["problems"])
            plan["tasks"][0]["theta"] = [value + 1.0 for value in
                                         plan["tasks"][0]["theta"]]
            bad = cs.validate_source(plan, tmp / "reference")
            self.assertFalse(bad["ok"])
            self.assertTrue(any("piano" in problem for problem in bad["problems"]))

    def test_source_validation_fails_on_wrong_reference(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            fx.build_reference_run(tmp / "reference")
            plan = fx.source_plan_to_memory(tmp / "reference")
            other = tmp / "other_reference"
            fx.build_reference_run(other)
            (other / "target" / "target.json").write_text(
                json.dumps({"target": {"burst_interval_mean": 999.0}}),
                encoding="utf-8")
            report = cs.validate_source(plan, other)
            self.assertFalse(report["ok"])
            self.assertTrue(any("fingerprint" in problem
                                for problem in report["problems"]))

    def test_resume_recomputes_plan_hash_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            plan = {"protocol": "x", "tasks": [1, 2]}
            plan["sha256"] = cs.plan_selfhash(plan)
            run.mkdir(parents=True, exist_ok=True)
            (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            tampered = dict(plan)
            tampered["sha256"] = "0" * 64
            (run / "plan.json").write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(run_multiseed.ResumeRefused):
                run_multiseed.verify_resume(run, plan, {"sha256": "ref"},
                                            {"sha256": "fp",
                                             "reference_inputs_sha256": "ref"})

    def test_seed_propagation_reads_params_input_not_only_task_json(self):
        with tempfile.TemporaryDirectory() as name:
            tasks_dir = Path(name)
            task = {"task": "t1", "random_seed": 111, "batch_seed": 222}
            folder = tasks_dir / "t1"
            folder.mkdir(parents=True)
            (folder / "task.json").write_text(
                json.dumps({"seeds": {"random_seed": 111, "batch_seed": 222}}),
                encoding="utf-8")
            (folder / "params_input.pickle").write_bytes(pickle.dumps(
                {"params_settings": {"sim_time": 200.1, "random_seed": 111,
                                     "batch_seed": 999}}))
            report = run_multiseed.verify_seed_propagation([task], tasks_dir)
            self.assertFalse(report["ok"])
            self.assertTrue(any("params_input batch_seed" in problem
                                for problem in report["problems"]))

    def test_reuse_problem_rejects_tampered_pickle(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            params = folder / "params_input.pickle"
            params.write_bytes(pickle.dumps(
                {"params_settings": {"sim_time": 200.1, "random_seed": 1,
                                     "batch_seed": 2}}))
            meta = folder / "task.json"
            meta.write_text(json.dumps({"seeds": {"random_seed": 1,
                                                  "batch_seed": 2},
                                        "params_input_sha256": "deadbeef"}),
                            encoding="utf-8")
            item = {"random_seed": 1, "batch_seed": 2}
            self.assertIsNotNone(run_multiseed.reuse_problem(params, meta, item))

    def test_archive_previous_attempts_moves_files(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            tasks_dir = run / "tasks"
            folder = tasks_dir / "t1"
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"state": "simulating"}),
                                                encoding="utf-8")
            (folder / "analysis.json").write_text(json.dumps({"state": "analyzed"}),
                                                  encoding="utf-8")
            log_dir = run / "logs"
            log_dir.mkdir()
            (log_dir / "t1.log").write_text("attempt log", encoding="utf-8")
            archived = run_multiseed.archive_previous_attempts(
                [{"task": "t1"}], tasks_dir, run)
            self.assertEqual(len(archived), 1)
            self.assertFalse((folder / "status.json").exists())
            target = Path(archived[0]["archive"])
            self.assertTrue((target / "status.json").is_file())
            self.assertTrue((target / "analysis.json").is_file())
            self.assertTrue((target / "t1.log").is_file())


class TestFixedGalleries(unittest.TestCase):
    def test_missing_configuration_keeps_ten_fixed_slots(self):
        slots = plots_multiseed.slots([], "pert_c05_s005_0013",
                                      {"pert_c05_s005_0013": "traccia assente"})
        self.assertEqual(len(slots), 10)
        self.assertEqual([record["seed_index"] for record in slots],
                         list(range(1, 11)))
        spec = plots_multiseed.trace_gallery_spec(slots, {"plot": {}},
                                                  {"task": "pert_c05_s005_0013"})
        self.assertEqual(len(spec["cells"]), 11)  # riferimento + 10 slot
        self.assertFalse(any(cell["has_data"] for cell in spec["cells"][1:]))
        self.assertTrue(all("MANCANTE" in cell["subtitle"]
                            for cell in spec["cells"][1:]))

    def test_trace_and_zoom_galleries_use_limited_arrays(self):
        record = {"task": "c__new01", "config_task": "c", "label": "new",
                  "seed_index": 1, "state": "analyzed", "shape_distance": 0.3,
                  "plot": {"trace_t": [float(value) for value in range(100)],
                           "trace_rate": [1.0] * 100,
                           "zoom_rel": [-1.0, 0.0, 1.0], "zoom_rate": [0.0, 1.0, 0.0]}}
        slots = [record] + plots_multiseed.slots([], "c", {})[1:]
        spec = plots_multiseed.zoom_gallery_spec(slots, {"plot": {}},
                                                 {"task": "c"})
        self.assertEqual(len(spec["cells"]), 11)
        self.assertTrue(spec["cells"][1]["has_data"])


if __name__ == "__main__":
    unittest.main()
