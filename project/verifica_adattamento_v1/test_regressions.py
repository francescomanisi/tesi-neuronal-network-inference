"""Regressioni del giro di correzione: zero valido, selezione corrotta, output
parziali completi, contabilita' degli avvii, prior/contratto, prepare/trace."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import locale_analysis as la
import locale_protocol as lp
import oat_selection as sel
import run_locale
import source_guard as sg
import test_local_e2e as tle


def _components(T=1.0, S=1.0, L=1.0, G=1.0, D=1.0):
    return {"T": T, "S": S, "L": L, "G": G, "D": D}


def _record(config_id, seed_index, components, state="analyzed", epochs=5):
    return {"task": "%s__s%02d" % (config_id, seed_index), "config_id": config_id,
            "kind": "variant", "role": "oat", "seed_index": seed_index,
            "state": state, "components": components,
            "shape_distance": components.get("S"), "temporal_max": components.get("T"),
            "event": {"n_epochs_with_recomputed_profile": epochs},
            "screening_error": {}, "official": {}, "background": {}, "flat": {},
            "dimension_index": 1, "dimension_name": "params.x", "direction": "plus"}


class ZeroIsAValue(unittest.TestCase):
    def test_zero_temporal_error_is_evaluable(self):
        record = _record("A", 1, _components())
        record["screening_error"] = {name: 0.0 for name in la.fc.FEATURES_4}
        self.assertTrue(la._axes(record)["temporal"])
        self.assertTrue(la._axes(record)["joint"])

    def test_none_or_nan_is_not_evaluable_but_zero_is(self):
        record = _record("A", 1, _components())
        record["screening_error"] = {name: 0.0 for name in la.fc.FEATURES_4}
        record["screening_error"][la.fc.FEATURES_4[0]] = None
        self.assertFalse(la._axes(record)["temporal"])
        record["screening_error"][la.fc.FEATURES_4[0]] = float("nan")
        self.assertFalse(la._axes(record)["temporal"])

    def test_selection_accepts_a_zero_axis(self):
        records = [_record("A", index, _components(T=0.0)) for index in (1, 2, 3)]
        payload = sel.select(records, expected_runs=3)
        by_id = {row["config_id"]: row for row in payload["configs"]}
        self.assertTrue(by_id["A"]["eligible"])
        self.assertEqual(by_id["A"]["axes"]["T"], 0.0)
        self.assertIn("A", payload["front"])


class SelectionFailClosed(unittest.TestCase):
    def test_corrupt_selection_is_not_treated_as_absent(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "selection.json"
            path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(sel.SelectionError):
                sel.read_selection(path)
            with self.assertRaises(sel.SelectionError):
                sel.write_immutable(path, sel.select([], expected_runs=3))
            self.assertEqual(path.read_text(encoding="utf-8"), "{not-json")

    def test_tampered_selection_refuses_resume_and_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name, dimensions=1)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            self.assertEqual(run_locale.execute(
                args, modules=modules, bounds=case["bounds"], env=case["env"],
                configs_override=case["configs"]), 0)
            path = args.run / "selection.json"
            payload = json.loads(path.read_text())
            self.assertNotEqual(payload["selected"], ["oat_d01_plus"])
            payload["selected"] = ["oat_d01_plus"]     # valore palesemente diverso
            path.write_text(json.dumps(payload), encoding="utf-8")
            before = path.read_bytes()
            args.resume = True
            with self.assertRaises(sel.SelectionError):
                run_locale.execute(args, modules=modules, bounds=case["bounds"],
                                   env=case["env"],
                                   configs_override=case["configs"])
            self.assertEqual(path.read_bytes(), before)


class Disjointness(unittest.TestCase):
    def test_run_inside_an_input_is_refused(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            reference = root / "reference"
            (reference / "target").mkdir(parents=True)
            with self.assertRaises(sg.DisjointnessError):
                sg.assert_paths_disjoint(reference / "run", [reference])
            with self.assertRaises(sg.DisjointnessError):
                sg.assert_paths_disjoint(root, [reference])
            self.assertIn("run", sg.assert_paths_disjoint(root / "run", [reference]))

    def test_symlinked_parent_is_resolved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            real = root / "real_input"
            real.mkdir()
            link = root / "link_input"
            try:
                os.symlink(real, link, target_is_directory=True)
            except (OSError, NotImplementedError, AttributeError):
                self.skipTest("symlink non supportati su questo host")
            with self.assertRaises(sg.DisjointnessError):
                sg.assert_paths_disjoint(link / "run", [real])

    def test_launcher_checks_disjointness_before_output_mutation(self):
        script = (Path(__file__).resolve().parent / "avvia_round_locale.sh"
                  ).read_text(encoding="utf-8")
        guard = script.index("source_guard.py")
        mkdir = script.index('mkdir -p -- "$run"')
        self.assertLess(guard, mkdir,
                        "la guardia di disgiunzione deve precedere la creazione "
                        "della cartella di output")


class PriorContract(unittest.TestCase):
    def test_contract_mode_does_not_need_the_pickle(self):
        import dry_plan_locale as dp
        with tempfile.TemporaryDirectory() as name:
            source = fx.build_source_plan(Path(name) / "source", None)
            payload = dp.build(source["path"], None, None, None, None)
            self.assertIn("contratto documentato", payload["bounds_source"]["source"])
            self.assertIn("bounds_sha256", payload["bounds_source"])
            self.assertLessEqual(payload["oat_counts"]["configs"],
                                 1 + len(dp.lp.DOSE_CONFIGS))
            self.assertGreaterEqual(payload["oat_counts"]["configs"], 1)

    def test_pickle_path_requires_explicit_flag(self):
        import dry_plan_locale as dp
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = fx.build_source_plan(root / "source", None)
            params = root / "prior.pickle"
            params.write_bytes(b"not-a-real-prior")
            with self.assertRaises(SystemExit):
                dp.build(source["path"], params, "0" * 64, None, None,
                         allow_prior_pickle=False)

    def test_contract_mismatch_is_enforced(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            contract = json.loads((Path(__file__).resolve().parent /
                                   "PRIOR_CONTRACT.json").read_text())
            # Stesso numero di righe, ma un bound diverso: il confronto deve fallire.
            lines = contract["distribution"].splitlines()
            lines[0] = lines[0].replace("high: 0.9800000190734863", "high: 0.99")
            contract["distribution"] = "\n".join(lines) + "\n"
            bad = root / "PRIOR_CONTRACT_bad.json"
            bad.write_text(json.dumps(contract), encoding="utf-8")

            class FakeMarginal:
                def __init__(self, low, high):
                    self.low, self.high = low, high

            names, bounds = sg.contract_bounds(
                Path(__file__).resolve().parent / "PRIOR_CONTRACT.json")
            fake = type("FakePrior", (), {})()
            fake.names = list(names)
            fake.marginals = [FakeMarginal(*bounds[index]) for index in range(len(names))]
            fake.b2_units = [""] * len(names)
            sg.assert_contract_match(fake, Path(__file__).resolve().parent /
                                     "PRIOR_CONTRACT.json")
            with self.assertRaises(sg.SourceGuardError):
                import prior_guard
                sg.assert_contract_match(fake, bad)


class PrepareAndReuse(unittest.TestCase):
    class BoomDataUtils:
        def fill_params_dict(self, params_sim, frame, prior_dict, n):
            raise RuntimeError("fixture: fill_params_dict non disponibile")

    def test_failed_preparation_is_not_sent_to_the_simulator(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            params = root / "params.pickle"
            params.write_bytes(pickle.dumps({"fixture": True}))
            tasks = [{"task": "t1", "config_id": "c1", "label": "screen",
                      "seed_index": 1, "theta": [0.5] * 28,
                      "theta_sha256": "x" * 64, "random_seed": 1, "batch_seed": 2,
                      "theta_named": {}}]
            prepared, failures, contract = run_locale.prepare_tasks(
                tasks, root / "tasks", params, {}, self.BoomDataUtils(),
                second_unit=1.0, run=root / "run")
            self.assertEqual(prepared, [])
            self.assertEqual(len(failures), 1)
            self.assertEqual(contract["failed_tasks"], ["t1"])
            self.assertTrue((root / "tasks" / "t1" / "prepare_failed.json").is_file())

    def test_stale_or_unverifiable_cache_is_rejected_and_archived(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            task = root / "tasks" / "t1"
            task.mkdir(parents=True)
            params_run = {"params_settings": {"sim_time": run_locale.EXPECTED_DURATION_S,
                                              "random_seed": 1, "batch_seed": 2,
                                              "params_Epop.C": 100.0}}
            (task / "params_input.pickle").write_bytes(pickle.dumps(params_run))
            meta = {"state": "prepared", "task": "t1", "config_id": "c1",
                    "label": "screen", "seed_index": 1, "theta_sha256": "wrong",
                    "seeds": {"random_seed": 1, "batch_seed": 2},
                    "params_input_sha256":
                        run_locale.sha256_file(task / "params_input.pickle")}
            (task / "task.json").write_text(json.dumps(meta), encoding="utf-8")
            item = {"task": "t1", "config_id": "c1", "label": "screen",
                    "seed_index": 1, "theta": [0.5] * 28, "theta_sha256": "right",
                    "random_seed": 1, "batch_seed": 2}
            reason = run_locale.reuse_problem(task / "params_input.pickle",
                                              task / "task.json", item, 1.0)
            self.assertIn("theta_sha256", reason)
            archive = run_locale.archive_rejected_prepare(root, "t1", reason)
            self.assertTrue((Path(archive["archive"]) / "params_input.pickle").is_file())
            self.assertFalse((task / "params_input.pickle").exists())


class RetryAccounting(unittest.TestCase):
    def test_launch_counter_survives_pool_crash_before_results(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            task = {"task": "a", "random_seed": 1, "config_id": "center_0018",
                    "circuit": 0, "seed_index": 1}
            def interrupted_pool(tasks, command_for, *args, **kwargs):
                command_for(*tasks[0])
                raise RuntimeError("pool interrupted before result collection")
            with patch("pool_runner.run_pool", side_effect=interrupted_pool):
                with self.assertRaisesRegex(RuntimeError, "pool interrupted"):
                    run_locale.simulate_tasks([task], root / "tasks", root / "ref",
                                              root / "params", root, root, 1, 10,
                                              None)
            self.assertEqual(run_locale.start_count(root, "a"), 1)

    def test_deadline_does_not_consume_an_attempt(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            run_locale.record_starts(run, [
                {"task": "a", "state": "not_run_deadline"},
                {"task": "b", "state": "failed", "returncode": 3}])
            self.assertEqual(run_locale.start_count(run, "a"), 0)
            self.assertEqual(run_locale.start_count(run, "b"), 1)

    def test_archived_failure_without_a_new_start_still_retries(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = root / "run"
            tasks_dir = root / "tasks"
            (tasks_dir / "t1").mkdir(parents=True)
            (tasks_dir / "t1" / "status.json").write_text(
                json.dumps({"state": "simulating"}), encoding="utf-8")
            # un tentativo archiviato ma MAI un secondo avvio
            (run / "attempts" / "t1" / "20260101T000000Z").mkdir(parents=True)
            done, pending = run_locale.pending_tasks(
                [{"task": "t1"}], tasks_dir, run)
            self.assertEqual(done, [])
            self.assertEqual([item["task"] for item in pending], ["t1"])
            # dopo il secondo avvio reale il task esaurisce i tentativi
            run_locale.record_starts(run, [{"task": "t1", "state": "failed"}])
            run_locale.record_starts(run, [{"task": "t1", "state": "timeout"}])
            done, pending = run_locale.pending_tasks(
                [{"task": "t1"}], tasks_dir, run)
            self.assertEqual(len(done), 1)
            self.assertEqual(pending, [])

    def test_run_counts_separate_planned_attempted_and_attempts(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            run_locale.record_starts(run, [{"task": "a", "state": "ok"},
                                           {"task": "a", "state": "timeout"}])
            counts = run_locale._run_counts([{"task": "a"}, {"task": "b"}], run)
            self.assertEqual(counts["planned_tasks"], 2)
            self.assertEqual(counts["tasks_attempted_unique"], 1)
            self.assertEqual(counts["total_attempts"], 2)
            self.assertEqual(counts["tasks_never_attempted"], 1)


class PartialCheckpoints(unittest.TestCase):
    def test_validation_partial_includes_rows_csv_and_figures(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name, dimensions=1)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            self.assertEqual(run_locale.execute(
                args, modules=modules, bounds=case["bounds"], env=case["env"],
                configs_override=case["configs"]), 0)
            run = args.run
            # rompe UN task di validazione: il gate resta incompleto
            victim = sorted((run / "tasks").glob("center_0018__v0*"))[0]
            (victim / "analysis.json").unlink()
            (victim / "metrics.json").unlink()
            args.resume = True
            args.skip_sims = True
            code = run_locale.execute(args, modules=modules, bounds=case["bounds"],
                                      env=case["env"],
                                      configs_override=case["configs"])
            self.assertEqual(code, 3)
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["checkpoint_stage"], "validation")
            planned = len(json.loads(
                (run / "validation_plan.json").read_text())["tasks"])
            rows = (run / "per_task_validation.csv").read_text().splitlines()
            self.assertEqual(len(rows) - 1, planned)
            summary = json.loads((run / "locale_summary.json").read_text())
            self.assertEqual(summary["validation_state"]["state"], "incomplete")
            self.assertEqual(len(summary["validation_summaries"]),
                             1 + len(summary["selection"]["selected"]))
            self.assertTrue(summary["figures"].get("rendered", 0) > 0)
            figure_index = json.loads((run / "figures_index.json").read_text())
            rendered = {item["figure_id"] for item in figure_index["figures"]}
            self.assertIn("galleria_validazione_center_0018", rendered)
            self.assertIn("zoom_validazione_center_0018", rendered)
            # la selezione congelata e' rimasta identica
            self.assertTrue((run / "selection.json").is_file())
            self.assertIn("validazione", (run / "REPORT_ADATTAMENTO.md"
                                          ).read_text())

    def test_missing_trace_on_analyzed_task_is_an_explicit_partial(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name, dimensions=1)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            self.assertEqual(run_locale.execute(
                args, modules=modules, bounds=case["bounds"], env=case["env"],
                configs_override=case["configs"]), 0)
            run = args.run
            victim = sorted((run / "tasks").glob("center_0018__s0*"))[0]
            (victim / "rate_trace.npz").unlink()
            args.resume = True
            code = run_locale.execute(args, modules=modules, bounds=case["bounds"],
                                      env=case["env"],
                                      configs_override=case["configs"])
            self.assertEqual(code, 3)
            status = json.loads((run / "run_status.json").read_text())
            self.assertTrue(any("senza traccia" in reason
                                for reason in status["partial_reasons"]))
            summary = json.loads((run / "locale_summary.json").read_text())
            planned = len(json.loads((run / "plan.json").read_text())["screening_tasks"])
            rows = (run / "per_task_screening.csv").read_text().splitlines()
            self.assertEqual(len(rows) - 1, planned)


class PairedRows(unittest.TestCase):
    def test_seven_explicit_rows_with_seed_pairs_and_reasons(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name, dimensions=1)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            self.assertEqual(run_locale.execute(
                args, modules=modules, bounds=case["bounds"], env=case["env"],
                configs_override=case["configs"]), 0)
            summary = json.loads((args.run / "locale_summary.json").read_text())
            paired = summary["paired_validation"]
            self.assertEqual(paired["n_validation_seeds_planned"], 7)
            self.assertEqual(len(paired["center_rows"]), 7)
            for config_id, block in paired["candidates"].items():
                for axis in ("T", "S", "L", "G", "D"):
                    rows = block["per_axis"][axis]["rows"]
                    self.assertEqual(len(rows), 7, (config_id, axis))
                    for index, row in enumerate(rows, start=1):
                        self.assertEqual(row["index"], index)
                        self.assertIsNotNone(row["random_seed"])
                        self.assertIsNotNone(row["batch_seed"])
                        if row["delta"] is not None:
                            self.assertAlmostEqual(
                                row["delta"],
                                float(row["candidate_value"]) - float(row["center_value"]),
                                places=12)
                        else:
                            self.assertTrue(row["reason"])
            # una riga con motivo: task del centro rimosso dopo la validazione
            run = args.run
            victim = sorted((run / "tasks").glob("center_0018__v0*"))[0]
            (victim / "analysis.json").unlink()
            (victim / "metrics.json").unlink()
            args.resume = True
            args.skip_sims = True
            run_locale.execute(args, modules=modules, bounds=case["bounds"],
                               env=case["env"], configs_override=case["configs"])
            summary = json.loads((run / "locale_summary.json").read_text())
            paired = summary["paired_validation"]
            missing_rows = [row for block in paired["candidates"].values()
                            for row in block["per_axis"]["T"]["rows"]
                            if row["delta"] is None]
            self.assertTrue(missing_rows)
            self.assertTrue(all(row["reason"] for row in missing_rows))
            self.assertEqual(len(paired["center_rows"]), 7)


class BackendVersions(unittest.TestCase):
    def test_backend_versions_are_explicit(self):
        report = run_locale.backend_versions()
        for name in ("brian2", "automind", "sbi", "torch"):
            self.assertIn(name, report)
            self.assertIn(report[name]["state"], ("available", "unavailable"))
            if report[name]["state"] == "unavailable":
                self.assertTrue(report[name]["error"])
        self.assertIn("automind_pinned_source", report)


class PairedTableRenders(unittest.TestCase):
    """Job 144282: `tabella_paired` aveva solo l'intestazione e matplotlib.table
    falliva con IndexError, quindi `validazione_paired` (obbligatoria) spariva."""

    def _records(self, config_ids):
        rows = []
        for config_id in config_ids:
            for index in range(1, 8):
                rows.append({"label": "valid", "config_id": config_id,
                             "seed_index": index,
                             "components": _components(T=0.1 * index)})
        return rows

    def _render(self, spec):
        import plot_figures
        with tempfile.TemporaryDirectory() as name:
            png, pdf = Path(name) / "p.png", Path(name) / "p.pdf"
            plot_figures.render(spec, png, pdf)
            self.assertTrue(png.is_file())

    def test_table_has_data_rows_and_renders(self):
        import plots_locale
        spec = plots_locale.paired_validation_spec(
            self._records(["center_0018", "oat_d01_minus"]),
            {"selected": ["oat_d01_minus"]})
        table = [p for p in spec["panels"] if p["id"] == "tabella_paired"][0]
        self.assertEqual(len(table["rows"]) - 1, len(lp.SELECTION["axes"]))
        self.assertTrue(all(row[3] == "7" for row in table["rows"][1:]))
        self._render(spec)

    def test_empty_selection_still_renders(self):
        import plots_locale
        spec = plots_locale.paired_validation_spec(
            self._records(["center_0018"]), {"selected": []})
        table = [p for p in spec["panels"] if p["id"] == "tabella_paired"][0]
        self.assertEqual(len(table["rows"]), 2)
        self._render(spec)


if __name__ == "__main__":
    unittest.main()
