"""E2E con guasti iniettati: deadline parziale, task incompleto, traccia mancante
e screening tutto non idoneo (fase B saltata). Esercita la VERA pipeline.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_local_e2e as tle


class TestInjectedFaultEndToEnd(unittest.TestCase):
    def test_deadline_partial_resume_and_selection_gate(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            args.time_budget_hours = 0.0
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 3)
            run = args.run
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["state"], "partial_for_review")
            self.assertEqual(status["checkpoint_stage"], "screening")
            self.assertFalse((run / "selection.json").is_file())
            gate = json.loads((run / "screening_gate.json").read_text())
            self.assertFalse(gate["complete"])
            # resume: screening prima, selezione dopo
            args.time_budget_hours = 0.5
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 0)
            self.assertTrue((run / "selection.json").is_file())
            summary = json.loads((run / "locale_summary.json").read_text())
            self.assertEqual(summary["validation_state"]["state"], "validated")

    def test_incomplete_screening_task_blocks_selection(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 0)
            run = args.run
            selection_before = (run / "selection.json").read_bytes()
            victim = sorted((run / "tasks").glob("center_0018__s0*"))[0]
            (victim / "analysis.json").unlink()
            (victim / "metrics.json").unlink()
            args.resume = True
            args.skip_sims = True
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 3)
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["checkpoint_stage"], "screening")
            self.assertEqual((run / "selection.json").read_bytes(), selection_before)

    def test_missing_trace_keeps_row_and_denominator(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 0)
            run = args.run
            victim = sorted((run / "tasks").glob("center_0018__s0*"))[0]
            (victim / "rate_trace.npz").unlink()
            args.resume = True
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            # la traccia persa rende i record di screening divergenti dalla
            # selezione congelata: il run resta PARZIALE e riusa la selezione
            # approvata, senza riscriverla.
            self.assertEqual(code, 3)
            status = json.loads((run / "run_status.json").read_text())
            self.assertTrue(status["partial"])
            state = json.loads((run / "selection_state.json").read_text())
            self.assertEqual(state["divergence"]["state"],
                             "divergence_frozen_reused")
            summary = json.loads((run / "locale_summary.json").read_text())
            self.assertIsNotNone(summary["selection_divergence"])
            planned = len(json.loads((run / "plan.json").read_text())["screening_tasks"])
            rows = (run / "per_task_screening.csv").read_text().splitlines()
            self.assertEqual(len(rows) - 1, planned)
            missing = sum(item["denominators"].get("missing_trace", 0)
                          for item in summary["screening_summaries"])
            self.assertGreaterEqual(missing, 1)

    def test_all_invalid_screening_skips_phase_b_honestly(self):
        with tempfile.TemporaryDirectory() as name:
            case = tle.build_case(name)
            modules = tle.load_fake_modules(case["fake"])
            args = case["args"]
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 0)
            run = args.run
            for folder in (run / "tasks").glob("*/"):
                if folder.name.startswith("_") or "__v" in folder.name:
                    continue
                (folder / "analysis.json").write_text(
                    json.dumps({"state": "insufficient_bursts"}), encoding="utf-8")
                (folder / "metrics.json").unlink(missing_ok=True)
            for path in (run / "selection.json", run / "validation_plan.json",
                         run / "validation_summaries.json"):
                path.unlink(missing_ok=True)
            for folder in (run / "tasks").glob("*__v*/"):
                for item in folder.iterdir():
                    item.unlink()
            args.resume = True
            code = tle.run_locale.execute(args, modules=modules,
                                          bounds=case["bounds"], env=case["env"],
                                          configs_override=case["configs"])
            self.assertEqual(code, 0)
            summary = json.loads((run / "locale_summary.json").read_text())
            self.assertEqual(summary["validation_state"]["state"],
                             "skipped_no_candidates")
            self.assertEqual(summary["selection"]["selected"], [])
            self.assertIn("saltata", summary["validation_state"]["reason"])
            report = (run / "REPORT_ROUND_LOCALE0018.md").read_text()
            self.assertIn("Fase B non eseguita", report)


if __name__ == "__main__":
    unittest.main()
