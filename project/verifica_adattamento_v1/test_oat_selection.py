"""Selezione: fronte di Pareto, rank (forma, max, somma, ID), inidonei, immutabilita'."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oat_selection as sel


def record(config_id, seed_index, components, state="analyzed", epochs=5,
           kind="variant"):
    return {
        "task": "%s__s%02d" % (config_id, seed_index), "config_id": config_id,
        "kind": kind, "role": "oat", "seed_index": seed_index, "state": state,
        "components": components,
        "event": {"n_epochs_with_recomputed_profile": epochs},
        "dimension_index": 1, "dimension_name": "params.x", "direction": "plus",
        "actual_delta": 0.1, "clamped": False,
    }


def triple(config_id, axes):
    values = dict(zip(sel.AXES, axes))
    return [record(config_id, index, dict(values)) for index in (1, 2, 3)]


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.records = []
        self.records += triple("A", (1.0, 1.0, 1.0, 1.0, 1.0))
        self.records += triple("B", (0.5, 2.0, 1.0, 1.0, 1.0))
        self.records += triple("C", (2.0, 0.5, 1.0, 1.0, 1.0))
        self.records += triple("D", (1.5, 1.5, 1.5, 1.5, 1.5))
        self.records += [record("center_0018", 1, dict(zip(sel.AXES,
                                                           (9.0, 9.0, 9.0, 9.0, 9.0))),
                                kind="center"),
                         record("center_0018", 2, dict(zip(sel.AXES,
                                                           (9.0, 9.0, 9.0, 9.0, 9.0))),
                                kind="center")]

    def test_axis_table_uses_median_over_all_planned_runs(self):
        table = sel.config_axis_table(self.records, expected_runs=3)
        by_id = {row["config_id"]: row for row in table}
        self.assertEqual(by_id["A"]["axes"]["T"], 1.0)
        self.assertTrue(by_id["A"]["eligible"])
        # il centro ha solo 2 repliche su 3: non idoneo
        self.assertFalse(by_id["center_0018"]["eligible"])

    def test_front_and_rank_and_no_filling_from_dominated(self):
        payload = sel.select(self.records, expected_runs=3)
        self.assertEqual(payload["front"], ["A", "B", "C"])
        self.assertNotIn("D", payload["front"])
        # rank per forma S: C (0.5), A (1.0), B (2.0)
        self.assertEqual(payload["ranked_front"][0]["config_id"], "C")
        self.assertEqual(payload["selected"], ["C", "A", "B"])
        # con cap 2 il dominato D non viene mai pescato per riempire
        original = sel.MAX_SELECTED
        sel.MAX_SELECTED = 2
        try:
            payload = sel.select(self.records, expected_runs=3)
        finally:
            sel.MAX_SELECTED = original
        self.assertEqual(payload["selected"], ["C", "A"])
        self.assertNotIn("D", payload["selected"])

    def test_ties_stay_on_the_front_and_break_by_id(self):
        records = []
        records += triple("Z_one", (1.0, 1.0, 1.0, 1.0, 1.0))
        records += triple("A_two", (1.0, 1.0, 1.0, 1.0, 1.0))
        payload = sel.select(records, expected_runs=3)
        self.assertEqual(payload["front"], ["A_two", "Z_one"])
        self.assertEqual(payload["ranked_front"][0]["config_id"], "A_two")

    def test_ineligible_candidates_are_excluded_with_reasons(self):
        records = list(self.records)
        records += [record("bad", 1, dict(zip(sel.AXES, (0.1, 0.1, 0.1, 0.1, 0.1))),
                           state="insufficient_bursts", epochs=0),
                    record("bad", 2, dict(zip(sel.AXES, (0.1, 0.1, 0.1, 0.1, 0.1))),
                           state="insufficient_bursts", epochs=0),
                    record("bad", 3, dict(zip(sel.AXES, (0.1, 0.1, 0.1, 0.1, 0.1))),
                           state="insufficient_bursts", epochs=0)]
        payload = sel.select(records, expected_runs=3)
        by_id = {row["config_id"]: row for row in payload["configs"]}
        self.assertFalse(by_id["bad"]["eligible"])
        self.assertNotIn("bad", payload["front"])
        self.assertTrue(any("stato" in reason
                            for reason in by_id["bad"]["ineligibility_reasons"]))

    def test_missing_component_marks_the_candidate_ineligible(self):
        records = []
        records += triple("A", (1.0, 1.0, 1.0, 1.0, 1.0))
        broken = dict(zip(sel.AXES, (0.1, 0.1, 0.1, 0.1, 0.1)))
        broken["G"] = None
        records += triple("broken", (0.1, 0.1, 0.1, 0.1, 0.1))
        for row in records:
            if row["config_id"] == "broken":
                row["components"]["G"] = None
        payload = sel.select(records, expected_runs=3)
        by_id = {row["config_id"]: row for row in payload["configs"]}
        self.assertFalse(by_id["broken"]["eligible"])
        self.assertTrue(any("G" in reason
                            for reason in by_id["broken"]["ineligibility_reasons"]))

    def test_empty_selection_is_reported_honestly(self):
        payload = sel.select([], expected_runs=3)
        self.assertEqual(payload["selected"], [])
        self.assertTrue(payload["selection_empty"])
        self.assertEqual(payload["n_eligible_candidates"], 0)


class TestImmutability(unittest.TestCase):
    def test_write_once_and_refuse_tamper(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "selection.json"
            payload = sel.select([], expected_runs=3)
            written, state = sel.write_immutable(path, payload)
            self.assertEqual(state, "written")
            _, again = sel.write_immutable(path, payload)
            self.assertEqual(again, "unchanged")
            changed = json.loads(path.read_text())
            changed["selected"] = ["fake"]
            path.write_text(json.dumps(changed), encoding="utf-8")
            stored = sel.read_selection(path)
            status, problems = sel.reconcile(stored, payload)
            self.assertEqual(status, "tampered")
            self.assertTrue(problems)
            with self.assertRaises(sel.SelectionError):
                sel.write_immutable(path, payload)

    def test_reconcile_matches_recomputed_selection(self):
        payload = sel.select([], expected_runs=3)
        status, problems = sel.reconcile(payload, payload)
        self.assertEqual((status, problems), ("match", []))
        self.assertEqual((sel.reconcile(None, payload)), ("fresh", []))


if __name__ == "__main__":
    unittest.main()
