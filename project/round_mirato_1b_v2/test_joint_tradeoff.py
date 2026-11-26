"""Compromessi forma/tempi: Pareto, flag congelati, rappresentanti, CSV."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit_contract as ac
import feature_contract as fc
import joint_tradeoff as jt
import round_protocol as rp


def record(task, distance, temporal, group="training_with_subpeaks",
           stratum="with_subpeaks", state="analyzed", per_feature=None):
    return {"task": task, "group_label": group, "stratum": stratum, "state": state,
            "shape_distance": distance, "temporal_max": temporal,
            "temporal_per_feature": per_feature or {}}


class TestPareto(unittest.TestCase):
    def test_frontier_keeps_ties_and_drops_dominated(self):
        points = [
            {"task": "a", "shape_distance": 1.0, "temporal_max": 5.0},
            {"task": "b", "shape_distance": 2.0, "temporal_max": 4.0},
            {"task": "c", "shape_distance": 3.0, "temporal_max": 6.0},
            {"task": "d", "shape_distance": 2.0, "temporal_max": 4.0},
            {"task": "e", "shape_distance": 4.0, "temporal_max": 9.0},
            {"task": "f", "shape_distance": 0.5, "temporal_max": 8.0},
        ]
        frontier = jt.pareto_frontier(points)
        self.assertEqual([point["task"] for point in frontier],
                         ["f", "a", "b", "d"])
        self.assertEqual(jt.pareto_frontier([{"task": "x", "shape_distance": None,
                                              "temporal_max": 1.0}]), [])

    def test_pareto_representatives_are_deterministic_and_capped(self):
        frontier = [{"task": "t%02d" % index, "shape_distance": float(index),
                     "temporal_max": float(100 - index)} for index in range(30)]
        chosen = jt.pareto_representatives(frontier, 10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(chosen[0]["task"], "t00")
        self.assertEqual(chosen[-1]["task"], "t29")
        self.assertEqual(jt.pareto_representatives(frontier[:3], 10),
                         frontier[:3])


class TestFlags(unittest.TestCase):
    def test_thresholds_are_the_job1_frozen_ones(self):
        self.assertEqual(rp.JOINT["temporal_threshold"], 1.0)
        self.assertEqual(rp.JOINT["shape_distance_threshold"], 1.0)
        self.assertTrue(jt.flags(0.9, 0.9)["joint_compatible"])
        self.assertFalse(jt.flags(1.0, 0.5)["shape_close"])
        self.assertFalse(jt.flags(0.5, 1.0)["temporal_compatible"])
        missing = jt.flags(None, 0.5)
        self.assertFalse(missing["evaluable"])
        self.assertIsNone(missing["joint_compatible"])

    def test_temporal_max_requires_all_four_features(self):
        errors = {name: 0.1 * (index + 1) for index, name in
                  enumerate(fc.FEATURES_4)}
        value, missing = jt.temporal_max(errors)
        self.assertFalse(missing)
        self.assertAlmostEqual(value, 0.4, places=9)
        broken = dict(errors)
        broken.pop(fc.FEATURES_4[-1])
        self.assertEqual(jt.temporal_max(broken), (None, True))
        self.assertEqual(jt.temporal_max(None), (None, True))

    def test_distance_from_flat_matches_job1_formula(self):
        flat = {key: 1.0 for key in rp.DISTANCE["scales"]}
        reference = {key: 1.0 for key in rp.DISTANCE["scales"]}
        distance, missing = jt.distance_from_flat(flat, reference)
        self.assertEqual(missing, [])
        self.assertAlmostEqual(distance, 0.0, places=12)
        flat["rise_10_90_s"] = 1.05
        distance, _ = jt.distance_from_flat(flat, reference)
        self.assertAlmostEqual(distance,
                               0.05 / rp.DISTANCE["scales"]["rise_10_90_s"]
                               / len(rp.DISTANCE["scales"]), places=9)
        del flat["tail_level_2p5_3"]
        self.assertIsNone(jt.distance_from_flat(flat, reference)[0])


class TestRepresentatives(unittest.TestCase):
    def _records(self):
        rows = []
        for index in range(12):
            group = ("training_with_subpeaks" if index < 8
                     else "perturbazione_sigma_005")
            rows.append(record("t%02d" % index, 0.1 * (index + 1),
                               0.1 * (12 - index), group=group))
        return rows

    def test_union_is_deduped_capped_and_explained(self):
        rows = self._records()
        shape_rows = {row["task"]: {"task": row["task"],
                                    "shape_distance": row["shape_distance"]}
                      for row in rows}
        union = jt.representative_union(rows, shape_rows)
        self.assertLessEqual(len(union), ac.JOINT["representatives"]["cap"])
        tasks = [item["task"] for item in union]
        self.assertEqual(len(tasks), len(set(tasks)))
        self.assertIn("top_job1_forma", union[0]["reasons"])
        self.assertTrue(any("migliore_perturbazione" in item["reasons"]
                            for item in union))
        merged = [item for item in union if len(item["reasons"]) > 1]
        self.assertTrue(merged)

    def test_evaluate_denominators_and_rows(self):
        rows = self._records() + [record("t99", None, 0.5)]
        output = jt.evaluate(rows, {})
        self.assertEqual(output["denominators"]["n_total"], len(rows))
        self.assertEqual(output["denominators"]["n_evaluable"], len(rows) - 1)
        self.assertIn("distanza di forma mancante",
                      output["denominators"]["excluded_reasons"])
        self.assertGreaterEqual(output["counts"]["shape_close"], 0)
        self.assertTrue(output["frontier"])
        with tempfile.TemporaryDirectory() as tmp:
            path = jt.write_rows_csv(Path(tmp) / "joint.csv", output["rows"])
            text = path.read_text(encoding="utf-8")
            self.assertIn("temporal_compatible", text)
            self.assertIn("t00", text)

    def test_load_shape_ranking_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shape_ranking.csv"
            path.write_text(
                "excluded,group,missing_features,rank,shape_distance,task\n"
                "False,training,[],1,2.5,t1\n"
                "True,perturbazione,a|b,,,t2\n", encoding="utf-8", newline="\n")
            rows = jt.load_shape_ranking(path)
            self.assertEqual(rows["t1"]["shape_distance"], 2.5)
            self.assertTrue(rows["t2"]["excluded"])
            self.assertEqual(rows["t2"]["missing_features"], ["a", "b"])
            self.assertEqual(jt.old_top_tasks(rows, 2), ["t1"])


if __name__ == "__main__":
    unittest.main()
