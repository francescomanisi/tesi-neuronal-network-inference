"""Test di selezione (boundary/seed/shortfall) e del classificatore descrittivo."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import classifier
import dataset_selection as ds
import feature_contract as fc
import round_protocol as rp
import vicini_training


def staged(n_pos, n_neg, theta_value=0.5, seed=1):
    rng = np.random.default_rng(seed)
    total = n_pos + n_neg
    features = rng.uniform(0.5, 2.0, (total, len(fc.FEATURES_6)))
    features[:n_pos, fc.FEATURES_6.index("burst_numsubpeaks_mean")] = 1.5
    features[n_pos:, fc.FEATURES_6.index("burst_numsubpeaks_mean")] = 0.0
    return {"theta": np.full((total, fc.THETA_DIM), theta_value),
            "features": features,
            "row_id": np.arange(1, total + 1),
            "batch_seed": np.full(total, 7.0),
            "random_seed": np.arange(100, 100 + total, dtype=float),
            "split": np.array(["train"] * total)}


class TestTrainingSelection(unittest.TestCase):
    def test_selection_is_deterministic_unique_and_logs_probabilities(self):
        data = staged(40, 60)
        first, summary_first = ds.select_training(data, n_pos=10, n_rest=5, seed=99)
        second, summary_second = ds.select_training(data, n_pos=10, n_rest=5, seed=99)
        self.assertEqual([row["row_id"] for row in first],
                         [row["row_id"] for row in second])
        self.assertEqual(summary_first, summary_second)
        self.assertEqual(summary_first["selected"]["with_subpeaks"], 10)
        self.assertEqual(summary_first["selected"]["without_subpeaks"], 5)
        self.assertEqual(summary_first["unique_row_ids"], 15)
        self.assertEqual(summary_first["duplicates"], 0)
        self.assertAlmostEqual(summary_first["inclusion_probability"]["with_subpeaks"],
                               10 / 40)
        self.assertAlmostEqual(summary_first["inclusion_probability"]["without_subpeaks"],
                               5 / 60)
        self.assertTrue(all(row["selection_probability"] > 0 for row in first))
        self.assertTrue(all(row["features_csv"]["burst_numsubpeaks_mean"] is not None
                            for row in first))

    def test_shortfall_is_declared_and_filled_without_duplication(self):
        data = staged(5, 25)
        rows, summary = ds.select_training(data, n_pos=10, n_rest=5, seed=7)
        self.assertEqual(summary["selected"]["with_subpeaks"], 5)
        self.assertEqual(summary["shortfall"]["with_subpeaks"], 5)
        self.assertEqual(summary["shortfall_filled_from_remaining"], 5)
        self.assertEqual(summary["unique_row_ids"], len(rows))
        self.assertEqual(len(rows), 15)
        fills = [row for row in rows if row["shortfall_fill"]]
        self.assertEqual(len(fills), 5)
        self.assertTrue(all(row["stratum"] == "without_subpeaks" for row in fills))
        for row in rows:
            value = row["features_csv"]["burst_numsubpeaks_mean"]
            if row["stratum"] == "with_subpeaks":
                self.assertGreater(value, 0)

    def test_missing_subpeak_feature_is_not_positive(self):
        data = staged(3, 3)
        data["features"][0, fc.FEATURES_6.index("burst_numsubpeaks_mean")] = np.nan
        rows, summary = ds.select_training(data, n_pos=10, n_rest=2, seed=3)
        self.assertEqual(summary["with_subpeaks"], 2)
        self.assertEqual(summary["selected"]["with_subpeaks"], 2)
        # La riga con il valore mancante non e' positiva: se compare, sta nello
        # strato "senza sottopicchi", mai in quello con sottopicchi.
        self.assertNotIn(1, [row["row_id"] for row in rows
                             if row["stratum"] == "with_subpeaks"])

    def test_tiny_dataset_reports_the_actual_shortfall_not_the_requested_one(self):
        data = staged(2, 3)
        rows, summary = ds.select_training(data, n_pos=10, n_rest=5, seed=5)
        self.assertEqual(summary["selected"]["with_subpeaks"], 2)
        self.assertEqual(summary["shortfall"]["with_subpeaks"], 8)
        self.assertEqual(summary["shortfall_requested_from_remaining"], 8)
        self.assertEqual(summary["selected"]["without_subpeaks"], 3)
        self.assertEqual(summary["shortfall"]["without_subpeaks"], 2)
        # nessuno riempimento possibile: il pool negativo e' piu' piccolo della quota
        self.assertEqual(summary["shortfall_filled_from_remaining"], 0)
        self.assertEqual(summary["total_shortfall"], 10)
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(row["shortfall_fill"] for row in rows), 0)

    def test_partial_fill_is_counted_exactly(self):
        data = staged(2, 6)
        rows, summary = ds.select_training(data, n_pos=10, n_rest=2, seed=11)
        self.assertEqual(summary["shortfall"]["with_subpeaks"], 8)
        self.assertEqual(summary["selected"]["without_subpeaks"], 6)
        self.assertEqual(summary["shortfall_filled_from_remaining"], 4)
        self.assertEqual(summary["shortfall"]["without_subpeaks"], 0)
        self.assertEqual(summary["total_shortfall"], 4)
        self.assertEqual(sum(row["shortfall_fill"] for row in rows), 4)


class TestCenterProvenance(unittest.TestCase):
    TARGET = {name: 1.0 for name in fc.FEATURES_6}

    def _write(self, run, payload):
        folder = Path(run) / "esplorazione_morfologia_v1"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "esplorazione.json").write_text(json.dumps(payload),
                                                  encoding="utf-8", newline="\n")

    def test_corrupt_record_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "esplorazione_morfologia_v1"
            folder.mkdir(parents=True)
            (folder / "esplorazione.json").write_text("{non-json", encoding="utf-8")
            with self.assertRaises(ds.SelectionError):
                ds.resolve_centers(run, staged(40, 60), self.TARGET)

    def test_record_without_selection_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self._write(run, {"meta": {}, "selection": None})
            with self.assertRaises(ds.SelectionError):
                ds.resolve_centers(run, staged(40, 60), self.TARGET)

    def test_record_mismatch_fails_instead_of_silently_recomputing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            data = staged(40, 60)
            chosen, _summary = vicini_training.select(data, self.TARGET, 30, 10)
            altered = [dict(item) for item in chosen]
            altered[0]["theta"] = [0.0] * fc.THETA_DIM
            self._write(run, {"selection": altered})
            with self.assertRaises(ds.SelectionError) as context:
                ds.resolve_centers(run, data, self.TARGET)
            self.assertIn("theta", str(context.exception))
            missing = [dict(item) for item in chosen][1:]
            self._write(run, {"selection": missing})
            with self.assertRaises(ds.SelectionError) as context:
                ds.resolve_centers(run, data, self.TARGET)
            self.assertIn("assente nel record", str(context.exception))
            self._write(run, {"selection": [dict(item) for item in chosen]})
            centers, meta = ds.resolve_centers(run, data, self.TARGET)
            self.assertEqual(len(centers), len(rp.PERTURBATION["centers_ranks"]))
            self.assertIn("finished_exploration_record", meta["provenance"])

    def test_without_record_the_provenance_is_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            centers, meta = ds.resolve_centers(Path(tmp), staged(40, 60), self.TARGET)
            self.assertEqual(meta["provenance"], "recomputed_from_staged")
            self.assertEqual([item["center_rank"] for item in centers],
                             list(rp.PERTURBATION["centers_ranks"]))


class TestPerturbations(unittest.TestCase):
    def test_plan_is_balanced_and_deterministic(self):
        centers = [{"center_rank": rank, "center_row_id": 100 + rank,
                    "center_split": "train", "center_task": "vicini_6feature_r%02d" % rank,
                    "random_seed_center": 1.0, "batch_seed_center": 1.0,
                    "features_csv": {}, "theta_center": [0.5] * fc.THETA_DIM}
                   for rank in rp.PERTURBATION["centers_ranks"]]
        bounds = np.tile(np.array([0.0, 1.0]), (fc.THETA_DIM, 1))
        tasks = ds.build_perturbations(centers, bounds, total=500)
        counts = {}
        for task in tasks:
            key = (task["center_rank"], task["sigma"])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(len(tasks), 500)
        self.assertEqual(len(counts), 12)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(sum(counts.values()), 500)
        again = ds.build_perturbations(centers, bounds, total=500)
        self.assertEqual([task["task"] for task in tasks],
                         [task["task"] for task in again])
        self.assertTrue(all(task["noise_seed"] == other["noise_seed"]
                            for task, other in zip(tasks, again)))
        self.assertTrue(all(task["random_seed"] == other["random_seed"]
                            for task, other in zip(tasks, again)))

    def test_clipping_at_the_prior_boundary_is_logged(self):
        # Centri esattamente sui bordi del box: qualunque rumore non nullo viene
        # tagliato, quindi il clipping e' osservabile per costruzione.
        centers = [{"center_rank": rank, "center_row_id": 1 + rank, "center_split": "train",
                    "center_task": "centro", "random_seed_center": 1.0,
                    "batch_seed_center": 1.0, "features_csv": {},
                    "theta_center": [0.0 if index % 2 else 1.0
                                     for index in range(fc.THETA_DIM)]}
                   for rank in rp.PERTURBATION["centers_ranks"]]
        bounds = np.tile(np.array([0.0, 1.0]), (fc.THETA_DIM, 1))
        tasks = ds.build_perturbations(centers, bounds, total=48)
        self.assertTrue(any(task["n_clipped"] > 0 for task in tasks))
        for task in tasks:
            self.assertEqual(task["n_clipped"], len(task["clipped_dims"]))
            self.assertEqual(task["n_clipped"], len(task["clipped_names"]))
            self.assertAlmostEqual(task["clipped_fraction"],
                                   task["n_clipped"] / fc.THETA_DIM)
            for index in task["clipped_dims"]:
                value = task["theta"][index]
                self.assertGreaterEqual(value, bounds[index, 0] - 1e-12)
                self.assertLessEqual(value, bounds[index, 1] + 1e-12)

    def test_unit_box_round_trip(self):
        bounds = np.column_stack([np.full(fc.THETA_DIM, -2.0),
                                  np.full(fc.THETA_DIM, 3.0)])
        theta = np.linspace(-2.0, 3.0, fc.THETA_DIM)
        unit = ds.unit_box(theta, bounds)
        back = ds.from_unit_box(unit, bounds)
        self.assertTrue(np.allclose(theta, back))
        self.assertTrue((unit >= 0).all() and (unit <= 1).all())


class TestClassifier(unittest.TestCase):
    def test_labels_follow_the_preregistered_priority(self):
        plateau = {"occupancy80_first_second": 0.7, "reverb_count": 2,
                   "decay_90_10_s": 1.0, "tail_level_2p5_3": 0.2}
        self.assertEqual(classifier.label_of(plateau)[0], "plateau")
        reverb = {"occupancy80_first_second": 0.1, "reverb_count": 1,
                  "decay_90_10_s": 0.1, "tail_level_2p5_3": 0.0}
        self.assertEqual(classifier.label_of(reverb)[0], "riverberazione")
        shoulder = {"occupancy80_first_second": 0.2, "reverb_count": 0,
                    "decay_90_10_s": 0.7, "tail_level_2p5_3": 0.08}
        self.assertEqual(classifier.label_of(shoulder)[0], "spalla")
        none = {"occupancy80_first_second": 0.2, "reverb_count": 0,
                "decay_90_10_s": 0.1, "tail_level_2p5_3": 0.0}
        self.assertEqual(classifier.label_of(none)[0], "nessuna")
        missing = {"occupancy80_first_second": None, "reverb_count": 0}
        label, reason = classifier.label_of(missing)
        self.assertIsNone(label)
        self.assertIn("occupancy80", reason)

    def test_sparse_classes_are_not_classified(self):
        records = []
        for index in range(30):
            flat = {"occupancy80_first_second": 0.7, "reverb_count": 0,
                    "decay_90_10_s": 1.0, "tail_level_2p5_3": 0.2}
            records.append({"task": "t%d" % index, "theta": [float(index)] * fc.THETA_DIM,
                            "flat": flat, "group": "training", "stratum": "with_subpeaks",
                            "split_group_key": index})
        report = classifier.fit_descriptive(records)
        self.assertIn("non eseguita", report["state"])
        self.assertEqual(report["n_labeled"], 30)

    def test_separable_signal_gives_high_accuracy_and_importance(self):
        rng = np.random.default_rng(4)
        records = []
        for index in range(240):
            informative = float(index % 2)
            theta = np.zeros(fc.THETA_DIM)
            theta[0] = informative
            theta[1] = rng.normal()
            flat = {"occupancy80_first_second": 0.7 if informative else 0.1,
                    "reverb_count": 0.0,
                    "decay_90_10_s": 1.0 if informative else 0.1,
                    "tail_level_2p5_3": 0.2 if informative else 0.0}
            records.append({"task": "t%d" % index, "theta": theta.tolist(), "flat": flat,
                            "group": "perturbazione", "stratum": "sigma_010",
                            "split_group_key": index})
        report = classifier.fit_descriptive(records)
        self.assertEqual(report["state"], "eseguita")
        self.assertGreater(report["balanced_accuracy_holdout"], 0.9)
        top = report["importance"][0]
        self.assertEqual(top["feature"], fc.THETA_NAMES[0])
        self.assertGreater(top["importance_mean"], 0.2)

    def test_group_split_is_deterministic_and_disjoint(self):
        keys = np.arange(20)
        train_a, hold_a = classifier.group_split(keys, 0.7)
        train_b, hold_b = classifier.group_split(keys, 0.7)
        self.assertEqual(train_a.tolist(), train_b.tolist())
        self.assertEqual(hold_a.tolist(), hold_b.tolist())
        self.assertEqual(set(train_a) & set(hold_a), set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
