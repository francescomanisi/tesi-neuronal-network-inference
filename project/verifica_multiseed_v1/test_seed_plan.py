"""Piano dei semi: 10 coppie nuove deterministiche, replay esatto, no collisioni."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixture_synthetic as fx
import config_selection as cs
import seed_plan as sp


def fixture_configs():
    configs, provenance = cs.select_configurations(fx.source_plan_to_memory())
    return configs, provenance


class TestSeedPlan(unittest.TestCase):
    def test_exactly_ten_new_pairs_and_deterministic(self):
        configs, _ = fixture_configs()
        first = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs))
        second = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        for pair in first:
            self.assertGreaterEqual(pair["random_seed"], 1)
            self.assertGreaterEqual(pair["batch_seed"], 1)

    def test_new_pairs_do_not_collide_with_original_or_each_other(self):
        configs, _ = fixture_configs()
        forbidden = sp.original_pairs(configs)
        pairs = sp.choose_seed_pairs(forbidden_pairs=forbidden)
        observed = {(pair["random_seed"], pair["batch_seed"]) for pair in pairs}
        self.assertEqual(len(observed), 10)
        self.assertFalse(observed & forbidden)

    def test_build_and_validate_33_tasks_paired_and_replay_exact(self):
        configs, _ = fixture_configs()
        pairs = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs))
        tasks = sp.build_tasks(configs, pairs)
        counts = sp.validate_tasks(tasks, configs, pairs)
        self.assertEqual(counts["total"], 33)
        self.assertEqual(counts["new"], 30)
        self.assertEqual(counts["replay"], 3)
        for config in configs:
            bucket = counts["per_configuration"][config["task"]]
            self.assertEqual(bucket, {"new": 10, "replay": 1})
            new_tasks = [item for item in tasks
                         if item["config_task"] == config["task"]
                         and item["label"] == "new"]
            self.assertEqual([(item["random_seed"], item["batch_seed"])
                              for item in new_tasks],
                             [(pair["random_seed"], pair["batch_seed"])
                              for pair in pairs])
            replay = [item for item in tasks
                      if item["config_task"] == config["task"]
                      and item["label"] == "replay"][0]
            self.assertEqual((replay["random_seed"], replay["batch_seed"]),
                             (config["random_seed"], config["batch_seed"]))

    def test_duplicate_new_pair_is_rejected(self):
        configs, _ = fixture_configs()
        pairs = sp.choose_seed_pairs(forbidden_pairs=sp.original_pairs(configs))
        tasks = sp.build_tasks(configs, pairs)
        # Forza una collisione fra due coppie nuove: la validazione deve fallire.
        tasks[0]["random_seed"] = tasks[1]["random_seed"]
        tasks[0]["batch_seed"] = tasks[1]["batch_seed"]
        with self.assertRaises(sp.SeedPlanError):
            sp.validate_tasks(tasks, configs, pairs)


if __name__ == "__main__":
    unittest.main()
