"""Etichette corrette: 0 vs n/d, mediana vs per-seme vs pooled, None, sottotitolo."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import multiseed_analysis as ma
import plots_multiseed
import report_multiseed as report


def _summary():
    return {
        "task": "pert_c05_s005_0013", "role": "candidate_best_perturbation",
        "denominators": {"planned": 10, "prepared": 10, "attempted": 9, "analyzed": 8,
                         "insufficient_bursts": 1, "early_stopped": 1, "failed": 0,
                         "timeout": 0, "missing": 0, "qc_comparable": 8,
                         "missing_trace": 1, "never_attempted": 0,
                         "evaluable_temporal": 9, "evaluable_shape": 8,
                         "evaluable_joint": 8, "evaluable_background_gap": 7},
        "primary_success": {"n_analyzed": 8, "denominator": 10, "value": 0.8},
        "axis_evaluable": {"planned": 10, "temporal": 9, "shape": 8, "joint": 8,
                           "event_qc": 8, "background_gap": 7},
        "fractions": {"temporal_compatible": {"n": 7, "denominator": 9,
                                              "value": 7 / 9},
                      "shape_close": {"n": 4, "denominator": 8, "value": 0.5},
                      "joint_compatible": {"n": 4, "denominator": 8, "value": 0.5}},
        "median_profile_reverb": {
            "n_evaluable": 8, "n_missing": 2, "n_with_reverb": 2,
            "fraction_with_reverb": {"n": 2, "denominator": 8, "value": 0.25},
            "histogram": {"n_with_0": 6, "n_with_1": 2, "n_with_2": 0,
                          "n_with_3plus": 0}, "count_stats": {"n": 8}},
        "event_per_seed": {"n_seeds_comparable": 8,
                           "per_seed_median_event_count": {"n": 8, "median": 1.0,
                                                           "q25": 0.0, "q75": 2.0,
                                                           "min": 0.0, "max": 3.0},
                           "per_seed_rmse_median": {"n": 8, "median": 0.4,
                                                    "q25": 0.3, "q75": 0.5,
                                                    "min": 0.2, "max": 0.6}},
        "event_pooled_secondary": {
            "n_epochs": 50,
            "histogram": {"n_with_0": 20, "n_with_1": 18, "n_with_2": 8,
                          "n_with_3plus": 4}},
        "event_low_qc": {"n": 2, "rows": [{"task": "x__new01"},
                                          {"task": "x__new02"}]},
        "background": {}, "temporal_error_per_feature": {},
        "temporal_max": {}, "shape_distance": {}, "event_rmse_vs_reference": {},
        "accepted_epochs": {}, "temporal_max_all_planned": {},
        "official_features": {}, "new_features": {},
    }


class TestLabels(unittest.TestCase):
    def test_zero_is_zero_and_missing_is_not_zero(self):
        self.assertEqual(report.fmt(0.0), "0")
        self.assertEqual(report.fmt(0), "0")
        self.assertEqual(report.fmt(None), "n/d")
        self.assertEqual(report.fmt(float("nan")), "n/d")
        self.assertNotEqual(report.fmt(0.0), "n/d")

    def test_reverb_zero_preserved_and_missing_is_not_zero(self):
        self.assertEqual(report.reverb_count_label(0), "0")
        self.assertEqual(report.reverb_count_label(2), "2")
        self.assertEqual(report.reverb_count_label(None), "n/d")
        self.assertNotEqual(report.reverb_count_label(0), "n/d")

    def test_unset_compatibility_is_none_not_false(self):
        self.assertEqual(report.compatibility_label(None), "n/d")
        self.assertEqual(report.compatibility_label(True), "si")
        self.assertEqual(report.compatibility_label(False), "no")

    def test_reverb_subtitle_uses_the_same_numbers_as_the_table(self):
        summary = _summary()
        numbers = report.median_reverb_numbers(summary)
        label = report.reverb_median_label(summary)
        subtitle = report.reverb_subtitle(summary)
        self.assertIn(label, subtitle)
        self.assertIn("0/1/2/3+=" + "/".join(str(value) for value in
                                            numbers["counts_0_1_2_3plus"]), label)
        self.assertIn("MEDIANA", subtitle)
        spec = plots_multiseed.reverb_spec({summary["task"]: []}, [summary],
                                           {"event": {}})
        self.assertEqual(spec["cells"][0]["subtitle"], subtitle)

    def test_report_separates_median_per_seed_and_pooled(self):
        summary = {"state": "finished", "exit_code": 0, "synthetic_fixture": True,
                   "configurations": [], "counts": {}, "figures": {},
                   "source_validation": {}, "versions": {}, "reference": {},
                   "replay_comparisons": [{
                       "config_task": "tr_row0887497",
                       "replay_vs_source": {
                           "state": "compared",
                           "provenance": {"source": "features/<id>.json",
                                          "sha256": "abc"},
                           "differences": {"burst_interval_mean": {
                               "source": 20.0, "replay": 20.5,
                               "absolute_difference": 0.5}},
                           "trace_comparison": {"state": "compared",
                                                "max_absolute_difference": 0.1,
                                                "pearson_r": 0.999}},
                       "training_csv_reproduction": None}],
                   "configuration_summaries": [_summary()]}
        text = report.markdown(summary, [], None)
        self.assertIn("SULLA MEDIANA delle epoche accettate", text)
        self.assertIn("per evento, per seme (primario)", text)
        self.assertIn("pooled SECONDARIO", text)
        self.assertIn("Task a basso QC", text)
        self.assertIn("Conteggio primario (analyzed): **8/10**", text)
        self.assertIn("Denominatori per asse", text)
        self.assertIn("differenza ASSOLUTA", text)
        self.assertIn("FIXTURE SINTETICA", text)
        self.assertIn("planned=10", text)

    def test_replay_flags_with_missing_axis_print_as_missing(self):
        summary = {"state": "finished", "exit_code": 0, "configurations": [],
                   "counts": {}, "figures": {}, "source_validation": {},
                   "versions": {}, "reference": {}, "replay_comparisons": [
                       {"config_task": "tr_row0887497", "replay_vs_source": {
                           "state": "compared", "provenance": {"source":
                                                               "features/<id>.json"},
                           "differences": {"burst_interval_mean": {
                               "source": 20.0, "replay": 20.5,
                               "absolute_difference": 0.5}},
                           "trace_comparison": {"state": "unavailable"}},
                        "training_csv_reproduction": None}],
                   "configuration_summaries": []}
        record = {"task": "tr_row0887497__replay", "config_task": "tr_row0887497",
                  "label": "replay", "state": "analyzed", "group": "training",
                  "temporal_max": 0.5, "shape_distance": None,
                  "flags": {"temporal_compatible": True, "shape_close": None,
                            "joint_compatible": None}}
        text = report.markdown(summary, [record], None)
        self.assertIn("differenza ASSOLUTA", text)
        self.assertIn("0.5", text)
        self.assertIn("unavailable", text)


class TestPlotPayload(unittest.TestCase):
    def test_plot_payload_does_not_retain_the_full_trace(self):
        import numpy as np
        t = np.round(np.arange(0, 200101) * 0.001, 6)
        rate = np.abs(np.sin(t)) + 0.1
        payload = ma._plot_payload(t, rate, np.asarray([10.0, 30.0]),
                                   np.asarray([1.0, 1.0]), None, None)
        self.assertLessEqual(len(payload["trace_t"]), ma.MAX_PLOT_POINTS)
        self.assertLessEqual(len(payload["trace_rate"]), ma.MAX_PLOT_POINTS)
        self.assertLess(len(payload["trace_t"]), len(t))

    def test_plot_payload_without_trace_is_empty_not_fake(self):
        payload = ma._plot_payload(None, None, [], [], None, None)
        self.assertIsNone(payload["trace_t"])
        self.assertIsNone(payload["median_norm"])


if __name__ == "__main__":
    unittest.main()
