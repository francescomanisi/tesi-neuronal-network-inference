"""Fixture di figura: tracce complete + zoom + profilo, resa e controllata.

La specifica dei dati e verificata sempre; il disegno usa matplotlib quando c'e e
il backend di riserva (Pillow) quando manca. Il PNG della fixture viene lasciato
in `NSF_QA_DIR` se la variabile e definita (ispezione a vista), altrimenti in una
cartella temporanea.
"""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import figure_spec
import plot_figures
import trace_utils


def bursty_trace(seed, n_bursts, amplitude, width_s, offset_s=0.0, baseline=0.4):
    t = np.arange(0.0, 200.1, trace_utils.DT)
    rate = np.full_like(t, baseline)
    rng = np.random.default_rng(seed)
    peaks = np.sort(rng.uniform(12.0, 190.0, n_bursts)) + offset_s
    heights = amplitude * rng.uniform(0.7, 1.3, n_bursts)
    for peak, height in zip(peaks, heights):
        rate += height * np.exp(-0.5 * ((t - peak) / width_s) ** 2)
    return t, rate, peaks, heights


def profiles(seed, width_s, peak_shift=0.0):
    # Griglia VERA dei profili salvati da quality_core (-1..+3 s, 4001 campioni).
    # In nsf_ricostruzione_v1 il fixture usava zoom_grid() (-1..+1 s): per questo i
    # test passavano mentre sull'HPC tutti i pannelli dei profili restavano vuoti.
    grid = trace_utils.profile_grid()
    profile = np.exp(-0.5 * ((grid - peak_shift) / width_s) ** 2)
    rng = np.random.default_rng(seed)
    spread = 0.06 * rng.random(len(grid))
    return {"normalized_q25": profile - spread, "normalized_median": profile,
            "normalized_q75": profile + spread}


class TestCandidateSpec(unittest.TestCase):
    def fixture(self):
        ref_t, ref_rate, ref_peaks, ref_heights = bursty_trace(1, 6, 12.0, 0.35)
        sim_t, sim_rate, sim_peaks, sim_heights = bursty_trace(2, 4, 7.0, 0.55,
                                                               offset_s=0.05)
        reference = {"t": ref_t, "rate": ref_rate, "burst_times": ref_peaks,
                     "burst_heights": ref_heights, "profiles": profiles(1, 0.35),
                     "target": {"target": {name: 1.0 for name in fc.FEATURES_6}}}
        candidate = {"t": sim_t, "rate": sim_rate, "burst_times": sim_peaks,
                     "burst_heights": sim_heights, "profiles": profiles(2, 0.55, 0.05),
                     "status": {"state": "analyzed"},
                     "analysis": {"features": {name: 1.0 for name in fc.FEATURES_6},
                                  "quality": {"state": "qc_comparable",
                                              "comparison": {
                                                  "state": "compared",
                                                  "normalized_profile_rmse": 0.23}}}}
        record = {"task": "nsf6_ricostruito_c001_s0", "arm": "nsf6_ricostruito",
                  "circuit": 1, "replicate": 0, "seed": 2026093011, "state": "analyzed",
                  "worst_screening_error": 0.4}
        return record, reference, candidate

    def test_panels_are_complete_and_use_native_scales(self):
        record, reference, candidate = self.fixture()
        spec = figure_spec.candidate_spec(record, reference, candidate)
        self.assertEqual(spec["kind"], "candidate")
        ids = [panel["id"] for panel in spec["panels"]]
        self.assertEqual(ids, ["reference_trace", "simulation_trace", "reference_zoom",
                               "simulation_zoom", "burst_profile", "numbers"])
        for panel in spec["panels"][:2]:
            self.assertEqual(panel["ylabel"], "Rate (unita native)")
            self.assertGreater(max(panel["x"]), 190.0)
        for panel in spec["panels"][2:4]:
            self.assertIn("rango", panel["note"])
            self.assertAlmostEqual(min(panel["x"]), -1.0)
            self.assertAlmostEqual(max(panel["x"]), 3.0)
        profile = spec["panels"][4]
        self.assertEqual(len(profile["bands"]), 2)
        self.assertEqual(len(profile["series"]), 2)
        self.assertEqual(plot_figures.validate_spec(spec), [])

    def test_failed_candidate_still_produces_a_figure_spec(self):
        record, reference, _ = self.fixture()
        candidate = {"status": {"state": "simulator_empty_return"}, "analysis": {}}
        spec = figure_spec.candidate_spec(record, reference, candidate)
        self.assertEqual(spec["kind"], "candidate")
        self.assertIn("simulator_empty_return", spec["subtitle"])
        # Le tracce di rate non esistono: i pannelli restano, vuoti e con il motivo.
        zoom = [panel for panel in spec["panels"] if panel["id"] == "simulation_zoom"][0]
        self.assertEqual(zoom["series"], [])
        self.assertIn("simulator_empty_return", zoom["empty_reason"])
        inventory = {item["panel"]: item for item in plot_figures.panel_inventory(spec)}
        self.assertFalse(inventory["simulation_trace"]["has_data"])
        self.assertTrue(inventory["reference_trace"]["has_data"])


class TestRendering(unittest.TestCase):
    def render(self, spec, out_dir, name):
        out_dir = Path(out_dir)
        png = out_dir / (name + ".png")
        pdf = out_dir / (name + ".pdf")
        try:
            info = plot_figures.render(spec, png, pdf, prefer="auto")
        except plot_figures.RenderUnavailable as exc:
            self.skipTest("nessun backend di rendering disponibile: " + str(exc))
        return png, pdf, info

    def test_fixture_is_rendered_and_is_a_real_png(self):
        record, reference, candidate = TestCandidateSpec().fixture()
        spec = figure_spec.candidate_spec(record, reference, candidate)
        qa_dir = os.environ.get("NSF_QA_DIR")
        tmp = tempfile.mkdtemp(prefix="nsf_fixture_")
        try:
            png, pdf, info = self.render(spec, tmp, "fixture_candidato")
            self.assertTrue(png.is_file())
            data = png.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(len(data), 5000)
            self.assertIn(info["renderer"], ("matplotlib", "pillow_fallback"))
            if info["renderer"] == "matplotlib":
                self.assertTrue(pdf.is_file())
            if qa_dir:
                target = Path(qa_dir)
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(png, target / "fixture_candidato.png")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_group_figure_specs_cover_every_record(self):
        records = []
        reference = TestCandidateSpec().fixture()[1]
        for arm in ("controllo_ufficiale", "nsf6_ricostruito"):
            for circuit in range(1, 4):
                _, _, candidate = TestCandidateSpec().fixture()
                records.append({"task": "%s_c%03d_s0" % (arm, circuit), "arm": arm,
                                "circuit": circuit, "replicate": 0, "seed": 1,
                                "state": "analyzed", "candidate": candidate})
        gallery = figure_spec.gallery_spec([item for item in records
                                            if item["arm"] == "controllo_ufficiale"],
                                           reference, "controllo_ufficiale")
        self.assertEqual(len(gallery["cells"]), 3)
        self.assertEqual(plot_figures.validate_spec(gallery), [])
        compare = figure_spec.compare_spec(records, reference)
        self.assertEqual(len(compare["panels"]), 2)
        self.assertEqual(plot_figures.validate_spec(compare), [])
        for panel in compare["panels"]:
            self.assertEqual(len(panel["series"]), 2)
        features = figure_spec.features_spec(records, reference)
        self.assertEqual(len(features["panels"]), 6)
        metrics = figure_spec.metrics_spec(records)
        self.assertEqual(len(metrics["panels"]), len(figure_spec.METRIC_KEYS))
        states = figure_spec.states_spec(records, [{"arm": item["arm"]} for item in records])
        self.assertEqual(len(states["panels"]), 2)
        self.assertEqual(sum(states["panels"][0]["values"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
