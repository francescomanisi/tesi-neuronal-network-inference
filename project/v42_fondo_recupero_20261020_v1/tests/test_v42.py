"""Behavioral checks for the background/recovery pilot."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import importlib.util
from unittest import mock
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "frozen"))
sys.path.insert(0, str(HERE / "hpc"))

import arms
import gallery
import metrics
import prior_benchmark_core as prior
import robust_score as rs
import rumore_core
import v42_diagnostics


class CalibrationTests(unittest.TestCase):
    def test_order_statistic_and_strict_threshold(self):
        result = rs.calibration_threshold({
            "a": np.arange(128, dtype=float),
            "b": np.arange(128, dtype=float) + 2.0,
        })
        self.assertEqual(result["one_based_rank"], 123)
        self.assertEqual(result["zero_based_index"], 122)
        self.assertEqual(result["q_by_family"]["a"], 122.0)
        self.assertEqual(result["q"], 124.0)
        self.assertEqual(result["strict_rule"], "R > q")

    def test_calibration_reproducible_and_no_eval_truth(self):
        calibration = json.loads(
            (HERE / "data/CALIBRATION.json").read_text("utf-8"))
        fresh = json.loads((HERE / "data/FRESH_COHORT.json").read_text("utf-8"))
        self.assertEqual(calibration["seed_root"], 2026122000)
        self.assertEqual(fresh["seed_root"], 2026122100)
        self.assertNotEqual(calibration["seed_root"], fresh["seed_root"])
        for family_rows in calibration["seeds"].values():
            self.assertTrue(all("truth" not in row for row in family_rows))
        self.assertEqual(calibration["status"], "frozen")

    def test_variance_responds_to_overdispersion_and_correlation(self):
        rng = np.random.default_rng(2026122300)
        constant = np.full(1200, 18, dtype=np.int64)
        nb = rng.negative_binomial(4, 4 / 22, 1200)
        innovations = rng.normal(size=1200)
        latent = np.empty(1200)
        latent[0] = innovations[0]
        for i in range(1, 1200):
            latent[i] = .8 * latent[i - 1] + innovations[i]
        correlated = rng.poisson(18 * np.exp(.25 * latent - .5 * .25 ** 2))
        constant_scan = rs.scan_robust(constant)
        nb_scan = rs.scan_robust(nb)
        corr_scan = rs.scan_robust(correlated)
        self.assertGreater(float(np.max(nb_scan["widths"][0]["v_left"])),
                           18.0)
        self.assertGreater(float(np.max(
            corr_scan["widths"][0]["lrv_left"]
            - corr_scan["widths"][0]["gamma0_left"])), 0.0)
        self.assertEqual(float(constant_scan["max_r"]), 0.0)

    def test_zero_and_no_valid_flank(self):
        zeros = rs.scan_robust(np.zeros(1200, dtype=np.int64))
        self.assertEqual(float(zeros["max_r"]), 0.0)
        with self.assertRaises(ValueError):
            rs.scan_robust(np.zeros(50, dtype=np.int64))
        fractional = np.zeros(1200)
        fractional[30] = 20.00001
        with self.assertRaises(ValueError):
            rs.scan_robust(fractional)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior.SEED_ROOT = 2026122100
        cls.case, cls.trains, cls.matrix = prior.generate_case(
            "single_strong", 0)
        cls.recovery = rs.recover_short(
            cls.case["counts"], q=10.0, per_channel_counts=cls.matrix,
            poisson_core=rumore_core)

    def test_recovery_uses_same_window_r_and_poisson(self):
        self.assertGreater(len(self.recovery["passing_windows"]), 0)
        for row in self.recovery["passing_windows"]:
            self.assertGreater(row["r"], 10.0)
            self.assertGreater(row["poisson"], 16.74731110491667)
            self.assertGreaterEqual(row["center_s"], row["start_s"])
            self.assertLessEqual(row["center_s"],
                                 row["start_s"] + row["width_s"])
        for peak in self.recovery["selected_peaks"]:
            self.assertGreaterEqual(peak["support_start_s"], 0.0)
            self.assertLessEqual(peak["support_end_s"], 120.0)

    def test_merge_and_split_rules_are_deterministic(self):
        parent = dict(peak_s=5.0, start_s=0.0, end_s=10.0,
                      evidence="base")
        children = [
            dict(peak_s=2.05, start_s=1.5, end_s=2.5, r=20.0,
                 width_s=.2, poisson=50.0, evidence="verified_short_recovery"),
            dict(peak_s=7.05, start_s=6.5, end_s=7.5, r=21.0,
                 width_s=.3, poisson=60.0, evidence="verified_short_recovery"),
        ]
        for child in children:
            child.update(b_left=0., b_right=0.,
                         representative=dict(smoothed_peak=20.))
        split, decisions = rs.recovery_split(
            [parent], children, counts=np.zeros(1200))
        self.assertEqual(len(split), 2)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(len({round(event["peak_s"], 2)
                              for event in split}), 2)
        persistent, decisions = rs.recovery_split(
            [parent], children, counts=np.full(1200, 20))
        self.assertEqual(len(persistent), 1)
        self.assertEqual(decisions, [])
        unverified, decisions = rs.recovery_split([parent], children)
        self.assertEqual(len(unverified), 1)
        parents = [dict(peak_s=4.0, start_s=0.0, end_s=10.0,
                        evidence="base"),
                   dict(peak_s=6.0, start_s=0.5, end_s=9.5,
                        evidence="base")]
        ambiguous, decisions = rs.recovery_split(
            parents, children, counts=np.zeros(1200))
        self.assertEqual(len(ambiguous), 2)
        self.assertEqual(decisions, [])

    def test_matching_common_range_and_pending_status(self):
        match = metrics.match_events([10.0, 115.0],
                                     [dict(start_s=10.0, end_s=10.5),
                                      dict(start_s=111.5, end_s=112.0)])
        self.assertEqual(match["tp"], 1)
        self.assertEqual(match["fn"], 1)
        rows = arms.build_arms(None, None, dict(groups=[]), 10.0)
        self.assertEqual(rows["v42"]["status"], "pending")
        self.assertEqual(rows["standalone_recovery"]["status"], "complete")


class DetectorTests(unittest.TestCase):
    def test_v42_contains_frozen_v41_short_events(self):
        trains, _ = prior.legacy_control_trains(20261031, True)
        matrix = prior.per_channel_counts(trains)
        result = v42_diagnostics.diagnose(matrix, 120.0)
        self.assertTrue(result["short_containment"])
        self.assertEqual(result["v41"]["n_events"],
                         result["v42"]["n_events"])
        self.assertGreater(result["pre_distance_maxima"], 0)
        self.assertIn("decision_rows", result["occupancy_compression"])

    def test_paired_multi_strong_exact_aggregate(self):
        prior.SEED_ROOT = 2026122100
        single, _, _ = prior.generate_case("single_strong", 4)
        multi, _, _ = prior.generate_case("multi_strong", 4)
        self.assertEqual(single["counts"], multi["counts"])
        self.assertEqual(single["counts_total"], multi["counts_total"])


class ArtifactTests(unittest.TestCase):
    def test_real_npz_without_synthetic_fields(self):
        spec = importlib.util.spec_from_file_location(
            'recovery_hpc_worker', HERE / 'hpc/worker.py')
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        aggregate, matrix, truth, trains = worker._load_npz(
            HERE / 'data/fixtures/sara_glut_spikes_window.npz')
        self.assertEqual(matrix.shape, (60, 1200))
        self.assertEqual(int(aggregate.sum()), sum(t.size for t in trains))
        self.assertEqual(truth, [])

    def test_hpc_gallery_and_timeout(self):
        spec = importlib.util.spec_from_file_location(
            'recovery_hpc_main', HERE / 'hpc/main.py')
        main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(main)
        with tempfile.TemporaryDirectory(dir=HERE / 'tests') as folder:
            out = Path(folder)
            main.gallery(out, [])
            self.assertTrue((out / 'gallery/APRI_QUI.html').is_file())
            task = out / 'task.json'
            task.write_text('{}', encoding='utf-8')
            def timeout(*args, **kwargs):
                state = out / 'cases/timeout/status.json'
                state.write_text('{"state":"running"}', encoding='utf-8')
                raise main.subprocess.TimeoutExpired('worker', .01)
            with mock.patch.object(main.subprocess, 'run', side_effect=timeout):
                result = main.run_one(HERE / 'hpc/worker.py', task, 'timeout',
                                      out, 'missing', 10., .01)
            self.assertEqual(result['state'], 'error')
            self.assertEqual(result['reason'], 'worker_timeout')

    def test_font_and_pending_png(self):
        from PIL import ImageFont
        self.assertIn("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      gallery.FONT_CANDIDATES)
        self.assertIsInstance(gallery._font(20), ImageFont.FreeTypeFont)
        with tempfile.TemporaryDirectory(dir=HERE / "tests") as temporary:
            path = Path(temporary) / "pending.png"
            gallery.render_pending(path, "pending", ["raw missing"])
            self.assertGreater(path.stat().st_size, 5000)

    def test_scripts_are_lf_and_have_resources(self):
        for relative in ("hpc/job.slurm", "hpc/submit.sh"):
            path = HERE / relative
            self.assertNotIn(b"\r\n", path.read_bytes(), relative)
        script = (HERE / "hpc/job.slurm").read_text("utf-8")
        self.assertIn("#SBATCH --partition=ulow", script)
        self.assertIn("#SBATCH --time=12:00:00", script)
        self.assertIn("trap finish EXIT", script)
        self.assertIn("tar -czf", script)

    def test_final_zip_if_present(self):
        workspace = HERE.parents[1]
        zip_path = workspace / "outputs/v42_fondo_recupero_20261020_v1.zip"
        manifest_path = workspace / (
            "outputs/v42_fondo_recupero_20261020_v1/ARCHIVE_MANIFEST.json")
        if not zip_path.exists() or not manifest_path.exists():
            self.skipTest("archive not built yet")
        import hashlib
        import zipfile
        manifest = json.loads(manifest_path.read_text("utf-8"))
        with zipfile.ZipFile(zip_path) as archive:
            names = set(archive.namelist())
            for member, expected in manifest["files"].items():
                self.assertIn(member, names)
                self.assertEqual(hashlib.sha256(
                    archive.read(member)).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

