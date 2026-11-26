"""Numerical and artifact tests for the Poisson burst feasibility study."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rumore_core as core


class ContrastTests(unittest.TestCase):
    def test_deviance_zero_when_window_does_not_exceed_flank(self):
        self.assertEqual(core.poisson_deviance(10.0, 100.0, 1, 10), 0.0)
        self.assertEqual(core.poisson_deviance(20.0, 40.0, 2, 4), 0.0)
        self.assertGreater(core.poisson_deviance(120.0, 100.0, 10, 10), 0.0)

    def test_deviance_scales_with_duplicate_counts(self):
        one = core.poisson_deviance(24.0, 80.0, 2, 10)
        two = core.poisson_deviance(48.0, 160.0, 4, 20)
        self.assertAlmostEqual(float(two), 2.0 * float(one), places=12)

    def test_scan_rejects_asymmetric_elevation(self):
        counts = np.full(1200, 18.0)
        counts[500:505] += 100.0
        left_only = counts.copy()
        right_only = counts.copy()
        right_only[500:505] = 18.0
        m = 5
        starts = np.array([500])
        both = core.poisson_window_scores(counts[None, :], starts, m, 50, 2)
        left_scores = core.poisson_window_scores(left_only[None, :], starts, m, 50, 2)
        right_scores = core.poisson_window_scores(right_only[None, :], starts, m, 50, 2)
        self.assertGreater(both[0, 0], 0.0)
        self.assertGreater(left_scores[0, 0], 0.0)
        self.assertEqual(right_scores[0, 0], 0.0)

    def test_mirror_symmetry(self):
        rng = np.random.default_rng(7)
        counts = rng.poisson(18.0, 1200)
        mirrored = counts[::-1]
        score = core.scan_poisson(counts[None, :])["best_score"][0]
        mirrored_score = core.scan_poisson(mirrored[None, :])["best_score"][0]
        self.assertAlmostEqual(score, mirrored_score, places=10)

    def test_boundary_censoring(self):
        counts = np.zeros(100)
        counts[:3] = 1e6
        counts[-3:] = 1e6
        result = core.scan_poisson(counts[None, :])
        self.assertEqual(result["best_score"][0], 0.0)
        self.assertIsNone(result["best_scores"][0])
        self.assertEqual(core.scan_variance(counts[None, :])["best_score"][0], 0.0)

    def test_variance_contrast_is_nonnegative_and_finite(self):
        rng = np.random.default_rng(11)
        counts = rng.poisson(18.0, 1200).astype(float)
        counts[400:405] += 30.0
        result = core.scan_variance(counts[None, :])
        self.assertTrue(np.isfinite(result["best_score"][0]))
        self.assertGreaterEqual(result["best_score"][0], 0.0)

    def test_variance_interval_rejects_negative_evidence(self):
        counts = np.full(1200, 18.0)
        score = core.variance_interval_score(counts, 500, 5)
        self.assertEqual(score, 0.0)


class DenoiseTests(unittest.TestCase):
    def test_haar_round_trip(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=64)
        approx, details = core.haar_forward(x, 3)
        recovered = core.haar_inverse(approx, details, x.size, 3)
        np.testing.assert_allclose(recovered, x, atol=1e-12)

    def test_anscombe_inverse_at_zero_and_low_rates(self):
        table = core.anscombe_inverse_table()
        y0 = 2.0 * np.sqrt(0.375)
        self.assertEqual(float(core.anscombe_inverse(np.array([y0]))[0]), 0.0)
        lambdas = np.array([0.0, 0.01, 0.1, 0.6, 2.0, 5.0, 12.0])
        values = np.array([core.expected_anscombe(lam) for lam in lambdas])
        recovered = core.anscombe_inverse(values, table)
        np.testing.assert_allclose(recovered, lambdas, atol=0.03)
        self.assertTrue(np.all(np.diff(recovered) >= -1e-9))

    def test_anscombe_large_count_branch(self):
        y = float(core.anscombe_forward(np.array([1000.0]))[0])
        recovered = core.anscombe_inverse(np.array([y]))[0]
        self.assertAlmostEqual(float(recovered), 1000.0, delta=0.3)

    def test_anscombe_mean_inverse_roundtrip_across_join(self):
        for lam in (0.0, 0.6, 19.99, 20.0, 20.01, 100.0, 1000.0, 2000.0, 5000.0):
            y = core.expected_anscombe(lam)
            recovered = float(core.anscombe_inverse(np.array([y]))[0])
            self.assertAlmostEqual(recovered, lam, delta=0.05, msg=f"lambda={lam}")

    def test_anscombe_inverse_is_continuous_near_join(self):
        table = core.anscombe_inverse_table()
        upper = float(table[-1, 1])
        ys = np.linspace(upper - 0.01, upper + 0.2, 200)
        values = core.anscombe_inverse(ys, table)
        self.assertTrue(np.all(np.diff(values) >= -1e-9))
        self.assertLess(float(np.max(np.diff(values))), 0.2)
        y20 = core.expected_anscombe(20.0)
        values20 = core.anscombe_inverse(
            np.linspace(y20 - 0.01, y20 + 0.01, 101), table
        )
        self.assertTrue(np.all(np.diff(values20) >= -1e-9))
        self.assertLess(float(np.ptp(values20)), 0.2)

    def test_nonzero_constant_transformed_dc_is_preserved(self):
        counts = np.full(1200, 18.0)
        recovered = core.denoise_anscombe_haar(counts)
        reference = core.anscombe_inverse(core.anscombe_forward(counts))
        np.testing.assert_allclose(recovered, reference, atol=1e-9)
        self.assertLess(float(np.max(np.abs(recovered - 18.0))), 0.3)
        low = core.denoise_anscombe_haar(np.full(1200, 0.6))
        self.assertLess(float(np.max(np.abs(low - 0.6))), 0.5)

    def test_denoised_intensity_is_finite_and_nonnegative(self):
        rng = np.random.default_rng(4)
        counts = rng.poisson(0.6, 1200).astype(float)
        estimates = core.denoise_anscombe_haar(counts)
        self.assertEqual(estimates.shape, counts.shape)
        self.assertTrue(np.isfinite(estimates).all())
        self.assertTrue((estimates >= 0.0).all())
        zero = core.denoise_anscombe_haar(np.zeros(1200))
        np.testing.assert_allclose(zero, 0.0, atol=1e-10)

    def test_moving_average_preserves_mean_at_edges(self):
        x = np.arange(20.0)
        smooth = core.moving_average(x, 5)
        self.assertEqual(smooth.shape, x.shape)
        self.assertAlmostEqual(float(smooth.sum()), float(x.sum()), places=10)

    def test_duration_and_onset_use_local_event_neighborhood(self):
        truth = np.zeros(200)
        truth[50:60] = 10.0
        estimate = np.zeros(200)
        estimate[49:60] = 10.0
        estimate[120:130] = 50.0
        metrics = core.intensity_metrics(
            estimate, truth, 0.0, isolated_event=True, dt_s=0.1
        )
        self.assertAlmostEqual(metrics["duration_error_s"], 0.1, delta=1e-9)
        self.assertAlmostEqual(metrics["leading_edge_shift_s"], -0.1, delta=1e-9)
        metrics_dt = core.intensity_metrics(
            estimate, truth, 0.0, isolated_event=True, dt_s=0.2
        )
        self.assertAlmostEqual(metrics_dt["leading_edge_shift_s"], -0.2, delta=1e-9)


class SimulationAndArtifactTests(unittest.TestCase):
    def test_old_control_generator_seed_and_intervals(self):
        counts, intervals = core.old_control_counts(20261016, single=True)
        self.assertEqual(counts.shape, (1200,))
        self.assertEqual(len(intervals), 22)
        repeated, repeated_intervals = core.old_control_counts(20261016, single=True)
        np.testing.assert_array_equal(counts, repeated)
        self.assertEqual(intervals, repeated_intervals)
        self.assertGreaterEqual(int(counts.sum()), 22 * 100)

    def test_wilson_interval_contains_sample_proportion(self):
        low, high = core.wilson_interval(10, 200)
        self.assertLessEqual(low, 0.05)
        self.assertGreaterEqual(high, 0.05)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_archive_manifest(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary) / "studio_rumore_burst_v1"
            root.mkdir()
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            (root / "b.txt").write_text("beta", encoding="utf-8")
            manifest = core.build_archive_manifest(root)
            zip_path = Path(temporary) / "bundle.zip"
            core.write_archive(root, zip_path, manifest)
            expected = hashlib.sha256(b"alpha").hexdigest()
            self.assertEqual(manifest["files"]["a.txt"], expected)
            self.assertTrue(core.verify_archive(zip_path, manifest))
            (root / "a.txt").write_text("changed", encoding="utf-8")
            self.assertFalse(core.verify_archive(zip_path, core.build_archive_manifest(root)))

    def test_frozen_config_contract(self):
        config = json.loads((HERE / "config.json").read_text("utf-8"))
        self.assertEqual(config["dt_s"], 0.1)
        self.assertEqual(config["flank_s"], 5.0)
        self.assertIn(config["guard_s"], (0.0, 0.2))
        self.assertGreaterEqual(config["calibration_replicates"], 399)
        self.assertGreaterEqual(config["test_replicates"], 200)
        self.assertEqual(
            config["widths_s"], [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0]
        )

    def test_final_archive_if_present(self):
        workspace = HERE.parents[1]
        zip_path = workspace / "outputs" / "studio_rumore_burst_v1.zip"
        manifest_path = (
            workspace
            / "outputs"
            / "studio_rumore_burst_v1"
            / "ARCHIVE_MANIFEST.json"
        )
        if not zip_path.exists() or not manifest_path.exists():
            self.skipTest("final archive not generated in this checkout")
        manifest = json.loads(manifest_path.read_text("utf-8"))
        self.assertTrue(core.verify_archive(zip_path, manifest))

    def test_hpc_crop_mapping_keeps_target_window(self):
        config = json.loads((HERE / "config.json").read_text("utf-8"))
        full = np.full(2001, 18.0)
        full[1605:1610] += 40.0
        start = int(round(config["hpc"]["analysis_crop_s"][0] / config["dt_s"]))
        stop = int(round(config["hpc"]["analysis_crop_s"][1] / config["dt_s"]))
        crop = full[start:stop]
        self.assertEqual(crop.size, 1200)
        result = core.scan_poisson(
            crop[None, :],
            widths_s=config["widths_s"],
            dt_s=config["dt_s"],
            flank_s=config["flank_s"],
            guard_s=config["guard_s"],
        )
        best = result["best_scores"][0]
        absolute = best["start_s"] + config["hpc"]["analysis_crop_s"][0]
        self.assertGreaterEqual(absolute, config["hpc"]["target_zoom_s"][0])
        self.assertLessEqual(absolute, config["hpc"]["target_zoom_s"][1])

    def test_shell_scripts_use_lf(self):
        for relative in ("hpc/run_a11.sh", "hpc/job_a11.slurm"):
            path = HERE / relative
            if not path.exists():
                self.fail("missing HPC script " + relative)
            self.assertNotIn(b"\r\n", path.read_bytes(), relative)


if __name__ == "__main__":
    unittest.main(verbosity=2)
