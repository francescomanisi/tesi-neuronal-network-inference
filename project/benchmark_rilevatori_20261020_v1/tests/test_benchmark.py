"""Meaningful checks for the frozen detector comparison pilot."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "frozen"))
sys.path.insert(0, str(HERE / "hpc"))

import benchmark_core as core
import benchmark_metrics as metrics
import rumore_core as rumore


class GenerationTests(unittest.TestCase):
    def test_reproducible_and_conserved(self):
        for family in core.FAMILIES:
            first = core.generate_case(family["key"], 3)
            second = core.generate_case(family["key"], 3)
            self.assertEqual(first[0]["trains_hash"], second[0]["trains_hash"])
            self.assertEqual(first[0]["truth_hash"], second[0]["truth_hash"])
            case, trains, matrix = first
            self.assertEqual(case["channels"], 60)
            self.assertEqual(len(case["counts"]), 1200)
            self.assertEqual(int(np.sum(case["counts"])), case["counts_total"])
            self.assertEqual(int(matrix.sum()), case["counts_total"])
            self.assertEqual(sum(t.size for t in trains), case["counts_total"])
            for train in trains:
                self.assertTrue(np.isfinite(train).all())
                self.assertTrue((train >= 0.0).all())
                self.assertTrue((train < 120.0).all())
                self.assertFalse(np.any(np.diff(train) < 0))

    def test_paired_single_and_multi_aggregate_equality(self):
        for replicate in range(core.REPLICATES_PER_FAMILY):
            single = core.generate_case("single_strong", replicate)[0]
            multi = core.generate_case("multi_strong", replicate)[0]
            core.assert_paired_case(single, multi)
            self.assertEqual(single["counts"], multi["counts"])
            self.assertEqual(single["truth"], multi["truth"])

    def test_multi_strong_uses_twelve_channels(self):
        case, trains, matrix = core.generate_case("multi_strong", 0)
        packet_bins = np.zeros(matrix.shape[1], dtype=bool)
        for window in case["truth"]:
            a = int(round(window["start_s"] / 0.1))
            b = int(round(window["end_s"] / 0.1))
            packet_bins[a:b] = True
        active = (matrix[:, packet_bins] > 0).any(axis=1)
        self.assertGreaterEqual(int(active.sum()), 12)

    def test_family_sizes(self):
        cases, payload = core.generate_cohort()
        self.assertEqual(len(cases), 192)
        self.assertEqual(len(payload), 192)
        self.assertTrue(all(len(row["truth"]) >= 0 for row in cases))


class FrozenRuleTests(unittest.TestCase):
    def test_thresholds_and_config_identity(self):
        thresholds = json.loads(
            (HERE / "config/HPC_THRESHOLDS.json").read_text("utf-8"))
        config = json.loads(
            (HERE / "config/studio_config.json").read_text("utf-8"))
        self.assertEqual(thresholds["config_sha256"],
                         core.sha256_file(HERE / "config/studio_config.json"))
        self.assertEqual(float(thresholds["poisson_baseline"]),
                         core.CUTOFF_POISSON_BASELINE)
        self.assertEqual(float(thresholds["poisson_broad"]),
                         core.CUTOFF_POISSON_BROAD)
        self.assertEqual(float(thresholds["variance_hac"]),
                         core.CUTOFF_VARIANCE_HAC)
        self.assertEqual(tuple(config["widths_s"]), core.WIDTHS_S)
        self.assertEqual(config["denoise"]["anscombe_shift"], 0.375)

    def test_anscombe_far_tail_uses_fixed_mean_inverse(self):
        y = float(rumore.anscombe_forward(np.array([5000.0]))[0])
        recovered = float(rumore.anscombe_inverse(np.array([y]))[0])
        self.assertAlmostEqual(recovered, 5000.0, delta=0.5)
        d = 100.0
        expected = (d * d / 4.0 + 0.25 * np.sqrt(1.5) / d
                    - 1.375 / (d * d)
                    + 0.625 * np.sqrt(1.5) / (d * d * d) - 0.125)
        measured = float(rumore._asymptotic_mean_inverse(np.array([d]))[0])
        self.assertAlmostEqual(measured, expected, places=12)
        naive = (d / 2.0) ** 2 - 3.0 / 8.0
        self.assertGreater(abs(measured - naive), 0.1)
        source = (HERE / "frozen/rumore_core.py").read_text("utf-8")
        self.assertIn("- 1.375 / (d * d)", source)
        self.assertIn("- 0.125", source)

    def test_regions_rule_is_contiguous_and_max_evidence(self):
        profile = np.zeros(40)
        profile[4:6] = [3.0, 7.0]
        profile[10:13] = [9.0, 11.0, 9.5]
        found = core.regions(profile, 5.0, dt=0.1)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]["representative_s"], 0.55)
        self.assertAlmostEqual(found[1]["representative_s"], 1.15)
        self.assertAlmostEqual(found[1]["score"], 11.0)

    def test_haar_display_preserves_approximation_dc(self):
        estimate = rumore.denoise_anscombe_haar(np.full(1200, 18.0))
        self.assertLess(float(np.max(np.abs(estimate - 18.0))), 0.3)
        self.assertTrue(np.isfinite(estimate).all())

    def test_frozen_source_identity(self):
        manifest = json.loads(
            (HERE / "data/case_manifest.json").read_text("utf-8"))
        self.assertEqual(len(manifest["cases"]), 192)
        self.assertEqual(manifest["author_options"]["expected_sha256"],
                         "fed9705649ad395e495491f534a94977368fdbc7759495f3"
                         "18f13bc83420f38f")
        legacy = {row["id"]: row for row in manifest["legacy_controls"]}
        self.assertEqual(legacy["LEGACY_NULL_tonic"]["expected"],
                         dict(official80=19, v42=0, hybrid_drop80=19,
                              poisson_baseline=0, poisson_broad=0,
                              variance_hac=0))
        self.assertEqual(legacy["LEGACY_NULL_single"]["expected"],
                         dict(official80=11, v42=0, hybrid_drop80=9,
                              poisson_baseline=22, poisson_broad=0,
                              variance_hac=0))
        for name in ("detector_v2.py", "detector_v4.py", "detector_v41.py",
                     "detector_v42.py", "hybrid.py", "backend.py",
                     "spikes_summary_official.py", "coherence.py", "core.py",
                     "procedura.py", "rumore_core.py"):
            self.assertTrue((HERE / "frozen" / name).is_file(), name)
        self.assertEqual(core.sha256_file(HERE / "frozen/rumore_core.py"),
                         "073057841453604222e9b051770df67db810993b6d3d560f27"
                         "f6274005dcdf5b")

    def test_legacy_generator_reproduces_frozen_counts(self):
        for seed, single in ((20261015, False), (20261016, True)):
            trains, windows = core.legacy_control_trains(seed, single)
            counts, intervals = rumore.old_control_counts(seed, single=single)
            np.testing.assert_array_equal(core.bin_times(trains), counts)
            self.assertEqual(
                [(w["start_s"], w["end_s"]) for w in windows],
                [(float(a), float(b)) for a, b in intervals])

    def test_v42_adapter_signature_on_small_counts(self):
        import detector_v42
        import copy
        rng = np.random.default_rng(4)
        counts = rng.poisson(0.3, (60, 600)).astype(np.int32)
        config = copy.deepcopy(detector_v42.CONFIG)
        config["short"]["surrogates"] = 2
        config["short"]["check_surrogates"] = 1
        config["long"]["surrogates"] = 2
        config["long"]["check_surrogates"] = 1
        result = detector_v42.detect_counts(counts, 60.0, config)
        self.assertIn("events", result)
        self.assertEqual(result["summary"]["total_channels"], 60)


class MatchingTests(unittest.TestCase):
    def test_maximum_cardinality_beats_deadline_greedy(self):
        # 20.55 overlaps both tolerances and is nearer the second truth; 20.9
        # overlaps only the second. A nearest-greedy assignment gives 1, the
        # maximum-cardinality matching must give 2.
        truth = [dict(start_s=20.0, end_s=20.4),
                 dict(start_s=20.6, end_s=21.0)]
        predictions = [20.55, 20.9]
        match = metrics.match_events(predictions, truth)
        self.assertEqual(match["tp"], 2)
        self.assertEqual(match["fp"], 0)
        self.assertEqual(match["fn"], 0)
        self.assertEqual(len({pair["truth"]["start_s"] for pair in match["pairs"]}),
                         2)
        self.assertEqual(len({pair["prediction_s"] for pair in match["pairs"]}), 2)

    def test_one_prediction_cannot_match_two_windows(self):
        truth = [dict(start_s=20.0, end_s=20.5),
                 dict(start_s=20.8, end_s=21.3)]
        match = metrics.match_events([20.65], truth)
        self.assertEqual(match["tp"], 1)
        self.assertEqual(match["fn"], 1)
        self.assertEqual(match["fp"], 0)

    def test_boundary_censoring_ignores_prediction(self):
        truth = [dict(start_s=5.0, end_s=5.5)]
        match = metrics.match_events([5.4], truth)
        self.assertEqual(len(match["censored_truth"]), 1)
        self.assertEqual(match["tp"], 0)
        self.assertEqual(match["fp"], 0)
        self.assertEqual(match["ignored_censored_predictions_s"], [5.4])
        outside = metrics.match_events([5.1], truth)
        self.assertEqual(outside["predictions_outside_common_s"], [5.1])
        self.assertEqual(outside["fp"], 0)

    def test_unmatched_in_common_is_false_positive(self):
        match = metrics.match_events([50.0], [])
        self.assertEqual(match["fp"], 1)
        self.assertEqual(match["precision"], 0.0)
        self.assertEqual(match["recall_state"], "undefined_no_eligible_truth")

    def test_split_burst_extra_prediction_is_false_positive(self):
        truth = [dict(start_s=20.0, end_s=20.5)]
        match = metrics.match_events([20.2, 20.45], truth)
        self.assertEqual(match["tp"], 1)
        self.assertEqual(match["fp"], 1)


class StatusAndCacheTests(unittest.TestCase):
    def test_pending_and_error_never_become_zero(self):
        family = dict(id=6, key="single_strong", group="positive")
        pending = metrics.summarise_family(
            family, "v42", [dict(status="pending", reason="missing")])
        self.assertEqual(pending["status"], "pending")
        self.assertNotIn("tp", pending)
        mixed = metrics.summarise_family(
            family, "v42",
            [dict(status="complete", tp=2, fp=0, fn=1,
                  n_predictions_full=2, n_predictions_common=2,
                  eligible_truth=[1, 2], censored_truth=[],
                  ignored_censored_predictions_s=[]),
             dict(status="error", reason="boom")])
        self.assertEqual(mixed["status"], "partial")
        self.assertEqual(mixed["tp"], 2)
        self.assertEqual(mixed["cases_error"], 1)
        error = metrics.summarise_family(
            family, "v42", [dict(status="error", reason="boom")])
        self.assertEqual(error["status"], "error")
        self.assertNotIn("tp", error)

    def test_legacy_cache_identity_invalidation(self):
        import run_local_pilot as local
        legacy = dict(duration_s=120.0,
                      provenance=dict(
                          seed=20261015,
                          backend=dict(
                              options_sha256=(
                                  "fed9705649ad395e495491f534a94977368fdbc775"
                                  "9495f318f13bc83420f38f"),
                              source_sha256="a")))
        self.assertEqual(local.legacy_identity_problems(legacy, 20261015, "a"),
                         [])
        self.assertIn("seed_changed",
                      local.legacy_identity_problems(legacy, 20261016, "a"))
        legacy["duration_s"] = 60.0
        self.assertIn("duration_changed",
                      local.legacy_identity_problems(legacy, 20261015, "a"))
        legacy["duration_s"] = 120.0
        legacy["provenance"]["backend"]["options_sha256"] = "b"
        self.assertIn("options_changed",
                      local.legacy_identity_problems(legacy, 20261015, "a"))
        self.assertIn("official_source_changed",
                      local.legacy_identity_problems(legacy, 20261015, "b"))

    def test_resume_requires_identical_identity_and_complete_state(self):
        first = dict(manifest_sha256="a", case_manifest_sha256="b")
        second = dict(manifest_sha256="c", case_manifest_sha256="b")
        self.assertTrue(core.resume_allowed(first, first, "complete"))
        self.assertFalse(core.resume_allowed(first, second, "complete"))
        self.assertFalse(core.resume_allowed(first, first, "partial"))
        self.assertFalse(core.resume_allowed(first, first, "error"))

    def test_legacy_regression_flags_mismatch_and_error(self):
        expected = dict(official80=11, v42=0, hybrid_drop80=9,
                        poisson_baseline=22, poisson_broad=0,
                        variance_hac=0)
        complete = {
            method: dict(status="complete",
                         candidates=[{}] * expected[method])
            for method in expected
        }
        passed = metrics.legacy_regression(expected, complete, expected)
        self.assertEqual(passed["status"], "pass")
        complete["hybrid_drop80"] = dict(status="complete", candidates=[])
        failed = metrics.legacy_regression(expected, complete, expected)
        self.assertEqual(failed["status"], "fail")
        self.assertEqual(failed["mismatches"][0]["method"], "hybrid_drop80")
        error = {method: dict(status="error") for method in expected}
        flagged = metrics.legacy_regression(expected, error, expected)
        self.assertEqual(flagged["status"], "fail")
        self.assertTrue(all(row["measured"] is None
                            for row in flagged["mismatches"]))


class ArtifactTests(unittest.TestCase):
    def test_verify_bundle_rejects_tampered_member(self):
        import verify_bundle
        with tempfile.TemporaryDirectory(dir=HERE / "tests") as temporary:
            root = Path(temporary) / "bundle"
            project = root / "project/benchmark_rilevatori_20261020_v1"
            (project / "config").mkdir(parents=True)
            (project / "data").mkdir()
            (project / "hpc").mkdir()
            (project / "frozen").mkdir()
            config = HERE / "config/studio_config.json"
            thresholds = HERE / "config/HPC_THRESHOLDS.json"
            (project / "config/studio_config.json").write_bytes(
                config.read_bytes())
            (project / "config/HPC_THRESHOLDS.json").write_bytes(
                thresholds.read_bytes())
            (project / "frozen/LICENSE_AUTOMIND.txt").write_text(
                "license", encoding="utf-8")
            for name in ("pilot_main.py", "pilot_worker.py", "job_pilot.slurm",
                         "submit_pilot.sh", "run_pilot.sh"):
                (project / "hpc" / name).write_text("x", encoding="utf-8")
            (project / "SUBMIT.md").write_text("x", encoding="utf-8")
            case_manifest = dict(
                cases=[], author_options=dict(expected_sha256="x"))
            (project / "data/case_manifest.json").write_text(
                json.dumps(case_manifest), encoding="utf-8")
            manifest = dict(
                config_sha256=__import__("hashlib").sha256(
                    config.read_bytes()).hexdigest(),
                case_manifest_sha256=__import__("hashlib").sha256(
                    (project / "data/case_manifest.json").read_bytes()).hexdigest(),
                files={"SUBMIT.md": "x"})
            (project / "PROJECT_MANIFEST.json").write_text(
                json.dumps(manifest), encoding="utf-8")
            result = verify_bundle.verify(root)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(any("SUBMIT.md" in item
                                for item in result["problems"]))

    def test_slurm_script_archives_on_failure(self):
        text = (HERE / "hpc/job_pilot.slurm").read_text("utf-8")
        self.assertIn("trap finish EXIT", text)
        self.assertIn("tar -czf", text)
        self.assertIn("exit_code.txt", text)
        self.assertIn("#SBATCH --partition=ulow", text)
        self.assertIn("#SBATCH --cpus-per-task=4", text)
        self.assertIn("#SBATCH --mem=16G", text)
        self.assertIn("#SBATCH --time=12:00:00", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertNotIn(b"\r\n", (HERE / "hpc/job_pilot.slurm").read_bytes())
        submit = (HERE / "hpc/submit_pilot.sh").read_text("utf-8")
        self.assertIn("mktemp -d", submit)
        self.assertIn("cp -a", submit)
        self.assertIn("sbatch", submit)
        self.assertNotIn(b"\r\n", (HERE / "hpc/submit_pilot.sh").read_bytes())

    def test_hpc_control_helpers(self):
        import pilot_worker
        self.assertEqual(pilot_worker._max_abs([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertEqual(pilot_worker._max_abs([], []), 0.0)
        self.assertIsNone(pilot_worker._max_abs([1.0], [1.0, 2.0]))
        self.assertEqual(
            pilot_worker.build_matching([
                dict(peak_s=1.0), dict(representative_s=2.0)]),
            [1.0, 2.0])

    def test_gallery_renders_readable_png(self):
        import benchmark_gallery as gallery
        import rumore_plot
        with tempfile.TemporaryDirectory(dir=HERE / "tests") as temporary:
            rng = np.random.default_rng(3)
            counts = rng.poisson(18.0, 1200)
            denoised = rumore.denoise_anscombe_haar(counts)
            profile = np.zeros(1200)
            profile[500:520] = 20.0
            rows = [dict(method=method, label=core.METHOD_LABELS[method],
                         status="pending", reason="test")
                    for method in core.METHODS]
            path = Path(temporary) / "case.png"
            gallery.render_case(
                path, "test", "provenance", counts, denoised, profile,
                profile, dict(poisson_baseline=16.747,
                              poisson_broad=329.92, variance_hac=9.938),
                rows, [(20.0, 20.5)], 10.0, 40.0, occupancy=None,
                detail=False)
            self.assertGreater(path.stat().st_size, 20000)
            from PIL import Image
            image = Image.open(path)
            self.assertEqual(image.size, (1500, 1210))
            colors = image.convert("RGB").getcolors(maxcolors=100000)
            self.assertGreater(len(colors), 20)

    def test_gallery_font_has_linux_scalable_fallback(self):
        import benchmark_gallery as gallery
        from PIL import ImageFont
        self.assertIn("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      gallery.FONT_CANDIDATES)
        self.assertIn("/usr/share/fonts/dejavu/DejaVuSans.ttf",
                      gallery.FONT_CANDIDATES)
        font = gallery._font(20)
        self.assertIsInstance(font, ImageFont.FreeTypeFont)

    def test_final_archive_if_present(self):
        workspace = HERE.parents[1]
        zip_path = workspace / "outputs/benchmark_rilevatori_20261020_v1.zip"
        manifest_path = workspace / (
            "outputs/benchmark_rilevatori_20261020_v1/ARCHIVE_MANIFEST.json")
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

