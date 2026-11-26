"""Verifica dello spettro su dati sintetici: funzioni numeriche e job completo.

Nessun AutoMIND richiesto: `compute_summary_features` e sostituita da un doppio
che restituisce gli stessi oggetti (summary_psd con riga exc_rate, summary_bursts).
"""
import json
import os
from pathlib import Path
import pickle
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import run_verifica
import spectral_check as sc

F_AXIS = np.arange(0, 1001) * 0.5
PSD_COLS = ["psd_%s" % repr(float(f)) for f in F_AXIS]
EXTRA = run_verifica.EXTRA_BURST


def synthetic_psd(rng, n, bump_hz=None, floor=-3.0, scale=None):
    """1/f + picco a bassa frequenza + fondo bianco; ampiezza arbitraria per riga."""
    f = np.maximum(F_AXIS, 0.25)
    bump_hz = rng.uniform(0.8, 6.0, n) if bump_hz is None else np.full(n, bump_hz)
    scale = rng.uniform(0.1, 100.0, n) if scale is None else np.full(n, scale)
    out = np.empty((n, len(F_AXIS)))
    for i in range(n):
        log_p = 2.0 - 1.5 * np.log10(f) + 1.2 * np.exp(-0.5 * ((np.log2(f) -
                                                                np.log2(bump_hz[i])) / 0.6) ** 2)
        power = 10 ** log_p + 10 ** floor
        out[i] = power * scale[i] * np.exp(0.05 * rng.standard_normal(len(F_AXIS)))
    return out, bump_hz


def features_for(rng, n):
    base = np.array([25.4, 0.2, 1.55, 1.46, 0.48, 1.86])
    values = base * rng.uniform(0.5, 2.0, (n, 6))
    values[:, 4] = np.clip(values[:, 4], 0.01, 0.99)
    return values


class FakeFrame:
    pass


def fake_compute(spikes, options):
    import pandas as pd
    assert options["params_analysis"]["do_psd"] is True
    psd = spikes["fake_psd"]
    frame = pd.DataFrame([psd], index=["exc_rate"], columns=PSD_COLS)
    bursts = pd.DataFrame([spikes["fake_bursts"]])
    return {"summary_psd": frame, "summary_bursts": bursts}


def build(root, n_rows=1200, reference_floor=-3.0, misalign=False):
    rng = np.random.default_rng(3)
    root = Path(root)
    run = root / "run"
    (run / "staged").mkdir(parents=True)
    (run / "target").mkdir()
    psd, bumps = synthetic_psd(rng, n_rows)
    feats = features_for(rng, n_rows)
    extra = rng.uniform(0.01, 2.0, (n_rows, len(EXTRA)))
    header = ([""] + list(fc.THETA_NAMES[:3]) + list(fc.FEATURES_6) + EXTRA + PSD_COLS +
              ["pca_total"])
    lines = [",".join(header)]
    for i in range(n_rows):
        row = [str(i), "0.1", "0.2", "0.3"] + ["%.17g" % v for v in feats[i]] + \
              ["%.17g" % v for v in extra[i]] + ["%.6g" % v for v in psd[i]] + ["0.5"]
        lines.append(",".join(row))
    zip_path = root / "training.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("training/MK1_summary_training_all.csv", "\n".join(lines) + "\n")
    accepted = np.arange(1, n_rows + 1, 2)            # righe accettate dal "QC"
    split = np.where(accepted % 10 < 7, "train", np.where(accepted % 10 < 9,
                                                          "validation", "test"))
    for name in ("train", "validation", "test"):
        ids = accepted[split == name]
        staged = feats[ids - 1].copy()
        if misalign and name == "train":
            staged[0, 0] += 1.0
        np.savez_compressed(run / "staged" / (name + ".npz"), row_id=ids, features=staged)
    ref_psd, _ = synthetic_psd(rng, 1, bump_hz=2.0, floor=reference_floor, scale=7.0)
    ref_bursts = dict(zip(fc.FEATURES_6, [25.4, 0.197, 1.55, 1.457, 0.4815, 1.857]))
    ref_bursts.update({name: 0.5 for name in EXTRA})
    with (run / "target" / "spikes_seconds_200p1.pickle").open("wb") as handle:
        pickle.dump({"exc_spikes": {}, "fake_psd": ref_psd[0], "fake_bursts": ref_bursts},
                    handle)
    with (run / "target" / "analysis_options.pickle").open("wb") as handle:
        pickle.dump({"params_analysis": {"do_psd": False, "do_pca": False,
                                         "nperseg_ratio": 2.0, "noverlap_ratio": 0.75,
                                         "analysis_window": [5.1, 200.1]}}, handle)
    (run / "target" / "target.json").write_text(json.dumps({"target": ref_bursts}),
                                                encoding="utf-8")
    plan = []
    (run / "ppc" / "candidates").mkdir(parents=True)
    for k in range(40):
        arm = "controllo_ufficiale" if k % 2 else "nsf6_ricostruito"
        task = "%s_c%03d_s0" % (arm, k + 1)
        plan.append({"task": task, "arm": arm, "circuit": k + 1, "replicate": 0,
                     "seed": 1})
        folder = run / "ppc" / "candidates" / task
        folder.mkdir()
        if k == 0:
            (folder / "status.json").write_text(json.dumps({"state": "early_stopped",
                                                            "early_stopped": True}))
            continue
        bump = rng.uniform(0.8, 6.0)
        sim_psd, _ = synthetic_psd(rng, 1, bump_hz=bump)
        bursts = dict(ref_bursts)
        bursts["burst_onset_time_mean"] = 1.0 / bump
        with (folder / "simulation_raw.pickle").open("wb") as handle:
            pickle.dump(({}, {"exc_spikes": {}, "fake_psd": sim_psd[0],
                              "fake_bursts": bursts}, None), handle)
        # Forma legata alla frequenza del picco: decadimento ~ 1/f
        summary = {"state": "qc_comparable"}
        for key in run_verifica.SHAPE_KEYS:
            summary[key + "_median"] = float(1.0 / bump + 0.02 * rng.standard_normal())
        (folder / "status.json").write_text(json.dumps({"state": "analyzed"}))
        (folder / "analysis.json").write_text(json.dumps({"quality": {"summary": summary}}))
    (run / "ppc" / "ppc_plan.json").write_text(json.dumps({"items": plan}))
    return run, zip_path


class TestSpectralFunctions(unittest.TestCase):
    def test_frequency_axis_from_training_column_names(self):
        axis = sc.f_axis_from_columns(["psd_0.0", "psd_0.5", "psd_500.0"])
        self.assertEqual(axis.tolist(), [0.0, 0.5, 500.0])
        with self.assertRaises(ValueError):
            sc.f_axis_from_columns(["pca_1"])

    def test_band_powers_and_normalization_ignore_the_amplitude(self):
        rng = np.random.default_rng(0)
        psd, _ = synthetic_psd(rng, 1, bump_hz=2.0, scale=1.0)
        scaled = psd * 1234.5
        np.testing.assert_allclose(sc.band_powers(psd, F_AXIS), sc.band_powers(scaled, F_AXIS))
        a, _ = sc.normalized(psd, F_AXIS, (0.5, 50))
        b, _ = sc.normalized(scaled, F_AXIS, (0.5, 50))
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_logpsd_scaler_matches_the_author_definition(self):
        x = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 13.0]])
        expected = (x - x.mean(1, keepdims=True)) * 0.1
        np.testing.assert_allclose(sc.logPSD_scaler(x), expected)

    def test_author_filter_drops_rows_with_zeros(self):
        rng = np.random.default_rng(1)
        psd, _ = synthetic_psd(rng, 3)
        psd[1, 10] = 0.0
        good = sc.manual_filter_logPSD(sc.safe_log10(psd), F_AXIS)
        self.assertEqual(good.tolist(), [True, False, True])

    def test_knn_excludes_self_and_percentiles(self):
        pool = np.array([[0.0], [1.0], [3.0]])
        d = sc.knn_mean_distance(pool, pool, k=1, exclude_self=True)
        np.testing.assert_allclose(d, [1.0, 1.0, 2.0])
        self.assertAlmostEqual(sc.percentile_of(1.5, [1.0, 1.0, 2.0]), 100.0 * 2 / 3)

    def test_spearman_and_redundancy(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(400, 4))
        y = x[:, 0] + 0.01 * rng.normal(size=400)
        self.assertGreater(sc.r2_from_predictors(y, x), 0.99)
        self.assertLess(sc.r2_from_predictors(rng.normal(size=400), x), 0.1)
        rho, n = sc.spearman([1, 2, 3, 4], [10, 20, 30, 40])
        self.assertAlmostEqual(rho, 1.0)
        self.assertEqual(n, 4)

    def test_quantile_position_reports_zeros(self):
        info = sc.quantile_position(1.86, [0, 0, 0, 1, 2])
        self.assertEqual(info["fraction_zero"], 0.6)
        self.assertEqual(info["percentile"], 80.0)


class TestVerificationJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir, cls.zip_path = build(cls.tmp.name)
        args = types.SimpleNamespace(run=cls.run_dir, training_zip=cls.zip_path,
                                     member="training/MK1_summary_training_all.csv",
                                     expected_csv_bytes=None, out_name="verifica_spettro_v1",
                                     skip_ppc=False)
        cls.code = run_verifica.execute(args, modules=(fake_compute, sc.manual_filter_logPSD))
        cls.out = cls.run_dir / "verifica_spettro_v1"
        cls.payload = json.loads((cls.out / "verifica_spettro.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_job_completes_and_rows_are_aligned(self):
        self.assertEqual(self.code, 0)
        alignment = self.payload["meta"]["alignment"]
        self.assertEqual(alignment["rows_found"], alignment["rows_requested"])
        self.assertEqual(alignment["rows_feature_mismatch"], 0)
        self.assertTrue(self.payload["meta"]["reference_burst_consistent_with_target"])
        self.assertTrue(self.payload["result"]["filter"]["copy_vs_official"]
                        ["identical_to_official"])

    def test_reference_inside_the_synthetic_cloud_is_in_support(self):
        support = self.payload["result"]["support"]
        self.assertEqual(support["0.5-10 Hz"]["verdict"], "dentro il supporto")
        self.assertTrue(self.payload["reading"]["low_bands_in_support"])

    def test_shape_link_is_detected_on_the_ppc(self):
        shape = self.payload["result"]["shape"]
        self.assertEqual(shape["n_ppc_with_spectrum"], 39)
        self.assertEqual(shape["verdict_bands"], "informativo sulla forma")
        self.assertIn("nsf6_ricostruito_c001_s0", self.payload["result"]["ppc_missing"])

    def test_outputs_and_archive(self):
        for name in ("VERIFICA_SPETTRO.md", "verifica_spettro.json", "spettri.npz",
                     "verifica_status.json"):
            self.assertTrue((self.out / name).is_file(), name)
        report = (self.out / "VERIFICA_SPETTRO.md").read_text(encoding="utf-8")
        self.assertIn("Decisione proposta", report)
        self.assertIn("organoid_utils", report)
        figures = list((self.out / "figure").glob("*.png"))
        try:
            import matplotlib  # noqa: F401
            self.assertEqual(len(figures), 6)
        except ImportError:
            pass
        with tarfile.open(self.out / "verifica_spettro_da_condividere.tar.gz") as tar:
            self.assertTrue(any(n.endswith("VERIFICA_SPETTRO.md") for n in tar.getnames()))

    def test_original_run_is_not_modified(self):
        names = sorted(p.name for p in self.run_dir.iterdir())
        self.assertEqual(names, ["ppc", "staged", "target", "verifica_spettro_v1"])


class TestFailuresAreExplicit(unittest.TestCase):
    def test_misaligned_rows_stop_the_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, zip_path = build(tmp, n_rows=200, misalign=True)
            row_ids, feats, _ = run_verifica.load_staged(run)
            with self.assertRaises(run_verifica.VerificationError):
                run_verifica.read_training_columns(
                    zip_path, "training/MK1_summary_training_all.csv", row_ids, feats)

    def test_a_noisy_reference_falls_outside_the_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, zip_path = build(tmp, n_rows=600, reference_floor=1.5)
            args = types.SimpleNamespace(run=run, training_zip=zip_path,
                                         member="training/MK1_summary_training_all.csv",
                                         expected_csv_bytes=None, out_name="v",
                                         skip_ppc=True)
            run_verifica.execute(args, modules=(fake_compute, sc.manual_filter_logPSD))
            payload = json.loads((run / "v" / "verifica_spettro.json").read_text(
                encoding="utf-8"))
            self.assertEqual(payload["result"]["support"]["1-490 Hz"]["verdict"],
                             "fuori dal supporto")
            self.assertLess(payload["result"]["noise_floor"]["train"]["percentile"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
