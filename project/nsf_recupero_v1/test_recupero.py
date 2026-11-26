"""Recupero senza nuove simulazioni: NaN nel JSON, griglia dei profili, run sintetico.

Il run sintetico riproduce il guasto reale di nsf_ricostruzione_v1: un burst a
plateau lungo non torna sotto il 10% entro +3 s, `crossing()` restituisce NaN e
la vecchia scrittura con `allow_nan=False` falliva, trasformando una simulazione
completa in `simulation_error`. Il recupero deve rianalizzare il
`simulation_raw.pickle` conservato con lo stesso codice, scrivere null con
registro esplicito e produrre una figura per ogni task del piano.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tarfile
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import figure_spec
import json_safe
import legacy_core
import plot_figures
import ppc_worker
import quality_core
import recover_run
import trace_utils

TARGET = {"burst_interval_mean": 25.4, "burst_interval_cv": 0.2, "burst_width_mean": 1.55,
          "burst_offset_time_mean": 1.46, "burst_mean_fr_mean": 0.48,
          "burst_numsubpeaks_mean": 1.86}


def trace(peaks, height, plateau_s, decay_s=0.25, baseline=0.5, seed=0):
    t = np.round(np.arange(0, 200100, dtype=float) * trace_utils.DT, 6)
    rate = np.full_like(t, baseline)
    rng = np.random.default_rng(seed)
    for peak in peaks:
        rise = (t >= peak - 0.15) & (t < peak)
        rate[rise] += height * (t[rise] - (peak - 0.15)) / 0.15
        rate[np.isclose(t, peak)] += height
        hold = (t > peak) & (t <= peak + plateau_s)
        rate[hold] += 0.85 * height
        tail = t > peak + plateau_s
        rate[tail] += 0.85 * height * np.exp(-(t[tail] - peak - plateau_s) / decay_s)
    rate += rng.uniform(0, 0.02, len(t))
    return t, rate, np.asarray(peaks, dtype=float), np.full(len(peaks), height + baseline)


def strict_loads(text):
    """json.loads che rifiuta i token non standard NaN/Infinity/-Infinity."""
    def reject(token):
        raise AssertionError("token JSON non finito nel file: " + token)
    return json.loads(text, parse_constant=reject)


class FakeAnalysis:
    """`analysis_utils` finto: restituisce gli oggetti che il worker si aspetta."""

    def __init__(self):
        import pandas as pd
        self.pd = pd
        self.calls = 0

    def compute_summary_features(self, working, options):
        self.calls += 1
        t, rate, peaks, heights, features = working["fake"]
        frame = (self.pd.DataFrame([features]) if features else self.pd.DataFrame())
        return {"pop_rates": {"t_ds": t, "avgpop_rate": rate},
                "summary_burst_stats": {"burst_times": peaks, "burst_heights": heights},
                "summary_bursts": frame}


def sim_result(t, rate, peaks, heights, features, early=False):
    params = {"params_settings": {"sim_time": 200.1}, "params_analysis":
              {"early_stopped": early}}
    spikes = {"exc_spikes": {"0": np.array([1.0, 2.0])},
              "fake": (t, rate, peaks, heights, features)}
    return (params, spikes, None)


def build_run(root):
    run = Path(root) / "run"
    target = run / "target"
    target.mkdir(parents=True)
    peaks = [20.0, 45.0, 70.0, 95.0, 120.0, 145.0, 170.0]
    t, rate, peaks, heights = trace(peaks, 400.0, 0.9, seed=1)
    np.savez_compressed(target / "reference_trace.npz", t=t, rate=rate, burst_times=peaks,
                        burst_heights=heights)
    summary, _, profiles, _, _ = quality_core.analyze({"t_ds": t, "avgpop_rate": rate},
                                                      {"burst_times": peaks}, "ref")
    (target / "quality_summary.json").write_text(json_safe.dumps({"summary": summary}),
                                                 encoding="utf-8")
    np.savez_compressed(target / "quality_profiles.npz", **profiles)
    (target / "target.json").write_text(json.dumps({"target": TARGET}), encoding="utf-8")
    (target / "analysis_options.pickle").write_bytes(
        pickle.dumps({"params_analysis": {"do_pca": False}}))
    plan = []
    for arm in figure_spec.ARMS:
        for circuit in (1, 2):
            plan.append({"task": "%s_c%03d_s0" % (arm, circuit), "arm": arm,
                         "circuit": circuit, "replicate": 0, "seed": 2026093011})
    (run / "ppc").mkdir()
    (run / "ppc" / "ppc_plan.json").write_text(json.dumps({"items": plan}), encoding="utf-8")
    fake = FakeAnalysis()
    features = {name: value * 1.1 for name, value in TARGET.items()}
    cases = {
        "controllo_ufficiale_c001_s0": ("analyzed", trace(peaks, 300.0, 0.6, seed=2),
                                        features),
        "controllo_ufficiale_c002_s0": ("early_stopped", None, None),
        "nsf6_ricostruito_c001_s0": ("nan_failure", trace(peaks, 200.0, 4.2, seed=3),
                                     features),
        "nsf6_ricostruito_c002_s0": ("insufficient", trace([60.0], 100.0, 0.5, seed=4), {}),
    }
    for task, (kind, data, feats) in cases.items():
        folder = run / "ppc" / "candidates" / task
        folder.mkdir(parents=True)
        item = [entry for entry in plan if entry["task"] == task][0]
        ppc_worker.write_json(folder / "status.json", {"state": "prepared", **item})
        if kind == "early_stopped":
            ppc_worker.update_status(folder, state="early_stopped", early_stopped=True)
            continue
        result = sim_result(*data, feats)
        if kind == "nan_failure":
            with (folder / "simulation_raw.pickle").open("wb") as handle:
                pickle.dump(result, handle)
            # Stato della v1: traccia salvata, poi la scrittura di analysis.json fallisce.
            t_c, r_c, p_c, h_c = data
            np.savez_compressed(folder / "rate_trace.npz", t=t_c, rate=r_c,
                                burst_times=p_c, burst_heights=h_c)
            ppc_worker.update_status(
                folder, state="simulation_error", actual_sim_time_s=200.1,
                early_stopped=False,
                reason="Traceback ...\nValueError: Out of range float values are not "
                       "JSON compliant: nan\n")
            continue
        ppc_worker.analyze_simulation(folder, result, target, item["arm"], item["circuit"],
                                      0, item["seed"], 2026093003, 1.0, fake)
    return run, plan, fake


class TestJsonSafe(unittest.TestCase):
    def test_non_finite_become_null_with_an_explicit_register(self):
        payload = {"a": float("nan"), "b": [1.0, float("inf"), np.float64(-np.inf)],
                   "c": {"d": np.float32(2.5), "e": np.nan}, "f": np.int64(3)}
        text = json_safe.dumps(payload)
        data = json.loads(text)
        self.assertIsNone(data["a"])
        self.assertEqual(data["b"], [1.0, None, None])
        self.assertEqual(data["c"]["d"], 2.5)
        self.assertEqual(data["f"], 3)
        register = data["non_finite_fields"]
        self.assertEqual(register["count"], 4)
        self.assertEqual(register["by_kind"], {"-inf": 1, "inf": 1, "nan": 2})
        self.assertIn({"path": "$.c.e", "original": "nan"}, register["paths"])
        strict_loads(text)

    def test_missing_values_are_never_written_as_zero(self):
        data = json.loads(json_safe.dumps({"width_50_s": float("nan")}))
        self.assertIsNone(data["width_50_s"])
        self.assertNotEqual(data["width_50_s"], 0)

    def test_register_survives_a_status_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ppc_worker.write_json(folder / "status.json", {"x": float("nan")})
            ppc_worker.update_status(folder, state="analyzed")
            data = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(data["state"], "analyzed")
            self.assertEqual(data["non_finite_fields"]["count"], 1)

    def test_the_v1_writer_fails_on_the_same_payload(self):
        with self.assertRaises(ValueError):
            json.dumps({"rows": [{"width_10_s": float("nan")}]}, allow_nan=False)


class TestProfileGrid(unittest.TestCase):
    def test_profile_grid_is_the_epoch_grid_of_quality_core(self):
        grid = trace_utils.profile_grid()
        self.assertEqual(len(grid), len(legacy_core.GRID))
        self.assertEqual(len(grid), 4001)
        self.assertAlmostEqual(grid[0], -1.0)
        self.assertAlmostEqual(grid[-1], 3.0)
        self.assertEqual(len(trace_utils.epoch_grid()), 4001)

    def test_a_profile_on_the_wrong_grid_is_an_explicit_error(self):
        wrong = {key: np.zeros(2001) for key in ("normalized_q25", "normalized_median",
                                                 "normalized_q75")}
        with self.assertRaises(trace_utils.ProfileGridError):
            trace_utils.profile_band(wrong, grid=trace_utils.profile_grid())

    def test_the_v1_mismatch_is_reported_not_silently_dropped(self):
        spec = {"kind": "lines_multi", "panels": [{
            "type": "lines", "id": "p", "x": list(trace_utils.zoom_grid()),
            "series": [{"label": "profilo", "y": [0.0] * 4001}], "bands": []}]}
        problems = plot_figures.validate_spec(spec)
        self.assertEqual(problems, [{"panel": "p", "item": "profilo", "length": 4001,
                                     "axis_length": 2001}])


class TestSyntheticRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir, cls.plan, _ = build_run(cls.tmp.name)
        failed = cls.run_dir / "ppc" / "candidates" / "nsf6_ricostruito_c001_s0"
        cls.original_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in failed.iterdir()}
        cls.fake = FakeAnalysis()
        args = types.SimpleNamespace(run=cls.run_dir, out_name="recupero_v1",
                                     analysis_seed=2026093003, skip_reanalysis=False)
        cls.code = recover_run.execute(args, modules=(1.0, cls.fake))
        cls.out = cls.run_dir / "recupero_v1"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_failed_task_is_reanalyzed_from_the_kept_raw_result(self):
        status = json.loads((self.out / "candidates" / "nsf6_ricostruito_c001_s0" /
                             "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "analyzed")
        recovery = status["recovery"]
        self.assertEqual(recovery["original_state"], "simulation_error")
        self.assertTrue(recovery["original_failure_is_nan_json"])
        self.assertFalse(recovery["new_simulation"])
        self.assertEqual(recovery["trace_identity"], {"checked": True, "identical": True,
                                                      "keys": ["burst_heights",
                                                               "burst_times", "rate", "t"]})
        self.assertEqual(self.fake.calls, 1)

    def test_nan_metrics_are_null_with_register_and_missing_crossing_flag(self):
        text = (self.out / "candidates" / "nsf6_ricostruito_c001_s0" /
                "analysis.json").read_text(encoding="utf-8")
        analysis = strict_loads(text)
        self.assertGreater(analysis["non_finite_fields"]["count"], 0)
        rows = [row for row in analysis["quality"]["rows"] if row.get("qc_accepted")]
        self.assertTrue(rows)
        self.assertTrue(all(row["missing_crossing"] for row in rows))
        self.assertTrue(all(row["width_10_s"] is None for row in rows))
        self.assertEqual(analysis["quality"]["comparison"]["state"], "compared")

    def test_original_files_are_untouched(self):
        failed = self.run_dir / "ppc" / "candidates" / "nsf6_ricostruito_c001_s0"
        now = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in failed.iterdir()}
        self.assertEqual(now, self.original_hashes)
        self.assertFalse((failed / "analysis.json").exists())

    def test_one_figure_per_planned_task_and_no_spec_problems(self):
        index = json.loads((self.out / "figures_index.json").read_text(encoding="utf-8"))
        candidates = [item for item in index["figures"] if item["kind"] == "candidate"]
        self.assertEqual(sorted(item["task"] for item in candidates),
                         sorted(item["task"] for item in self.plan))
        for item in index["figures"]:
            self.assertEqual(item.get("spec_problems") or [], [], item.get("png"))
            self.assertTrue(Path(item["png"]).is_file())
        early = [item for item in candidates if item["task"] ==
                 "controllo_ufficiale_c002_s0"][0]
        empty = [panel for panel in early["panels"] if not panel["has_data"]]
        self.assertTrue(empty)
        self.assertTrue(all("early_stopped" in panel["empty_reason"] for panel in empty))

    def test_profile_panels_have_drawn_curves(self):
        if not plot_figures.matplotlib_available():
            self.skipTest("matplotlib non disponibile")
        index = json.loads((self.out / "figures_index.json").read_text(encoding="utf-8"))
        compare = [item for item in index["figures"] if item.get("key") ==
                   "confronto_profili"][0]
        self.assertTrue(all(panel["has_data"] for panel in compare["panels"]))
        analyzed = [item for item in index["figures"] if item.get("task") ==
                    "controllo_ufficiale_c001_s0"][0]
        profile = [p for p in analyzed["panels"] if p["panel"] == "burst_profile"][0]
        self.assertTrue(profile["has_data"])

    def test_report_tables_and_archive_are_written(self):
        expected = 0 if plot_figures.matplotlib_available() else 3
        self.assertEqual(self.code, expected)
        report = (self.out / "RAPPORTO_RECUPERO.md").read_text(encoding="utf-8")
        self.assertIn("NaN nel JSON", report)
        self.assertIn("Valutazione congiunta", report)
        self.assertIn("nessuna conclusione di miglioramento morfologico generale", report)
        for name in ("disponibilita_dati.csv", "controllo_figure.csv",
                     "metrics/candidates.csv", "valutazione_congiunta.json",
                     "profili_normalizzati.npz", "recupero_status.json"):
            self.assertTrue((self.out / name).is_file(), name)
        with np.load(self.out / "profili_normalizzati.npz") as archive:
            self.assertEqual(len(archive["grid_s"]), 4001)
        with tarfile.open(self.out / "nsf_recupero_da_condividere.tar.gz") as tar:
            names = tar.getnames()
        self.assertTrue(any(name.endswith("RAPPORTO_RECUPERO.md") for name in names))
        self.assertFalse(any(name.endswith(".pickle") for name in names))

    def test_joint_evaluation_counts_every_planned_simulation(self):
        evaluation = json.loads((self.out / "valutazione_congiunta.json")
                                .read_text(encoding="utf-8"))
        for arm in figure_spec.ARMS:
            info = evaluation["arms"][arm]
            self.assertEqual(sum(info["outcomes"].values()), info["planned"])
        self.assertEqual(evaluation["arms"]["controllo_ufficiale"]["outcomes"]
                         .get("early_stopped"), 1)
        self.assertEqual(evaluation["rules"]["thresholds"], "nessuna soglia di successo")

    def test_a_second_recovery_never_overwrites_the_first(self):
        out = recover_run.output_dir(self.run_dir)
        try:
            self.assertNotEqual(out.name, "recupero_v1")
            self.assertTrue(out.name.startswith("recupero_v1_"))
        finally:
            out.rmdir()


class TestRecoveryLaunchers(unittest.TestCase):
    PACKAGE = Path(__file__).resolve().parent

    def read(self, name):
        data = (self.PACKAGE / name).read_bytes()
        self.assertNotIn(b"\r", data, name)
        return data.decode("utf-8")

    def test_scripts_pass_a_real_shell_syntax_check(self):
        import subprocess
        import test_package
        shell = test_package.find_shell()
        if shell is None:
            self.skipTest("nessuna shell bash/sh disponibile per il controllo di sintassi")
        for name in ("avvia_recupero.sh", "lancio_recupero.slurm"):
            completed = subprocess.run([shell, "-n", str(self.PACKAGE / name)],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, name + ": " + completed.stderr[-500:])

    def test_launcher_submits_one_short_job_and_never_trains_or_simulates(self):
        text = self.read("avvia_recupero.sh")
        self.assertEqual(text.count("sbatch --parsable"), 2)  # comando + sua copia nel log
        self.assertIn('job="$(sbatch --parsable --job-name=NSF6_recupero', text)
        self.assertIn("--time=02:00:00", text)
        self.assertIn("nsf_ricostruzione/nsf_20260930T140310Z_bgtR6o", text)
        self.assertIn('code="$run/code_recupero_$stamp"', text)
        self.assertIn('mkdir -- "$code"', text)
        # Dopo la copia nessun file nuovo nella cartella del codice: il job verifica
        # che contenga esattamente il manifest (guasto del primo lancio, job 143989).
        after_copy = text[text.index('"$code/"\n'):]
        for line in after_copy.splitlines():
            self.assertNotRegex(line, r'>\s*"\$code/', line)
        for forbidden in ("run_pipeline_fase1.py", "run_pipeline_ppc.py",
                          "lancio_train_nsf.slurm\"", "lancio_ppc_nsf.slurm\"", "rm -rf",
                          "pip install", '"$run/code/"', "--dependency"):
            self.assertNotIn(forbidden, text)

    def test_job_verifies_and_tests_before_recovering(self):
        text = self.read("lancio_recupero.slurm")
        launch = text.index('"$code/recover_run.py" --run')
        self.assertLess(text.index('"$code/verifica_pacchetto.py"'), launch)
        self.assertLess(text.index("-m unittest discover"), launch)
        self.assertIn('if [ -z "${SLURM_JOB_ID:-}" ]; then', text)
        self.assertNotIn("set -euo pipefail", text)
        for forbidden in ("ppc_worker.py --folder", "run_simulator", "nsf_training",
                          "rm -rf"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
