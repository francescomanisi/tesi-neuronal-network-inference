"""End-to-end con simulatore FINTO e VERO process pool.

La fixture crea moduli `brian2`/`automind` finti in una cartella temporanea e li
espone ai sottoprocessi via `PYTHONPATH`: il pacchetto usa quindi il suo vero
`pool_runner` + `ppc_worker` (processi separati, timeout, log), solo il
simulatore e' sintetico. Il rapporto marca l'esecuzione come fixture sintetica.

Copre: preparazione degli input, piano immutabile con 1500+500 task, shortfall,
resume senza rieseguire i task completati, guasto di un task che non blocca gli
altri, feature nuove, figure, archivio condivisibile, assenza di
`simulation_raw.pickle`.
"""
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_contract as fc
import figure_spec
import quality_core
import round_protocol as rp
import run_round
import trace_utils

PACKAGE = Path(__file__).resolve().parent
TARGET = {"burst_interval_mean": 25.4, "burst_interval_cv": 0.2,
          "burst_width_mean": 1.55, "burst_offset_time_mean": 1.46,
          "burst_mean_fr_mean": 0.48, "burst_numsubpeaks_mean": 1.86}

BRIAN2_SOURCE = '''"""Fixture: finto brian2 (nessuna simulazione reale)."""
second = 1.0


def start_scope():
    return None
'''

AUTOMIND_INIT = '"""Fixture: finto pacchetto automind."""\n'
SIM_INIT = ""
UTILS_INIT = ""
B2_INTERFACE_SOURCE = '''"""Fixture: cache Brian2 disattivata."""


def set_b2_cache(path, flag=True):
    return {"path": str(path), "flag": bool(flag)}
'''
RUNNERS_SOURCE = '''"""Fixture: simulatore deterministico a forma controllata."""
import fixture_common
import os
from pathlib import Path


def run_simulator(params):
    settings = params["params_settings"]
    target = os.environ.get("FIXTURE_FAIL_TASK")
    if target and Path.cwd().name == target:
        # Guasto iniettato esplicitamente dal test, non dal valore dei parametri.
        raise RuntimeError("fixture: guasto sintetico richiesto dai parametri")
    kind = fixture_common.kind_for(float(settings.get("synthetic_shape", 0.5)))
    seed = int(settings.get("random_seed", 1)) + int(settings.get("batch_seed", 0) or 0)
    return params, fixture_common.spikes_for(kind, seed), None
'''
ANALYSIS_UTILS_SOURCE = '''"""Fixture: compute_summary_features finta ma con la stessa interfaccia."""
import fixture_common


def compute_summary_features(spikes, options):
    return fixture_common.fake_compute(spikes, options)
'''
DATA_UTILS_SOURCE = '''"""Fixture: fill_params_dict finto (nessun prior reale)."""
import fixture_common


def fill_params_dict(params_sim, frame, prior_dict, n):
    return fixture_common.fill_params(params_sim, frame)
'''

FIXTURE_COMMON_SOURCE = '''"""Modulo condiviso della fixture sintetica (mai in produzione)."""
import numpy as np
import pandas as pd

import feature_contract as fc

DT = 0.001
T = np.round(np.arange(0, 200100) * DT, 6)
PEAKS = np.arange(20.0, 190.0, 25.0)


def kind_for(value):
    if value < 0.34:
        return "gradino"
    if value < 0.67:
        return "appuntito"
    return "riverbero"


def envelope(kind):
    env = np.full(len(T), 0.5)
    for peak in PEAKS:
        rel = T - peak
        if kind == "gradino":
            select = (rel >= 0) & (rel < 1.2)
            env[select] += 40.0
        elif kind == "appuntito":
            select = rel >= 0
            env[select] += 40.0 * np.exp(-rel[select] / 0.25)
        else:
            select = rel >= 0
            # Picco appuntito + riverberazioni a ~2 Hz (bump a 0.85/1.30/1.80 s,
            # separazione ~0.45-0.50 s). I bump superano la soglia di altezza 0.3
            # del protocollo sul profilo normalizzato, cosi' la fixture esercita
            # davvero la regola delle riverberazioni.
            local = rel[select]
            bump = sum(28.0 * np.exp(-0.5 * ((local - center) / 0.12) ** 2)
                       for center in (0.85, 1.30, 1.80))
            env[select] += 60.0 * np.exp(-local / 0.12) + bump
    return env


def spikes_for(kind, seed, n_exc=100, n_inh=30):
    rng = np.random.default_rng(int(seed) % (2 ** 31 - 1))
    out = {}
    for key, n_units, scale in (("exc_spikes", n_exc, 1.0), ("inh_spikes", n_inh, 0.35)):
        env = envelope(kind) * scale
        units = {}
        for unit in range(n_units):
            counts = rng.poisson(env * DT)
            index = np.flatnonzero(counts)
            units[unit] = T[index] + rng.uniform(0, DT, len(index))
        out[key] = units
    return out


def fill_params(params_sim, frame):
    rows = []
    for _position, row in frame.iterrows():
        theta = [float(row[name]) for name in fc.THETA_NAMES]
        rows.append({
            "params_settings": {"sim_time": 200.1, "random_seed": 1, "batch_seed": 1,
                                "synthetic_shape": float(np.mean(theta)),
                                "synthetic_theta": theta},
            "params_analysis": {"early_stopped": False, "do_pca": False}})
    return rows


def fake_compute(spikes, options):
    trains = [np.asarray(value) for key, data in spikes.items()
              if key.endswith("_spikes") and isinstance(data, dict)
              for value in data.values()]
    counts = np.histogram(np.concatenate(trains) if trains else [], bins=len(T),
                          range=(0, len(T) * DT))[0]
    rate = counts / max(1, len(trains)) / DT
    kernel = np.exp(-0.5 * (np.arange(-25, 26) * DT / 0.005) ** 2)
    smooth = np.convolve(rate, kernel / kernel.sum(), mode="same")
    # Soglia robusta: la media di popolazione della fixture e' rumorosa, quindi
    # serve una soglia a molti sigma per non rilevare fluttuazioni come burst.
    center = np.median(smooth)
    spread = 1.4826 * np.median(np.abs(smooth - center))
    threshold = center + 12.0 * max(float(spread), 0.25)
    above = smooth > threshold
    edges = np.flatnonzero(np.diff(above.astype(int)))
    segments = []
    for start, end in zip(edges[::2], edges[1::2]):
        segment = smooth[start:end + 1]
        if len(segment) < 20:
            continue
        position = int(np.argmax(segment))
        segments.append((start, end, position, segment))
    # Un rilevatore reale non restituisce piu' "burst" per le oscillazioni
    # attorno allo stesso evento: si fondono i segmenti entro 2 s tenendo il
    # picco piu' alto (scelta della fixture, non del pacchetto).
    merged = []
    for candidate in sorted(segments, key=lambda item: item[0] + item[2]):
        if merged and (T[candidate[0] + candidate[2]] -
                       T[merged[-1][0] + merged[-1][2]]) < 2.0:
            if candidate[3][candidate[2]] > merged[-1][3][merged[-1][2]]:
                merged[-1] = candidate
            continue
        merged.append(candidate)
    peaks, heights, widths, means, subs = [], [], [], [], []
    for start, end, position, segment in merged:
        peaks.append(T[start + position])
        heights.append(segment[position])
        widths.append((end - start) * DT)
        means.append(segment.mean() / segment[position])
        local = ((segment[1:-1] > segment[:-2]) & (segment[1:-1] > segment[2:]) &
                 (segment[1:-1] > 0.4 * segment[position]))
        subs.append(max(0, int(local.sum()) - 1))
    peaks = np.asarray(peaks)
    result = {"pop_rates": {"t_ds": T, "avgpop_rate": smooth},
              "summary_burst_stats": {"burst_times": peaks,
                                      "burst_heights": np.asarray(heights)}}
    if len(peaks) >= 3:
        intervals = np.diff(peaks)
        row = {"burst_interval_mean": intervals.mean(),
               "burst_interval_cv": intervals.std() / intervals.mean(),
               "burst_width_mean": np.mean(widths),
               "burst_offset_time_mean": np.mean(widths) / 2,
               "burst_mean_fr_mean": np.mean(means),
               "burst_numsubpeaks_mean": np.mean(subs),
               "burst_onset_time_mean": 0.1, "burst_corr_mean": 0.7,
               "burst_corr_std": 0.1, "burst_width_std": np.std(widths),
               "burst_interval_std": intervals.std(),
               "burst_numsubpeaks_std": np.std(subs),
               "burst_mean_fr_std": np.std(means)}
        result["summary_bursts"] = pd.DataFrame([row])
    else:
        result["summary_bursts"] = pd.DataFrame()
    segment = 2000
    count = (len(rate) - segment) // (segment // 4)
    spectrum = np.mean([np.abs(np.fft.rfft(
        rate[k * segment // 4:k * segment // 4 + segment] * np.hanning(segment))) ** 2
        for k in range(max(1, count))], 0) + 1e-9
    freqs = np.fft.rfftfreq(segment, DT)
    result["summary_psd"] = pd.DataFrame(
        [spectrum], index=["exc_rate"], columns=["psd_%s" % repr(float(f))
                                                 for f in freqs])
    return result
'''


def write_fixture_modules(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "brian2.py").write_text(BRIAN2_SOURCE, encoding="utf-8", newline="\n")
    (root / "fixture_common.py").write_text(FIXTURE_COMMON_SOURCE, encoding="utf-8",
                                            newline="\n")
    (root / "automind").mkdir(parents=True, exist_ok=True)
    (root / "automind" / "__init__.py").write_text(AUTOMIND_INIT, encoding="utf-8",
                                                   newline="\n")
    (root / "automind" / "sim").mkdir(exist_ok=True)
    (root / "automind" / "sim" / "__init__.py").write_text(SIM_INIT, encoding="utf-8",
                                                           newline="\n")
    (root / "automind" / "sim" / "b2_interface.py").write_text(
        B2_INTERFACE_SOURCE, encoding="utf-8", newline="\n")
    (root / "automind" / "sim" / "runners.py").write_text(RUNNERS_SOURCE,
                                                          encoding="utf-8", newline="\n")
    (root / "automind" / "utils").mkdir(exist_ok=True)
    (root / "automind" / "utils" / "__init__.py").write_text(UTILS_INIT,
                                                             encoding="utf-8", newline="\n")
    (root / "automind" / "utils" / "analysis_utils.py").write_text(
        ANALYSIS_UTILS_SOURCE, encoding="utf-8", newline="\n")
    (root / "automind" / "utils" / "data_utils.py").write_text(
        DATA_UTILS_SOURCE, encoding="utf-8", newline="\n")
    return root


def load_fixture_common(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fixture_common",
                                                  Path(root) / "fixture_common.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fixture_common"] = module
    spec.loader.exec_module(module)
    return module


class FakeDataUtils:
    def __init__(self, common):
        self.common = common

    def fill_params_dict(self, params_sim, frame, prior_dict, n):
        return self.common.fill_params(params_sim, frame)


def build_reference_run(root, common, n_pos=1200, n_neg=1800):
    run = Path(root) / "reference_run"
    for name in ("staged", "target"):
        (run / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    index = fc.FEATURES_6.index("burst_numsubpeaks_mean")
    row_id = 1
    for name, n_pos_split, n_neg_split in (("train", 600, 900), ("validation", 360, 540),
                                           ("test", 240, 360)):
        total = n_pos_split + n_neg_split
        features = rng.uniform(0.5, 2.0, (total, len(fc.FEATURES_6)))
        features[:n_pos_split, index] = 1.5
        features[n_pos_split:, index] = 0.0
        theta = rng.uniform(0.0, 1.0, (total, fc.THETA_DIM))
        np.savez_compressed(run / "staged" / (name + ".npz"), theta=theta,
                            features=features, row_id=np.arange(row_id, row_id + total),
                            batch_seed=np.full(total, 7.0),
                            random_seed=np.arange(row_id, row_id + total, dtype=float))
        row_id += total
    (run / "target" / "target.json").write_text(json.dumps({"target": TARGET}),
                                                encoding="utf-8", newline="\n")
    with (run / "target" / "analysis_options.pickle").open("wb") as handle:
        pickle.dump({"params_analysis": {"do_pca": False, "do_psd": True}}, handle)
    reference_spikes = common.spikes_for("riverbero", 5, n_exc=64, n_inh=16)
    reference_spikes["t_end"] = 200.1
    with (run / "target" / "spikes_seconds_200p1.pickle").open("wb") as handle:
        pickle.dump(reference_spikes, handle)
    computed = common.fake_compute(reference_spikes, None)
    summary, _rows, profiles, _epochs, _accepted = quality_core.analyze(
        computed["pop_rates"], computed["summary_burst_stats"], "riferimento")
    (run / "target" / "quality_summary.json").write_text(
        json.dumps({"summary": summary}), encoding="utf-8", newline="\n")
    np.savez_compressed(run / "target" / "quality_profiles.npz", **profiles)
    t = computed["pop_rates"]["t_ds"]
    rate = computed["pop_rates"]["avgpop_rate"]
    np.savez_compressed(run / "target" / "reference_trace.npz", t=t, rate=rate,
                        burst_times=computed["summary_burst_stats"]["burst_times"],
                        burst_heights=computed["summary_burst_stats"]["burst_heights"])
    return run


def reduced_plan(plan, n_training=8, sigma=0.05, shape_classes=True):
    training = [task for task in plan["tasks"] if task["group"] == "training"][:n_training]
    centers, perturbations = set(), []
    for task in plan["tasks"]:
        if task["group"] != "perturbazione" or abs(task["sigma"] - sigma) > 1e-9:
            continue
        if task["center_rank"] in centers:
            continue
        centers.add(task["center_rank"])
        perturbations.append(task)
    tasks = [dict(task) for task in training + perturbations]
    if shape_classes:
        # La fixture sceglie esplicitamente le tre morfologie (gradino,
        # appuntito, con riverberazioni) cosi' il run esercita anche il
        # conteggio delle riverberazioni e le etichette del classificatore.
        pattern = (0.2, 0.2, 0.5, 0.5, 0.8, 0.8, 0.8, 0.2)
        for index in range(min(n_training, len(tasks))):
            value = pattern[index % len(pattern)]
            tasks[index] = dict(tasks[index])
            tasks[index]["theta"] = [value] * fc.THETA_DIM
    reduced = dict(plan)
    reduced["tasks"] = tasks
    reduced["counts"] = {
        "total": len(tasks),
        "training": sum(1 for task in tasks if task["group"] == "training"),
        "perturbazione": sum(1 for task in tasks if task["group"] == "perturbazione"),
        "training_with_subpeaks": sum(1 for task in tasks
                                      if task.get("stratum") == "with_subpeaks"),
        "training_without_subpeaks": sum(1 for task in tasks
                                         if task.get("stratum") == "without_subpeaks"),
    }
    reduced["sha256"] = run_round.plan_hash(reduced)
    return reduced


def arguments(run, reference_run, params, workers=4):
    return types.SimpleNamespace(
        run=run, reference_run=reference_run, code_dir=PACKAGE, prior=None,
        prior_sha256=None, params=params, workers=workers, per_sim_walltime=180.0,
        time_budget_hours=1.0, n_all=30, n_morph=10, skip_sims=False, synthetic=True)


class TestRoundEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="round_mirato_e2e_")
        cls.root = Path(cls.tmp.name)
        cls.fixture = write_fixture_modules(cls.root / "fixture")
        cls.common = load_fixture_common(cls.fixture)
        cls.reference_run = build_reference_run(cls.root, cls.common)
        cls.params = cls.root / "params.pickle"
        with cls.params.open("wb") as handle:
            pickle.dump({"dummy": True}, handle)
        cls.run_dir = cls.root / "round_run"
        cls.bounds = np.tile(np.array([0.0, 1.0]), (fc.THETA_DIM, 1))
        cls.modules = {"compute": None, "quality": None,
                       "data_utils": FakeDataUtils(cls.common)}
        cls.env = dict(os.environ)
        cls.env["PYTHONPATH"] = (str(cls.fixture) + os.pathsep +
                                 cls.env.get("PYTHONPATH", ""))
        cls.env["PYTHONDONTWRITEBYTECODE"] = "1"
        cls.env["MPLCONFIGDIR"] = str(cls.run_dir / "mpl")
        fingerprint = run_round.input_fingerprint(cls.reference_run)
        staged = run_round.ds.load_staged(cls.reference_run)
        cls.full_plan = run_round.build_plan(cls.reference_run, fingerprint, staged,
                                             cls.bounds, cls.modules)
        cls.plan = reduced_plan(cls.full_plan)
        cls.failed_task = [task["task"] for task in cls.plan["tasks"]
                           if task["group"] == "training"][0]
        cls.env["FIXTURE_FAIL_TASK"] = cls.failed_task
        cls.code = run_round.execute(arguments(cls.run_dir, cls.reference_run, cls.params,
                                               workers=4),
                                     modules=cls.modules, bounds=cls.bounds,
                                     env=cls.env, plan_override=cls.plan)
        cls.summary = json.loads((cls.run_dir / "round_mirato_summary.json").read_text(
            encoding="utf-8"))
        cls.status = json.loads((cls.run_dir / "run_status.json").read_text(
            encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_full_plan_has_the_contracted_counts(self):
        counts = self.full_plan["counts"]
        self.assertEqual(counts["training"], 1500)
        self.assertEqual(counts["perturbazione"], 500)
        self.assertEqual(counts["total"], 2000)
        self.assertEqual(self.full_plan["selection"]["unique_row_ids"], 1500)
        cell_counts = [cell["count"] for cell in self.full_plan["perturbation_cells"]]
        self.assertEqual(sum(cell_counts), 500)
        self.assertLessEqual(max(cell_counts) - min(cell_counts), 1)
        self.assertEqual(sorted(set(cell_counts)), [41, 42])
        identifiers = [task["task"] for task in self.full_plan["tasks"]]
        self.assertEqual(len(set(identifiers)), 2000)

    def test_every_task_has_a_new_seed_and_trace(self):
        for task in self.full_plan["tasks"]:
            self.assertIsInstance(task["random_seed"], int)
        perturbations = [task for task in self.full_plan["tasks"]
                         if task["group"] == "perturbazione"]
        self.assertTrue(all(task["proposal"] == "gaussian_unit_box_clipped"
                            for task in perturbations))
        self.assertTrue(all(task["noise_seed"][0] == rp.PERTURBATION["seed"]
                            for task in perturbations))

    def test_run_records_the_synthetic_fixture_and_a_partial_exit(self):
        self.assertEqual(self.code, run_round.EXIT_PARTIAL)
        self.assertTrue(self.summary["synthetic_fixture"])
        self.assertFalse(self.summary["new_training"])
        self.assertEqual(self.status["state"], "finished")
        failed = self.failed_task
        import csv
        with (self.run_dir / "per_task_new_features.csv").open(
                encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(self.plan["tasks"]))
        self.assertIn(failed, [row["task"] for row in rows])
        status = json.loads((self.run_dir / "tasks" / failed /
                             "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "simulation_error")

    def test_other_tasks_are_analyzed_and_traces_kept(self):
        analyzed = 0
        for task in self.plan["tasks"]:
            folder = self.run_dir / "tasks" / task["task"]
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            if status["state"] == "analyzed":
                analyzed += 1
                t, rate, _peaks, _heights = _load_trace(folder)
                self.assertGreater(len(t), 100000)
                with np.load(folder / "quality_profiles.npz") as archive:
                    self.assertIn("normalized_median", archive.files)
            self.assertFalse((folder / "simulation_raw.pickle").exists())
        self.assertGreaterEqual(analyzed, len(self.plan["tasks"]) - 1)
        self.assertEqual(list(self.run_dir.rglob("simulation_raw.pickle")), [])

    def test_new_features_reference_and_ranking(self):
        self.assertTrue((self.run_dir / "reference_features.json").is_file())
        flat = self.summary["reference_flat"]
        for key in rp.NEW_FEATURE_KEYS:
            self.assertIn(key, flat)
        self.assertIsNotNone(self.summary["reference_features"]["shape"]["decay_90_10_s"])
        self.assertGreaterEqual(self.summary["top20_denominator"]["evaluable"], 2)
        reverb = self.summary["reverb_counts"]
        self.assertIn("training_with_subpeaks", reverb)
        self.assertGreaterEqual(reverb["training_with_subpeaks"]["n_tasks"], 1)

    def test_figures_index_and_profile_grid(self):
        index = json.loads((self.run_dir / "figures_index.json").read_text(
            encoding="utf-8"))
        self.assertIn(index["renderer_available"], ("matplotlib", "pillow_fallback"))
        problems = sum(len(item.get("spec_problems") or []) for item in index["figures"])
        self.assertEqual(problems, 0)
        if index["renderer_available"] == "pillow_fallback":
            self.assertTrue((self.run_dir / "figure" / "galleria_top20.png").is_file())
            self.assertTrue(list((self.run_dir / "figure" / "top20").glob("*.png")))
        top = self.summary["top20"][0]["task"]
        candidate = figure_spec.candidate_artifacts(self.run_dir / "tasks" / top)
        reference = figure_spec.reference_artifacts(self.reference_run / "target")
        spec = figure_spec.candidate_spec({"task": top, "arm": "training", "circuit": 1,
                                           "replicate": 0, "seed": 1, "state": "analyzed",
                                           "worst_screening_error": None},
                                          reference, candidate)
        profile = [panel for panel in spec["panels"] if panel["id"] == "burst_profile"][0]
        self.assertEqual(len(profile["x"]), 4001)
        self.assertTrue(profile["series"])
        for series in profile["series"]:
            self.assertEqual(len(series["y"]), len(profile["x"]))
        for band in profile["bands"]:
            self.assertEqual(len(band["q25"]), len(profile["x"]))

    def test_archive_and_manifest(self):
        archive = self.run_dir / "round_mirato_da_condividere.tar.gz"
        self.assertTrue(archive.is_file())
        import tarfile
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            status_name = [name for name in names if name.endswith("run_status.json")]
            self.assertTrue(status_name)
            archived_status = json.loads(tar.extractfile(status_name[0]).read())
        self.assertTrue(any(name.endswith("ROUND_MIRATO.md") for name in names))
        self.assertFalse(any(name.endswith(".npz") for name in names))
        self.assertFalse(any(name.endswith(".pickle") for name in names))
        # L'archivio contiene lo stato FINALE, non quello iniziale.
        self.assertEqual(archived_status["state"], "finished")
        self.assertEqual(archived_status["exit_code"], self.code)
        self.assertNotEqual(archived_status.get("state"), "starting")
        manifest = json.loads((self.run_dir / "manifest_paths.json").read_text(
            encoding="utf-8"))
        self.assertTrue(manifest["entries"])
        report = (self.run_dir / "ROUND_MIRATO.md").read_text(encoding="utf-8")
        for needle in ("FIXTURE SINTETICA", "Riverberazioni", "Top 20", "job 2",
                       "proposal", "Riproducibilita", "congiunto"):
            self.assertIn(needle, report)
        joint = self.summary["joint_check"]
        for key in ("n_evaluable", "n_joint_compatible", "thresholds", "rule"):
            self.assertIn(key, joint)
        self.assertGreaterEqual(self.summary["reproduction"]["n_compared"], 1)

    def test_figure_partial_reasons_are_recorded_with_details(self):
        status = json.loads((self.run_dir / "run_status.json").read_text(
            encoding="utf-8"))
        figures = status["figures"]
        self.assertIn(figures["backend"], ("matplotlib", "pillow_fallback"))
        render = self.summary["figures"]
        self.assertIn("mandatory", render)
        self.assertIn("skipped_details", render)
        if figures["backend"] == "pillow_fallback":
            # Il backend di ripiego non disegna i pannelli a punti/barre: il run
            # DEVE dichiararsi parziale con il motivo, non fingere un successo.
            self.assertTrue(render["skipped_details"])
            self.assertTrue(render["missing_mandatory"])
            self.assertTrue(any("figure" in reason for reason in
                                status["partial_reasons"]), status["partial_reasons"])
            self.assertTrue(render["skipped_details"][0]["reason"])

    def test_resume_archives_an_acknowledged_stop_request(self):
        signal_dir = self.run_dir / "signal"
        signal_dir.mkdir(parents=True, exist_ok=True)
        (signal_dir / "stop_request.json").write_text(
            json.dumps({"reason": "segnale di anticipo USR1", "source": "slurm",
                        "utc": "2026-01-01T00:00:00Z"}), encoding="utf-8", newline="\n")
        code = run_round.execute(arguments(self.run_dir, self.reference_run, self.params,
                                           workers=2),
                                 modules=self.modules, bounds=self.bounds,
                                 env=self.env, plan_override=self.plan)
        self.assertEqual(code, run_round.EXIT_PARTIAL)
        self.assertFalse((signal_dir / "stop_request.json").exists())
        self.assertTrue(list(signal_dir.glob("stop_request_ack_*.json")))
        status = json.loads((self.run_dir / "run_status.json").read_text(
            encoding="utf-8"))
        self.assertEqual(status["state"], "finished")
        self.assertIsNotNone(status["previous_stop_archived"])

    def test_resume_refuses_a_changed_params_pickle(self):
        original = self.params.read_bytes()
        plan_before = (self.run_dir / "plan.json").read_bytes()
        fingerprint_before = (self.run_dir / "resume_fingerprint.json").read_bytes()
        status_before = (self.run_dir / "run_status.json").read_bytes()
        try:
            self.params.write_bytes(original + b"# tamper")
            with self.assertRaises(RuntimeError):
                run_round.execute(arguments(self.run_dir, self.reference_run,
                                            self.params, workers=2),
                                  modules=self.modules, bounds=self.bounds,
                                  env=self.env, plan_override=self.plan)
        finally:
            self.params.write_bytes(original)
        # Un resume rifiutato NON tocca le provenance del run.
        self.assertEqual(plan_before, (self.run_dir / "plan.json").read_bytes())
        self.assertEqual(fingerprint_before,
                         (self.run_dir / "resume_fingerprint.json").read_bytes())
        # Il rifiuto non deve sovrascrivere lo stato del run esistente.
        self.assertEqual(status_before, (self.run_dir / "run_status.json").read_bytes())
        self.assertTrue(list(self.run_dir.glob("resume_refused_*.json")))

    def test_resume_skips_completed_and_retries_failed(self):
        code = run_round.execute(arguments(self.run_dir, self.reference_run, self.params,
                                           workers=2),
                                 modules=self.modules, bounds=self.bounds,
                                 env=self.env, plan_override=self.plan)
        self.assertEqual(code, run_round.EXIT_PARTIAL)
        pool = json.loads((self.run_dir / "pool_results.json").read_text(
            encoding="utf-8"))
        self.assertEqual(len(pool["skipped_resume"]), len(self.plan["tasks"]) - 1)
        self.assertEqual(len(pool["results"]), 1)
        self.assertIn(pool["results"][0]["state"], ("failed",))
        status = json.loads((self.run_dir / "run_status.json").read_text(
            encoding="utf-8"))
        self.assertEqual(status["state"], "finished")


def _load_trace(folder):
    import shape_features as sf
    return sf.load_rate_trace(folder)


class TestFailureDiagnostics(unittest.TestCase):
    """Un guasto di preflight deve lasciare stato `failed` + diagnostica, non un run muto."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="round_mirato_fail_")
        root = Path(cls.tmp.name)
        fixture = write_fixture_modules(root / "fixture")
        common = load_fixture_common(fixture)
        cls.reference_run = build_reference_run(root, common)
        cls.modules = {"compute": None, "quality": None,
                       "data_utils": FakeDataUtils(common)}
        cls.env = dict(os.environ)
        cls.env["PYTHONPATH"] = (str(fixture) + os.pathsep +
                                 cls.env.get("PYTHONPATH", ""))
        cls.env["PYTHONDONTWRITEBYTECODE"] = "1"
        cls.bounds = np.tile(np.array([0.0, 1.0]), (fc.THETA_DIM, 1))
        cls.run_dir = root / "broken_run"
        cls.env["MPLCONFIGDIR"] = str(cls.run_dir / "mpl")
        params = root / "params.pickle"
        params.write_bytes(pickle.dumps({"dummy": True}))
        cls.missing_params = root / "params_mancante.pickle"
        fingerprint = run_round.input_fingerprint(cls.reference_run)
        staged = run_round.ds.load_staged(cls.reference_run)
        plan = run_round.build_plan(cls.reference_run, fingerprint, staged, cls.bounds,
                                    cls.modules)
        cls.plan = reduced_plan(plan, n_training=3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_failure_writes_status_diagnostic_archive_and_releases_lock(self):
        args = arguments(self.run_dir, self.reference_run, self.missing_params, workers=1)
        with self.assertRaises(RuntimeError):
            run_round.execute(args, modules=self.modules, bounds=self.bounds,
                              env=self.env, plan_override=self.plan)
        status = json.loads((self.run_dir / "run_status.json").read_text(
            encoding="utf-8"))
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["exit_code"], run_round.EXIT_ERROR)
        self.assertIn("parametri", status["traceback"])
        archive = self.run_dir / "round_mirato_diagnostica.tar.gz"
        self.assertTrue(archive.is_file())
        import tarfile
        with tarfile.open(archive) as tar:
            names = tar.getnames()
        self.assertTrue(any(name.endswith("DIAGNOSTIC_TRACEBACK.txt") for name in names))
        self.assertTrue(any(name.endswith("run_status.json") for name in names))
        self.assertFalse((self.run_dir / run_round.LOCK_NAME).exists())
        job_exit = json.loads((self.run_dir / "job_exit.json").read_text(
            encoding="utf-8"))
        self.assertEqual(job_exit["state"], "failed")
        self.assertNotEqual(job_exit["exit_code"], 0)

    def test_disjointness_is_checked_before_any_write(self):
        args = arguments(self.reference_run, self.reference_run, self.missing_params,
                         workers=1)
        with self.assertRaises(ValueError):
            run_round.execute(args, modules=self.modules, bounds=self.bounds,
                              env=self.env, plan_override=self.plan)
        # Nessuno stato scritto dentro il run di riferimento.
        self.assertFalse((self.reference_run / "run_status.json").exists())
        self.assertFalse((self.reference_run / run_round.LOCK_NAME).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
