"""Test locali: piano, protocollo, statistiche dopo 20 s, gate, report e archivio.

Nessuna simulazione scientifica: fixture sintetiche e simulatore sostituito.
"""
from copy import deepcopy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import signal
import sys
import tarfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import json_safe
import misure_dopo20 as md
import report_cv
import task_pool
import testsupport
import vicini_cv as v


def fake_analysis(circuit_or_target, kind="original", cv_times=None):
    """Analisi che riproduce esattamente un riferimento (o tempi diversi)."""
    ref, orig = circuit_or_target["reference_v42"], circuit_or_target["reference_originale"]
    times = list(ref["times_s"]) if cv_times is None else list(cv_times)
    v42 = {"state": "measured", "features": dict(ref["features"]),
           "burst": {"anchored": len(times), "times_s": times},
           "rate": {"negative_samples": 7, "min": -0.001}, "detected": len(times)}
    original = {"state": "measured", "features": dict(orig["features"]), "detected": orig["detected"]}
    late = md.late_stats(times)
    return {"kind": kind, "state": "analyzed", "measurements": {"v42": v42, "originale": original},
            "late": late, "per_burst": {"check_ok": True, "width_after20": .3, "offset_after20": .1},
            "D_late": {"sara_glut": 0.5, "ipsc_div20": 0.7}}


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.spec = v.read(v.HERE / "PROTOCOLLO.json")

    def test_circuits_neighbours_controls_and_targets(self):
        c = self.spec["circuits"]
        self.assertEqual(len(c), 12)
        self.assertEqual(len({x["task"] for x in c}), 12)
        sara = [x["task"] for x in c if x["target"] == "sara_glut"]
        ipsc = [x["task"] for x in c if x["target"] == "ipsc_div20"]
        self.assertEqual(sara, ["riga_0240122", "riga_0135112", "riga_0693289", "riga_0407325", "riga_0831770"])
        self.assertEqual(ipsc, ["riga_0736496", "riga_0199961", "riga_0547729", "riga_0524257", "riga_0857462"])
        controls = [x for x in c if x["role"] == "controllo_metronomo"]
        self.assertEqual(len(controls), 2)
        for x in controls:
            self.assertGreaterEqual(x["original_late"]["n_late"], 30)
            self.assertLess(x["original_late"]["cv_late"], 0.02)
            again = md.late_stats(x["reference_v42"]["times_s"])
            self.assertAlmostEqual(again["cv_late"], x["original_late"]["cv_late"], places=12)
        t = self.spec["targets"]
        self.assertAlmostEqual(t["sara_glut"]["ibi"], 10.8716, places=4)
        self.assertAlmostEqual(t["sara_glut"]["cv_after20"], 0.36334, places=5)
        self.assertAlmostEqual(t["sara_glut"]["width"], 0.32746, places=5)
        self.assertAlmostEqual(t["sara_glut"]["offset"], 0.14793, places=5)
        self.assertAlmostEqual(t["ipsc_div20"]["ibi"], 3.72940, places=5)
        self.assertAlmostEqual(t["ipsc_div20"]["cv_after20"], 0.22131, places=5)
        self.assertAlmostEqual(t["ipsc_div20"]["width"], 0.60375, places=5)
        self.assertAlmostEqual(t["ipsc_div20"]["offset"], 0.49042, places=5)
        for tid, target in t.items():
            self.assertAlmostEqual(md.late_stats(target["reference_v42"]["times_s"])["cv_late"],
                                   target["cv_after20"], places=12)

    def test_original_D_late_reproduces_selection(self):
        for c in self.spec["circuits"]:
            f = c["reference_v42"]["features"]
            late = md.late_stats(c["reference_v42"]["times_s"])
            for tid, target in self.spec["targets"].items():
                d = md.d_late(late["ibi_late"], late["cv_late"], f["burst_width_mean"],
                              f["burst_offset_time_mean"], target)
                self.assertAlmostEqual(d, c["original_late"]["D_late_" + tid], places=12)

    def test_frozen_sources_and_seeds(self):
        for name, expected in self.spec["frozen_sha256"].items():
            self.assertEqual(v.sha(v.HERE / name), expected, name)
        self.assertEqual(self.spec["fresh_seed_pairs"],
                         [[202610211, 202610311], [202610212, 202610312], [202610213, 202610313]])
        for tid, target in self.spec["targets"].items():
            self.assertEqual(v.sha(v.HERE / target["spikes_file"]), target["spikes_sha256"])
            with np.load(v.HERE / target["spikes_file"], allow_pickle=False) as z:
                self.assertEqual(len(z.files), target["n_channels"])

    def test_plan_has_50_tasks_with_exact_identities(self):
        plan = v.make_plan(self.spec)
        self.assertEqual(len(plan), 50)
        self.assertEqual(sum(x["kind"] == "fresh" for x in plan), 36)
        self.assertEqual(sum(x["kind"] == "original" for x in plan), 12)
        for c in self.spec["circuits"]:
            rows = [x for x in plan if x.get("source_task") == c["task"]]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["identity"]["theta"] == c["theta"] for r in rows))
            self.assertEqual(rows[0]["identity"]["mode"], "reuse")
            self.assertEqual(rows[0]["identity"]["random_seed"], c["original_random_seed"])
            for i, r in enumerate(rows[1:]):
                self.assertEqual(r["identity"]["mode"], "new")
                self.assertEqual([r["identity"]["random_seed"], r["identity"]["batch_seed"]],
                                 self.spec["fresh_seed_pairs"][i])
                self.assertNotIn("raw_path", r["identity"])

    def test_plan_rejects_reused_or_duplicate_seeds(self):
        spec = deepcopy(self.spec)
        c = spec["circuits"][0]
        spec["fresh_seed_pairs"][0] = [c["original_random_seed"], c["original_batch_seed"]]
        with self.assertRaises(v.ContractError):
            v.make_plan(spec)
        spec = deepcopy(self.spec)
        spec["fresh_seed_pairs"][1] = spec["fresh_seed_pairs"][0]
        with self.assertRaises(v.ContractError):
            v.make_plan(spec)

    def test_slurm_archive_name_and_resources_match_protocol(self):
        text = (v.HERE / "lancio_vicini_cv.slurm").read_text(encoding="utf-8")
        self.assertIn(self.spec["archive_name"], text)
        self.assertIn("trap finish EXIT", text)
        import lancia_vicini_cv
        command = lancia_vicini_cv.sbatch_command(self.spec, Path("/x/run"))
        self.assertIn("--partition=ulow", command)
        self.assertIn("--cpus-per-task=4", command)
        self.assertIn("--mem=32G", command)
        self.assertLess(self.spec["soft_walltime_s"], 6 * 3600)


class StatisticsTest(unittest.TestCase):
    def test_late_stats_definitions(self):
        times = [5.0, 18.0, 20.0, 22.0, 26.0, 28.0]
        s = md.late_stats(times)
        d = np.array([2.0, 4.0, 2.0])
        self.assertEqual(s["n_late"], 4)
        self.assertAlmostEqual(s["ibi_late"], d.mean())
        self.assertAlmostEqual(s["cv_late"], d.std(ddof=0) / d.mean())
        cv2 = np.mean([2 * 2 / 6, 2 * 2 / 6])
        self.assertAlmostEqual(s["cv2_late"], cv2)
        self.assertIsNone(md.late_stats([21.0, 25.0])["cv_late"])
        self.assertAlmostEqual(md.late_stats([21.0, 25.0])["ibi_late"], 4.0)
        self.assertIsNone(md.late_stats([1.0, 30.0])["ibi_late"])
        self.assertEqual(md.late_stats([])["n_late"], 0)
        self.assertEqual(md.late_stats([25.0, 21.0, 23.0])["cv_late"], 0.0)

    def test_d_late_and_invalid_values(self):
        target = {"ibi": 10.0, "cv_after20": 0.2, "width": 0.5, "offset": 0.1}
        self.assertAlmostEqual(md.d_late(10.0, 0.2, 0.5, 0.1, target), 0.0)
        self.assertAlmostEqual(md.d_late(100.0, 0.2, 0.5, 0.1, target), 1.0)
        self.assertIsNone(md.d_late(None, 0.2, 0.5, 0.1, target))
        self.assertIsNone(md.d_late(10.0, 0.0, 0.5, 0.1, target))

    def test_outcome_rule_is_the_declared_one(self):
        rule = v.read(v.HERE / "PROTOCOLLO.json")["outcome_rule"]
        self.assertEqual(md.outcome_label([0.3, 0.2, 0.01], rule), "irregolare riproducibile")
        self.assertEqual(md.outcome_label([0.05, 0.01, 0.5], rule), "metronomo")
        self.assertEqual(md.outcome_label([0.3, 0.1, 0.01], rule), "dipende dal seme")
        self.assertEqual(md.outcome_label([0.3, None, None], rule), "dipende dal seme")
        self.assertEqual(md.outcome_label([0.19999, 0.06, 0.1], rule), "dipende dal seme")

    def test_restricted_means(self):
        r = md.restricted_means([10.0, 20.0, 30.0], [1.0, 2.0, 4.0], [0.1, 0.2, 0.4])
        self.assertEqual(r["n"], 2)
        self.assertAlmostEqual(r["width_after20"], 3.0)
        self.assertAlmostEqual(r["offset_after20"], 0.3)
        self.assertIsNone(md.restricted_means([1.0], [1.0], [1.0])["width_after20"])

    def test_per_burst_values_reproduce_official_formulas(self):
        import mk1_backend
        from types import SimpleNamespace
        from types import ModuleType
        stubs = {}
        try:
            import numba  # noqa: F401
        except ImportError:  # solo in locale: jit come identita, nessun effetto numerico
            stubs["numba"] = ModuleType("numba")
            stubs["numba"].jit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
        try:
            import sklearn.decomposition  # noqa: F401
        except ImportError:  # PCA non usata da queste formule
            stubs["sklearn"] = ModuleType("sklearn")
            stubs["sklearn.decomposition"] = ModuleType("sklearn.decomposition")
            stubs["sklearn.decomposition"].PCA = object
        sys.modules.update(stubs)
        try:
            ss = mk1_backend.load_official_module()
        except mk1_backend.BackendError as exc:
            self.skipTest(str(exc))
        finally:
            for name in stubs:
                sys.modules.pop(name, None)
        fs, n = 1000.0, 60000
        t = np.arange(n) / fs
        rate = np.zeros(n)
        peaks = [5000, 15000, 25000, 33000, 47000]
        for k, p in enumerate(peaks):
            rate += (50 + 10 * k) * np.exp(-0.5 * ((np.arange(n) - p) / (40 + 20 * k)) ** 2)
        rate -= 0.001  # rate a segno, mai tagliato
        kwargs = {"burst_wlen": 4.0, "burst_win": [-0.5, 2.5], "burst_rel_height": 0.95}
        backend = SimpleNamespace(kwargs=kwargs, ss=ss)
        noise = mk1_backend.analysis_noise(n)
        burst = mk1_backend.burst_from_indices(rate, fs, peaks, kwargs, ss, noise)
        frame = ss.compute_burst_summaries(burst).iloc[0]
        features = {"burst_width_mean": float(frame["burst_width_mean"]),
                    "burst_offset_time_mean": float(frame["burst_offset_time_mean"])}
        trace = {"t": t, "rate": rate, "burst_times": np.asarray(peaks) / fs}
        result = md.per_burst_values(trace, backend, features, mk1_backend)
        self.assertTrue(result["check_ok"], result)
        late = np.asarray(peaks) / fs >= 20
        self.assertEqual(result["n_after20"], int(late.sum()))
        self.assertAlmostEqual(result["width_after20"], float(np.mean(np.asarray(result["widths_s"])[late])))
        bad = md.per_burst_values(trace, backend, {"burst_width_mean": 9.0,
                                                   "burst_offset_time_mean": 9.0}, mk1_backend)
        self.assertFalse(bad["check_ok"])
        self.assertIsNone(bad["width_after20"])


class GateTest(unittest.TestCase):
    def setUp(self):
        self.spec = v.read(v.HERE / "PROTOCOLLO.json")
        self.tol = self.spec["reproduction_tolerance"]
        self.c = self.spec["circuits"][0]

    def check(self, analysis, status=None, identity=True):
        return v.compare_reference(analysis, status or {"state": "analyzed"}, self.c["reference_v42"],
                                   self.c["reference_originale"], self.tol, identity)

    def test_exact_reference_passes(self):
        self.assertTrue(self.check(fake_analysis(self.c))["ok"])

    def test_any_drift_fails(self):
        cases = []
        a = fake_analysis(self.c); a["measurements"]["v42"]["features"]["burst_interval_cv"] *= 1 + 1e-6; cases.append(a)
        a = fake_analysis(self.c); a["measurements"]["v42"]["features"]["burst_peak_fr_mean"] *= 1.01; cases.append(a)
        a = fake_analysis(self.c); a["measurements"]["originale"]["features"]["burst_width_mean"] *= 1.01; cases.append(a)
        a = fake_analysis(self.c); a["measurements"]["originale"]["detected"] += 1; cases.append(a)
        a = fake_analysis(self.c); a["measurements"]["v42"]["burst"]["anchored"] += 1; cases.append(a)
        a = fake_analysis(self.c); a["measurements"]["v42"]["burst"]["times_s"][3] += 0.001; cases.append(a)
        a = fake_analysis(self.c); del a["measurements"]["v42"]["features"]["burst_width_mean"]; cases.append(a)
        for i, analysis in enumerate(cases):
            self.assertFalse(self.check(analysis)["ok"], i)
        self.assertFalse(self.check(fake_analysis(self.c), identity=False)["ok"])
        self.assertFalse(self.check(fake_analysis(self.c), {"state": "crash_review_required"})["ok"])
        self.assertFalse(self.check({}, {})["ok"])


class FixtureMixin:
    def make_fixture(self):
        spec = deepcopy(v.read(v.HERE / "PROTOCOLLO.json"))
        src = self.root / "src"
        staged = src / "staged"
        staged.mkdir(parents=True)
        for name in ("prior", "mk1_options"):
            path = src / (name + ".bin")
            path.write_bytes(name.encode())
            spec["inputs"][name] = {"path": str(path), "sha256": v.sha(path)}
        by_split = {}
        for c in spec["circuits"]:
            folder = src / c["task"]
            folder.mkdir()
            for key in ("raw", "params"):
                path = folder / (key + ".pickle")
                path.write_bytes((key + c["task"]).encode())
                c[key] = {"path": str(path), "sha256": v.sha(path)}
            path = folder / "identity.json"
            json_safe.write_json(path, {"row_id": c["row_id"], "theta": c["theta"]})
            c["source_identity"] = {"path": str(path), "sha256": v.sha(path)}
            by_split.setdefault(c["split"], []).append(c)
        pins = {}
        for split in ("train", "validation", "test"):
            rows = by_split.get(split, [])
            path = staged / (split + ".npz")
            np.savez_compressed(path, row_id=np.asarray([c["row_id"] for c in rows] + [1], np.int64),
                                theta=np.asarray([c["theta"] for c in rows] + [[0.0] * 28]),
                                random_seed=np.asarray([c["original_random_seed"] for c in rows] + [1]),
                                batch_seed=np.asarray([c["original_batch_seed"] for c in rows] + [1]))
            pins[split + ".npz"] = v.sha(path)
        spec["inputs"]["staged"] = {"dir": str(staged), "pins": pins}
        spec["source_147140"]["run"] = str(self.root / "assente_147140")
        for t in spec["targets"].values():
            t["hpc_spikes_path"] = str(self.root / "assente.npz")
        return spec


class PipelineTest(FixtureMixin, unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory("vicini_cv_test_")
        self.output = self.root / "out"
        self.output.mkdir()
        self.spec = v.read(v.HERE / "PROTOCOLLO.json")

    def tearDown(self):
        testsupport.cleanup(self.root)

    def test_prepare_accepts_fixture_and_leaves_sources_untouched(self):
        spec = self.make_fixture()
        before = {str(p): v.sha(p) for p in (self.root / "src").rglob("*") if p.is_file()}
        plan = v.prepare(self.output, spec, verify_science=False)
        after = {str(p): v.sha(p) for p in (self.root / "src").rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(len(plan), 50)
        checks = v.read(self.output / "input_checks.json")
        self.assertFalse(checks["147140/raw_plan.json"]["present"])
        self.assertTrue((self.output / "tasks/riga_0240122_seme2/identity.json").is_file())

    def test_prepare_reads_each_staged_array_once(self):
        """Regressione job 147741: z["theta"][i] riga per riga esauriva la memoria."""
        spec = self.make_fixture()
        accesses = []
        real_load = v.np.load

        class Counting:
            def __init__(self, inner):
                self.inner = inner

            def __enter__(self):
                self.inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self.inner.__exit__(*exc)

            def __getitem__(self, key):
                accesses.append(key)
                return self.inner[key]

        def load(*args, **kwargs):
            return Counting(real_load(*args, **kwargs))
        v.np.load = load
        try:
            v.prepare(self.output, spec, verify_science=False)
        finally:
            v.np.load = real_load
        n_files = len(spec["inputs"]["staged"]["pins"])
        for key in ("row_id", "theta", "random_seed", "batch_seed"):
            self.assertEqual(accesses.count(key), n_files, key)

    def test_prepare_rejects_changed_raw_theta_seed_and_split(self):
        spec = self.make_fixture()
        Path(spec["circuits"][3]["raw"]["path"]).write_bytes(b"changed")
        with self.assertRaises(v.ContractError):
            v.prepare(self.output, spec, False)
        for mutate in (lambda c: c["theta"].__setitem__(0, c["theta"][0] * 1.0001),
                       lambda c: c.__setitem__("original_random_seed", 5),
                       lambda c: c.__setitem__("split", "test" if c["split"] != "test" else "train")):
            spec = self.make_fixture_fresh()
            mutate(spec["circuits"][0])
            with self.assertRaises(v.ContractError):
                v.prepare(self.output, spec, False)

    def make_fixture_fresh(self):
        testsupport.cleanup(self.root / "src")
        return self.make_fixture()

    def test_present_but_different_147140_file_is_rejected(self):
        spec = self.make_fixture()
        run = self.root / "run147140"
        run.mkdir()
        (run / "raw_plan.json").write_text("{}\n", encoding="utf-8")
        spec["source_147140"]["run"] = str(run)
        with self.assertRaises(v.ContractError):
            v.prepare(self.output, spec, False)

    def write_fake(self, spec, tasks, fresh_cv=None, break_task=None):
        for t in tasks:
            folder = self.output / "tasks" / t["task"]
            folder.mkdir(parents=True, exist_ok=True)
            if t["kind"] == "real":
                ref = spec["targets"][t["target"]]
                analysis = fake_analysis(ref, "real")
            else:
                c = next(c for c in spec["circuits"] if c["task"] == t["source_task"])
                times = None
                if t["kind"] == "fresh" and fresh_cv is not None:
                    times = list(25.0 + np.cumsum(np.full(12, 3.0) * (1 + fresh_cv * np.resize([1, -1], 12))))
                analysis = fake_analysis(c, t["kind"], times)
                json_safe.write_json(folder / "identity_report.json", {"ok": True})
            if t["task"] == break_task:
                analysis["measurements"]["v42"]["burst"]["anchored"] += 1
            json_safe.write_json(folder / "analysis.json", analysis)
            json_safe.write_json(folder / "status.json", {"state": "analyzed"})

    def test_gate_failure_starts_no_fresh_simulation(self):
        plan = v.make_plan(self.spec)
        groups = []

        def group(output, tasks, *args):
            groups.append(tasks)
            self.write_fake(self.spec, tasks, break_task="riga_0012969_originale")
        with patch.object(v, "prepare", return_value=plan), patch.object(v, "run_group", side_effect=group):
            with self.assertRaises(v.ContractError):
                v.execute(self.output, self.spec, time.time() + 100, lambda: False)
        self.assertEqual(len(groups), 1)
        self.assertTrue(all(t["kind"] != "fresh" for t in groups[0]))
        rep = v.read(self.output / "original_reproduction.json")
        self.assertEqual(len(rep), 14)
        self.assertFalse(rep["riga_0012969_originale"]["ok"])

    def test_happy_path_report_figures_and_archive(self):
        plan = v.make_plan(self.spec)
        json_safe.write_json(self.output / "plan.json", plan)
        json_safe.write_json(self.output / "input_checks.json", {})

        def group(output, tasks, *args):
            self.write_fake(self.spec, tasks, fresh_cv=0.3)
        with patch.object(v, "prepare", return_value=plan), patch.object(v, "run_group", side_effect=group):
            self.assertEqual(v.execute(self.output, self.spec, time.time() + 100, lambda: False), 0)
        # tracce e spike sintetici per esercitare davvero il disegno
        rng = np.random.default_rng(1)
        for name in ("riga_0240122_seme1", "reale_sara_glut"):
            folder = self.output / "tasks" / name / "measurements/v42"
            folder.mkdir(parents=True, exist_ok=True)
            t = np.arange(0, 200.1, 0.01)
            np.savez_compressed(folder / "rate_trace.npz", t=t, rate=np.sin(t) - 0.1,
                                burst_times=np.array([30.0, 60.0]), burst_heights=np.array([0.9, 0.9]))
        units = rng.integers(0, 200, 5000)
        np.savez_compressed(self.output / "tasks/riga_0240122_seme1/spikes_native.npz",
                            times=rng.uniform(0, 200.1, 5000), units=units, n_units=np.int32(200))
        (self.output / "tasks/riga_0240122_seme1/simulation_raw.pickle").write_bytes(b"x")
        json_safe.write_json(self.output / "run_status.json", {"state": "complete", "exit_code": 0})
        rows = report_cv.generate(self.output, self.spec)
        self.assertEqual(len(rows), 50)
        summary = v.read(self.output / "summary.json")
        self.assertEqual(len(summary["circuits"]), 12)
        self.assertTrue(all(c["label"] == "irregolare riproducibile" for c in summary["circuits"]))
        status = v.read(self.output / "figures_status.json")
        self.assertEqual(status["errors"], {})
        self.assertEqual(len(status["images"]), 13)
        for image in status["images"]:
            self.assertTrue((self.output / image).is_file(), image)
        html_text = (self.output / "APRI_QUI.html").read_text(encoding="utf-8")
        self.assertIn("irregolare riproducibile", html_text)
        archive = report_cv.archive(self.output, self.spec)
        with tarfile.open(archive) as tar:
            names = tar.getnames()
        self.assertTrue(any(n.endswith("RISULTATI.csv") for n in names))
        self.assertTrue(any(n.endswith("RIEPILOGO_CIRCUITI.csv") for n in names))
        self.assertTrue(any(n.endswith("cv_dopo20_riepilogo.png") for n in names))
        self.assertFalse(any(n.endswith(".pickle") or n.endswith("spikes_native.npz") for n in names))

    def test_partial_report_keeps_all_denominators(self):
        json_safe.write_json(self.output / "plan.json", v.fallback_plan(self.spec))
        json_safe.write_json(self.output / "run_status.json", {"state": "failed_or_partial"})
        with patch.object(report_cv, "plots", side_effect=RuntimeError("plotfixture")):
            rows = report_cv.generate(self.output, self.spec)
        self.assertEqual(len(rows), 50)
        self.assertTrue(all(r["state"] == "not_started" for r in rows))
        self.assertTrue(all(c["label"] == "dipende dal seme" and not c["label_complete"]
                            for c in v.read(self.output / "summary.json")["circuits"]))
        self.assertTrue(report_cv.archive(self.output, self.spec).is_file())

    def test_main_finalizes_preflight_error(self):
        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT,
                                                     getattr(signal, "SIGUSR1", signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()), \
                 patch.object(v, "execute", side_effect=v.ContractError("preflightfixture")), \
                 patch.object(report_cv, "plots", return_value=([], {})):
                self.assertEqual(v.main(["--output", str(self.output)]), 2)
        finally:
            for s, h in handlers.items():
                signal.signal(s, h)
        self.assertEqual(v.read(self.output / "run_status.json")["exit_code"], 2)
        self.assertTrue((self.output / self.spec["archive_name"]).is_file())
        self.assertFalse((self.output / "execution.lock").exists())

    def test_timeout_and_stop_are_explicit(self):
        command = lambda *args: [sys.executable, "-c", "import time;time.sleep(10)"]
        result = task_pool.run_pool([("one", {})], command, self.output / "timeout",
                                    per_task_timeout=.2, poll_s=.03, grace_s=.05)
        self.assertEqual(result[0]["state"], "timeout")
        result = task_pool.run_pool([("two", {})], command, self.output / "stop", stop=lambda: True)
        self.assertEqual(result[0]["state"], "not_run_stop")


if __name__ == "__main__":
    unittest.main(verbosity=2)
