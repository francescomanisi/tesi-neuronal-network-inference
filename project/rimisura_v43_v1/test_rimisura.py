"""Test locali: protocollo, rilevatori congelati, piano, worker con misura sostituita, controllo di
riproduzione, pipeline a due fasi, scadenza, report parziale/di emergenza, archivio, memoria.

Nessuna misura scientifica: AutoMIND e il rate MK1 sono sostituiti; il rilevatore v4.2/v4.3, l'ancoraggio
v2 e le formule ufficiali (spikes_summary_official) girano davvero quando scipy/pandas ci sono.
"""
from contextlib import redirect_stderr
from copy import deepcopy
import difflib
import io
import json
from pathlib import Path
import pickle
import runpy
import signal
import sys
import tarfile
import time
import tracemalloc
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

import analisi_fase2 as af
import json_safe
import misura_v43
import misure_dopo20 as md
import report_v43
import rimisura as v
import task_pool
import testsupport

SPEC = v.read(v.HERE / "PROTOCOLLO.json")
KW = {"burst_wlen": 4.0, "burst_win": [-0.5, 2.5], "burst_rel_height": 0.95, "verbose": False}


def official_module():
    import mk1_backend
    stubs = {}
    try:
        import numba  # noqa: F401
    except ImportError:  # solo in locale: jit come identita, nessun effetto numerico
        stubs["numba"] = ModuleType("numba")
        stubs["numba"].jit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    try:
        import sklearn.decomposition  # noqa: F401
    except ImportError:
        stubs["sklearn"] = ModuleType("sklearn")
        stubs["sklearn.decomposition"] = ModuleType("sklearn.decomposition")
        stubs["sklearn.decomposition"].PCA = object
    sys.modules.update(stubs)
    try:
        return mk1_backend.load_official_module()
    finally:
        for name in stubs:
            sys.modules.pop(name, None)


def fake_rate(trains, duration):
    dt = 0.001
    n = int(round(duration / dt))
    t = np.arange(n) * dt
    spikes = np.concatenate([np.asarray(x, float) for x in trains]) if trains else np.array([])
    counts = np.histogram(spikes, bins=np.r_[t, t[-1] + dt] - dt / 2)[0]
    k = np.arange(-25, 26) * dt
    g = np.exp(-k ** 2 / (2 * 0.005 ** 2))
    rate = np.convolve(counts / dt / len(trains), g / g.sum(), "same") - 1e-3  # a segno, mai tagliato
    return t, rate


def network_trains(seed=7, n=200, T=200.1):
    """Rete sintetica: burst sincroni regolari + un blocco asincrono, 200 unita native."""
    rng = np.random.default_rng(seed)
    trains = [list(rng.uniform(0, T, rng.poisson(1.0 * T))) for _ in range(n)]
    for b in np.arange(12.0, T - 3, 9.0):
        for i in range(n):
            trains[i] += list(b + rng.uniform(0, .08, rng.poisson(2.5)))
    for i in range(n):
        trains[i] += list(rng.uniform(100, 118, rng.poisson(1.75 * 18)))
    return [np.sort(np.asarray([x for x in tr if 0 <= x < T])) for tr in trains]


class FakeStack:
    """Sostituisce AutoMIND (misura ufficiale) e il rate MK1; tutto il resto della misura e reale."""

    def __init__(self, test):
        import author_measure
        import feature_contract as fc
        import mk1_backend
        try:
            import pandas  # noqa: F401
            ss = official_module()
        except Exception as exc:
            test.skipTest("stack locale incompleto: " + str(exc))
        self.ss = ss

        def init(backend, options_path, expected_sha=None, ss=None):
            backend.kwargs = dict(KW)
            backend.ss = self.ss
            backend.dt = backend.dt_bin = 0.001
            backend.provenance = {"fake_backend": True, "detection": {"detector": "v4.2"}}

        def rate(backend, trains, spike_fs, duration):
            return fake_rate(trains, duration)

        def real_spikes(trains, fs, duration):
            return {"trains": trains, "duration": duration}

        def measure(spikes, params, folder, trace_name="rate_trace.npz"):
            from scipy import signal as sg
            t, r = fake_rate(spikes["trains"], spikes["duration"])
            pk = sg.find_peaks(r, height=0.3 * r.max(), distance=2000)[0]
            d = np.diff(pk / 1000.0)
            features = {fc.FEATURES_4[0]: float(d.mean()), fc.FEATURES_4[1]: float(d.std() / d.mean()),
                        fc.FEATURES_4[2]: 0.1, fc.FEATURES_4[3]: 0.05}
            record = {"state": "measured", "features": features, "feature_order": fc.FEATURES_4,
                      "detected": int(len(pk))}
            return record, {"t": t, "rate": r, "burst_times": pk / 1000.0, "burst_heights": r[pk]}

        self.patches = [patch.object(mk1_backend.Backend, "__init__", init),
                        patch.object(mk1_backend.Backend, "rate", rate),
                        patch.object(author_measure, "real_spikes", real_spikes),
                        patch.object(author_measure, "measure", measure)]
        for p in self.patches:
            p.start()

    def stop(self):
        for p in reversed(self.patches):
            p.stop()


# ----------------------------------------------------------------------- protocollo
class ProtocolTest(unittest.TestCase):
    def test_frozen_sources_fixtures_and_rows(self):
        checks = v.check_code(SPEC)
        self.assertIn("code/detector_v41b.py", checks)
        self.assertEqual(SPEC["frozen_sha256"]["detector_v41.py"],
                         "48b5c79be4929e843d978d2efaf4fe70415a1aeafbe630aace0a51dea60c2820")
        for name in ("compare_extract.py", "author_measure.py", "contratto5.py", "misure_dopo20.py", "mk1_backend.py",
                     "procedura.py", "task_pool.py", "run_lock.py", "json_safe.py", "detector_v42.py"):
            self.assertIn(name, SPEC["frozen_sha256"])

    def _changed(self, old, new):
        a = (v.HERE / old).read_text(encoding="utf-8").splitlines()
        b = (v.HERE / new).read_text(encoding="utf-8").splitlines()
        return [line for line in difflib.unified_diff(a, b, lineterm="", n=0)
                if line[:1] in "+-" and not line.startswith(("+++", "---"))]

    def test_v41b_changes_only_the_noise_line(self):
        changed = self._changed("detector_v41.py", "detector_v41b.py")
        code = [c for c in changed if c[1:].strip() and not c[1:].lstrip().startswith("#")]
        removed = [c for c in code if c.startswith("-")]
        added = [c for c in code if c.startswith("+")]
        self.assertEqual(len(removed), 2, changed)  # riga del rumore + etichetta di versione
        self.assertIn("noise=np.maximum(cand['noise'],config['noise_floor_channels'])", removed[1])
        self.assertIn("version='4.1-pilot'", removed[0])
        text = "\n".join(added)
        self.assertIn("bg=np.maximum(frozen.gauss(occ,config['slow_sigma_s'],config['bin_s']),0.)", text)
        self.assertIn("noise=np.maximum(cand['noise'],np.maximum(config['noise_floor_channels'],np.sqrt(bg)))", text)
        doc = [c for c in added if "version=" not in c and "bg=" not in c and "noise=" not in c and "dt=" not in c]
        self.assertTrue(all(not c[1:].strip() or c[1:].lstrip().startswith("#") or c in changed for c in doc))

    def test_v43_is_v42_with_v41b(self):
        a = (v.HERE / "detector_v42.py").read_text(encoding="utf-8").split('"""', 2)[2]
        b = (v.HERE / "detector_v43.py").read_text(encoding="utf-8").split('"""', 2)[2]
        a = a.replace("import detector_v41\n", "import detector_v41b as detector_v41\n").replace(
            "version='4.2-dev'", "version='4.3-esplorativo'")
        self.assertEqual(a, b)
        import detector_v41
        import detector_v41b
        import detector_v42
        import detector_v43
        for scale in ("short", "long"):
            c42 = {k: x for k, x in detector_v42.CONFIG[scale].items() if k != "version"}
            c43 = {k: x for k, x in detector_v43.CONFIG[scale].items() if k != "version"}
            self.assertEqual(c42, c43)
        self.assertEqual(detector_v43.CONFIG["long_min_recruited_fraction"], 0.15)
        self.assertEqual({k: x for k, x in detector_v41.CONFIG.items() if k != "version"},
                         {k: x for k, x in detector_v41b.CONFIG.items() if k != "version"})

    def test_floor_matches_declared_rule(self):
        import detector_v4 as d4
        import detector_v41b
        rng = np.random.default_rng(3)
        occ = np.r_[np.zeros(300), rng.poisson(30, 400), np.zeros(300)].astype(float)
        occ[350] += 40
        for config in (detector_v41b.CONFIG, dict(detector_v41b.CONFIG, sigma_s=1.0, slow_sigma_s=30.0,
                                                   prominence_window_s=10.0, min_separation_s=3.0)):
            _, cand, noise, _ = detector_v41b.episodes(occ, config)
            bg = np.maximum(d4.gauss(occ, config["slow_sigma_s"], config["bin_s"]), 0.)
            np.testing.assert_array_equal(noise, np.maximum(cand["noise"], np.maximum(1.0, np.sqrt(bg))))
            self.assertTrue((noise[400:600] > 2).all())

    def test_plan_phase1_and_phase2(self):
        plan = v.make_plan(SPEC)
        p1 = [x for x in plan if x["phase"] == 1]
        p2 = [x for x in plan if x["phase"] == 2]
        self.assertEqual(len(p1), 50)
        self.assertEqual(sum(x["kind"] == "real" for x in p1), 2)
        self.assertEqual(sum(x["kind"] == "fresh" for x in p1), 36)
        self.assertTrue(all(x["measure_v42"] for x in p1))
        self.assertTrue(all(x["raw"]["path"].startswith("/scratch1/") and len(x["raw"]["sha256"]) == 64
                            for x in p1 if x["kind"] != "real"))
        self.assertEqual(len(p2), 1024)
        self.assertEqual(sum(x["missing"] for x in p2), 7)
        gate = [x["task"] for x in p2 if x["gate"]]
        self.assertEqual(gate, [x["task"] for x in p2[:20]])
        rows = v.load_rows(SPEC)
        lowest = sorted((r for r in rows if not r["missing"]), key=lambda r: r["row_id"])[:20]
        self.assertEqual(gate, [r["task"] for r in lowest])
        self.assertEqual(gate[0], "riga_0000212")
        self.assertEqual(v.make_plan(SPEC), plan)  # ordine deterministico
        self.assertTrue(all(x["missing"] for x in p2[-7:]))

    def test_references_match_147745_and_targets(self):
        tasks = {t["task"]: t for t in SPEC["phase1"]["tasks"]}
        for tid, target in SPEC["targets"].items():
            late = md.late_stats(tasks["reale_" + tid]["reference"]["v42"]["times_s"])
            self.assertAlmostEqual(late["cv_late"], target["cv_after20"], places=12)
        ref = tasks["riga_0240122_originale"]["reference"]
        self.assertEqual(ref["v42"]["anchored"], 16)
        self.assertEqual(tasks["riga_0831770_seme2"]["reference"]["v42"]["state"], "excluded_feature_domain")
        for t in tasks.values():
            r = t["reference"]["v42"]
            self.assertEqual(len(r["times_s"]), r["anchored"])
            self.assertEqual(len(r["heights"]), r["anchored"])

    def test_resources_slurm_and_readme(self):
        r = SPEC["resources"]
        self.assertEqual((r["partition"], r["cpus"], r["mem"], r["time"]), ("ulow", 16, "64G", "12:00:00"))
        self.assertLessEqual(r["workers"] * SPEC["worker_rss_limit_gb"], 60)
        self.assertLess(SPEC["soft_walltime_s"], 12 * 3600)
        text = (v.HERE / "lancio_rimisura.slurm").read_text(encoding="utf-8")
        self.assertIn(SPEC["archive_name"], text)
        self.assertIn("trap finish EXIT", text)
        import lancia_rimisura
        command = lancia_rimisura.sbatch_command(SPEC, Path("/x/run"))
        for flag in ("--partition=ulow", "--cpus-per-task=16", "--mem=64G", "--time=12:00:00", "--signal=B:USR1@1200"):
            self.assertIn(flag, command)
        launch = ("cd /scratch1/fmanisi/automind_sara_test && unzip -n rimisura_v43_v1.zip -d rimisura_v43_v1 "
                  "&& bash rimisura_v43_v1/avvia_rimisura.sh")
        self.assertIn(launch, (v.HERE / "README.md").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------- statistiche
class StatisticsTest(unittest.TestCase):
    def test_event_matching(self):
        pairs, a, b = misura_v43.match_events([10.0, 20.0, 30.0, 30.05], [10.02, 29.99, 45.0], 0.1)
        self.assertEqual(pairs, [(0, 0), (2, 1)])
        self.assertEqual(a, [1, 3])
        self.assertEqual(b, [2])
        c = misura_v43.compare_events([10, 20, 30, 40], [100, 5, 100, 100], [10, 30, 40, 55], [100, 100, 100, 7], .1, .1)
        self.assertEqual((c["n_removed"], c["n_added"], c["n_both"]), (1, 1, 3))
        self.assertEqual(c["removed_heights"], [5.0])
        self.assertEqual(c["removed_small_height_fraction"], 1.0)
        self.assertIsNone(misura_v43.compare_events([1.0], [1.0], [1.0], [1.0], .1, .1)["removed_small_height_fraction"])

    def test_phase2_analysis_reproduces_reference_on_v42(self):
        rows = v.load_rows(SPEC)
        inp = [dict(task=r["task"], theta=r["theta"], split=r["split"], times_s=r["reference"]["v42"]["times_s"],
                    features=r["reference"]["v42"]["features"]) for r in rows if not r["missing"]]
        late = af.late_rows(inp, 4)
        res = af.parameter_auc(late)
        self.assertEqual((len(late), res["n_irregolari"], res["n_metronomi"]), (540, 41, 460))
        top = {s["param"]: s for s in res["parametri"]}
        self.assertEqual(res["parametri"][0]["param"], max(top, key=lambda p: abs(top[p]["auc"] - .5)))
        sara = af.neighbours(late, SPEC["targets"]["sara_glut"], 10)
        self.assertEqual([n["task"] for n in sara[:5]], ["riga_0240122", "riga_0135112", "riga_0693289",
                                                         "riga_0407325", "riga_0831770"])
        ipsc = af.neighbours(late, SPEC["targets"]["ipsc_div20"], 10)
        self.assertEqual([n["task"] for n in ipsc[:5]], ["riga_0736496", "riga_0199961", "riga_0547729",
                                                         "riga_0524257", "riga_0857462"])

    def test_outcome_rule_unchanged(self):
        rule = SPEC["outcome_rule"]
        self.assertEqual((rule["irregular_threshold"], rule["metronome_threshold"], rule["min_seeds"]), (0.2, 0.05, 2))
        self.assertEqual(md.outcome_label([0.3, 0.2, 0.01], rule), "irregolare riproducibile")
        self.assertEqual(md.outcome_label([0.05, 0.01, 0.5], rule), "metronomo")


# ----------------------------------------------------------------------- memoria
class MemoryTest(unittest.TestCase):
    def test_rss_guard_bounds_worker(self):
        over, value = v.rss_exceeded(100, reader=lambda: 200)
        self.assertTrue(over)
        self.assertFalse(v.rss_exceeded(100, reader=lambda: 50)[0])
        self.assertFalse(v.rss_exceeded(100, reader=lambda: None)[0])
        hit = []
        thread = v.start_rss_guard(100, Path("."), interval_s=.01, reader=lambda: 500, on_exceed=hit.append)
        thread.join(2)
        self.assertEqual(hit, [500])
        self.assertIsNone(v.start_rss_guard(100, Path("."), reader=lambda: None))
        self.assertGreater(SPEC["worker_rss_limit_gb"], 1)

    def test_realistic_size_measurement_path_memory(self):
        """200 unita x 200 s (~100k spike), conteggi 200x2001, rate a 1 ms (200100 campioni): picco < 400 MB."""
        import detector_v42
        import detector_v43
        trains = network_trains()
        self.assertGreater(sum(len(t) for t in trains), 50000)
        tracemalloc.start()
        try:
            r42 = detector_v42.detect(trains, 200.1)
            r43 = detector_v43.detect(trains, 200.1)
            t, rate = fake_rate(trains, 200.1)
            self.assertEqual(len(rate), 200100)
            p42 = [e["peak_s"] for e in r42["events"]]
            p43 = [e["peak_s"] for e in r43["events"]]
            misura_v43.compare_events(p42, np.ones(len(p42)), p43, np.ones(len(p43)), .1, .1)
            record = {"state": "measured", "features": {}, "burst": {"anchored": len(p43), "times_s": p43,
                                                                     "heights": [1.0] * len(p43)}}
            misura_v43.detector_summary(record, t, rate, None, SPEC["targets"])
            rows = v.load_rows(SPEC)
            del rows
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 400 * 2 ** 20, peak / 2 ** 20)
        self.assertGreater(len(p42), len(p43) - 3)


# ----------------------------------------------------------------------- worker
class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory("rimisura_worker_")
        self.output = self.root / "out"
        self.output.mkdir()
        self.stack = FakeStack(self)
        self.options = self.root / "mk1.pickle"
        self.options.write_bytes(pickle.dumps({"params_analysis": {}}))
        self.trains = network_trains()

    def tearDown(self):
        self.stack.stop()
        testsupport.cleanup(self.root)

    def raw(self, seed=11, batch=22):
        params = {"params_settings": {"sim_time": 200.1, "random_seed": seed, "batch_seed": batch},
                  "params_analysis": {"early_stopped": False}}
        spikes = {"exc_spikes": {i: t for i, t in enumerate(self.trains)},
                  "inh_spikes": {i: np.array([1.0, 2.0]) for i in range(50)}}
        path = self.root / ("raw_%d.pickle" % seed)
        path.write_bytes(pickle.dumps((params, spikes, {})))
        return path

    def setup(self, task, raw=None, seeds=(11, 22)):
        spec = deepcopy(SPEC)
        spec["inputs"]["mk1_options"] = {"path": str(self.options), "sha256": v.sha(self.options)}
        plan = v.make_plan(spec)
        item = next(x for x in plan if x["task"] == task)
        if raw is not None:
            item["raw"] = {"path": str(raw), "sha256": v.sha(raw), "bytes": raw.stat().st_size}
            item["random_seed"], item["batch_seed"] = seeds
        json_safe.write_json(self.output / "plan.json", plan)
        json_safe.write_json(self.output / "protocol_resolved.json", spec)
        return v.task_folder(self.output, item)

    def test_phase1_simulation_measured_with_both_detectors(self):
        folder = self.setup("riga_0240122_seme1", self.raw())
        self.assertEqual(v.worker(self.output, "riga_0240122_seme1"), 0, (folder / "status.json").read_text())
        a = v.read(folder / "analysis.json")
        self.assertEqual(a["state"], "analyzed")
        self.assertEqual(a["unit_count"], 200)
        self.assertEqual(a["spike_fs_hz"], 25000.0)
        self.assertTrue(a["measurements"]["v43"]["same_rate_as_v42"])
        self.assertIn("v43_total", a["measurements"]["v43"]["detection"])
        for det in ("v42", "v43"):
            d = a["detectors"][det]
            self.assertEqual(len(d["times_s"]), d["anchored"])
            self.assertGreaterEqual(d["late"]["n_late"], 10)
            self.assertIn("sara_glut", d["D_late"])
        c = a["events_comparison"]
        self.assertEqual(c["n_both"] + c["n_removed"], c["n_v42"])
        self.assertEqual(c["n_both"] + c["n_added"], c["n_v43"])
        self.assertTrue((folder / "measurements/v42/rate_trace.npz").is_file())
        self.assertTrue((folder / "measurements/v43/events.npz").is_file())
        self.assertFalse((folder / "measurements/v43/rate_trace.npz").exists())
        # la stessa misura ripetuta riproduce esattamente se stessa (controllo di riproduzione)
        reference = {"v42": dict(a["detectors"]["v42"], state=a["measurements"]["v42"]["state"],
                                 features=a["measurements"]["v42"]["features"]),
                     "originale": {"state": a["measurements"]["originale"]["state"],
                                   "features": a["measurements"]["originale"]["features"],
                                   "detected": a["measurements"]["originale"]["detected"]}}
        status = v.read(folder / "status.json")
        tol = SPEC["reproduction_tolerance"]
        self.assertTrue(v.compare_reference(a, status, reference, tol)["ok"])
        drift = deepcopy(a)
        drift["measurements"]["v42"]["burst"]["times_s"][2] += 0.001
        self.assertFalse(v.compare_reference(drift, status, reference, tol)["ok"])
        drift = deepcopy(a)
        drift["measurements"]["v42"]["features"]["burst_peak_fr_mean"] *= 1 + 1e-6
        self.assertFalse(v.compare_reference(drift, status, reference, tol)["ok"])

    def test_changed_raw_and_wrong_seed_are_technical(self):
        raw = self.raw()
        folder = self.setup("riga_0240122_seme2", raw)
        raw.write_bytes(raw.read_bytes() + b"x")
        self.assertEqual(v.worker(self.output, "riga_0240122_seme2"), 3)
        self.assertEqual(v.read(folder / "status.json")["state"], "raw_sha_mismatch")
        folder = self.setup("riga_0240122_seme3", self.raw(seed=12), seeds=(99, 22))
        self.assertEqual(v.worker(self.output, "riga_0240122_seme3"), 3)
        self.assertEqual(v.read(folder / "status.json")["state"], "seed_mismatch")

    def test_phase2_row_measured_only_with_v43(self):
        plan = v.make_plan(SPEC)
        task = next(x["task"] for x in plan if x["phase"] == 2 and not x["gate"] and not x["missing"])
        folder = self.setup(task, self.raw())
        self.assertEqual(v.worker(self.output, task), 0, (folder / "status.json").read_text())
        a = v.read(folder / "analysis.json")
        self.assertNotIn("v42", a["measurements"])
        self.assertEqual(a["detectors"]["v42"]["source"], "riferimento job 147140")
        self.assertIn("v43", a["measurements"])
        self.assertFalse((folder / "measurements/v42").exists())

    def test_real_target_uses_bundled_channels(self):
        folder = self.setup("reale_sara_glut")
        self.assertEqual(v.worker(self.output, "reale_sara_glut"), 0, (folder / "status.json").read_text())
        self.assertEqual(v.read(folder / "analysis.json")["unit_count"], 60)


# ----------------------------------------------------------------------- pipeline e report
def fake_task_analysis(reference, v43_times=None, kind="original"):
    v42 = reference["v42"]
    times43 = list(v42["times_s"]) if v43_times is None else list(v43_times)
    heights43 = [100.0] * len(times43)
    measurements = {"v42": {"state": v42["state"], "features": v42["features"],
                            "burst": {"anchored": v42["anchored"], "times_s": v42["times_s"], "heights": v42["heights"]},
                            "detected": v42.get("detected")},
                    "originale": dict(reference["originale"]), "v43": {"state": "measured"}}
    dets = {}
    for det, times, heights, f in (("v42", v42["times_s"], v42["heights"], v42["features"] or {}),
                                   ("v43", times43, heights43, v42["features"] or {})):
        late = md.late_stats(times)
        dets[det] = {"state": "measured", "anchored": len(times), "times_s": list(times), "heights": list(heights),
                     "features": f, "late": late, "per_burst": {},
                     "D_late": {tid: md.d_late(late["ibi_late"], late["cv_late"], f.get("burst_width_mean"),
                                               f.get("burst_offset_time_mean"), t)
                                for tid, t in SPEC["targets"].items()}}
    cmp_ = misura_v43.compare_events(v42["times_s"], v42["heights"], times43, heights43, .1, .1)
    return {"state": "analyzed", "kind": kind, "measurements": measurements, "detectors": dets,
            "events_comparison": cmp_}


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory("rimisura_pipe_")
        self.output = self.root / "out"
        self.output.mkdir()
        self.plan = v.make_plan(SPEC)
        self.refs = {t["task"]: t["reference"] for t in SPEC["phase1"]["tasks"]}
        self.refs.update({r["task"]: r["reference"] for r in v.load_rows(SPEC) if not r["missing"]})

    def tearDown(self):
        testsupport.cleanup(self.root)

    def write(self, items, break_task=None, thin=False, stop_after=None):
        for n, item in enumerate(items):
            folder = v.task_folder(self.output, item)
            folder.mkdir(parents=True, exist_ok=True)
            if stop_after is not None and n >= stop_after:
                json_safe.write_json(folder / "status.json", {"state": "not_run_deadline"})
                continue
            ref = self.refs[item["task"]]
            times = None
            if thin and ref["v42"]["times_s"]:
                times = [t for i, t in enumerate(ref["v42"]["times_s"]) if i % 3 != 1]
            analysis = fake_task_analysis(ref, times, item["kind"])
            if item["task"] == break_task:
                analysis["measurements"]["v42"]["burst"]["anchored"] += 1
            json_safe.write_json(folder / "analysis.json", analysis)
            json_safe.write_json(folder / "status.json", {"state": "analyzed", "peak_rss_mb": 300.0})

    def execute(self, group):
        json_safe.write_json(self.output / "input_checks.json", {})
        with patch.object(v, "prepare", return_value=self.plan), patch.object(v, "run_group", side_effect=group), \
                patch.object(report_v43, "plots", return_value=([], {})):
            return v.execute(self.output, SPEC, time.time() + 1000, lambda: False)

    def test_phase1_gate_failure_blocks_v43_numbers_and_phase2(self):
        groups = []

        def group(output, items, *args):
            groups.append(items)
            self.write(items, break_task="riga_0478747_originale", thin=True)
        with self.assertRaises(v.ContractError):
            self.execute(group)
        self.assertEqual(len(groups), 1)
        self.assertTrue(all(x["phase"] == 1 for x in groups[0]))
        self.assertEqual(v.read(self.output / "fase2_stato.json")["state"], "non_avviata")
        with patch.object(report_v43, "plots", return_value=([], {})):
            rows = report_v43.generate(self.output, SPEC)
        self.assertTrue(all(r["v43_cv_late"] is None and r["n_removed_by_v43"] is None for r in rows))
        self.assertIn("controllo e fallito", (self.output / "RAPPORTO.md").read_text(encoding="utf-8"))

    def test_phase2_gate_failure_stops_phase2(self):
        groups = []

        def group(output, items, *args):
            groups.append(items)
            self.write(items, break_task="riga_0000212")
        with self.assertRaises(v.ContractError):
            self.execute(group)
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(groups[1]), 20)
        self.assertEqual(v.read(self.output / "fase2_stato.json")["state"], "controllo_fallito")

    def test_deadline_leaves_partial_phase2_and_full_report(self):
        def group(output, items, *args):
            if items[0]["phase"] == 2 and not items[0]["gate"]:
                self.write(items, stop_after=300)
            else:
                self.write(items, thin=True)
        self.assertEqual(self.execute(group), 0)
        state = v.read(self.output / "fase2_stato.json")
        self.assertEqual(state["state"], "parziale_scadenza")
        self.assertEqual(state["n_analyzed"], 320)
        json_safe.write_json(self.output / "run_status.json", {"state": "complete_fase2_parziale", "exit_code": 0})
        rows = report_v43.generate(self.output, SPEC)
        self.assertEqual(len(rows), 50)
        self.assertTrue(all(r["v43_usable"] for r in rows))
        summary = v.read(self.output / "summary.json")
        a2 = summary["fase2"]["analisi"]
        self.assertFalse(a2["completa"])
        self.assertEqual(a2["n_righe_v43"], 320)
        self.assertEqual(len(a2["vicini"]["sara_glut"]["v43_bersaglio_v43"]), 10)
        self.assertEqual(len(a2["auc"]["v43"]["parametri"]), 28)
        self.assertIn("RISULTATI PARZIALI", (self.output / "RAPPORTO.md").read_text(encoding="utf-8"))
        status = v.read(self.output / "figures_status.json")
        self.assertEqual(status["errors"], {})
        self.assertIn("FIGURE/fase1_cv_v42_v43.png", status["images"])
        self.assertIn("FIGURE/fase2_auc_v43.png", status["images"])
        self.assertIn("FIGURE/fase1_riga_0240122.png", status["images"])
        self.assertEqual(len(status["images"]), 1 + 1 + 12 + 2)
        (v.task_folder(self.output, self.plan[2]) / "simulation_raw.pickle").write_bytes(b"x")
        (v.task_folder(self.output, self.plan[60]) / "measurements" / "v42").mkdir(parents=True, exist_ok=True)
        np.savez(v.task_folder(self.output, self.plan[60]) / "measurements" / "v42" / "rate_trace.npz", t=[0.0])
        archive = report_v43.archive(self.output, SPEC)
        with tarfile.open(archive) as tar:
            names = tar.getnames()
        self.assertTrue(any(n.endswith("fase1/riga_0240122_seme1/analysis.json") for n in names))
        self.assertTrue(any(n.startswith("rimisura_v43_v1/fase2/") and n.endswith("analysis.json") for n in names))
        self.assertFalse(any(n.endswith(".pickle") for n in names))
        self.assertFalse(any("/fase2/" in n and n.endswith("rate_trace.npz") for n in names))
        for name in ("FASE1_TASK.csv", "FASE1_CIRCUITI.csv", "FASE2_RIGHE.csv", "FASE2_VICINI.csv", "FASE2_AUC.csv",
                     "APRI_QUI.html", "RAPPORTO.md", "summary.json"):
            self.assertTrue(any(n.endswith(name) for n in names), name)

    def test_emergency_report_reads_partial_task_results(self):
        p1 = [x for x in self.plan if x["phase"] == 1]
        json_safe.write_json(self.output / "plan.json", self.plan)
        self.write(p1[:10])
        folder = v.task_folder(self.output, p1[10])
        folder.mkdir(parents=True)
        json_safe.write_json(folder / "analysis.json", fake_task_analysis(self.refs[p1[10]["task"]]))
        json_safe.write_json(folder / "status.json", {"state": "extracting_v43"})  # status non aggiornato
        folder = v.task_folder(self.output, p1[11])
        folder.mkdir(parents=True)
        json_safe.write_json(folder / "pool_result.json", {"state": "timeout"})
        argv = sys.argv
        sys.argv = ["finalizza_errore.py", str(self.output), "2", "fixture"]
        try:
            with patch.object(report_v43, "plots", return_value=([], {})):
                runpy.run_path(str(v.HERE / "finalizza_errore.py"), run_name="__main__")
        finally:
            sys.argv = argv
        rows = report_v43.generate.__globals__["read"]  # noqa: F841 (solo per chiarezza)
        text = (self.output / "FASE1_TASK.csv").read_text(encoding="utf-8")
        self.assertEqual(text.count(",analyzed,"), 11)
        self.assertIn(",timeout,", text)
        self.assertEqual(text.count(",not_started,"), 38)
        summary = v.read(self.output / "summary.json")
        self.assertEqual(summary["fase1"]["riprodotti"], 10)  # status non aggiornato: prudenza, v4.3 non mostrata
        self.assertTrue((self.output / SPEC["archive_name"]).is_file())

    def test_main_finalizes_preflight_error_and_releases_lock(self):
        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT,
                                                     getattr(signal, "SIGUSR1", signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()), \
                    patch.object(v, "execute", side_effect=v.ContractError("preflightfixture")), \
                    patch.object(report_v43, "plots", return_value=([], {})):
                self.assertEqual(v.main(["--output", str(self.output)]), 2)
        finally:
            for s, h in handlers.items():
                signal.signal(s, h)
        self.assertEqual(v.read(self.output / "run_status.json")["exit_code"], 2)
        self.assertTrue((self.output / SPEC["archive_name"]).is_file())
        self.assertFalse((self.output / "execution.lock").exists())

    def test_prepare_with_fixture_and_optional_pins(self):
        spec = deepcopy(SPEC)
        options = self.root / "mk1.pickle"
        options.write_bytes(b"opzioni")
        spec["inputs"]["mk1_options"] = {"path": str(options), "sha256": v.sha(options)}
        for t in spec["targets"].values():
            t["hpc_spikes_path"] = str(self.root / "assente.npz")
        # Sul cluster il raw_plan del job 147140 esiste davvero (job 147777 fallito qui): il test
        # dell'assenza deve usare un percorso che non esiste in nessun ambiente.
        spec["phase2"]["raw_plan"]["path"] = str(self.root / "raw_plan_assente.json")
        plan = v.prepare(self.output, spec, verify_science=False)
        self.assertEqual(len(plan), 1074)
        missing = [x for x in plan if x.get("missing")]
        self.assertEqual(v.read(v.task_folder(self.output, missing[0]) / "status.json")["state"], v.MISSING_ROW)
        checks = v.read(self.output / "input_checks.json")
        self.assertFalse(checks["147140/raw_plan.json"]["present"])
        bad = self.root / "raw_plan.json"
        bad.write_text("{}\n", encoding="utf-8")
        spec["phase2"]["raw_plan"]["path"] = str(bad)
        with self.assertRaises(v.ContractError):
            v.prepare(self.output, spec, verify_science=False)

    def test_timeout_and_stop_are_explicit(self):
        command = lambda *args: [sys.executable, "-c", "import time;time.sleep(10)"]
        result = task_pool.run_pool([("one", {})], command, self.output / "timeout",
                                    per_task_timeout=.2, poll_s=.03, grace_s=.05)
        self.assertEqual(result[0]["state"], "timeout")
        result = task_pool.run_pool([("two", {})], command, self.output / "stop", stop=lambda: True)
        self.assertEqual(result[0]["state"], "not_run_stop")
        result = task_pool.run_pool([("three", {})], command, self.output / "dl", deadline=time.time() - 1)
        self.assertEqual(result[0]["state"], "not_run_deadline")


if __name__ == "__main__":
    unittest.main(verbosity=2)
