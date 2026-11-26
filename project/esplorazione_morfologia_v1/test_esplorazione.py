"""Esplorazione della morfologia su dati sintetici (nessun AutoMIND richiesto).

`compute_summary_features` e sostituita da un'analisi finta con la stessa
interfaccia (pop_rates, summary_burst_stats, summary_bursts, summary_psd); il
QC morfologico e quello vero (`quality_core.analyze`). Il simulatore finto genera
spike di Poisson modulati da burst "a gradino" o "appuntiti con sottopicchi".
"""
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fc_names
import feature_contract as fc
import misura_mea as mm
import ppc_worker
import quality_core
import run_esplorazione as rx
import vicini_training

DT = 0.001
T = np.round(np.arange(0, 200100) * DT, 6)
TARGET = {"burst_interval_mean": 25.4, "burst_interval_cv": 0.2, "burst_width_mean": 1.55,
          "burst_offset_time_mean": 1.46, "burst_mean_fr_mean": 0.48,
          "burst_numsubpeaks_mean": 1.86}


def envelope(peaks, kind):
    env = np.full(len(T), 0.5)
    for p in peaks:
        if kind == "gradino":
            sel = (T >= p) & (T < p + 1.2)
            env[sel] += 40.0
        else:
            rel = T - p
            sel = (rel >= 0) & (rel < 2.0)
            env[sel] += 40.0 * np.exp(-rel[sel] / 0.25) + 15.0 * np.maximum(
                np.sin(2 * np.pi * 2.2 * rel[sel]), 0) * np.exp(-rel[sel] / 0.9)
    return env


def spikes_from(env, n_units, rng, key="exc_spikes"):
    out = {}
    for unit in range(n_units):
        counts = rng.poisson(env * DT)
        idx = np.flatnonzero(counts)
        out[unit] = T[idx] + rng.uniform(0, DT, len(idx))
    return {key: out}


class FakeAnalysis:
    def __init__(self):
        import pandas as pd
        self.pd = pd

    def compute_summary_features(self, spikes, options):
        return fake_compute(spikes, options)


def fake_compute(spikes, options):
    import pandas as pd
    trains = [np.asarray(v) for k, d in spikes.items() if k.endswith("_spikes")
              for v in d.values()]
    counts = np.histogram(np.concatenate(trains) if trains else [], bins=len(T),
                          range=(0, len(T) * DT))[0]
    rate = counts / max(1, len(trains)) / DT
    kernel = np.exp(-0.5 * (np.arange(-25, 26) * DT / 0.005) ** 2)
    smooth = np.convolve(rate, kernel / kernel.sum(), mode="same")
    thr = 5 * np.median(smooth) + 1.0
    above = smooth > thr
    edges = np.flatnonzero(np.diff(above.astype(int)))
    peaks, heights, widths, means, subs = [], [], [], [], []
    for start, end in zip(edges[::2], edges[1::2]):
        seg = smooth[start:end + 1]
        if len(seg) < 20:
            continue
        i = int(np.argmax(seg))
        peaks.append(T[start + i])
        heights.append(seg[i])
        widths.append((end - start) * DT)
        means.append(seg.mean() / seg[i])
        loc = (seg[1:-1] > seg[:-2]) & (seg[1:-1] > seg[2:]) & (seg[1:-1] > 0.4 * seg[i])
        subs.append(max(0, int(loc.sum()) - 1))
    peaks = np.asarray(peaks)
    result = {"pop_rates": {"t_ds": T, "avgpop_rate": smooth},
              "summary_burst_stats": {"burst_times": peaks, "burst_heights": np.asarray(heights)}}
    if len(peaks) >= 3:
        iv = np.diff(peaks)
        row = {"burst_interval_mean": iv.mean(), "burst_interval_cv": iv.std() / iv.mean(),
               "burst_width_mean": np.mean(widths), "burst_offset_time_mean": np.mean(widths) / 2,
               "burst_mean_fr_mean": np.mean(means), "burst_numsubpeaks_mean": np.mean(subs),
               "burst_onset_time_mean": 0.1, "burst_corr_mean": 0.7, "burst_corr_std": 0.1,
               "burst_width_std": np.std(widths), "burst_interval_std": iv.std(),
               "burst_numsubpeaks_std": np.std(subs), "burst_mean_fr_std": np.std(means)}
        result["summary_bursts"] = pd.DataFrame([row])
    else:
        result["summary_bursts"] = pd.DataFrame()
    seg = 2000
    n = (len(rate) - seg) // (seg // 4)
    spec = np.mean([np.abs(np.fft.rfft(rate[k * seg // 4:k * seg // 4 + seg] *
                                       np.hanning(seg))) ** 2 for k in range(n)], 0) + 1e-9
    freqs = np.fft.rfftfreq(seg, DT)
    result["summary_psd"] = pd.DataFrame([spec], index=["exc_rate"],
                                         columns=["psd_%s" % repr(float(f)) for f in freqs])
    return result


MODULES = {"compute": fake_compute, "quality": quality_core.analyze, "data_utils": None}


def build(root, n_ppc=4):
    rng = np.random.default_rng(5)
    run = Path(root) / "run"
    for sub in ("target", "staged", "ppc/candidates"):
        (run / sub).mkdir(parents=True)
    peaks = np.arange(20.0, 190.0, 25.0)
    ref = spikes_from(envelope(peaks, "appuntito"), 64, rng)
    ref["t_end"] = 200.1
    with (run / "target" / "spikes_seconds_200p1.pickle").open("wb") as handle:
        pickle.dump(ref, handle)
    with (run / "target" / "analysis_options.pickle").open("wb") as handle:
        pickle.dump({"params_analysis": {"do_pca": False, "do_psd": True}}, handle)
    (run / "target" / "target.json").write_text(json.dumps({"target": TARGET}))
    computed = fake_compute(ref, None)
    summary, _, profiles, _, _ = quality_core.analyze(computed["pop_rates"],
                                                      computed["summary_burst_stats"], "ref")
    (run / "target" / "quality_summary.json").write_text(json_dump({"summary": summary}))
    np.savez_compressed(run / "target" / "quality_profiles.npz", **profiles)
    np.savez_compressed(run / "target" / "reference_trace.npz", t=T,
                        rate=computed["pop_rates"]["avgpop_rate"],
                        burst_times=computed["summary_burst_stats"]["burst_times"],
                        burst_heights=computed["summary_burst_stats"]["burst_heights"])
    plan = []
    for k in range(n_ppc):
        arm = "controllo_ufficiale" if k % 2 else "nsf6_ricostruito"
        task = "%s_c%03d_s0" % (arm, k + 1)
        plan.append({"task": task, "arm": arm, "circuit": k + 1, "replicate": 0, "seed": 1})
        folder = run / "ppc" / "candidates" / task
        folder.mkdir()
        sp = spikes_from(envelope(peaks + k, "gradino"), 120, rng)
        sp.update(spikes_from(envelope(peaks + k, "gradino"), 30, rng, "inh_spikes"))
        with (folder / "simulation_raw.pickle").open("wb") as handle:
            pickle.dump(({}, sp, None), handle)
        (folder / "status.json").write_text(json.dumps({"state": "analyzed"}))
    (run / "ppc" / "ppc_plan.json").write_text(json.dumps({"items": plan}))
    n = 60
    feats = np.tile([TARGET[name] for name in fc.FEATURES_6], (n, 1)) * rng.uniform(
        0.5, 2.0, (n, 6))
    feats[:, 4] = np.clip(feats[:, 4], 0.05, 0.95)
    feats[: n // 2, 5] = 0.0
    for i, name in enumerate(("train", "validation", "test")):
        sel = np.arange(n)[i::3]
        np.savez_compressed(run / "staged" / (name + ".npz"), theta=rng.uniform(0, 1, (len(sel), 28)),
                            features=feats[sel], row_id=sel + 1,
                            batch_seed=np.full(len(sel), 7.0), random_seed=sel + 100.0)
    return run


def json_dump(payload):
    import json_safe
    return json_safe.dumps(payload)


def fake_simulate(chosen, sims_dir, run):
    """Simulatore finto: i vicini con sottopicchi nel CSV producono burst appuntiti."""
    rng = np.random.default_rng(9)
    peaks = np.arange(20.0, 190.0, 25.0)
    for item in chosen:
        folder = Path(sims_dir) / item["task"]
        folder.mkdir(parents=True, exist_ok=True)
        ppc_worker.write_json(folder / "status.json", {"state": "prepared"})
        kind = "appuntito" if item["rank"] % 2 else "gradino"
        sp = spikes_from(envelope(peaks, kind), 100, rng)
        result = ({"params_settings": {"sim_time": 200.1},
                   "params_analysis": {"early_stopped": False}}, sp, None)
        with (folder / "simulation_raw.pickle").open("wb") as handle:
            pickle.dump(result, handle)
        ppc_worker.analyze_simulation(folder, result, Path(run) / "target", item["group"],
                                      item["rank"], 0, int(item["random_seed"]), 2026093003,
                                      1.0, FakeAnalysis())
    return [{"task": item["task"], "state": "finished"} for item in chosen]


class TestMeasurementFunctions(unittest.TestCase):
    def test_observe_variants_follow_the_reference_convention(self):
        rng = np.random.default_rng(0)
        spikes = {"exc_spikes": {i: np.array([1.0 + i, 2.0]) for i in range(200)},
                  "inh_spikes": {i: np.array([3.0]) for i in range(50)}}
        full, info = mm.observe(spikes, "completa", rng)
        self.assertEqual(set(full), {"exc_spikes", "inh_spikes", "t_end"})
        obs, info = mm.observe(spikes, "neuroni64", rng)
        self.assertEqual(set(obs), {"exc_spikes", "t_end"})
        self.assertEqual(len(obs["exc_spikes"]), 64)
        # rate per neurone 0.78/195 Hz; il rate richiesto chiederebbe k=10, ma con 250
        # neuroni il massimo e 250 // 64 = 3 neuroni distinti per canale.
        obs, info = mm.observe(spikes, "canali64", rng, ref_rate_per_channel=3 * 2.5 / 195.0)
        self.assertEqual(len(obs["exc_spikes"]), 64)
        self.assertEqual(info["k"], 3)

    def test_calibration_is_bounded(self):
        self.assertEqual(mm.calibrate_k(0.0, 5.0, 1000), 1)
        self.assertEqual(mm.calibrate_k(1.0, 5.0, 1000), 5)
        self.assertEqual(mm.calibrate_k(0.001, 5.0, 640), 10)

    def test_toward_reference(self):
        self.assertEqual(mm.toward_reference(0.9, 0.5, 0.5), 1.0)
        self.assertEqual(mm.toward_reference(0.9, 0.9, 0.5), 0.0)
        self.assertLess(mm.toward_reference(0.9, 1.3, 0.5), 0)
        self.assertIsNone(mm.toward_reference(None, 0.5, 0.5))

    def test_neighbour_selection_requires_subpeaks_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = build(tmp, n_ppc=1)
            staged = vicini_training.load_staged(run)
            a, summary = vicini_training.select(staged, TARGET, 5, 3)
            b, _ = vicini_training.select(staged, TARGET, 5, 3)
            self.assertEqual([x["row_id"] for x in a], [x["row_id"] for x in b])
            self.assertEqual(len(a), 8)
            self.assertTrue(all(x["features_csv"]["burst_numsubpeaks_mean"] > 0 for x in a))
            self.assertEqual(len({x["row_id"] for x in a}), 8)
            self.assertAlmostEqual(summary["fraction_with_subpeaks"], 0.5)


class TestExplorationJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = build(cls.tmp.name)
        args = types.SimpleNamespace(run=cls.run_dir, prior=None, prior_sha256=None, params=None,
                                     workers=1, per_sim_walltime=60, repeats=2, n_all=3,
                                     n_morph=2, out_name="esplorazione_morfologia_v1",
                                     skip_sims=False)
        cls.code = rx.execute(args, modules=MODULES, simulate=fake_simulate)
        cls.out = cls.run_dir / "esplorazione_morfologia_v1"
        cls.payload = json.loads((cls.out / "esplorazione.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_job_completes(self):
        self.assertEqual(self.code, 0)
        status = json.loads((self.out / "esplorazione_status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "finished")

    def test_part1_measures_every_variant_for_every_ppc_simulation(self):
        rows = [line for line in (self.out / "misure_per_variante.csv").read_text(
            encoding="utf-8").splitlines()[1:]]
        self.assertEqual(len(rows), 4 * (1 + 2 + 2) + 5 * (1 + 2 + 2))
        table = self.payload["measurement_ppc"]["table"]
        metrics = {entry["metric"] for entry in table}
        self.assertIn("burst_mean_fr_mean", metrics)
        self.assertIn("shape.rise_10_90_s", metrics)
        self.assertIsInstance(self.payload["measurement_verdict"], str)

    def test_part2_reproducibility_and_similarity(self):
        repro = self.payload["reproducibility"]
        self.assertEqual(len(repro), 5)
        self.assertTrue(all(r["state"] in ("analyzed", "insufficient_bursts") for r in repro))
        similarity = self.payload["similarity"]
        self.assertEqual(similarity["simulated"], 5)
        self.assertIn("reproduced_within_5pct", similarity)

    def test_report_figures_and_archive(self):
        report = (self.out / "ESPLORAZIONE_MORFOLOGIA.md").read_text(encoding="utf-8")
        for needle in ("Parte 1", "Parte 2", "Come leggere il risultato"):
            self.assertIn(needle, report)
        try:
            import matplotlib  # noqa: F401
            for name in ("misura_ppc.png", "misura_vicini.png", "riproducibilita.png"):
                self.assertTrue((self.out / "figure" / name).is_file(), name)
            self.assertEqual(len(list((self.out / "figure" / "vicini").glob("*.png"))), 5)
        except ImportError:
            pass
        import tarfile
        with tarfile.open(self.out / "esplorazione_da_condividere.tar.gz") as tar:
            names = tar.getnames()
        self.assertTrue(any(n.endswith("ESPLORAZIONE_MORFOLOGIA.md") for n in names))
        self.assertFalse(any(n.endswith(".pickle") for n in names))

    def test_original_run_untouched(self):
        self.assertEqual(sorted(p.name for p in self.run_dir.iterdir()),
                         ["esplorazione_morfologia_v1", "ppc", "staged", "target"])


class TestPart2FailureKeepsPart1(unittest.TestCase):
    def test_a_part2_crash_is_reported_and_part1_is_kept(self):
        def broken_simulate(chosen, sims_dir, run):
            raise ModuleNotFoundError("No module named 'run_state'")

        with tempfile.TemporaryDirectory() as tmp:
            run = build(tmp, n_ppc=2)
            args = types.SimpleNamespace(run=run, prior=None, prior_sha256=None, params=None,
                                         workers=1, per_sim_walltime=60, repeats=1, n_all=2,
                                         n_morph=1, out_name="e", skip_sims=False)
            code = rx.execute(args, modules=MODULES, simulate=broken_simulate)
            out = run / "e"
            self.assertEqual(code, rx.EXIT_PARTIAL)
            part1 = json.loads((out / "parte1_misura.json").read_text(encoding="utf-8"))
            self.assertEqual(part1["measurement_ppc"]["tasks"], 2)
            report = (out / "ESPLORAZIONE_MORFOLOGIA.md").read_text(encoding="utf-8")
            self.assertIn("parte 2 interrotta", report)
            self.assertIn("run_state", report)
            self.assertTrue((out / "esplorazione_da_condividere.tar.gz").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
