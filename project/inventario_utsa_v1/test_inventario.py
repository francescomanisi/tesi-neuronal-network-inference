"""Test di inventario_utsa: lettura SpiQ, segmenti, distanze e pipeline completa.

La pipeline completa usa un backend FINTO al posto di AutoMIND (rate da istogramma
a 1 ms e burst da massimi locali): il resto (lettura, segmenti, forma con
`shape_features`, distanze dalle simulazioni, figure, rapporto, archivio) e'
il codice reale del pacchetto.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import inventario_utsa as inv

PACKAGE = Path(__file__).resolve().parent
REAL_NAMES = [
    "3DMEA-Cr1395-CrtCrt-10uMBic-04182025-1715.dat",
    "3DMEA-Cr1395-CrtCrt-120DIV-10uMAMPA+100uMAPV-04182025-1500.dat",
    "3DMEA-Cr1395-CrtCrt-120DIV-30uMNMDA+15uMCNQX+10uMGlycine-04182025-1610_2.dat",
    "3DMEA-Cr1395-CrtCrt-120DIV-60uMGABA-04182025-1345.dat",
    "3DMEA-Cr1395-CrtCrt-120DIV-75uMGlutamate-04182025-1235.dat",
    "3DMEA-Cr1395-CrtCrt-120DIV-Base-04182025-1125.dat",
    "3DMEA-Cr1395-CrtCrt-50uMCGP36216-04182025-1820.dat",
    "3DMEA-Cr1395-CrtCrt-60uMBaclofen-04182025-1905.dat",
]

META = """#
# Script:     get_info.sh (MCS) v 0.2
# -------------------------------
[info]
type = "MCS"
Data_Date =  "18 April 2025"
Data_MeaName =  "60-3DMEA200/12/50"
Data_Recording_0_Duration =  {duration_us}
Nchans = {nchans}
Nsamples = {nsamples}

[chans]
Unit = "V"
Tick = 40
ConversionFactor = 8670

[channels_names]
ID_0 = "47"
"""


def make_recording(root, name, duration=450.0, nchans=8, ibi=20.0, seed=0):
    """Cartella .dat sintetica nel formato SpiQ con burst a decadimento lento."""
    rng = np.random.default_rng(seed)
    folder = Path(root) / "Organoid1" / name
    (folder / "SPK").mkdir(parents=True)
    fs = 25000.0
    (folder / "meta.toml").write_text(META.format(
        duration_us=int(duration * 1e6), nchans=nchans, nsamples=int(duration * fs)),
        encoding="utf-8")
    starts = np.arange(7.0, duration - 5.0, ibi) + rng.uniform(-2, 2, size=len(
        np.arange(7.0, duration - 5.0, ibi)))
    for ch in range(1, nchans + 1):
        times = [rng.uniform(0, duration, size=int(0.5 * duration))]
        for start in starts:
            n = rng.poisson(60)
            times.append(start + rng.exponential(0.6, size=n))
        times = np.sort(np.concatenate(times))
        times = times[(times >= 0) & (times < duration)]
        np.savetxt(folder / "SPK" / ("spk_%d.txt" % ch),
                   np.column_stack([times, -np.ones_like(times)]), fmt="%.5f")
    return folder


class FakeBackend:
    """Imita AutoMIND: rate a 1 ms (finestra 5 ms) e massimi locali come burst."""
    ratio = 0.8

    def features(self, trains, fs, t_end):
        t = np.arange(0, int(round(t_end * 1000))) * 0.001
        counts = np.zeros(len(t))
        for times in trains:
            idx = np.clip((np.asarray(times) * 1000).astype(int), 0, len(t) - 1)
            np.add.at(counts, idx, 1.0)
        kernel = np.ones(50) / 50.0
        rate = np.convolve(counts, kernel, mode="same") * 1000.0 / max(1, len(trains))
        peaks = self._peaks(t, rate, self.ratio)
        heights = rate[(peaks * 1000).astype(int)] if len(peaks) else np.zeros(0)
        if len(peaks) >= 3:
            ibi = np.diff(peaks)
            row = {"burst_interval_mean": float(ibi.mean()),
                   "burst_interval_cv": float(ibi.std() / ibi.mean()),
                   "burst_width_mean": 1.0, "burst_offset_time_mean": 0.8,
                   "burst_mean_fr_mean": 0.6, "burst_numsubpeaks_mean": 0.0}
        else:
            row = {}
        return row, t, rate, peaks, heights

    @staticmethod
    def _peaks(t, rate, ratio):
        threshold = ratio * rate.max()
        out, last = [], -1e9
        candidates = np.where((rate[1:-1] >= rate[:-2]) & (rate[1:-1] > rate[2:])
                              & (rate[1:-1] > threshold))[0] + 1
        for i in candidates:
            if t[i] - last >= 3.0:
                out.append(t[i])
                last = t[i]
        return np.asarray(out, float)

    def burst_count(self, rate, ratio):
        t = np.arange(len(rate)) * 0.001
        return self._peaks(t, rate, ratio)

    def standardize(self, row):
        return [0.0, 0.0, 0.0, 0.0] if row else [None] * 4


class TestReading(unittest.TestCase):
    def test_names_of_the_eight_real_recordings(self):
        parsed = {inv.parse_name(Path("Organoid1") / n)["time_hhmm"]:
                  inv.parse_name(Path("Organoid1") / n) for n in REAL_NAMES}
        self.assertEqual(parsed["1125"]["condition"], "Base")
        self.assertTrue(parsed["1125"]["is_baseline"])
        self.assertEqual(parsed["1715"]["condition"], "10uMBic")
        self.assertEqual(parsed["1500"]["condition"], "10uMAMPA+100uMAPV")
        self.assertEqual(parsed["1610_2"]["condition"], "30uMNMDA+15uMCNQX+10uMGlycine")
        self.assertEqual(parsed["1610_2"]["minutes_of_day"], 16 * 60 + 10)
        self.assertEqual(parsed["1500"]["div"], "120DIV")
        self.assertIsNone(parsed["1820"]["div"])
        self.assertEqual(parsed["1905"]["organoid"], "Organoid1")

    def test_meta_spikes_and_segments(self):
        with tempfile.TemporaryDirectory() as name:
            folder = make_recording(name, "3DMEA-X-Y-Base-04182025-1125.dat")
            meta = inv.read_meta(folder)
            self.assertEqual(meta["fs"], 25000.0)
            self.assertAlmostEqual(meta["duration_s"], 450.0)
            self.assertTrue(meta["duration_consistent"])
            trains, check = inv.read_spikes(folder, meta)
            self.assertEqual(check["files"], 8)
            self.assertEqual(len(trains), 8)
            starts = inv.segment_starts(meta["duration_s"])
            self.assertEqual(starts, [0.0, 200.1])
            total = sum(len(t) for t in trains)
            in_segments = sum(len(t) for s in starts for t in inv.segment(trains, s, 200.1))
            tail = sum(int(np.sum(np.asarray(t) >= 400.2)) for t in trains)
            self.assertEqual(in_segments + tail, total)
            samples = inv.to_samples(trains, meta["fs"])
            self.assertTrue(all(s.dtype == np.int64 for s in samples))
            self.assertTrue(all((s < 450.0 * 25000).all() for s in samples))

    def test_bad_spike_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = make_recording(name, "3DMEA-X-Y-Base-04182025-1125.dat")
            meta = inv.read_meta(folder)
            (folder / "SPK" / "spk_3.txt").write_text("1.0\n2.0\n", encoding="utf-8")
            with self.assertRaises(inv.InventoryError):
                inv.read_spikes(folder, meta)
            (folder / "SPK" / "spk_3.txt").write_text("1.0 -1.0\n999.0 -1.0\n",
                                                       encoding="utf-8")
            with self.assertRaises(inv.InventoryError):
                inv.read_spikes(folder, meta)


class TestSimulationTable(unittest.TestCase):
    def test_table_reproduces_the_demo2_minimum(self):
        rows, matrix = inv.load_simulations()
        self.assertEqual(len(rows), matrix.shape[0])
        self.assertEqual(matrix.shape[1], len(inv.SHAPE_KEYS))
        self.assertTrue(np.isfinite(matrix).all())
        demo2 = json.loads((PACKAGE / "riferimento_demo2_forma.json").read_text())["features"]
        distances = inv.shape_distances(demo2, matrix)
        self.assertAlmostEqual(float(distances.min()), inv.PROTOCOL["demo2_S_min_vs_sim"],
                               places=3)
        missing = dict(demo2)
        missing["decay_90_10_s"] = None
        self.assertIsNone(inv.shape_distances(missing, matrix))


class TestEndToEnd(unittest.TestCase):
    def test_full_run_with_fake_backend(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "dati"
            make_recording(root, "3DMEA-Cr1-CrtCrt-120DIV-Base-04182025-1125.dat", seed=1)
            make_recording(root, "3DMEA-Cr1-CrtCrt-10uMBic-04182025-1715.dat", ibi=15.0,
                           seed=2)
            args = argparse.Namespace(data_root=root, modelli=None, run=Path(name) / "run")
            code = inv.run(args, backend=FakeBackend())
            self.assertEqual(code, 0)
            run = Path(name) / "run"
            with open(run / "registrazioni.csv", encoding="utf-8") as handle:
                recordings = list(csv.DictReader(handle))
            with open(run / "segmenti.csv", encoding="utf-8") as handle:
                segments = list(csv.DictReader(handle))
            self.assertEqual(len(recordings), 2)
            self.assertEqual(len(segments), 4)
            self.assertTrue(all(r["qc_state"] == "qc_comparable" for r in segments))
            self.assertTrue(all(float(r["S_min_vs_sim"]) > 0 for r in segments))
            self.assertTrue((run / "profili_normalizzati.npz").is_file())
            self.assertTrue((run / "figure" / "riepilogo_condizioni.png").is_file())
            self.assertEqual(len(list((run / "figure").glob("reg_*.png"))), 2)
            self.assertEqual(len(list((run / "npz").glob("*.npz"))), 2)
            report = (run / "REPORT_UTSA.md").read_text(encoding="utf-8")
            self.assertIn("10uMBic", report)
            with tarfile.open(run / inv.ARCHIVE_NAME) as tar:
                names = tar.getnames()
            self.assertTrue(any(n.endswith("REPORT_UTSA.md") for n in names))
            self.assertFalse(any("/npz/" in n for n in names))
            status = json.loads((run / "run_status.json").read_text())
            self.assertEqual(status["recordings_analyzed"], 2)

    def test_a_broken_recording_is_excluded_with_reason(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "dati"
            make_recording(root, "3DMEA-Cr1-CrtCrt-120DIV-Base-04182025-1125.dat", seed=1)
            broken = make_recording(root, "3DMEA-Cr1-CrtCrt-60uMGABA-04182025-1345.dat",
                                    seed=3)
            (broken / "meta.toml").unlink()
            args = argparse.Namespace(data_root=root, modelli=None, run=Path(name) / "run")
            self.assertEqual(inv.run(args, backend=FakeBackend()), 3)
            failures = json.loads((Path(name) / "run" / "esclusioni.json").read_text())
            self.assertEqual(len(failures["failures"]), 1)
            self.assertIn("meta.toml", failures["failures"][0]["reason"])


class TestMissingFeatures(unittest.TestCase):
    def test_feature_vector_handles_empty_and_none(self):
        # Job 144707: feature mancanti (None) arrivavano al log10 del posterior.
        self.assertIsNone(inv.feature_vector({}))
        self.assertIsNone(inv.feature_vector(None))
        row = {name: 1.0 for name in inv.FEATURES_4}
        self.assertEqual(inv.feature_vector(row), [1.0] * 4)
        row[inv.FEATURES_4[1]] = None
        self.assertIsNone(inv.feature_vector(row))
        row[inv.FEATURES_4[1]] = float("nan")
        self.assertIsNone(inv.feature_vector(row))

    def test_segment_without_bursts_does_not_drop_the_recording(self):
        class StrictBackend(FakeBackend):
            def standardize(self, row):
                if inv.feature_vector(row) is None:
                    raise TypeError("log10 su None")
                return [0.0] * 4

        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "dati"
            make_recording(root, "3DMEA-Cr1-CrtCrt-120DIV-Base-04182025-1125.dat",
                           ibi=150.0, seed=4)
            args = argparse.Namespace(data_root=root, modelli=None, run=Path(name) / "run")
            self.assertEqual(inv.run(args, backend=StrictBackend()), 0)
            with open(Path(name) / "run" / "segmenti.csv", encoding="utf-8") as handle:
                segments = list(csv.DictReader(handle))
            self.assertEqual(len(segments), 2)
            self.assertTrue(any(r["features_state"] != "ok" for r in segments))


class TestAutomindImportOrder(unittest.TestCase):
    def test_backend_imports_sim_before_utils(self):
        # Job 144706: importare analysis_utils per primo causa un import circolare.
        source = (PACKAGE / "inventario_utsa.py").read_text(encoding="utf-8")
        body = source[source.index("class AutomindBackend"):]
        self.assertLess(body.index("import brian2"),
                        body.index("from automind.utils import"))
        self.assertLess(body.index("from automind.sim import b2_interface, runners"),
                        body.index("from automind.utils import"))


class TestPackage(unittest.TestCase):
    def test_manifest_and_line_endings(self):
        listed = {}
        for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split("  ", 1)
                listed[name] = digest
        on_disk = sorted(p.name for p in PACKAGE.iterdir()
                         if p.is_file() and p.name != "SHA256SUMS")
        self.assertEqual(sorted(listed), on_disk)
        for name, digest in listed.items():
            data = (PACKAGE / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)
            self.assertNotIn(b"\r\n", data, name)

    def test_shell_syntax_when_bash_is_available(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash non disponibile")
        for name in ("avvia_inventario.sh", "lancio_inventario.slurm"):
            result = subprocess.run([bash, "-n", str(PACKAGE / name)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
