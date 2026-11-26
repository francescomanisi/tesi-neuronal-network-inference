"""Regressione di v4.3 contro la prova locale dichiarata (prova_pavimento.py) e di v4.2 contro i suoi numeri.

Numeri attesi in fixture_regressione_v43.json (copiati dai risultati della prova, non ricalcolati):
rete giocattolo a blocchi semi 100-104: 13/11/10/14/10 eventi; NULL_tonic e NULL_single_channel: 0;
Sara: 19 eventi con gli stessi tempi di v4.2; iPSC: 54 (v4.2: 53, in piu 174.55 s); UTSA Base intera:
51 (v4.2: 48), con i tempi di picco di entrambe le liste.
"""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

import detector_v2
import detector_v42
import detector_v43

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "fixture_regressione_v43.json").read_text(encoding="utf-8"))


def toy_blocks(seed, T=200.1, n=200):
    """Copia del generatore `toy_blocks` di outputs/analisi_eventi_asincroni/prova_pavimento.py."""
    rng = np.random.default_rng(seed)
    trains = [[] for _ in range(n)]
    t, bursts, blocks = 2.0, [], []
    while t < T - 3:
        t += rng.uniform(6, 10)
        dur = rng.uniform(2, 22)
        if t >= T - 3:
            break
        a, b = t, min(t + dur, T - 1)
        blocks.append((a, b))
        for i in range(n):
            trains[i] += list(rng.uniform(a, b, rng.poisson(1.75 * (b - a))))
        if b < T - 1:
            for i in range(n):
                trains[i] += list(b + rng.uniform(0, .05, rng.poisson(3)))
            bursts.append(b)
        t = b
    trains = [np.sort(np.array([x for x in tr if 0 <= x < T])) for tr in trains]
    return trains, bursts, blocks


def trains_null(seed, single, n_extra=100, T=120.):
    """Copia di `trains_null` di outputs/report_poisson_anscombe/script/figure.py (T = 120 s)."""
    rng = np.random.default_rng(int(seed))
    trains = []
    for ch in range(60):
        hz = .1 if single else 3.
        tr = np.sort(rng.uniform(0., T, rng.poisson(hz * T)))
        if single and ch == 0:
            pt = np.arange(5., T - 5., 5.)
            tr = np.sort(np.r_[tr, np.concatenate([rng.uniform(t, t + .5, n_extra) for t in pt])])
        trains.append(tr)
    return trains


def peaks(result):
    return sorted(e["peak_s"] for e in result["events"])


def real_counts(tid, duration=200.1):
    """Stessa preparazione della prova: canali ordinati per nome e tagliati a [0, durata)."""
    with np.load(HERE / ("reale_%s_spikes_window.npz" % tid), allow_pickle=False) as z:
        trains = [np.asarray(z[k], float) for k in sorted(z.files)]
    trains = [t[(t >= 0) & (t < duration)] for t in trains]
    return detector_v2.bin_counts(trains, duration, .1)


class ToyAndNullTest(unittest.TestCase):
    def test_toy_block_network_seeds_100_104(self):
        for seed, expected in sorted(EXPECTED["toy_blocks"].items()):
            trains, bursts, _ = toy_blocks(int(seed))
            self.assertEqual(len(bursts), expected["true_bursts"], seed)
            result = detector_v43.detect(trains, 200.1)
            p = np.array(peaks(result))
            self.assertEqual(len(p), expected["v43"], seed)
            found = sum(any(abs(p - x) < .5) for x in bursts)
            self.assertEqual(found, expected["v43_true_found"], seed)
        trains, _, _ = toy_blocks(100)
        self.assertEqual(len(detector_v42.detect(trains, 200.1)["events"]), EXPECTED["toy_blocks"]["100"]["v42"])

    def test_null_controls_give_no_events(self):
        for name, seed, single in (("NULL_tonic", 20261015, False), ("NULL_single_channel", 20261016, True)):
            counts = detector_v2.bin_counts(trains_null(seed, single), 120., .1)
            self.assertEqual(len(detector_v43.detect_counts(counts, 120.)["events"]), EXPECTED["null"][name]["v43"], name)
            self.assertEqual(len(detector_v42.detect_counts(counts, 120.)["events"]), EXPECTED["null"][name]["v42"], name)


class RealDataTest(unittest.TestCase):
    def test_sara_same_19_events(self):
        counts = real_counts("sara_glut")
        p43, p42 = peaks(detector_v43.detect_counts(counts, 200.1)), peaks(detector_v42.detect_counts(counts, 200.1))
        self.assertEqual(len(p43), EXPECTED["real"]["sara_glut"]["v43"])
        self.assertEqual(len(p42), EXPECTED["real"]["sara_glut"]["v42"])
        self.assertEqual(p43, p42)

    def test_ipsc_one_extra_event(self):
        counts = real_counts("ipsc_div20")
        p43, p42 = peaks(detector_v43.detect_counts(counts, 200.1)), peaks(detector_v42.detect_counts(counts, 200.1))
        self.assertEqual(len(p43), EXPECTED["real"]["ipsc_div20"]["v43"])
        self.assertEqual(len(p42), EXPECTED["real"]["ipsc_div20"]["v42"])
        extra = [x for x in p43 if np.min(np.abs(np.array(p42) - x)) > .05]
        lost = [x for x in p42 if np.min(np.abs(np.array(p43) - x)) > .05]
        self.assertEqual(extra, EXPECTED["real"]["ipsc_div20"]["added"])
        self.assertEqual(lost, EXPECTED["real"]["ipsc_div20"]["lost"])

    def test_worker_channel_order_equals_sorted_order(self):
        """Il worker legge i canali nell'ordine di z.files: deve coincidere con l'ordine della prova."""
        for tid in ("sara_glut", "ipsc_div20"):
            with np.load(HERE / ("reale_%s_spikes_window.npz" % tid), allow_pickle=False) as z:
                self.assertEqual(list(z.files), sorted(z.files))
                self.assertTrue(all(float(np.max(z[k], initial=0)) < 200.1 for k in z.files))


class UtsaBaseTest(unittest.TestCase):
    def test_full_base_recording_51_vs_48(self):
        info = EXPECTED["utsa_base"]
        with np.load(HERE / info["fixture_file"], allow_pickle=False) as z:
            counts = np.asarray(z["counts_uint8"])
        self.assertEqual(hashlib.sha256(counts.tobytes()).hexdigest(), info["counts_sha256"])
        counts = counts.astype(np.int32)
        duration = counts.shape[1] * .1
        p43 = peaks(detector_v43.detect_counts(counts, duration))
        p42 = peaks(detector_v42.detect_counts(counts, duration))
        self.assertEqual(len(p43), 51)
        self.assertEqual(len(p42), 48)
        np.testing.assert_allclose(p43, sorted(info["v43_peaks_s"]), rtol=0, atol=1e-9)
        np.testing.assert_allclose(p42, sorted(info["v42_peaks_s"]), rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
