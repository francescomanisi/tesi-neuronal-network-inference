"""Test locali (senza brian2): misure su conteggi sintetici, analisi di spike sintetici, regole di esito."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import features
import run


def synthetic_spikes(seed=0, duration=200.1, n_units=240, burst_every=10.0, recruited=1.0, rate=0.5):
    rng = np.random.default_rng(seed)
    units = {}
    times = np.arange(5.0, duration - 3, burst_every)
    for u in range(n_units):
        tr = list(rng.uniform(0, duration, rng.poisson(rate * duration)))
        if rng.random() < recruited:
            for t in times:
                tr += list(t + rng.uniform(0, 0.15, 8))
        units[u] = np.sort(np.array(tr))
    return {'exc_spikes': {u: v for u, v in units.items() if u < 200},
            'inh_spikes': {u: v for u, v in units.items() if u >= 200}, 't_end': duration}


class Features(unittest.TestCase):
    def test_counts(self):
        counts = np.zeros((10, 200), int)
        counts[:, 120] = 3          # picco: 10 canali, 30 spike
        counts[:2, 60:110] = 1      # fondo: 2 spike per bin
        ev = [dict(peak_s=12.05, start_s=11.9, end_s=12.3)]
        s, rows = features.summarize(counts, ev, active=10)
        self.assertAlmostEqual(s['reclutamento'], 1.0)
        self.assertAlmostEqual(s['contrasto'], np.log10(31 / 3))
        self.assertAlmostEqual(rows[0]['fondo_spike_per_bin'], 2.0)

    def test_no_events(self):
        self.assertIsNone(features.summarize(np.zeros((5, 50), int), [], 5))

    def test_analysis_separates_recruitment(self):
        full = run.analyze_spikes(synthetic_spikes(recruited=1.0), 1)
        part = run.analyze_spikes(synthetic_spikes(recruited=0.25), 1)
        self.assertGreaterEqual(full['eventi_v42'], 10)
        self.assertGreaterEqual(part['eventi_v42'], 10)
        self.assertGreater(full['riassunto']['reclutamento'], part['riassunto']['reclutamento'])
        self.assertGreater(full['riassunto']['contrasto'], part['riassunto']['contrasto'])


class Rules(unittest.TestCase):
    def protocol(self):
        return json.loads((Path(__file__).parent / 'PROTOCOL.json').read_text(encoding='utf-8'))

    def records(self, values):
        return [dict(task=f'T{i}', gruppo='training', state='analizzata', eventi_v42=5,
                     riassunto={f: v for f in features.FEATURES}) for i, v in enumerate(values)]

    def real(self, v):
        return {f'R{i}': dict(eventi_v42=50, riassunto={f: v for f in features.FEATURES}) for i in range(7)}

    def test_inside(self):
        ev = run.evaluate(self.records(np.linspace(0, 1, 200)), self.real(0.5), self.protocol())
        self.assertEqual(ev['feature']['contrasto']['stato'], 'compatibile')

    def test_outside(self):
        ev = run.evaluate(self.records(np.linspace(0, 1, 200)), self.real(3.0), self.protocol())
        self.assertEqual(ev['feature']['contrasto']['stato'], 'fuori_supporto')

    def test_collect(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for rel in ('fattibilita_riaddestramento/x/B_simulazioni/riga_1/simulation_raw.pickle',
                        'round_mirato/a/simulation_raw.pickle', 'altro/b/c/simulation_raw.pickle'):
                (base / rel).parent.mkdir(parents=True)
                (base / rel).write_bytes(b'')
            tr, other, census = run.collect(base)
            self.assertEqual(len(tr), 1)
            self.assertEqual(sorted(census), ['altro', 'round_mirato'])
            self.assertEqual(len(other), 2)


if __name__ == '__main__':
    unittest.main()
