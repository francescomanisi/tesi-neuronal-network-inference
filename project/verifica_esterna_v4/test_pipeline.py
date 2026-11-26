"""Pipeline completa su dati finti: inventario, esclusioni, v4, finestre cieche, archivio.
Rendering sostituito da mock: la resa reale si verifica solo sull'HPC (test_plots)."""
import csv
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import inventario
import plots
import run


def write_rec(folder, rng, duration=300., nch=10, offset=0.):
    folder = Path(folder)
    (folder / 'SPK').mkdir(parents=True)
    fs = 25000
    (folder / 'meta.toml').write_text('[info]\nNsamples=%d\nNchans=%d\n[chans]\nTick=40\n' % (int(duration * fs), nch))
    for ch in range(nch):
        t = np.sort(np.r_[rng.uniform(0, duration, 150), np.arange(10.01 + offset, duration, 7.)])
        (folder / 'SPK' / ('spk_%d.txt' % ch)).write_text(''.join('%.5f 1\n' % x for x in t))
    return folder


class PipelineTests(unittest.TestCase):
    def fixture(self, td):
        td = Path(td)
        rng = np.random.default_rng(0)
        base = td / 'base'
        dev_job = base / 'validazione_burst_utsa' / 'job144846'
        devs = []
        for i in range(8):
            d = write_rec(base / 'dati_.dat_nuovi' / 'Organoid1' / ('Dev%d.dat' % i), rng)
            fp = inventario.fingerprint(d)
            p = dev_job / 'recordings' / ('r%d' % i)
            p.mkdir(parents=True)
            run.js(p / 'input.json', {'folder': str(d), 'source_hashes': dict({'SPK/' + k: v for k, v in fp['spk'].items()},
                                                                               **{'meta.toml': fp['meta']})})
            devs.append(d)
        for i in range(3):
            write_rec(base / 'cartella_sara_latest' / ('G%d' % i) / ('New%d.dat' % i), rng, offset=i)
        write_rec(base / 'cartella_sara_estratta' / 'short.dat', rng, duration=60.)
        z = base / 'sara_march2025.zip'
        src = write_rec(td / 'tmpzip' / 'Z1.dat', rng, offset=2.5)
        with zipfile.ZipFile(z, 'w') as w:
            for f in sorted(src.rglob('*')):
                if f.is_file():
                    w.write(f, 'march/' + str(f.relative_to(src.parent)).replace('\\', '/'))
            w.write(devs[0] / 'meta.toml', 'march/Dev0copy.dat/meta.toml')
            for f in sorted((devs[0] / 'SPK').glob('*.txt')):
                w.write(f, 'march/Dev0copy.dat/SPK/' + f.name)
        out = base / 'verifica_esterna_v4' / 'run1'
        out.mkdir(parents=True)
        return base, dev_job, out

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            base, dev_job, out = self.fixture(td)
            with patch.object(plots, 'blind_panel') as panel:
                rc = run.analyze([base], dev_job, out)
            self.assertEqual(rc, 0)
            with (out / 'inventario_registrazioni.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            status = {Path(r['path']).name: (r['status'], r['reason']) for r in rows}
            for i in range(8):
                self.assertTrue(status['Dev%d.dat' % i][1].startswith('sviluppo v4'))
            self.assertTrue(status['Dev0copy.dat'][1].startswith('sviluppo v4'))
            self.assertIn('durata', status['short.dat'][1])
            for name in ['New0.dat', 'New1.dat', 'New2.dat', 'Z1.dat']:
                self.assertEqual(status[name][0], 'idoneo')
            mapping = json.loads((out / 'SIGILLATO_aprire_dopo_annotazione' / 'verification_mapping.json').read_text())
            self.assertEqual(len(mapping), 8)
            self.assertEqual(panel.call_count, 8)
            for c in panel.call_args_list:
                self.assertTrue(c.args[-1].startswith('X'))
                self.assertNotIn('New', c.args[-1])
            by_rec = {}
            for m in mapping:
                self.assertTrue(20 <= m['start_s'] and m['end_s'] <= 300 - 20)
                by_rec.setdefault(m['rid'], []).append(m['start_s'])
            for starts in by_rec.values():
                self.assertGreaterEqual(abs(starts[0] - starts[1]), 40)
            res = json.loads((out / 'SIGILLATO_aprire_dopo_annotazione' / 'risultati_v4.json').read_text())
            self.assertEqual(len(res), 4)
            run.archive(out)
            with tarfile.open(out / run.ARCHIVE) as t:
                names = t.getnames()
            self.assertIn('REPORT.md', names)
            self.assertFalse(any(n.startswith('estratti') for n in names))
            report = (out / 'REPORT.md').read_text(encoding='utf-8')
            self.assertNotIn('v4_events', report)

    def test_deterministic_selection(self):
        rng1, rng2 = np.random.default_rng(1), np.random.default_rng(1)
        recs = [dict(rid='R%d' % i, group='g%d' % (i % 3), duration_s=600.) for i in range(9)]
        a = [r['rid'] for r in run.choose_recordings(recs, rng1, 5)]
        b = [r['rid'] for r in run.choose_recordings(recs, rng2, 5)]
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 5)
        groups = [int(r[1:]) % 3 for r in a[:3]]
        self.assertEqual(len(set(groups)), 3)

    def test_population_rate(self):
        t, r = run.population_rate([np.array([5.0])], 4., 6., 1)
        self.assertAlmostEqual(float(r.sum() * .001), 1., places=3)


if __name__ == '__main__':
    unittest.main()
