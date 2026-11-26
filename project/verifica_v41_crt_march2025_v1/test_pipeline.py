"""Pipeline completa su uno ZIP finto: radice ZIP, esclusioni, v41, campione per serie, archivio.
Rendering sostituito da mock: la resa reale si verifica solo sull'HPC (test_plots)."""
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
    (folder / 'meta.toml').write_text('[info]\nNsamples=%d\nNchans=%d\n[chans]\nTick=40\n' % (int(duration * 25000), nch))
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
            run.js(p / 'input.json', {'folder': str(d), 'source_hashes': {'SPK/' + k: v for k, v in fp['spk'].items()}})
            devs.append(d)
        z = base / 'sara_march2025.zip'
        with zipfile.ZipFile(z, 'w') as w:
            for k in range(12):
                name = 'Mesh-MEA-%s-X-%dDOM-Baseline.dat' % ('M416' if k < 6 else 'M424', k)
                src = write_rec(td / 'tmp' / name, rng, offset=(k % 6) * .7)
                for f in sorted(src.rglob('*')):
                    if f.is_file():
                        w.write(f, 'sara_march2025/' + str(f.relative_to(src.parent)).replace('\\', '/'))
            w.write(devs[0] / 'meta.toml', 'sara_march2025/Hidden.dat/meta.toml')
            for f in sorted((devs[0] / 'SPK').glob('*.txt')):
                w.write(f, 'sara_march2025/Hidden.dat/SPK/' + f.name)
        out = base / 'verifica_march2025_v41' / 'run1'
        out.mkdir(parents=True)
        return base, z, dev_job, out

    def test_end_to_end_zip_root_and_series_balance(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            base, z, dev_job, out = self.fixture(td)
            with patch.object(plots, 'blind_panel') as panel:
                rc = run.analyze([z], dev_job, out)
            self.assertEqual(rc, 0)
            inv = json.loads((out / 'inventario_completo.json').read_text())
            status = {Path(r['path']).name: r['status'] for r in inv['spiq']}
            self.assertEqual(status.pop('Hidden.dat'), 'escluso')
            self.assertEqual(sorted(set(status.values())), ['idoneo'])
            self.assertEqual(len(status), 12)
            self.assertEqual(len(inv['zips']), 1)
            self.assertEqual(len(inv['zips'][0]['sha256']), 64)
            mapping = json.loads((out / 'SIGILLATO_aprire_dopo_annotazione' / 'verification_mapping.json').read_text())
            self.assertEqual(len(mapping), 20)
            rec_series = {}
            for m in mapping:
                rec_series[m['rid']] = run.series(dict(path=m['path'], group=m['group']))
            self.assertEqual(sorted(__import__('collections').Counter(rec_series.values()).values()), [5, 5])
            self.assertEqual(panel.call_count, 20)
            for c in panel.call_args_list:
                self.assertTrue(c.args[-1].startswith('M'))
                self.assertNotIn('Mesh', c.args[-1])
            self.assertTrue((out / run.BLIND_DIR / 'RISPOSTE_MARCH2025.csv').exists())
            res = json.loads((out / 'SIGILLATO_aprire_dopo_annotazione' / 'risultati_v41.json').read_text())
            self.assertEqual(len(res), 12)
            run.archive(out)
            with tarfile.open(out / run.ARCHIVE) as t:
                names = t.getnames()
            self.assertIn('REPORT.md', names)
            self.assertFalse(any(n.startswith('estratti') for n in names))
            self.assertNotIn('v41_events', (out / 'REPORT.md').read_text(encoding='utf-8'))

    def test_series_fallback(self):
        self.assertEqual(run.series(dict(path='/a/Mesh-MEA-M416-ARX.dat', group='g')), 'M416')
        self.assertEqual(run.series(dict(path='/a/3DMEA-Cr1.dat', group='g')), 'g')

    def test_empty_source_not_success(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            base,z,dev,out = self.fixture(td)
            empty=base/'empty';empty.mkdir()
            self.assertEqual(run.analyze([empty],dev,out,render=False),3)
            self.assertEqual(json.loads((out/'run_status.json').read_text())['state'],'partial_or_failed')

    def test_population_rate(self):
        t, r = run.population_rate([np.array([5.0])], 4., 6., 1)
        self.assertAlmostEqual(float(r.sum() * .001), 1., places=3)


if __name__ == '__main__':
    unittest.main()
