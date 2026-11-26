import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import inventario as inv

META = '[info]\nNsamples=3000000\nNchans=3\n[chans]\nTick=40\n'


def spiq(folder, contents):
    folder = Path(folder)
    (folder / 'SPK').mkdir(parents=True)
    (folder / 'meta.toml').write_text(META)
    for i, text in enumerate(contents):
        (folder / 'SPK' / ('spk_%d.txt' % i)).write_text(text)
    return folder


class InventoryTests(unittest.TestCase):
    def test_walk_finds_spiq_zip_h5_and_skips_outputs(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            root = Path(td) / 'base'
            spiq(root / 'cartella_sara_latest' / 'A' / 'rec1.dat', ['1 1\n'])
            spiq(root / 'rilevatore_rete_utsa_v4' / 'x' / 'code.dat', ['1 1\n'])
            (root / 'dati_h5').mkdir()
            (root / 'dati_h5' / 'r.h5').write_bytes(b'0')
            (root / 'a.zip').write_bytes(b'PK')
            out = root / 'verifica_esterna_v4' / 'run'
            out.mkdir(parents=True)
            f = inv.walk([root], out)
            self.assertEqual([Path(x['path']).name for x in f['spiq']], ['rec1.dat'])
            self.assertEqual(f['spiq'][0]['group'], 'cartella_sara_latest')
            self.assertEqual(len(f['h5']), 1)
            self.assertEqual(len(f['zips']), 1)
            self.assertTrue(any('rilevatore_rete_utsa_v4' in s['path'] for s in f['skipped']))

    def test_zip_extraction_only_spiq_members_and_macosx_ignored(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            z = Path(td) / 'sara.zip'
            with zipfile.ZipFile(z, 'w') as w:
                w.writestr('top/rec.dat/meta.toml', META)
                w.writestr('top/rec.dat/SPK/spk_0.txt', '1 1\n')
                w.writestr('top/rec.dat/LFP/lfp.bin', 'x')
                w.writestr('__MACOSX/top/rec.dat/._meta.toml', 'junk')
                w.writestr('top/other/readme.txt', 'x')
            info = inv.zip_recordings(z)
            self.assertEqual(info['recordings'], ['top/rec.dat/'])
            found = dict(spiq=[], zips=[dict(path=str(z), size=z.stat().st_size)], h5=[], skipped=[])
            inv.expand_zips(found, Path(td) / 'estratti')
            rec = Path(found['spiq'][0]['path'])
            self.assertTrue((rec / 'meta.toml').is_file())
            self.assertTrue((rec / 'SPK' / 'spk_0.txt').is_file())
            self.assertFalse((rec / 'LFP').exists())
            self.assertEqual(found['spiq'][0]['group'], 'sara.zip')

    def test_zip_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            z = Path(td) / 'bad.zip'
            with zipfile.ZipFile(z, 'w') as w:
                w.writestr('r/meta.toml', META)
                w.writestr('r/SPK/spk_0.txt', '1 1\n')
                w.writestr('r/SPK/spk_../../x.txt', 'x')
            target = inv.extract_recording(z, 'r/', Path(td) / 'out')
            self.assertFalse((Path(td) / 'x.txt').exists())
            self.assertTrue((target / 'SPK' / 'spk_0.txt').exists())

    def test_classify_dev_duplicate_name_and_empty(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            td = Path(td)
            dev_rec = spiq(td / 'dev' / 'Dev-1125.dat', ['1 1\n2 1\n', '3 1\n'])
            fp = inv.fingerprint(dev_rec)
            dev = {'Dev-1125.dat': {'SPK/' + k: v for k, v in fp['spk'].items()}}
            copy_dev = spiq(td / 'zip' / 'renamed.dat', ['1 1\n2 1\n', '9 1\n'])
            same_name = spiq(td / 'other' / 'Dev-1125.dat', ['5 1\n'])
            new = spiq(td / 'n1' / 'new.dat', ['4 1\n'])
            dup = spiq(td / 'n2' / 'new_copy.dat', ['4 1\n'])
            empty = spiq(td / 'n3' / 'empty.dat', [''])
            recs = [dict(path=str(p)) for p in [copy_dev, same_name, new, dup, empty]]
            inv.classify(recs, dev)
            st = [(r['status'], r.get('reason', '')) for r in recs]
            self.assertTrue(st[0][1].startswith('sviluppo v4'))
            self.assertIn('stesso nome', st[1][1])
            self.assertEqual(st[2][0], 'candidato')
            self.assertTrue(st[3][1].startswith('duplicato di'))
            self.assertIn('vuoti', st[4][1])

    def test_zip_file_as_root(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            z = Path(td) / 'sara_march2025.zip'
            with zipfile.ZipFile(z, 'w') as w:
                w.writestr('r.dat/meta.toml', META)
                w.writestr('r.dat/SPK/spk_0.txt', '1 1\n')
            out = Path(td) / 'out'
            out.mkdir()
            f = inv.walk([z], out)
            self.assertEqual([x['path'] for x in f['zips']], [str(z.resolve())])
            self.assertEqual(f['zips'][0]['sha256'], inv.sha256_file(z))
            inv.expand_zips(f, out / 'estratti')
            self.assertEqual([Path(x['path']).name for x in f['spiq']], ['r.dat'])

    def test_dev_fingerprints_from_job(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            p = Path(td) / 'recordings' / 'r1'
            p.mkdir(parents=True)
            (p / 'input.json').write_text(json.dumps({'folder': '/x/Org/R1.dat',
                                                      'source_hashes': {'meta.toml': 'a', 'SPK\\spk_0.txt': 'b'}}))
            self.assertEqual(inv.dev_fingerprints(td), {'R1.dat': {'SPK/spk_0.txt': 'b'}})


if __name__ == '__main__':
    unittest.main()
