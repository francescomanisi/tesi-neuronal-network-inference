"""Pipeline completa su un finto rapporto 144846 (I/O, hash, archivio, cecita').
Rendering sostituito da mock: la resa Matplotlib reale si verifica solo sull'HPC."""
import csv
import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import candidate_v1
import detector_v2
import plots
import run

NAMES = ['rec%d' % i for i in range(8)]


def dev_rows_methods(out):
    return set(json.loads((out / 'development_matching.json').read_text())[0])


class PipelineTests(unittest.TestCase):
    def fixture(self, root):
        src, pkg, out = root / 'source', root / 'package', root / 'out'
        src.mkdir()
        pkg.mkdir()
        out.mkdir()
        (src / 'slurm_job_id.txt').write_text('144846\n')
        hashes, expected = {}, {}
        rng = np.random.default_rng(0)
        for i, name in enumerate(NAMES):
            folder = root / ('input%d.dat' % i)
            (folder / 'SPK').mkdir(parents=True)
            (folder / 'meta.toml').write_text('[info]\nNsamples=1800000\nNchans=6\n[chans]\nTick=1000\n')
            trains = []
            for ch in range(6):
                t = np.sort(np.r_[rng.uniform(0, 1800, 200), np.arange(50.01, 1800, 37.)])
                trains.append(t)
                (folder / 'SPK' / ('spk_%d.txt' % ch)).write_text(''.join('%.4f 1\n' % x for x in t))
            rec = src / 'recordings' / name
            rec.mkdir(parents=True)
            files = [folder / 'meta.toml', *sorted((folder / 'SPK').glob('*.txt'))]
            run.js(rec / 'input.json', {'folder': str(folder),
                                        'source_hashes': {str(p.relative_to(folder)): run.digest(p) for p in files}})
            np.savez(rec / 'rate_trace.npz', t=np.arange(0, 1800, .1), rate=np.zeros(18000))
            (rec / 'events.csv').write_text('recording,method,window_id,peak_s,height,boundary_distance_s\n'
                                            'x,global_official,-1,50.01,1,1\nx,local_r05,-1,87.01,1,1\n')
            (rec / 'windows_to_review.csv').write_text('start_s,end_s\n0,20\n890,910\n1780,1800\n')
            hashes[name] = {p.name: run.digest(p) for p in rec.iterdir()}
            if i == 0:
                from spiq_io import read_meta, read_spikes
                meta = read_meta(folder)
                tr, _ = read_spikes(folder, meta)
                text = run.events_text(candidate_v1.segment(tr, meta['duration_s'])['events'])
                expected[name] = hashlib.sha256(text.encode('utf-8')).hexdigest()
                text2 = run.events_text(detector_v2.detect(tr, meta['duration_s'])['events'])
                expected2 = {name: hashlib.sha256(text2.encode('utf-8')).hexdigest()}
        run.js(pkg / 'frozen_report_hashes.json', hashes)
        run.js(pkg / 'v1_expected_events.json', {'sha256': expected})
        run.js(pkg / 'v2_expected_events.json', {'sha256': expected2})
        run.js(pkg / 'annotations_dev.json', {'windows': [
            {'window_id': 'W01', 'recording': 'rec0', 'start_s': 40., 'end_s': 60., 'count': 1,
             'events': [{'peak_s': 50.}]},
            {'window_id': 'D01', 'recording': 'rec1', 'start_s': 81., 'end_s': 84., 'count': 0, 'count_only': True}]})
        return src, pkg, out

    def run_fixture(self, td, breaker=None):
        src, pkg, out = self.fixture(Path(td))
        if breaker:
            breaker(Path(td))
        with patch.object(run, 'ROOT', pkg), patch.object(plots, 'dev_panel') as dev, \
                patch.object(plots, 'blind_panel') as blind, patch.object(plots, 'recording_summary') as summ:
            rc = run.analyze(src, out)
        return rc, out, dev, blind, summ

    def test_end_to_end_blind_and_sealed(self):
        with tempfile.TemporaryDirectory() as td:
            rc, out, dev, blind, summ = self.run_fixture(td)
            self.assertEqual(rc, 0)
            self.assertEqual(dev.call_count, 2)
            self.assertEqual(blind.call_count, 16)
            self.assertEqual(summ.call_count, 8)
            for c in blind.call_args_list:
                self.assertTrue(c.args[-1].startswith('T'))
                self.assertNotIn('rec', c.args[-1])
            mapping = json.loads((out / 'SIGILLATO_aprire_dopo_annotazione' / 'verification_mapping.json').read_text())
            self.assertEqual(len(mapping), 16)
            for item in mapping:
                for a, b in [(0, 20), (890, 910), (1780, 1800)] + ([(40, 60)] if item['recording'] == 'rec0' else []):
                    self.assertFalse(item['start_s'] < b + 20 and item['end_s'] > a - 20)
            with (out / 'DA_ANNOTARE_V3' / 'RISPOSTE_V3.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 16)
            results = json.loads((out / 'results.json').read_text())
            self.assertEqual([r['v1_reproduced_job144876'] for r in results], [True] + [False] * 7)
            self.assertEqual([r['v2_reproduced_job144879'] for r in results], [True] + [False] * 7)
            self.assertIn('v3', dev_rows_methods(out))
            dev_rows = json.loads((out / 'development_matching.json').read_text())
            self.assertEqual(dev_rows[0]['global_official']['categories'], {'matched': 1})
            self.assertTrue(dev_rows[1]['v2']['count_only'])
            self.assertTrue((out / 'REPORT.md').exists())
            run.archive(out)
            with tarfile.open(out / run.ARCHIVE) as t:
                names = t.getnames()
            self.assertIn('run_status.json', names)
            self.assertIn('recordings/rec0/v3_traces.npz', names)

    def test_changed_input_rejected_others_continue(self):
        with tempfile.TemporaryDirectory() as td:
            rc, out, *_ = self.run_fixture(td, lambda root: (root / 'input0.dat' / 'SPK' / 'spk_0.txt').write_text('4 1\n'))
            self.assertEqual(rc, 3)
            self.assertEqual(json.loads((out / 'run_status.json').read_text())['completed'], 7)
            self.assertIn('Input hash changed', json.loads((out / 'failures.json').read_text())[0]['error'])

    def test_render_error_is_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as td:
            src, pkg, out = self.fixture(Path(td))
            with patch.object(run, 'ROOT', pkg), patch.object(plots, 'dev_panel', side_effect=RuntimeError('x')), \
                    patch.object(plots, 'blind_panel'), patch.object(plots, 'recording_summary'):
                rc = run.analyze(src, out)
            self.assertEqual(rc, 3)
            self.assertEqual(len(json.loads((out / 'render_errors.json').read_text())), 2)

    def test_verification_windows_fallback(self):
        w = run.verification_windows(1800, [(990, 1010), (390, 410)])
        self.assertEqual(w, [(1300., 1320.), (700., 720.)])
        with self.assertRaises(ValueError):
            run.verification_windows(40, [])


if __name__ == '__main__':
    unittest.main()
