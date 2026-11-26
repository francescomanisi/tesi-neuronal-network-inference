import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run

class PipelineTests(unittest.TestCase):
    def fixture(self,root):
        src=root/'source';pkg=root/'package';out=root/'out'
        src.mkdir();pkg.mkdir();out.mkdir()
        run.js(pkg/'annotations.json',[])
        (src/'slurm_job_id.txt').write_text('144846\n')
        hashes={}
        for i in range(8):
            folder=root/f'input{i}.dat';(folder/'SPK').mkdir(parents=True)
            (folder/'meta.toml').write_text('[info]\nNsamples=1800000\nNchans=3\n[chans]\nTick=1000\n')
            for ch in range(3):(folder/'SPK'/f'spk_{ch}.txt').write_text('5.01 1\n10.01 1\n15.01 1\n')
            rec=src/'recordings'/f'rec{i}';rec.mkdir(parents=True)
            run.js(rec/'input.json',{'folder':str(folder),'source_hashes':{str(p.relative_to(folder)):run.digest(p) for p in [folder/'meta.toml',*sorted((folder/'SPK').glob('*.txt'))]}})
            np.savez(rec/'rate_trace.npz',t=np.arange(0,1800,.1),rate=np.zeros(18000))
            (rec/'events.csv').write_text('method,peak_s\nglobal_official,5.01\n')
            (rec/'windows_to_review.csv').write_text('start_s,end_s\n0,20\n890,910\n1780,1800\n')
            hashes[rec.name]={p.name:run.digest(p) for p in rec.iterdir()}
        run.js(pkg/'frozen_report_hashes.json',hashes)
        return src,pkg,out
    def test_end_to_end_io_and_blind_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            src,pkg,out=self.fixture(Path(td))
            with patch.object(run,'ROOT',pkg),patch.object(run,'panel') as draw:
                self.assertEqual(run.analyze(src,out),0)
                self.assertEqual(draw.call_count,16)
                self.assertTrue(all(len(c.args)==8 and not c.kwargs for c in draw.call_args_list))
                self.assertTrue(all('rec' not in c.args[-1] for c in draw.call_args_list))
            self.assertEqual(json.loads((out/'run_status.json').read_text())['completed'],8)
            with (out/'DA_ANNOTARE'/'RISPOSTE.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            run.archive(out)
            import tarfile
            with tarfile.open(out/run.ARCHIVE) as t:self.assertIn('run_status.json',t.getnames())
    def test_changed_inputs_are_rejected_and_others_continue(self):
        with tempfile.TemporaryDirectory() as td:
            src,pkg,out=self.fixture(Path(td))
            (Path(td)/'input0.dat'/'SPK'/'spk_0.txt').write_text('4 1\n')
            with patch.object(run,'ROOT',pkg),patch.object(run,'panel'):
                self.assertEqual(run.analyze(src,out),3)
            self.assertEqual(json.loads((out/'run_status.json').read_text())['completed'],7)
            self.assertIn('Input hash changed',json.loads((out/'failures.json').read_text())[0]['error'])
