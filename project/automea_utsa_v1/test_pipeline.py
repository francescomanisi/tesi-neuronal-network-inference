import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import job

class PipelineTests(unittest.TestCase):
    def test_real_source_io_and_png_render(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            base=Path(td);source=base/'source';out=base/'output';pkg=base/'package'
            pkg.mkdir();out.mkdir();record='synthetic';rec=source/'recordings'/record;rec.mkdir(parents=True)
            raw=base/'record.dat';(raw/'SPK').mkdir(parents=True)
            (raw/'meta.toml').write_text('[info]\nNsamples=500000\nNchans=3\n[chans]\nTick=40\n')
            for ch in range(3):
                (raw/'SPK'/f'spk_{ch}.txt').write_text(''.join(f'{x:.5f} 1\n' for x in np.r_[np.arange(3,3.1,.005),np.arange(8,8.1,.005)]))
            job.js(rec/'input.json',{'folder':str(raw),'source_hashes':{str(p.relative_to(raw)):job.digest(p) for p in [raw/'meta.toml',*sorted((raw/'SPK').glob('*.txt'))]}})
            t=np.arange(0,20,.001);np.savez(rec/'rate_trace.npz',t=t,rate=np.exp(-((t-3)/.1)**2))
            (rec/'events.csv').write_text('method,peak_s\nglobal_official,3.05\n')
            (rec/'windows_to_review.csv').write_text('start_s,end_s\n0,5\n')
            job.js(pkg/'review_mapping.json',[dict(recording=record,window_id='W01',start_s=0,end_s=5)])
            job.js(pkg/'annotations.json',{'windows':[]})
            job.js(pkg/'frozen_report_hashes.json',{record:{p.name:job.digest(p) for p in rec.iterdir()}})
            with patch.object(job,'ROOT',pkg),patch.object(job,'new_windows',return_value=[(5.,10.),(10.,15.)]):
                job.analyze_record(source,out,record,0)
            self.assertEqual(json.loads((out/'recordings'/record/'status.json').read_text())['state'],'complete')
            from PIL import Image
            for p in out.rglob('*.png'):
                with Image.open(p) as im:im.verify()
            self.assertEqual(len(list(out.rglob('*.png'))),4)
            job.archive(out)
            import tarfile
            with tarfile.open(out/job.ARCHIVE) as tar:self.assertIn('recordings/synthetic/status.json',tar.getnames())
            # Input integrity failure must not be turned into biological zero.
            (raw/'SPK'/'spk_0.txt').write_text('1 1\n')
            with patch.object(job,'ROOT',pkg):
                with self.assertRaisesRegex(ValueError,'Input hash changed'):job.analyze_record(source,out,record,0)
