import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import paired

class PairedTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'data';source.mkdir()
        for i in range(6):
            r=source/('test%d.dat'%i);(r/'SPK').mkdir(parents=True)
            (r/'meta.toml').write_text('[info]\nNsamples=7500000\nNchans=2\n[chans]\nTick=40\n')
            for ch in range(2):
                (r/'SPK'/('spk_%d.txt'%ch)).write_text(''.join('%.4f 1\n'%(10+i*.7+ch*.01+j*7) for j in range(35)))
        return source
    def test_paired_same_counts_and_blind_windows(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            root=Path(td);source=self.fixture(root);before={str(p):p.read_bytes() for p in source.rglob('*') if p.is_file()};calls=[]
            def detect(counts,duration):
                calls.append(counts)
                n=counts.shape[1]
                return dict(events=[],summary={'events':0,'P_threshold':0},rejected=[],
                    t=(np.arange(n)+.5)*.1,occ=(counts>0).sum(axis=0),z=np.zeros(n),noise=np.ones(n))
            with patch.object(paired.detector_v4,'detect_counts',side_effect=detect),patch.object(paired.detector_v41,'detect_counts',side_effect=detect):
                self.assertEqual(paired.analyze(source,root/'output',render=False),0)
            self.assertEqual(len(calls),12)
            for i in range(0,12,2):self.assertIs(calls[i],calls[i+1])
            out=root/'output';mapping=json.loads((out/'SIGILLATO_aprire_dopo_annotazione/verification_mapping.json').read_text())
            self.assertEqual(len(mapping),18)
            self.assertEqual(len({w['window_id'] for w in mapping}),18)
            for rid in {w['rid'] for w in mapping}:
                starts=sorted(w['start_s'] for w in mapping if w['rid']==rid)
                self.assertEqual(len(starts),3);self.assertTrue(all(b-a>=40 for a,b in zip(starts,starts[1:])))
            self.assertEqual(before,{str(p):p.read_bytes() for p in source.rglob('*') if p.is_file()})
            self.assertNotIn('P_threshold',(out/'REPORT.md').read_text())
            self.assertTrue((out/'DA_ANNOTARE/APRI_QUI.html').exists())
    def test_bad_spike_time_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            root=Path(td);source=self.fixture(root)
            (source/'test0.dat/SPK/spk_0.txt').write_text('999 1\n')
            with self.assertRaises(ValueError):paired.load_record(source/'test0.dat')
    def test_frozen_detectors(self):
        for name,sha in json.loads((paired.ROOT/'FROZEN_SOURCES.json').read_text()).items():
            self.assertEqual(hashlib.sha256((paired.ROOT/name).read_bytes()).hexdigest(),sha)
    def test_input_output_guard(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            root=Path(td);source=self.fixture(root)
            with self.assertRaises(ValueError):paired.analyze(source,source/'output',render=False)

if __name__=='__main__':unittest.main()
