import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import diagnosi as d


class FakeBackend:
    """Synthetic fixture only. Not a replacement for the real detector."""
    ratio=.8
    fs=1000.
    def provenance_files(self,out):
        d.write_json(out/'analysis_settings.json',{'synthetic':True})
    def rate(self,trains,fs,duration):
        t=np.arange(0,duration,.001)
        rate=np.zeros_like(t)
        for p,amp in [(10,10),(30,9),(50,8),(100,4),(220,2),(240,2),(260,2)]:
            rate+=amp*np.exp(-((t-p)/.1)**2)
        return t,rate
    def detect(self,rate,ratio):
        peaks=np.flatnonzero((rate[1:-1]>rate[:-2])&(rate[1:-1]>rate[2:])&
                             (rate[1:-1]>=rate.max()*ratio))+1
        times=peaks/self.fs
        return {'burst_times':times,'burst_heights':rate[peaks],
                'burst_widths':np.full(len(peaks),.2),
                'burst_width_ips':np.column_stack((times-.1,times+.1))}


def fixture(root,duration=410):
    folder=root/'Organoid1'/'3DMEA-Cr1-CrtCrt-120DIV-Base-04182025-1125.dat'
    (folder/'SPK').mkdir(parents=True)
    (folder/'meta.toml').write_text('[info]\nNchans=2\nNsamples=%d\n[chans]\nTick=40\n' % int(duration*25000))
    (folder/'SPK'/'spk_0.txt').write_text('10 1\n30 2\n50 3\n100 4\n')
    (folder/'SPK'/'spk_1.txt').write_text('')
    return folder


class TestDiagnostic(unittest.TestCase):
    def test_full_coverage_remainder(self):
        w=list(d.windows(1800))
        self.assertEqual(len(w),9)
        self.assertEqual(w[-1][2],1800)
        self.assertAlmostEqual(sum(b-a for _,a,b in w),1800)
        self.assertTrue(all(w[i][2]==w[i+1][1] for i in range(8)))

    def test_two_bursts_not_zero_cv(self):
        vals,state=d.four_features({'burst_times':[1,2]})
        self.assertTrue(all(x is None for x in vals.values()))
        self.assertEqual(state,'fewer_than_3_bursts')

    def test_feature_formulas(self):
        v,_=d.four_features({'burst_times':[1,3,7], 'burst_widths':[.2,.4,.6],
                            'burst_width_ips':[[.9,1.1],[2.8,3.2],[6.7,7.3]]})
        self.assertAlmostEqual(v['burst_interval_mean'],3)
        self.assertAlmostEqual(v['burst_interval_cv'],1/3)
        self.assertAlmostEqual(v['burst_width_mean'],.4)
        self.assertAlmostEqual(v['burst_offset_time_mean'],.2)

    def test_coordinates_and_bounds(self):
        stats={'burst_times':[0,2], 'burst_heights':[1,2]}
        rows=d.event_rows(stats,200.1,210,'r','m',1)
        self.assertEqual(rows[1]['peak_s'],202.1)
        self.assertEqual(rows[0]['boundary_distance_s'],0)
        with self.assertRaises(ValueError):
            d.event_rows(stats,0,2,'r','m',1)

    def test_strict_morphology_exception_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=np.arange(0,200.1,.001);rate=np.ones_like(t);rate[1]=-1e-12
            record=d.morphology(t,rate,{'burst_times':[]},'test',Path(tmp))
            self.assertEqual(record['state'],'technical_error')
            self.assertIn('Rate negativo',record['traceback'])
            self.assertEqual(record['negative_count'],1)
            self.assertEqual(rate[1],-1e-12)

    def test_no_bursts_is_not_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=np.arange(0,200.1,.001)
            r=d.morphology(t,np.zeros_like(t),{'burst_times':[]},'test',Path(tmp))
            self.assertEqual(r['state'],'qc_insufficient_epochs')

    def test_declining_amplitude_fixture(self):
        b=FakeBackend();t,y=b.rate([],25000,300)
        self.assertGreater(len(b.detect(y,.2)['burst_times']),len(b.detect(y,.8)['burst_times']))
        self.assertGreater(len(b.detect(y[t>=200],.8)['burst_times']),0)

    def test_review_contains_unmarked_windows(self):
        rows=d.review_windows(1800,[])
        self.assertEqual([r[3] for r in rows],['beginning','middle','end'])
        self.assertTrue(all(b-a==20 for _,a,b,_ in rows))

    def test_e2e_and_input_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';folder=fixture(data)
            before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
            args=argparse.Namespace(data_root=data,run=root/'run',modelli='unused')
            self.assertEqual(d.run(args,FakeBackend()),0)
            after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            for p in (root/'run').rglob('*.svg'):
                ET.parse(p)
            with tarfile.open(root/'run'/d.ARCHIVE) as t:
                self.assertTrue(any(m.name.endswith('run_status.json') for m in t))
                self.assertTrue(any(m.name.endswith('manual_events.csv') for m in t))
            with self.assertRaises(ValueError):
                d.run(args,FakeBackend())

    def test_backend_failure_archived(self):
        class Broken(FakeBackend):
            def provenance_files(self,out):raise RuntimeError('test failure')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=argparse.Namespace(data_root=root/'data',run=root/'run',modelli='unused')
            self.assertEqual(d.run(args,Broken()),2)
            self.assertTrue((root/'run'/d.ARCHIVE).exists())
            self.assertIn('test failure',(root/'run'/'failures.json').read_text())

    def test_disjoint_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=argparse.Namespace(data_root=tmp,run=Path(tmp)/'out',modelli='unused')
            with self.assertRaises(ValueError):d.run(args,FakeBackend())

    def test_detection_error_is_partial_not_success(self):
        class Broken(FakeBackend):
            def detect(self,rate,ratio):raise ValueError('injected detector failure')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            args=argparse.Namespace(data_root=root/'data',run=root/'run',modelli='unused')
            self.assertEqual(d.run(args,Broken()),3)
            result=json.loads((root/'run'/'results.json').read_text())[0]
            self.assertGreater(result['technical_errors'],0)
            self.assertIn('injected detector failure',next((root/'run').rglob('errors.json')).read_text())

    def test_manifest_exact_coverage_and_lf(self):
        import verifica_pacchetto as v
        root=Path(__file__).parent
        if not (root/'SHA256SUMS').exists():
            self.skipTest('manifest generated during packaging')
        entries=v.parse_sha256sums(root)
        expected={p.name for p in root.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
        self.assertEqual({name for _,name in entries},expected)
        v.verify(root)


if __name__=='__main__':unittest.main()
