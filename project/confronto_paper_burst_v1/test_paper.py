import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import paper_detector as p

HERE=Path(__file__).resolve().parent


class Population(unittest.TestCase):
    def test_multiple_spikes_same_channel_bin_count_once(self):
        x,info=p.binary_population([[.1001,.1002,.1011],[.1003]],1.)
        self.assertEqual(x[100],2);self.assertEqual(x[101],1)
        self.assertEqual(info['collisions_within_channel_bin'],1)

    def test_invalid_times_rejected(self):
        for ts in [[-1.],[np.nan],[1.]]:
            with self.assertRaises(ValueError):p.binary_population([ts],1.)

    def test_gaussian_width_and_normalization(self):
        g=p.gaussian100();self.assertEqual(len(g),100)
        self.assertAlmostEqual(g.sum(),1.);self.assertTrue(np.allclose(g,g[::-1]))
        self.assertAlmostEqual((100-1)/(2*2.5)*.001,.0198)

    def test_peak_at_end_does_not_wrap_to_start(self):
        y,_=p.population_trace([[.999]],1.)
        self.assertEqual(len(y),1000);self.assertTrue(np.all(y[:100]==0))

    def test_separation_chooses_tallest_not_first(self):
        self.assertEqual(p.choose_separated([1000,1500,2500],[1,3,2],1000),[1500,2500])


class Packaging(unittest.TestCase):
    def test_frozen_sources_and_syntax(self):
        for n,d in json.loads((HERE/'FROZEN_SOURCES.json').read_text()).items():
            self.assertEqual(hashlib.sha256((HERE/n).read_bytes()).hexdigest(),d['sha256'],n)
        for f in HERE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=f.name)

    def test_partial_results_not_success(self):
        from paper_run import finalize
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out=Path(tmp);self.assertFalse(finalize(out,[],[],[{'kind':'demo'}]))
            self.assertEqual(json.loads((out/'run_status.json').read_text())['state'],'partial')


SCIPY=importlib.util.find_spec('scipy') is not None
if os.environ.get('REQUIRE_NUMERIC')=='1' and not SCIPY:raise RuntimeError('SciPy required on HPC')


@unittest.skipUnless(SCIPY,'SciPy required on HPC, unavailable locally')
class Numeric(unittest.TestCase):
    def test_height_threshold_and_unit_scale_are_distinct(self):
        t=np.arange(10000)*.001;y=.8*np.exp(-.5*((t-3)/.1)**2)
        r=p.detect(y)
        self.assertEqual(r['ratio80_codefloor']['n_peaks'],0)
        self.assertEqual(r['ratio80_total1hz']['n_peaks'],1)

    def test_75_can_accept_peak_80_does_not(self):
        t=np.arange(10000)*.001
        y=10*np.exp(-.5*((t-3)/.1)**2)+7.7*np.exp(-.5*((t-7)/.1)**2)
        self.assertEqual(len(p.primary_indices(y,.8,1.)[0]),1)
        self.assertEqual(len(p.primary_indices(y,.75,1.)[0]),2)

    def test_one_main_with_two_subpeaks(self):
        t=np.arange(10000)*.001
        y=sum(a*np.exp(-.5*((t-c)/.05)**2) for c,a in [(3.,10.),(3.4,5.),(3.8,4.)])
        r=p.detect(y)['ratio80_codefloor']
        self.assertEqual(r['n_peaks'],1)
        self.assertEqual(r['subpeaks'][0]['secondary_count'],2)
        self.assertTrue(r['subpeaks'][0]['primary_was_found'])

    def test_other_main_is_not_counted_as_subpeak(self):
        t=np.arange(10000)*.001
        y=sum(10*np.exp(-.5*((t-c)/.05)**2) for c in [3.,4.5])
        r=p.detect(y)['ratio80_codefloor'];self.assertEqual(r['n_peaks'],2)
        self.assertEqual(r['subpeaks'][0]['secondary_count'],0)
        self.assertTrue(r['subpeaks'][0]['other_main_indices_in_window'])

    def test_incomplete_window_not_padded_or_counted_complete(self):
        t=np.arange(5000)*.001;y=10*np.exp(-.5*((t-.1)/.05)**2)
        r=p.detect(y)['ratio80_codefloor']
        self.assertEqual(r['subpeaks'][0]['state'],'incomplete_window')
        self.assertIsNone(r['subpeaks'][0]['secondary_count'])


if __name__=='__main__':unittest.main()
