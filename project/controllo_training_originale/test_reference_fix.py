import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
import audit_training as audit


class ReferenceTests(unittest.TestCase):
    def call(self,mode):
        spikes={'exc_spikes':{'0':np.array([1.,2.])}}
        params={'marker':[7]}
        def official(s,p):
            self.assertEqual(s.pop('t_end'),250.)
            s['exc_spikes']['0'][0]=99;p['marker'][0]=99
            values=dict(zip(audit.tc.TIMING,[24.393750,.2010137083,1.5242694571,1.4212443813]))
            values.update(burst_mean_fr_mean=.3,burst_numsubpeaks_mean=2.)
            if mode=='mismatch':values[audit.tc.TIMING[0]]=10.
            if mode=='missing_subpeaks':values.pop('burst_numsubpeaks_mean')
            return pd.DataFrame([values]),{}, {'burst_times':np.array([1.,2.])}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);before=np.random.get_state()
            if mode=='success':result=audit.official_reference(spikes,params,SimpleNamespace(compute_spike_burst_features=official),path)
            else:
                with self.assertRaises(ValueError):audit.official_reference(spikes,params,SimpleNamespace(compute_spike_burst_features=official),path)
            diagnostic=json.loads((path/'reference_250_check.json').read_text())
            self.assertTrue((path/'reference_250_features.csv').is_file())
            self.assertEqual(spikes['exc_spikes']['0'][0],1.)
            self.assertEqual(params['marker'],[7]);self.assertNotIn('t_end',spikes)
            after=np.random.get_state();self.assertTrue(np.array_equal(before[1],after[1]));self.assertEqual(before[2:],after[2:])
            return diagnostic
    def test_official_path_preserves_inputs_and_random_state(self):
        self.assertEqual(self.call('success')['state'],'matched')
    def test_mismatch_saved_before_failure(self):
        d=self.call('mismatch');self.assertEqual(d['state'],'mismatch');self.assertFalse(d['within_tolerance'][0]);self.assertEqual(d['observed'][0],10.)
    def test_subpeaks_required(self):
        self.assertIn('sottopicchi',self.call('missing_subpeaks')['error'])


if __name__=='__main__':unittest.main()
