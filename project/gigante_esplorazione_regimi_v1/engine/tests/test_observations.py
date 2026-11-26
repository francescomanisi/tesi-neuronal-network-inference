import tempfile,unittest
from pathlib import Path
import numpy as np
from core import ROOT,config
from observations import observe

class ObservationContracts(unittest.TestCase):
    def setUp(self):
        self.c=config(ROOT/'configs/paper4.json');self.c.update(duration_s=1.,burn_s=0.)
    def test_requires_declared_gain(self):
        with self.assertRaises(ValueError):observe(self.c,'does_not_exist.csv','irrelevant','rate',0)
    def test_counts_preserve_silent_channel_denominator(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'bin') as t:
            p=Path(t);(p/'spikes.csv').write_text('time_s,channel\n0.101,1\n0.102,1\n')
            a=observe(self.c,p/'spikes.csv',p/'obs','spikes',1.,10)
            self.assertAlmostEqual(a['features'][0],.2)
    def test_sparse_rate_samples_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'bin') as t:
            p=Path(t);(p/'rate.csv').write_text('time_s,rate_hz\n0.1,3\n0.5,4\n')
            with self.assertRaises(ValueError):observe(self.c,p/'rate.csv',p/'obs','rate',1.)
    def test_nonfinite_spike_time_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'bin') as t:
            p=Path(t);(p/'spikes.csv').write_text('time_s,channel\nnan,A01\n')
            with self.assertRaises(ValueError):observe(self.c,p/'spikes.csv',p/'obs','spikes',1.,10)
    def test_text_channel_labels_and_channel_count(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'bin') as t:
            p=Path(t);(p/'spikes.csv').write_text('time_s,channel\n0.1,A01\n0.2,A02\n')
            with self.assertRaises(ValueError):observe(self.c,p/'spikes.csv',p/'obs','spikes',1.,1)
            r=observe(self.c,p/'spikes.csv',p/'obs','spikes',1.,2)
            self.assertAlmostEqual(r['features'][0],1.)

if __name__=='__main__':unittest.main()
