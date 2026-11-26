import unittest
import numpy as np
import detector_v4 as old
import detector_v41 as new

class Tests(unittest.TestCase):
    def test_rectangular_bursts_no_silent_events(self):
        c=np.zeros((60,2001),int);starts=[5,35,65,95,125,155,185]
        for p in starts:c[:,int(p*10):int((p+3)*10)]=1
        r=new.detect_counts(c,200.1)
        self.assertEqual(len(r['events']),7)
        self.assertTrue(all(e['peak_active_channels']>0 for e in r['events']))
        self.assertTrue(all(e['envelope']>0 for e in r['events']))
        self.assertTrue(all(e['noise']>=1 for e in r['events']))
    def test_overlapping_support_merges_subpeaks(self):
        z=np.array([0,5,8,7.5,8,9,5,0.])
        rows=[dict(idx=2,start_idx=1,end_idx=7),dict(idx=5,start_idx=1,end_idx=7)]
        self.assertEqual(len(new.group(rows,z,new.CONFIG)),1)
    def test_return_to_background_rearms_without_long_refractory(self):
        z=np.array([0,5,8,2,1,9,5,0.])
        rows=[dict(idx=2,start_idx=1,end_idx=7),dict(idx=5,start_idx=1,end_idx=7)]
        self.assertEqual(len(new.group(rows,z,new.CONFIG)),2)
    def test_nonoverlap_stays_separate(self):
        z=np.array([0,5,8,6,7,9,5,0.])
        rows=[dict(idx=2,start_idx=1,end_idx=4),dict(idx=5,start_idx=4,end_idx=7)]
        self.assertEqual(len(new.group(rows,z,new.CONFIG)),2)
    def test_empty(self):
        r=new.detect_counts(np.zeros((10,601),int),60.1)
        self.assertFalse(r['events'])
    def test_sustained_activity_drop_rearms_when_smoothing_hides_it(self):
        z=np.array([0,5,8,7.5,8,9,5,0.])
        rows=[dict(idx=2,start_idx=1,end_idx=7),dict(idx=5,start_idx=1,end_idx=7)]
        occ=np.array([0,10,20,5,5,20,10,0.])
        self.assertEqual(len(new.group(rows,z,new.CONFIG,occ)),2)
        occ[4]=20
        self.assertEqual(len(new.group(rows,z,new.CONFIG,occ)),1)
    def test_close_distinct_bursts_with_background_return(self):
        c=np.zeros((60,1001),int)
        for p in (20,21.5,50,51.5,80,81.5):c[:,int(p*10):int(p*10)+2]=1
        r=new.detect_counts(c,100.1)
        self.assertEqual(len(r['events']),6)
    def test_wrong_duration(self):
        with self.assertRaises(ValueError):new.detect_counts(np.zeros((2,100)),200)
    def test_gradual_bursts_on_noisy_background(self):
        rng=np.random.default_rng(1);duration=300.
        trains=[np.sort(rng.uniform(0,duration,rng.poisson(2*duration))) for _ in range(50)]
        peaks=np.arange(10.,duration-10,2.5)
        for p in peaks:
            for ch in rng.choice(50,30,replace=False):
                trains[ch]=np.sort(np.r_[trains[ch],rng.normal(p,.25,4)])
        r=new.detect(trains,duration)
        hits=sum(any(e['start_s']-.3<=p<=e['end_s']+.3 for e in r['events']) for p in peaks)
        self.assertGreaterEqual(hits,.9*len(peaks))
        self.assertLessEqual(len(r['events']),len(peaks)+3)
    def test_asynchronous_background_few_events(self):
        rng=np.random.default_rng(2);duration=300.
        trains=[np.sort(rng.uniform(0,duration,rng.poisson(rate*duration)))
                for rate in rng.uniform(.5,15,60)]
        r=new.detect(trains,duration)
        self.assertLessEqual(len(r['events']),3)

if __name__=='__main__':unittest.main()
