import unittest
import numpy as np
from engine import *
from job import new_windows

class Tests(unittest.TestCase):
    def test_original_loses_single_network_event(self):
        c=np.zeros(200,dtype=np.int16);c[30:60]=3
        self.assertEqual(network(c,3)[0],[])
        self.assertEqual(network(c,3,True)[0],[[29,60]])
    def test_fixed_tail(self):
        c=np.zeros(200,dtype=np.int16);c[180:]=3
        self.assertEqual(network(c,3,True)[0],[[179,199]])
    def test_fixed_left_boundary(self):
        c=np.zeros(200,dtype=np.int16);c[:20]=3
        self.assertEqual(network(c,3,True)[0],[[0,20]])
    def test_zero_active(self):
        self.assertEqual(network(np.zeros(100,dtype=np.int16),0,True)[0],[])
    def test_no_network(self):
        self.assertEqual(network(np.ones(100,dtype=np.int16),10,True)[0],[])
    def test_sum_adapter_matches_dense_literal_and_accelerated(self):
        rng=np.random.default_rng(23)
        for fixed in [False,True]:
            for _ in range(20):
                dense=rng.integers(0,2,(6,150),dtype=np.int16)
                # Long tonic runs exercise source no-zero edge behavior too.
                obj=load_class(fixed)();obj.active_channels=list(range(6));obj.bursts_binary=dense
                obj.detect_net('bursts')
                actual=network(dense.sum(axis=0),6,fixed)[0]
                self.assertEqual(actual,obj.net_bursts)
    def test_summed_masks(self):
        spans=[[[2,5],[8,9]],[[3,7]],[]];dense=np.zeros((3,12),int)
        for c,events in enumerate(spans):
            for a,b in events:dense[c,a:b+1]=1
        np.testing.assert_array_equal(summed_masks(spans,12),dense.sum(axis=0))
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):summed_masks([[[1,5],[3,6]]],10)
    def test_seconds_to_10khz(self):
        spikes=np.arange(1,1.101,.01)
        rev,bur,q=channel_events([spikes],3)
        self.assertEqual(len(rev[0]),1)
        self.assertGreaterEqual(rev[0][0][0],9999)
        self.assertLess(rev[0][0][1],11100)
        self.assertLess(q[0]['max_floor_error_s'],.000100001)
    def test_empty_channels(self):
        self.assertEqual(channel_events([[],[]],2)[0],[[],[]])
    def test_sparse_channels(self):
        self.assertEqual(channel_events([[.1,.5,1.]],2)[0],[[]])
    def test_bad_times(self):
        with self.assertRaises(ValueError):channel_events([[2]],2)
    def test_new_windows_exclude_reviewed(self):
        self.assertEqual(new_windows(1800,[(440,480),(1340,1370)]),[(200.,220.),(300.,320.)])
    def test_interval_censoring(self):
        rows=interval_rows([[0,9]],np.ones(10,dtype=int),.001)
        self.assertTrue(rows[0]['left_censored']);self.assertTrue(rows[0]['right_censored'])
    def test_unclosed_upstream_is_reported(self):
        self.assertEqual(interval_rows([[5]],np.ones(10),.001)[0]['status'],'upstream_unclosed_interval')

if __name__=='__main__':unittest.main()
