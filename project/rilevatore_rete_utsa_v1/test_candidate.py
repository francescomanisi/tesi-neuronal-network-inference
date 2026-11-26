import unittest
import numpy as np
from candidate import segment,heldout_windows
from run import expected,interval

class CandidateTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(segment([np.array([])]*60,20)['events'],[])
    def test_single_channel_cannot_be_population(self):
        self.assertEqual(segment([np.arange(0,20,.001)]+[[]]*59,20)['events'],[])
    def test_tonic_dense_population(self):
        self.assertEqual(segment([np.arange(.01,20,.05)]*60,20)['events'],[])
    def test_three_synchronous_episodes(self):
        train=np.concatenate([np.arange(a,a+.4,.025) for a in [5,10,15]])
        events=segment([train]*20+[[]]*40,20)['events']
        self.assertEqual(len(events),3)
        for e,p in zip(events,[5,10,15]):self.assertLess(abs(e['start_s']-p),.11)
    def test_occupancy_not_spike_count(self):
        result=segment([np.array([1.01,1.02,1.03])],2)
        self.assertEqual(result['occupancy'].max(),1)
    def test_separated_events_not_merged(self):
        events=segment([np.array([5.01,5.11,6.01,6.11])]*20,20)['events']
        self.assertEqual(len(events),2)
    def test_short_gap_merged(self):
        events=segment([np.array([5.01,5.21])]*20,20)['events']
        self.assertEqual(len(events),1)
    def test_boundary_flags(self):
        events=segment([np.array([.01,19.91])]*20,20)['events']
        self.assertTrue(events[0]['left_censored']);self.assertTrue(events[-1]['right_censored'])
    def test_invalid_time(self):
        for t in [-1,20,float('nan')]:
            with self.assertRaises(ValueError):segment([[t]],20)
    def test_holdout_exclusion(self):
        windows=heldout_windows(1800,[(290,330),(1190,1230)])
        self.assertEqual(windows,[(100.,120.),(200.,220.)])
    def test_no_available_holdout(self):
        with self.assertRaises(ValueError):heldout_windows(20,[])
    def test_annotation_formats(self):
        self.assertEqual(expected({'network_burst_count':0}),0)
        self.assertEqual(expected({'event_count':3}),3)
        self.assertEqual(expected({'events':[{},{}]}),2)
        self.assertEqual(interval({'window_s':[890,910]}),[890,910])

if __name__=='__main__':unittest.main()
