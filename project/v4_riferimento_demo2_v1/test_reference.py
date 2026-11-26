import unittest
import numpy as np
from reference import prepare

class ReferenceTests(unittest.TestCase):
    def test_explicit_crop_no_inferred_duration(self):
        d,t,p=prepare({'exc_spikes':{0:np.array([1,10,240,260])}},250)
        self.assertEqual(d['t_end'],250);self.assertEqual(t[0].tolist(),[1,10,240])
        self.assertEqual(p['removed_after_window'],1)
    def test_saved_duration_preserved(self):
        d,t,p=prepare({'exc_spikes':{0:np.array([1,100])},'t_end':200.1},250)
        self.assertEqual(d['t_end'],200.1)
    def test_invalid_seconds(self):
        with self.assertRaises(ValueError):prepare({'exc_spikes':{0:np.array([-1])}})
