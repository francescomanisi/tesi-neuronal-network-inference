import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import final_core as c
import legacy_core as old


def triangle():
    t=old.GRID
    return 100*np.where(t<0,np.clip((t+.1)/.1,0,1),np.clip(1-t,0,1))


def reference():
    row,_=c.event_features(triangle())
    rows=[deepcopy(row) for _ in range(7)]
    return rows,c.calibrate(rows,[25,.2,1.,.9])


class TemporalTests(unittest.TestCase):
    def test_mass_analytic_triangle(self):
        r,n=c.event_features(triangle())
        self.assertAlmostEqual(r['mass_before_0p5'],.75,places=7)
        self.assertAlmostEqual(r['mass_before_1'],1.,places=7)
        self.assertAlmostEqual(r['mass_t50_s'],1-np.sqrt(.5),places=5)
        self.assertAlmostEqual(r['mass_t90_s'],1-np.sqrt(.1),places=5)
        self.assertEqual(r['rebound_20ms'],0)

    def test_flat_tail_has_late_mass(self):
        y=triangle();y[1000:]=100
        r,_=c.event_features(y)
        self.assertAlmostEqual(r['mass_before_1'],1/3)
        self.assertAlmostEqual(r['mass_t50_s'],1.5)
        self.assertAlmostEqual(r['mass_t90_s'],2.7)
        self.assertEqual(r['rebound_20ms'],0)

    def test_risings_detected_not_noise_clamped(self):
        y=triangle();t=old.GRID
        y+=40*np.exp(-((t-1.5)/.1)**2)
        r,_=c.event_features(y)
        self.assertGreater(r['rebound_20ms'],.1)
        self.assertGreater(r['mass_t90_s'],1.)

    def test_band_negative_values_preserved(self):
        y=triangle()+10;y[3000:]=0
        r,_=c.event_features(y)
        self.assertAlmostEqual(r['level_7'],-.1)

    def test_indices_qc_checked(self):
        rows,n=c.describe_epochs(np.array([triangle()]*5),np.arange(5))
        self.assertEqual(n.shape,(5,4001))
        with self.assertRaises(ValueError):c.describe_epochs(np.array([triangle()]*5),np.array([0,1]))


class GateTests(unittest.TestCase):
    def test_identity_and_no_reference_mutation(self):
        rows,cal=reference();before=json.dumps(cal,sort_keys=True)
        result=c.evaluate(rows,[25,.2,1.,.9],7,cal)
        self.assertEqual(result['primary']['state'],'compatible_exploratory')
        self.assertTrue(all(x['state']=='compatible_exploratory' for x in result.values()))
        self.assertEqual(before,json.dumps(cal,sort_keys=True))

    def test_good_timing_cannot_compensate_missing_tail(self):
        rows,cal=reference()
        for r in rows:r['mass_t90_s']=0.01
        result=c.compare(rows,[25,.2,1.,.9],7,cal)
        self.assertTrue(result['domains']['timing'])
        self.assertFalse(result['domains']['tail_distribution'])
        self.assertEqual(result['state'],'not_jointly_compatible')

    def test_good_shape_cannot_compensate_timing(self):
        rows,cal=reference()
        result=c.compare(rows,[8,.001,.2,.1],7,cal)
        self.assertTrue(result['domains']['levels'])
        self.assertFalse(result['domains']['timing'])
        self.assertEqual(result['state'],'not_jointly_compatible')

    def test_median_cannot_hide_mixture(self):
        rows,cal=reference()
        for i,r in enumerate(rows):r['level_0' if i<4 else 'level_1']+=2
        result=c.compare(rows,[25,.2,1.,.9],7,cal)
        self.assertEqual(result['joint_event_fraction'],0)
        self.assertFalse(result['domains']['individual_events'])

    def test_low_sample_count_and_low_coverage_inconclusive(self):
        rows,cal=reference()
        self.assertEqual(c.compare(rows[:3],[25,.2,1,.9],3,cal)['state'],'inconclusive')
        self.assertEqual(c.compare(rows,[25,.2,1,.9],20,cal)['state'],'inconclusive')

    def test_missing_crossing_not_silently_ignored(self):
        rows,cal=reference()
        for r in rows[:3]:r['rise_10_90_s']=None
        result=c.compare(rows,[25,.2,1,.9],7,cal)
        self.assertEqual(result['state'],'inconclusive')
        self.assertIn('rise_10_90_s',result['insufficient_features'])

    def test_sensitivity_monotonic(self):
        rows,cal=reference()
        for r in rows:r['level_4']+=.06
        result=c.evaluate(rows,[25,.2,1,.9],7,cal)
        self.assertEqual(result['primary']['state'],'not_jointly_compatible')
        self.assertEqual(result['lenient']['state'],'compatible_exploratory')

    def test_leave_one_out_reveals_outlier_no_retuning(self):
        rows,cal=reference();rows[-1]['level_7']+=5
        tests=c.reference_leave_one_out(rows,[25,.2,1,.9])
        self.assertFalse(tests[-1]['within_all'])
        self.assertIn('level_7',tests[-1]['outside_features'])


if __name__ == "__main__": unittest.main()
