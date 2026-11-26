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
import audit_saved as audit
import collect_final as report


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


class WorkflowTests(unittest.TestCase):
    def test_save_case_end_to_end_from_rate(self):
        t=np.arange(200000)*.001;times=np.arange(10.,131.,20.)
        y=sum(np.interp(t-v,old.GRID,triangle(),left=0,right=0) for v in times)
        bursts={'burst_times':times,'burst_widths':np.ones(7),
                'burst_width_ips':np.column_stack([times-.1,times+.9])}
        rates={'t_ds':t,'avgpop_rate':y}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result,features,timing,_=audit.save_case(root/'target','target',rates,bursts)
            calibration=c.calibrate(features,timing)
            result,_,_,_=audit.save_case(root/'candidate','candidate',rates,bursts,calibration)
            old.write_json(root/'result.json',result)
            saved=json.loads((root/'result.json').read_text())
            self.assertEqual(saved['evaluation']['primary']['state'],'compatible_exploratory')
            self.assertEqual(saved['qc_events'],7)
            self.assertTrue((root/'candidate/profile.npz').is_file())

    def test_reference_instability_overrides_negative_model_conclusion(self):
        rows=[{'dataset':str(i),'state':'not_jointly_compatible','source_run':'prior','phase':'discovery'} for i in range(583)]
        status={'state':'completed_for_review','processed_cases':583,'changed_inputs':[]}
        bad={'leave_one_out':[{'within_all':i<3} for i in range(7)]}
        good={'leave_one_out':[{'within_all':i<4} for i in range(7)]}
        self.assertEqual(report.decide(rows,status,bad)['state'],'reference_limits_unstable')
        self.assertEqual(report.decide(rows,status,good)['state'],'stop_search_check_training')

    def test_no_simulation_training_sampling_calls_in_driver(self):
        tree=ast.parse(inspect.getsource(audit))
        calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertFalse(set(calls)&{'run_simulator','simulate_one','sample','fit','train','sample_from_posterior'})
        self.assertEqual(sum(n for _,n in audit.SOURCES.values()),583)

    def test_decision_requires_complete_audit(self):
        self.assertEqual(report.decide([],{'state':'completed_for_review'})['state'],'audit_incomplete')

    def test_three_replicas_required_all_seeds_distinct(self):
        rows=[{'dataset':str(i),'source_run':'mirata','phase':'validation','source_candidate_id':'x','random_seed':i,'state':'compatible_exploratory'} for i in range(3)]
        self.assertTrue(report.groups(rows)[0]['all_archived_replicas_compatible'])
        rows[1]['state']='inconclusive'
        self.assertFalse(report.groups(rows)[0]['all_archived_replicas_compatible'])
        rows[1]['state']='compatible_exploratory';rows[1]['random_seed']=0
        self.assertFalse(report.groups(rows)[0]['all_archived_replicas_compatible'])

    def test_inventory_distinguishes_xo_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'project';d=root/'demo2_data';d.mkdir(parents=True)
            (d/'summary.csv').write_text('x_o,burst_width_mean\nreference,1\n')
            result=report.inventory_training(root)
            self.assertTrue(result['files'][0]['has_x_o'])
            self.assertTrue(result['unavailable'])

    def test_partial_report_created_without_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=report.collect(Path(tmp),make_plots=False)
            self.assertTrue(archive.is_file())
            self.assertEqual(json.loads((Path(tmp)/'decision.json').read_text())['state'],'audit_incomplete')


if __name__=='__main__':unittest.main()
