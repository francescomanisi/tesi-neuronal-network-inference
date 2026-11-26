import ast
import inspect
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import numpy as np
import quality_core as q
import legacy_core as old
import collect_report
import reanalyze


def triangle():
    t=old.GRID
    return 100*np.where(t<0,np.clip((t+.1)/.1,0,1),np.clip(1-t,0,1))


def rates_with(peaks):
    t=np.arange(200000)*.001
    y=np.zeros_like(t)
    for peak in peaks:y+=np.interp(t-peak,old.GRID,triangle(),left=0,right=0)
    return {'t_ds':t,'avgpop_rate':y},{'burst_times':np.asarray(peaks)}


class Tests(unittest.TestCase):
    def test_triangle_analytic_widths(self):
        r,n=q.epoch_metrics(triangle())
        self.assertTrue(r['qc_accepted'])
        self.assertAlmostEqual(r['width_50_s'],.55,places=7)
        self.assertAlmostEqual(r['width_10_s'],.99,places=7)
        self.assertAlmostEqual(r['rise_10_90_s'],.08,places=7)
        self.assertAlmostEqual(r['decay_90_10_s'],.8,places=7)
        self.assertAlmostEqual(r['area_0_1'],.5,places=7)
        self.assertEqual(r['late_area_fraction'],0)
        self.assertAlmostEqual(n[1000],1)

    def test_tonic_small_excursion_excluded(self):
        y=np.full(4001,238.);y[1000]=239.;y[2000:]=0
        r,n=q.epoch_metrics(y)
        self.assertFalse(r['qc_accepted']);self.assertIsNone(n)
        self.assertIn('small_excursion_relative_to_peak',r['qc_reasons'])

    def test_nonpositive_amplitude(self):
        r,n=q.epoch_metrics(np.ones(4001))
        self.assertFalse(r['qc_accepted']);self.assertIsNone(n)

    def test_near_machine_precision_amplitude(self):
        self.assertIn('nonpositive_or_numerically_tiny_amplitude',q.flags(1e-14,100,0))

    def test_fluctuations_can_exclude_large_relative_excursion(self):
        self.assertIn('small_excursion_relative_to_local_fluctuations',q.flags(10,20,4))

    def test_zero_mad_is_explicit_no_division(self):
        r,n=q.epoch_metrics(triangle())
        self.assertTrue(r['zero_baseline_mad']);self.assertIsNone(r['amplitude_over_sigma'])
        self.assertTrue(np.isfinite(n).all())

    def test_negative_nonfinite_wrong_shape_rejected(self):
        for y in (np.zeros(3),np.full(4001,np.nan),np.full(4001,-1)):
            with self.assertRaises(ValueError):q.epoch_metrics(y)

    def test_no_clipping_of_normalized_negative_values(self):
        y=triangle()+10;y[3000:]=0
        r,n=q.epoch_metrics(y)
        self.assertTrue(r['qc_accepted']);self.assertAlmostEqual(n[-1],-.1)

    def test_tail_fraction_and_missing_crossing(self):
        y=triangle();y[1000:]=100
        r,n=q.epoch_metrics(y)
        self.assertTrue(r['qc_accepted']);self.assertTrue(r['missing_crossing'])
        self.assertTrue(r['return_not_observed_flag']);self.assertTrue(r['plateau_flag'])
        self.assertAlmostEqual(r['late_area_fraction'],2/3)
        self.assertAlmostEqual(r['time_above50_postpeak_s'],3)

    def test_periodic_events_do_not_block_morphology(self):
        result=q.analyze(*rates_with([20,40,60]),'periodic')
        self.assertEqual(result[0]['state'],'qc_comparable')
        self.assertEqual(result[0]['qc_accepted_epochs'],3)
        self.assertEqual(result[3].shape,(3,4001))

    def test_incomplete_and_overlapping_epochs(self):
        summary,rows,*_=q.analyze(*rates_with([5.5,20,21,50,198]),'test')
        self.assertEqual(summary['reasons']['incomplete_epoch'],2)
        self.assertEqual(summary['reasons']['other_detected_peak_in_epoch'],2)
        self.assertEqual(summary['qc_accepted_epochs'],1)

    def test_empty_events_preserved(self):
        summary,rows,profile,epochs,indices=q.analyze(*rates_with([]),'empty')
        self.assertTrue(summary['no_detected_peaks']);self.assertEqual(epochs.shape,(0,4001))
        self.assertEqual(profile,{})

    def test_sensitivity_stricter_cannot_increase_acceptance(self):
        summary,*_=q.analyze(*rates_with([20,40,60]),'test')
        table={(r['relative'],r['snr']):r['accepted_epochs'] for r in summary['sensitivity']}
        self.assertGreaterEqual(table[(.02,2)],table[(.05,5)])
        self.assertGreaterEqual(table[(.05,5)],table[(.1,10)])

    def test_identical_comparison_zero(self):
        s,e,p,*_=q.analyze(*rates_with([20,40,60]),'test')
        q.compare(s,p,s.copy(),p)
        self.assertEqual(s['normalized_profile_rmse'],0)
        self.assertEqual(s['late_area_fraction_difference'],0)

    def test_insufficient_epochs_not_scored(self):
        s,e,p,*_=q.analyze(*rates_with([20,40]),'test')
        q.compare(s,p,s.copy(),p)
        self.assertNotIn('normalized_profile_rmse',s)

    def test_partial_report_includes_censored_and_excludes_full_rate(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);case=root/'cases'/'a';case.mkdir(parents=True)
            (case/'status.json').write_text(json.dumps({'dataset':'a','state':'censored_early_stop'}))
            (case/'rate.npz').write_bytes(b'excluded')
            collect_report.collect(root)
            with tarfile.open(root/'report_rianalisi_da_condividere.tar.gz') as ar:
                names=ar.getnames()
                self.assertTrue(any(n.endswith('status.json') for n in names))
                self.assertFalse(any(n.endswith('rate.npz') for n in names))

    def test_driver_has_no_simulator_or_posterior_sampling_call(self):
        tree=ast.parse(inspect.getsource(reanalyze))
        forbidden={'run_simulator','simulate_one','sample_from_posterior','sample','fit','train'}
        calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertFalse(set(calls)&forbidden)


if __name__=='__main__':unittest.main(verbosity=2)
