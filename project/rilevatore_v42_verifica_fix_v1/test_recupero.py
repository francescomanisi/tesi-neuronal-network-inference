"""Regression tests: legacy results, unknown controls, immutable recovery."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import coherence as co
import recupera
import run
from core import FEATURES, write, digest


def frame():
    return dict(state='measured', n_peaks=2, peaks_s=[1.,2.],
        n_events=2, long_added=0, summary={}, features={k:1. for k in FEATURES})


def row(view='native'):
    return dict(task='B000',source='/raw/B000/simulation_raw.pickle',origin='job145246',
        view=view,state='analyzed',official=frame(),v41=frame(),v42=frame())


def fixture(source):
    source.mkdir()
    write(source/'S_selection.json',dict(n_145197=0,n_145246=1,items=[['B000','/raw/B000/simulation_raw.pickle','job145246']]))
    write(source/'S_results.json',[row(),row('mea60')]);write(source/'S_failures.json',[])
    write(source/'R_recordings.json',[dict(recording='R%d'%i,duration_s=600,v41=2,v42=2,long_added=0,check_v41=.1,check_v42_upper=.12) for i in range(6)])
    write(source/'R_windows.json',[dict(window='N%02d'%i,manual=2,uncertain=0,v41=2,v42=2) for i in range(1,19)])


class InternalControlTests(unittest.TestCase):
    def test_legacy_missing_control_does_not_crash_or_pass(self):
        r=co.evaluate([row()],'v42')
        self.assertIsNone(r['checks']['self_control'])
        self.assertEqual(r['self_control_unknown'],1)
        self.assertIn('INCONCLUSIVO',r['verdict'])
        self.assertEqual(r['both_measured'],1)

    def test_null_legacy_control_is_unknown(self):
        r=row();r['self_control_max_abs_diff']=None
        self.assertIsNone(co.evaluate([r],'v42')['checks']['self_control'])

    def test_known_good_and_failed_controls(self):
        r=row();r['self_control_max_abs_diff']=0.
        self.assertTrue(co.evaluate([r],'v42')['checks']['self_control'])
        r['self_control_max_abs_diff']=1.
        self.assertEqual(co.evaluate([r],'v42')['verdict'],'NON_VALIDO_controllo_interno_fallito')

    def test_failure_state_survives_null_serialization(self):
        r=row();r.update(self_control_max_abs_diff=None,self_control_state='failed')
        self.assertFalse(co.evaluate([r],'v42')['checks']['self_control'])

    def test_new_producer_writes_control(self):
        import fatt_run
        off=frame();burst=dict(burst_times=np.array([1.,2.]))
        data=dict(exc_spikes={0:np.array([1.,2.])},t_end=4.)
        opts=dict(params_analysis=dict(pop_sampler={'exc':None}))
        detected=dict(events=[],summary={})
        with patch.object(fatt_run,'source_rates',return_value=(np.arange(4)*.1,np.ones(4),burst,{'burst_wlen':20})), \
             patch.object(fatt_run,'frame',side_effect=[copy.deepcopy(off) for _ in range(4)]), \
             patch.object(co,'burst_from_indices',return_value={}), \
             patch.object(run.pr,'anchor_indices_v2',return_value=([],[])), \
             patch('detector_v41.detect',return_value=detected), \
             patch('detector_v42.detect',return_value=detected):
            r=run.analyze_view('native',data,opts,None)
        self.assertEqual(r['self_control_state'],'passed')
        self.assertEqual(r['self_control_max_abs_diff'],0.)


class RecoveryTests(unittest.TestCase):
    def test_recovery_end_to_end_and_source_unchanged(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            src=Path(d)/'source';out=Path(d)/'recovered';fixture(src)
            before={p.name:digest(p) for p in src.iterdir()}
            self.assertEqual(recupera.recover(src,out),0)
            self.assertEqual(before,{p.name:digest(p) for p in src.iterdir()})
            summary=json.loads((out/'S_summary.json').read_text())
            self.assertEqual(len(summary),4)
            self.assertTrue(all(r['self_control_unknown']==1 for r in summary))
            self.assertIn('NON REGISTRATI',(out/'REPORT.md').read_text())
            self.assertEqual(json.loads((out/'run_status.json').read_text())['scientific_validation'],'not_established')
            with self.assertRaises(FileExistsError):recupera.recover(src,out)

    def test_reject_incomplete_or_duplicate_results(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            src=Path(d)/'source';fixture(src)
            write(src/'S_results.json',[row()])
            with self.assertRaises(ValueError):recupera.load_checked(src)
            write(src/'S_results.json',[row(),row()])
            with self.assertRaises(ValueError):recupera.load_checked(src)

    def test_reject_output_inside_source(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            src=Path(d)/'source';fixture(src)
            with self.assertRaises(ValueError):recupera.recover(src,src/'new')


if __name__=='__main__':unittest.main()
