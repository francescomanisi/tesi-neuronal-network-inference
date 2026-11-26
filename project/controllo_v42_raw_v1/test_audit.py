import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import audit
from core import FEATURES


def frame():return dict(state='measured',n_peaks=2,peaks_s=[20.,80.],features={k:1. for k in FEATURES})


def row(i,view='native'):
    return dict(task='B%03d'%i,view=view,state='analyzed',origin='job145246',official=frame(),
        v41=dict(frame(),long_added=0,anchor_rejections=0),v42=dict(frame(),long_added=0,anchor_rejections=0))


class AuditTests(unittest.TestCase):
    def test_cache_comparison_finite_and_missing(self):
        a=frame();b=copy.deepcopy(a)
        self.assertTrue(audit.compare_frames(a,b)['passed'])
        b['features'][FEATURES[0]]=float('nan')
        self.assertFalse(audit.compare_frames(a,b)['passed'])
        a['features'][FEATURES[0]]=None;b['features'][FEATURES[0]]=None
        self.assertTrue(audit.compare_frames(a,b)['passed'])
        b['n_peaks']=3
        self.assertFalse(audit.compare_frames(a,b)['passed'])

    def test_array_shape_and_nonfinite_fail(self):
        self.assertFalse(audit.array_check([1],[1,2],1e-9)['passed'])
        self.assertFalse(audit.array_check([float('nan')],[float('nan')],1e-9)['passed'])
        self.assertTrue(audit.array_check([],[],1e-9)['passed'])

    def test_stratified_selection_reproducible_and_unique(self):
        rows=[]
        for view in ('native','mea60'):
            for i in range(30):
                r=row(i,view)
                if i<8:r['v41']['state']='insufficient_complete_epochs';r['v42']['long_added']=2
                elif i<15:r['v42']['long_added']=2
                elif i<20:r['v42']['anchor_rejections']=1
                elif i<25:r['v42']['state']='insufficient_complete_epochs'
                rows.append(r)
        a,strata=audit.select_examples(rows);b,_=audit.select_examples(list(reversed(rows)))
        self.assertEqual(a,b);self.assertEqual(len(a),24)
        self.assertEqual(len(set((x['task'],x['view']) for x in a)),24)
        self.assertEqual(sum(x['view']=='native' for x in a),12)
        self.assertTrue(all(x['requested']==x['selected'] for x in strata))

    def test_small_strata_not_silently_filled(self):
        a,strata=audit.select_examples([row(1)])
        self.assertEqual(len(a),1);self.assertEqual(strata[0]['selected'],0)

    def test_diagnostics_exposes_duplicates_and_overlaps(self):
        ev=[dict(start_s=0,end_s=3),dict(start_s=2,end_s=4)]
        why=[dict(reason='duplicate_anchor',anchor_s=2.)]
        b=dict(burst_times=[1.,2.],burst_width_ips=[[0.,3.],[1.5,2.5]])
        d=audit.diagnostics(ev,why,b)
        self.assertEqual(d['duplicate_anchor_rejections'],1)
        self.assertEqual(d['overlapping_detection_supports'],[[0,1]])
        self.assertEqual(d['width95_contains_other_peaks'][0]['other_peak_indices'],[1])

    def test_failed_aggregation_is_partial_and_gallery_exists(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)
            rc=audit.summarize(p,[{'task':'B000'}],[],[dict(task='B000',reason='missing')],[dict(task='B000',view='native')],[])
            self.assertEqual(rc,3)
            self.assertEqual(json.loads((p/'run_status.json').read_text())['state'],'partial_or_failed')
            self.assertIn('ATTENZIONE',(p/'FIGURE/APRI_QUI.html').read_text())

    def test_successful_aggregation_still_requires_biological_review(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)
            rows=[dict(task='B000',view=v,internal_control={'passed':True},official_cache={'passed':True},negative_rate_samples=0)
                for v in ('native','mea60')]
            self.assertEqual(audit.summarize(p,[{'task':'B000'}],rows,[],[],[]),0)
            status=json.loads((p/'run_status.json').read_text())
            self.assertEqual(status['biological_validation'],'requires_visual_review')
            # A duplicate must not masquerade as the two planned views.
            self.assertEqual(audit.summarize(p,[{'task':'B000'}],[rows[0],rows[0]],[],[],[]),3)


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ['scipy','pandas','numba','sklearn']), 'requires HPC scientific runtime')
class NumericalRuntimeTests(unittest.TestCase):
    def test_plateau_and_long_bursts_use_real_official_formulas(self):
        from fatt_run import official,frame as actual_frame
        ss=official();fs=1000.;t=np.arange(20000)/fs
        for plateau in (False,True):
            rate=np.exp(-.5*((t-6)/1.4)**2)+np.exp(-.5*((t-14)/1.4)**2)
            if plateau:rate=np.minimum(rate,.7)
            kwargs=dict(min_burst_height=0.,min_burst_height_ratio=.3,min_burst_distance=.5,
                burst_win=[-1,2],use_burst_prominence=True,burst_wlen=10.,burst_rel_height=.95,verbose=False,burst_max_window=[0,None])
            np.random.seed(audit.co.ANALYSIS_SEED)
            burst=ss.get_popburst_peaks(rate,fs,**kwargs)
            noise=audit.co.analysis_noise(len(rate))
            b=audit.co.burst_from_indices(rate,fs,np.round(burst['burst_times']*fs).astype(int),kwargs,ss,noise)
            r=audit.numerical_control(burst,b,actual_frame(burst,ss),actual_frame(b,ss))
            self.assertTrue(r['passed'],r)
            broken=copy.deepcopy(b);broken['burst_widths']=np.asarray(b['burst_widths'])+1.
            self.assertFalse(audit.numerical_control(burst,broken,actual_frame(burst,ss),actual_frame(b,ss))['passed'])


if __name__=='__main__':unittest.main()
