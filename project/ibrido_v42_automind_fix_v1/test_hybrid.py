import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import hybrid as h

HERE=Path(__file__).resolve().parent


def candidate(t,p=100,index=None):
    return dict(peak_s=t,prominence=p,index=int(t*1000) if index is None else index,origins=['official80'])


class Separation(unittest.TestCase):
    def pair(self,valley,dip_bins=8,drop=.8,background=10,peaks=(110,110)):
        x=np.full(50,110.,float);x[10]=peaks[0];x[30]=peaks[1]
        x[17:17+dip_bins]=valley
        return h.group_candidates([candidate(1),candidate(3)],x,np.full(50,background),drop=drop)

    def test_no_total_silence_needed(self):
        ev,why=self.pair(25)
        self.assertEqual(len(ev),2);self.assertAlmostEqual(why[0]['threshold'],30)

    def test_tonic_pedestal_does_not_require_zero(self):
        ev,_=self.pair(105,background=100,peaks=(200,200))
        self.assertEqual(len(ev),2)

    def test_shallow_valley_is_subpeak(self):
        ev,why=self.pair(40)
        self.assertEqual(len(ev),1);self.assertEqual(len(ev[0]['member_peaks_s']),2)
        self.assertFalse(why[0]['separated'])

    def test_single_bin_dip_cannot_rearm(self):
        ev,_=self.pair(0,dip_bins=1);self.assertEqual(len(ev),1)

    def test_exact_threshold_and_two_bins_rearm(self):
        ev,_=self.pair(30,dip_bins=2);self.assertEqual(len(ev),2)

    def test_smaller_peak_prevents_asymmetry_artifact(self):
        ev,why=self.pair(35,peaks=(110,510))
        self.assertEqual(len(ev),1);self.assertAlmostEqual(why[0]['threshold'],30)

    def test_sensitivity_is_not_auto_selected(self):
        self.assertEqual(len(self.pair(40,drop=.6)[0]),2)
        self.assertEqual(len(self.pair(40,drop=.9)[0]),1)

    def test_representative_is_highest_prominence(self):
        ev,_=h.group_candidates([candidate(1,10),candidate(1.5,20)],np.ones(30)*100,np.zeros(30))
        self.assertEqual(ev[0]['peak_s'],1.5)

    def test_duplicate_anchor_requires_explicit_deduplication(self):
        with self.assertRaises(ValueError):h.group_candidates([candidate(1),candidate(1)],np.ones(30),np.zeros(30))

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(h.group_candidates([],np.ones(30),np.zeros(30)),([],[]))
        with self.assertRaises(ValueError):h.group_candidates([],np.array([np.nan]),np.array([0.]))
        with self.assertRaises(ValueError):h.group_candidates([candidate(3)],np.ones(30),np.zeros(30))


class SignedRateRegression(unittest.TestCase):
    def test_filtered_undershoot_preserved_and_audited(self):
        rate=np.array([0.,-.005,2.,-.001]);before=rate.copy()
        audit=h.rate_diagnostics(rate,1000.,allow_signed_rate=True)
        self.assertTrue(np.array_equal(rate,before))
        self.assertEqual(audit['negative_samples'],2)
        self.assertAlmostEqual(audit['minimum'],-.005)
        self.assertEqual(audit['clipped_samples'],0)

    def test_signed_values_require_explicit_opt_in(self):
        with self.assertRaises(ValueError):h.rate_diagnostics([0.,-.005,2.],1000.)

    def test_nonfinite_or_invalid_rate_never_allowed(self):
        for rate,fs in [([np.nan],1000.),([np.inf],1000.),([],1000.),([0.],np.nan),([0.],0.)]:
            with self.assertRaises(ValueError):h.rate_diagnostics(rate,fs,allow_signed_rate=True)


class ResumeRegression(unittest.TestCase):
    def test_missing_or_changed_previous_results_rejected(self):
        from experiment import resume_successes
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp);source=base/'previous';source.mkdir();out=base/'new';out.mkdir()
            (source/'RESULTS.json').write_text('[]')
            with self.assertRaises(ValueError):resume_successes(source,out,[])


class Packaging(unittest.TestCase):
    def test_frozen_sources_and_python_syntax(self):
        for name,info in json.loads((HERE/'FROZEN_SOURCES.json').read_text()).items():
            self.assertEqual(hashlib.sha256((HERE/name).read_bytes()).hexdigest(),info['sha256'],name)
        for f in HERE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=f.name)

    def test_selection_and_real_windows(self):
        utsa=json.loads((HERE/'UTSA_INPUTS.json').read_text())
        windows=json.loads((HERE/'U_REVIEW.json').read_text())['windows']
        self.assertEqual(len(utsa),8)
        self.assertEqual(sum(len([w for w in windows if w['recording']==r['id']]) for r in utsa),16)
        examples=json.loads((HERE/'EXAMPLE_SELECTION.json').read_text())['examples']
        self.assertEqual(len(examples),24)
        self.assertIn('B293',{e['task'] for e in examples})

    def test_missing_results_cannot_be_reported_as_success(self):
        from experiment import report
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out=Path(tmp)
            self.assertFalse(report(out,[],[],[{'kind':'simulation'}]))
            self.assertEqual(json.loads((out/'run_status.json').read_text())['expected_views'],2)
            self.assertEqual(json.loads((out/'run_status.json').read_text())['state'],'partial')

    def test_plan_preserves_both_views_and_requires_all_inputs(self):
        from experiment import make_plan
        from unittest.mock import patch
        examples=json.loads((HERE/'EXAMPLE_SELECTION.json').read_text())['examples']
        selected=sorted({r['task'] for r in examples}|{'B293','S115','S239','B033'})
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp);source=base/'source';source.mkdir()
            rows=[];items=[]
            for task in selected:
                raw=base/(task+'.pickle');raw.touch();items.append([task,str(raw),'fixture'])
                rows.extend(dict(task=task,view=v,state='analyzed') for v in ('native','mea60'))
            (source/'S_results.json').write_text(json.dumps(rows))
            (source/'S_selection.json').write_text(json.dumps({'items':items}))
            utsa=[]
            for i in range(8):
                folder=base/('UTSA'+str(i));folder.mkdir();utsa.append(dict(id='U'+str(i),path=str(folder)))
            rats=base/'nuovi_dati_i23252';rats.mkdir()
            for i in range(6):(rats/('R%d.dat'%i)).mkdir()
            demo=base/'v4_riferimento_demo2'/'original';demo.mkdir(parents=True)
            (demo/'slurm_145110.out').touch();(demo/'provenance.json').write_text('{}')
            original=Path.read_text
            def read(path,*a,**kw):
                if path==HERE/'UTSA_INPUTS.json':return json.dumps(utsa)
                return original(path,*a,**kw)
            with patch.object(Path,'read_text',read):
                tasks=make_plan(base,source,base/'options',base/'mk1')
                self.assertEqual(len([t for t in tasks if t['kind']=='simulation']),22)
                self.assertEqual(len(tasks),39)
                item=next(t for t in tasks if t['id']=='B293')
                self.assertEqual(item['seed'],20261015+293)
                self.assertEqual(set(item['cached']),{'native','mea60'})
                Path(item['source']).unlink()
                with self.assertRaises(FileNotFoundError):make_plan(base,source,base/'options',base/'mk1')


SCIPY=importlib.util.find_spec('scipy') is not None
if os.environ.get('REQUIRE_NUMERIC')=='1' and not SCIPY:
    raise RuntimeError('HPC numeric tests require SciPy')


@unittest.skipUnless(SCIPY,'SciPy unavailable locally; required on HPC')
class EndToEnd(unittest.TestCase):
    def test_signed_envelope_preserves_negative_values(self):
        env,bg=h.envelope_from_rate(np.full(2000,-.005),1000.,allow_signed_rate=True)
        self.assertTrue(np.allclose(env,-.005))
        self.assertTrue(np.allclose(bg,-.005))

    def test_both_proposal_branches_and_relative_reset(self):
        fs=1000.;t=np.arange(120000)/fs
        rate=np.zeros(len(t))
        for center in (20,23,50):rate+=100*np.exp(-.5*((t-center)/.2)**2)
        counts=np.zeros((3,1200),int)
        for center in (20,23,50):counts[:2,int(center/.1)-1:int(center/.1)+2]=1
        r=h.detect([20000,50000],[20000,23000],rate,fs,counts,20.,np.zeros(len(t)))
        self.assertEqual([e['index'] for e in r['variants']['hybrid_drop80']],[20000,23000,50000])
        self.assertEqual(len(r['proposals']),3)
        counts[1:]=0
        r=h.detect([20000],[20000,23000],rate,fs,counts,20.,np.zeros(len(t)))
        self.assertEqual(r['variants']['hybrid_drop80'],[])
        self.assertEqual(len(r['rejected']),2)

    def test_negative_rate_is_not_silently_clipped(self):
        with self.assertRaises(ValueError):h.envelope_from_rate(np.array([0.,-1.]),1000.)

    def test_official_formulas_still_reconstruct_selected_peaks(self):
        from fatt_run import official,frame
        import coherence as co
        from audit import numerical_control
        ss=official();fs=1000.;t=np.arange(120000)/fs
        rate=sum(100*np.exp(-.5*((t-p)/.3)**2) for p in (20.,50.,80.))
        kwargs=dict(burst_wlen=20.,burst_rel_height=.95,burst_win=[-.5,2.5],
                    min_burst_height=1.,min_burst_distance=1.,min_burst_height_ratio=.8,verbose=False)
        # Only supply settings supported by the original callable; defaults for others.
        np.random.seed(co.ANALYSIS_SEED)
        b=ss.get_popburst_peaks(rate,fs=fs,**kwargs)
        rb=co.burst_from_indices(rate,fs,np.round(b['burst_times']*fs).astype(int),kwargs,ss,co.analysis_noise(len(rate)))
        self.assertGreater(len(b['burst_times']),1)
        self.assertTrue(numerical_control(b,rb,frame(b,ss),frame(rb,ss))['passed'])


if __name__=='__main__':unittest.main()
