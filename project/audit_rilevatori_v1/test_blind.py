import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import blind_audit as b

HERE=Path(__file__).resolve().parent


class Selection(unittest.TestCase):
    def test_disagreement_selection_is_internal_and_deterministic(self):
        item=dict(id='B033',cached={'native':{'official':{'peaks_s':[45.]},'v42':{'peaks_s':[45.,47.,49.,51.]}}})
        self.assertEqual(b.choose_sim(item),40.)
        self.assertEqual(b.choose_sim(item),b.choose_sim(item))

    def test_real_selection_excludes_known_windows_with_margin(self):
        windows=[dict(start_s=40.,end_s=60.),dict(start_s=100.,end_s=120.)]
        selected=b.choose_real(200.,windows,'UTSA00')
        self.assertFalse(any(selected<w['end_s']+10 and selected+20>w['start_s']-10 for w in windows))
        self.assertEqual(selected,b.choose_real(200.,windows,'UTSA00'))

    def test_masked_plan_has13_ids_without_changing_input(self):
        cases=[]
        for name in b.SIMS:
            cases.append(dict(id=name,kind='simulation',cached={'native':{'official':{'peaks_s':[45.]},'v42':{'peaks_s':[45.]}}}))
        cases += [dict(id=k,kind='utsa',windows=[]) for k in b.REALS]
        cases += [dict(id='DEMO2',kind='demo'),dict(id='NULL_tonic',kind='null'),dict(id='NULL_single_channel',kind='null')]
        original=json.dumps(cases)
        with patch.object(b.sources,'make_plan',return_value=cases):
            out=b.plan(Path('.'),Path('.'),Path('.'),Path('.'))
        self.assertEqual(len(out),13)
        self.assertEqual({r['blind_id'] for r in out},{'A%02d'%i for i in range(1,14)})
        self.assertEqual(json.dumps(cases),original)


class Packaging(unittest.TestCase):
    def test_frozen_sources_and_python_syntax(self):
        for n,v in json.loads((HERE/'FROZEN_SOURCES.json').read_text()).items():
            self.assertEqual(hashlib.sha256((HERE/n).read_bytes()).hexdigest(),v['sha256'],n)
        for f in HERE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=f.name)

    def test_partial_run_not_success_and_blank_sheet_leaks_no_methods(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            p=Path(tmp)
            self.assertFalse(b.finalize(p,[],[],[{}]*13))
            text=(p/'DA_ANNOTARE/APRI_QUI.html').read_text(encoding='utf-8')
            self.assertNotIn('AutoMIND',text);self.assertNotIn('v4.2',text)
            self.assertEqual(json.loads((p/'run_status.json').read_text())['state'],'partial')
            import zipfile
            with zipfile.ZipFile(p/'DA_ANNOTARE.zip') as z:
                self.assertTrue(all(n.startswith('DA_ANNOTARE/') for n in z.namelist()))
                self.assertFalse(any('PRIVATE' in n or 'DOPO' in n for n in z.namelist()))


NUMERIC=importlib.util.find_spec('scipy') is not None and importlib.util.find_spec('matplotlib') is not None
if os.environ.get('REQUIRE_NUMERIC')=='1' and not NUMERIC:raise RuntimeError('Numeric tests required on HPC')


@unittest.skipUnless(NUMERIC,'Full scientific runtime required on HPC')
class Numeric(unittest.TestCase):
    def test_synthetic_events_are_anchored_and_masked_figures_generated(self):
        import detector_v2,detector_v42
        import coherence as co
        import procedura as pr
        from fatt_run import official,frame
        from audit import numerical_control
        trains=[np.concatenate([np.arange(t,t+.6,.02) for t in [5.,15.,25.,35.]]) for _ in range(60)]
        counts=detector_v2.bin_counts(trains,50.,.1);det=detector_v42.detect_counts(counts,50.)
        fs=1000.;t=np.arange(50000)/fs
        rate=sum(100*np.exp(-.5*((t-c)/.2)**2) for c in [5.3,15.3,25.3,35.3])
        ss=official();kwargs=dict(min_burst_height=1.,min_burst_height_ratio=.8,min_burst_distance=1.,burst_win=[-.5,2.5],burst_wlen=20.,burst_rel_height=.95,verbose=False)
        np.random.seed(co.ANALYSIS_SEED);off=ss.get_popburst_peaks(rate,fs=fs,**kwargs)
        noise=co.analysis_noise(len(rate));rb=co.burst_from_indices(rate,fs,np.round(off['burst_times']*fs).astype(int),kwargs,ss,noise)
        self.assertTrue(numerical_control(off,rb,frame(off,ss),frame(rb,ss))['passed'])
        idx,why=pr.anchor_indices_v2(det['events'],rate,fs,kwargs['burst_wlen'],noise)
        self.assertGreater(len(idx),1)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            p=Path(tmp)/'blind.png';b.render(p,'A01',rate,fs,counts,20.)
            self.assertGreater(p.stat().st_size,10000)


if __name__=='__main__':unittest.main()
