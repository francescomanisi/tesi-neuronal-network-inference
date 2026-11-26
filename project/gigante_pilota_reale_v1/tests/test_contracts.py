import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pilot_core as p
import calibration as cal
import real_data as real
from prepare import design
from run_pilot import cached_simulation

def temporary():
    # Stay inside the run/workspace; Windows sandbox system TEMP can be read-only.
    return tempfile.TemporaryDirectory(dir=Path.cwd())

class CalibrationTests(unittest.TestCase):
    def test_rank_expands_only_and_audit_not_used(self):
        rng=np.random.default_rng(81);samples=rng.uniform(.35,.65,(64,300,4));truth=rng.uniform(.05,.95,(64,4))
        correction=cal.fit_expansion(samples,truth)
        self.assertEqual(correction['order_statistic_1_based'],59)
        self.assertTrue(np.all(np.asarray(correction['factors'])>=1))
        z=cal.logit(samples);q=np.quantile(z,[.05,.5,.95],axis=1);t=cal.logit(truth)
        score=abs(t-q[1])/np.where(t>=q[1],q[2]-q[1],q[1]-q[0])
        np.testing.assert_allclose(correction['factors'],np.maximum(1,np.sort(score,axis=0)[58]))
        self.assertEqual(correction,cal.fit_expansion(samples,truth))
        with self.assertRaises(ValueError):cal.fit_expansion(samples[:4],truth[:4])

    def test_expansion_support_median_and_saturation(self):
        rng=np.random.default_rng(3);u=rng.uniform(.1,.9,(3,101,4))
        v,sat=cal.expand(u,{'factors':[1,1.2,1.4,2]})
        np.testing.assert_allclose(np.median(cal.logit(u),axis=1),np.median(cal.logit(v),axis=1),atol=1e-12)
        self.assertTrue(np.all((v>0)&(v<1)));self.assertEqual(sat,[0.,0.,0.,0.])
        _,saturation=cal.expand(u,{'factors':[100]*4});self.assertTrue(all(x>0 for x in saturation))
        np.testing.assert_allclose(u,cal.expand(u,{'factors':[1]*4})[0],atol=1e-15)

    def test_coverage_and_wilson_limits(self):
        u=np.tile(np.linspace(.2,.8,101)[None,:,None],(20,1,4));truth=np.full((20,4),.5)
        m=cal.metrics(u,truth);self.assertEqual(m['coverage']['0.9'],[1.]*4)
        self.assertTrue(all(x[1]<=1 for x in m['coverage_wilson95']['0.9']))

class DesignTests(unittest.TestCase):
    def test_disjoint_splits_seeds_and_balanced_sampling(self):
        c=p.read(p.ROOT/'engine/configs/ringing4.json');pr=p.read(p.ROOT/'PROTOCOLLO.json')
        plan=design(c,pr,{1,2,3},np.zeros((4,4)))
        self.assertEqual(plan['budget_max'],416)
        rows=plan['cases'];self.assertEqual(sum(r['split']=='calibration' for r in rows),64)
        self.assertEqual(sum(r['split']=='audit' for r in rows),64)
        seeds=[r['seed'] for r in rows]+[s for xs in plan['ppc_seeds'].values() for ys in xs for s in ys]
        self.assertEqual(len(seeds),len(set(seeds)));self.assertTrue(set(seeds).isdisjoint({1,2,3}))
        self.assertEqual(plan,design(c,pr,{1,2,3},np.zeros((4,4))))
        self.assertTrue(all(np.all((np.asarray(r['unit'])>0)&(np.asarray(r['unit'])<1)) for r in rows))
        with patch('posterior.sample',side_effect=[np.full((3,4),.1),np.full((3,4),.2),np.full((3,4),.3)]):
            draws,comp=p.ensemble([('a',None,None),('b',None,None),('c',None,None)],np.zeros(18),3,123)
        np.testing.assert_array_equal(comp[:6],[0,1,2,0,1,2]);np.testing.assert_allclose(draws[:3,0],[.1,.2,.3])

class ObservationTests(unittest.TestCase):
    def test_silent_channels_and_window_boundary(self):
        c=p.read(p.ROOT/'engine/configs/ringing4.json')
        target=dict(n_channels=2,duration_s=200.,original_window_s=200.1)
        with temporary() as folder:
            f=Path(folder)/'s.npz';p.save_npz(f,channel_000=np.array([0.,.001,199.999,200.,200.05]),channel_001=np.array([]))
            y,x,occ=real.measurement(f,target,c)
            self.assertAlmostEqual(y.sum()*.002,1.5) # 3 spikes / 2 channels
            self.assertEqual(occ.max(),1);self.assertEqual(y[0],500)
            a=real.observed_array(y,1.,c);v,_,(t,y2,x2)=p.extract(a,c)
            self.assertEqual(len(t),100000);np.testing.assert_allclose(y,y2,rtol=1e-15);np.testing.assert_allclose(x,x2)
            scenes=real.scenarios(y,x,500.,c,[.9,1.,1.1]);self.assertEqual([s['id'] for s in scenes],['raw_gain1','peak_090','peak_100','peak_110'])
            self.assertFalse(scenes[0]['height_information_used_for_normalization']);self.assertTrue(scenes[2]['height_information_used_for_normalization'])
            self.assertAlmostEqual(scenes[2]['gain']*(x.max()-np.median(x)),500.)

    def test_training_reference_only_and_zero_event_display(self):
        train=np.zeros((3,18));train[:,17]=[1,0,1];train[:,9]=[300,999999,500]
        self.assertEqual(real.amplitude_reference(train),400.)
        c=p.read(p.ROOT/'engine/configs/ringing4.json');a=real.observed_array(np.zeros(100000),1.,c)
        v,info,trace,shape=p.trace_artifact(a,c)
        self.assertEqual(v[17],0);self.assertEqual(info['events'],[]);self.assertGreater(len(shape),0);self.assertEqual(len(trace),20000)
        self.assertEqual(len(real.scenarios(np.zeros(100000),np.zeros(100000),400,c,[.9,1,1.1])),1)

class IntegrityTests(unittest.TestCase):
    def test_pilot_verifier_not_shadowed_by_engine_script(self):
        import verify_package
        self.assertEqual(Path(verify_package.__file__).resolve().parent,p.ROOT)

    def test_cache_reuse_and_tampering_are_not_missing_bursts(self):
        c=p.read(p.ROOT/'engine/configs/ringing4.json');a=real.observed_array(np.zeros(100000),1.,c)
        task=dict(key='test',theta=[3.6,3.3,550,28],seed=102)
        with temporary() as folder:
            with patch('pilot_core.simulate',return_value=(a,{'seconds':.01})) as sim:
                r,hit=cached_simulation(task,c,folder,'signature');self.assertFalse(hit);self.assertEqual(sim.call_count,1)
            with patch('pilot_core.simulate',side_effect=AssertionError('No resimulation')):
                _,hit=cached_simulation(task,c,folder,'signature');self.assertTrue(hit)
            f=Path(folder)/'simulations/test/trace.npz';f.write_bytes(f.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'Cache alterata'):cached_simulation(task,c,folder,'signature')
        with temporary() as folder:
            with patch('pilot_core.simulate',side_effect=RuntimeError('C failed')):
                with self.assertRaisesRegex(RuntimeError,'C failed'):cached_simulation(task,c,folder,'signature')
            self.assertFalse((Path(folder)/'simulations/test/result.json').exists())

    def test_frozen_input_rejects_change(self):
        c=p.read(p.ROOT/'engine/configs/ringing4.json')
        with temporary() as folder:
            root=Path(folder);p.write_json(root/'contract.json',{'config':c});p.write_json(root/'plan.json',{'cases':[]})
            files={f.name:p.digest(f) for f in root.iterdir()};signature=p.hash_value(dict(files=files,engine_identity=p.identity(c)))
            p.write_json(root/'INPUT_MANIFEST.json',dict(files=files,signature=signature));p.check_bundle(root)
            p.write_json(root/'plan.json',{'cases':['tampered']})
            with self.assertRaisesRegex(ValueError,'alterato'):p.check_bundle(root)

    def test_failure_report_without_events_or_metrics(self):
        from report_pilot import render
        with temporary() as folder:
            p.write_json(Path(folder)/'failure.json',dict(error='technical',traceback='C error'))
            render(folder,failed=True);text=(Path(folder)/'APRI_QUI.html').read_text(encoding='utf-8')
            self.assertIn('C error',text);self.assertIn('Errore tecnico',text)

if __name__=='__main__':unittest.main()
