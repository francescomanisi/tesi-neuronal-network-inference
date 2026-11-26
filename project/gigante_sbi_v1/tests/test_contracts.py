import copy,json,os,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from core import ROOT,config,base_params,defaults,simulate,physical,to_unit,binary,identity
from features import extract,NAMES

class Contracts(unittest.TestCase):
    def setUp(self):
        self.c=config(ROOT/'configs/paper4.json');self.c.update(burn_s=0.,duration_s=1.)
        self.theta=np.array([base_params(self.c)[k] for k in self.c['free']])
    def test_prior_roundtrip(self):
        u=np.random.default_rng(14).uniform(.001,.999,(32,4))
        np.testing.assert_allclose(to_unit(self.c,physical(self.c,u)),u,atol=1e-14)
    def test_parameter_dictionaries_are_independent(self):
        a=base_params(self.c);b=base_params(self.c);a['w_exc']=1234
        self.assertNotEqual(b['w_exc'],1234);self.assertNotEqual(defaults()['w_exc'],1234)
    def test_parallel_parameter_labels_and_reproduction(self):
        from concurrent.futures import ThreadPoolExecutor
        cases=[(self.theta*np.array([1+.02*j,1,1,1]),921+j) for j in range(6)]
        with ThreadPoolExecutor(3) as pool:outputs=list(pool.map(lambda z:simulate(self.c,z[0],z[1]),cases))
        for (theta,seed),(a,m) in zip(cases,outputs):
            self.assertEqual(m['params']['seed'],seed)
            np.testing.assert_array_equal([m['params'][k] for k in self.c['free']],theta)
            b,_=simulate(self.c,theta,seed);np.testing.assert_array_equal(a,b)
    def test_configuration_divisibility(self):
        c=copy.deepcopy(self.c);c['bin_ms']=1.731
        with tempfile.TemporaryDirectory(dir=ROOT/'bin') as p:
            f=Path(p)/'c.json';f.write_text(json.dumps(c))
            with self.assertRaises(ValueError):config(f)
    def test_adapter_integrates_all_steps(self):
        a,_=simulate(self.c,self.theta,73,native=True)
        b,_=simulate(self.c,self.theta,73)
        n=round(self.c['bin_ms']/self.c['dt_ms'])
        expected=a[:,1:].reshape(-1,n,2).mean(1)
        np.testing.assert_allclose(b[:,1:],expected,rtol=2e-8,atol=1e-8)
        np.testing.assert_allclose(b[:,0],a[n-1::n,0])
        np.testing.assert_allclose((b[:,1:]*self.c['bin_ms']).sum(0),(a[:,1:]*self.c['dt_ms']).sum(0),rtol=2e-8)
    def test_reproducible_seed_and_noise_free(self):
        a,_=simulate(self.c,self.theta,39);b,_=simulate(self.c,self.theta,39)
        np.testing.assert_array_equal(a,b)
        d,_=simulate(self.c,self.theta,40)
        self.assertFalse(np.array_equal(a,d))
        a,_=simulate(self.c,self.theta,1,deterministic=True);b,_=simulate(self.c,self.theta,2,deterministic=True)
        np.testing.assert_array_equal(a,b)
    def test_new_source_extensions_off_equals_legacy(self):
        p=base_params(self.c);p.update(T=1000.,dt=.05)
        stdin='\n'.join(repr(v) for v in p.values())
        a=subprocess.run([str(binary('native')),'-t'],input=stdin,capture_output=True,check=True,text=True).stdout
        b=subprocess.run([str(binary('legacy')),'-t'],input=stdin,capture_output=True,check=True,text=True).stdout
        self.assertEqual(a,b)
    def test_adapter_forbids_stride(self):
        r=subprocess.run([str(binary()),'-s','2'],capture_output=True)
        self.assertNotEqual(r.returncode,0)
    def artificial(self,y):
        t=(np.arange(len(y))+1)*self.c['bin_ms'];return np.column_stack([t,y,y])
    def test_silence_and_tonic_have_no_fake_cv(self):
        for y in [np.zeros(500),np.ones(500)*60]:
            v,info,_=extract(self.artificial(y),self.c)
            self.assertEqual(v[3],0);self.assertEqual(v[16],0);self.assertTrue(np.isfinite(v).all())
    def test_complete_and_censored_events(self):
        y=np.zeros(500);y[:50]=120;y[200:250]=150;y[450:]=120
        v,info,_=extract(self.artificial(y),self.c)
        self.assertEqual(v[3],1);self.assertEqual(v[4],2);self.assertEqual(v[15],0)
    def test_two_peaks_one_episode_not_two_bursts(self):
        y=np.zeros(500);y[150:350]=80;y[160:180]=160;y[270:290]=130
        v,info,_=extract(self.artificial(y),self.c)
        self.assertEqual(v[3],1);self.assertGreaterEqual(v[12],1)
    def test_config_changes_identity(self):
        c=copy.deepcopy(self.c);c['dend']=[1.,1.]
        self.assertNotEqual(identity(c),identity(self.c))

class Neural(unittest.TestCase):
    def test_flow_learns_known_conditional_and_has_support(self):
        import torch,zuko
        torch.set_num_threads(2);torch.manual_seed(41)
        ctx=torch.randn(512,1);z=1.8*ctx+torch.randn(512,1)*.35
        f=zuko.flows.NSF(features=1,context=1,transforms=2,bins=8,hidden_features=[32,32]);o=torch.optim.Adam(f.parameters(),lr=.003)
        for i in range(140):
            o.zero_grad();loss=-f(ctx[:400]).log_prob(z[:400]).mean();loss.backward();o.step()
        with torch.no_grad():
            pred=f(torch.tensor([.7])).sample((1500,)).numpy().ravel()
            self.assertLess(abs(pred.mean()-1.26),.25)
            self.assertGreater(pred.std(),.15);self.assertLess(pred.std(),.75)
            u=1/(1+np.exp(-pred));self.assertTrue(((u>0)&(u<1)).all())

if __name__=='__main__':unittest.main()
