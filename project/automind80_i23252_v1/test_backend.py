import ast,hashlib,importlib.util,json,pickle,tempfile,unittest
from pathlib import Path
import numpy as np
from backend import convert,count,events,Backend,module
from core import digest
import audit

class Tests(unittest.TestCase):
    def test_sample_rounding_and_empty_channel_preserved(self):
        r=convert([np.array([.01001]),np.array([])],25000)['exc_spikes']
        self.assertEqual(len(r),2);self.assertEqual(r['0'][0],.01);self.assertEqual(len(r['1']),0)
    def test_point_vs_width_border_counts(self):
        e=[dict(peak_s=10.2,start_s=9.9,end_s=11)]
        self.assertEqual(count(e,0,10),{'peaks':0,'support':1})
        self.assertEqual(count(e,10,20),{'peaks':1,'support':1})
    def test_empty_events(self):
        self.assertEqual(events({'burst_times':[],'burst_width_ips':[],'burst_heights':[]},100),[])
    def test_frozen_author_module(self):
        for name,sha in json.loads((audit.ROOT/'FROZEN_SOURCES.json').read_text()).items():self.assertEqual(digest(audit.ROOT/name),sha)

HAVE_ALL=all(importlib.util.find_spec(n) is not None for n in ['scipy','brian2','pandas','numba','sklearn'])
@unittest.skipUnless(HAVE_ALL,'Real numerical backend available only on HPC')
class RealTests(unittest.TestCase):
    def test_real_three_bursts_with_mk1_style_rate(self):
        import brian2 as b2
        opts={'params_settings':{'dt':.0002*b2.second},'params_analysis':dict(dt_poprate=.001*b2.second,
            smooth_std=.005,pop_sampler={'exc':None},min_burst_height=10,min_burst_height_ratio=.8,
            min_burst_distance=.5,burst_win=[-1,3],use_burst_prominence=True,burst_wlen=20,
            burst_rel_height=.95,burst_max_window=[20,None])}
        trains=[np.concatenate([p+np.arange(0,.2,.005)+i*.00004 for p in [25,45,75]]) for i in range(12)]
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            p=Path(td)/'trusted_fixture.pickle';p.write_bytes(pickle.dumps(opts))
            b=Backend(p,expected_sha=digest(p));t,r,ev=b.analyze(trains,25000,100)
        self.assertEqual(len(ev),3);self.assertEqual(len(t),len(r));self.assertTrue(np.isfinite(r).all())
        for e,p in zip(ev,[25,45,75]):self.assertLess(abs(e['peak_s']-(p+.1)),.15)
        self.assertEqual(b.dt,.001);self.assertEqual(b.dt_bin,.0002)
    def test_official_eighty_percent_selection(self):
        from backend import SEED
        ss=module();t=np.arange(0,100,.001)
        rate=sum(h*np.exp(-((t-p)/.1)**2) for p,h in [(25,100),(45,95),(75,40)])
        np.random.seed(SEED)
        b=ss.get_popburst_peaks(rate,fs=1000,min_burst_height=10,min_burst_height_ratio=.8,
            min_burst_distance=.5,burst_win=[-1,3],use_burst_prominence=True,burst_wlen=20,
            burst_rel_height=.95,burst_max_window=[20,None],verbose=False)
        np.testing.assert_allclose(b['burst_times'],[25,45],atol=.002)

if __name__=='__main__':unittest.main()
