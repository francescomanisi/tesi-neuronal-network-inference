import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from core import stats, safe, write, select, classify


class CoreTests(unittest.TestCase):
    def test_cv_population_matches_automind(self):
        s=stats([0,2,6],[1,2],[.5,1])
        self.assertEqual(s['burst_interval_mean'],3)
        self.assertAlmostEqual(s['burst_interval_cv'],1/3)
        self.assertEqual(s['burst_width_mean'],1.5)

    def test_sparse_is_not_zero(self):
        self.assertIsNone(stats([],[],[])['burst_interval_mean'])
        self.assertIsNone(stats([1],[1],[1])['burst_interval_cv'])

    def test_numpy_serialization(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            p=Path(d)/'out.json';write(p,dict(a=np.int64(8),b=np.array([1,np.nan]),c=np.bool_(True)))
            x=json.loads(p.read_text());self.assertEqual(x,dict(a=8,b=[1,None],c=True))

    def test_selection_stratified_deterministic(self):
        paths=[Path('root')/r/'tasks'/str(i)/'simulation_raw.pickle'
               for r in ('a','b') for i in range(5)]
        result=select(paths,4)
        self.assertEqual(result,select(paths[::-1],4))
        self.assertEqual(sum('a' in p.parts for p in result),2)

    def test_missing_comparison(self):
        x=classify({},{});self.assertEqual(x['burst_width_mean']['state'],'unavailable')

    def test_frozen_v4(self):
        import detector_v4
        self.assertEqual(detector_v4.CONFIG['surrogates'],100)
        self.assertEqual(detector_v4.CONFIG['sigma_s'],.3)
        self.assertEqual(detector_v4.CONFIG['false_peak_rate_per_min'],.1)


@unittest.skipUnless(importlib.util.find_spec('scipy') and importlib.util.find_spec('brian2'),
                     'Requires real HPC scipy/brian2 runtime')
class OfficialTests(unittest.TestCase):
    def test_rate_and_features_equal_original_function(self):
        import ast
        import copy
        import pandas as pd
        import brian2 as b2
        from run import official,source_rates,frame_features,remap_v4
        ss=official()
        opts={'params_analysis':dict(dt_poprate=.001*b2.second,smooth_std=.005,
             pop_sampler={'exc':None},do_spikes=False,do_psd=False,do_bursts=True,do_pca=False,
             min_burst_height=10,min_burst_height_ratio=.8,min_burst_distance=.5,
             burst_win=[-1,3],use_burst_prominence=True,burst_wlen=20,
             burst_rel_height=.95,burst_max_window=[20,None])}
        # Literal official functions; no copied implementation in the oracle.
        tree=ast.parse((Path(__file__).parent/'analysis_utils_official.py').read_text())
        selected=[n for n in tree.body if isinstance(n,ast.FunctionDef)
                  and n.name in ('compute_burst_features','compute_summary_features')]
        env=dict(np=np,pd=pd,second=b2.second,spikes_summary=ss)
        exec(compile(ast.Module(body=selected,type_ignores=[]),'official_ast','exec'),env)
        train=np.concatenate([p+np.arange(0,.15,.005) for p in range(25,90,10)])
        spikes={'exc_spikes':{i:train+i*.0001 for i in range(12)},'t_end':100.}
        np.random.seed(20261013)
        actual=env['compute_summary_features'](spikes,copy.deepcopy(opts))
        t,rate,burst,kwargs=source_rates(spikes,opts,ss)
        np.testing.assert_array_equal(t,actual['pop_rates']['t_ds'])
        np.testing.assert_array_equal(rate,actual['pop_rates']['avgpop_rate'])
        np.testing.assert_array_equal(burst['burst_times'],actual['summary_burst_stats']['burst_times'])
        features=frame_features(burst,ss)['features']
        for k,v in features.items(): self.assertAlmostEqual(v,actual['summary_bursts'].iloc[0][k])
        hybrid,reasons,peaks,widths=remap_v4([dict(peak_s=p) for p in burst['burst_times']],
                                           rate,.001,kwargs,ss)
        self.assertFalse(reasons)
        for k,v in features.items(): self.assertAlmostEqual(v,hybrid[k],places=5)


if __name__=='__main__':unittest.main()
