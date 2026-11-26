import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import explore as e

class ExplorationTests(unittest.TestCase):
    def test_score_identity_gain_invariance_missing(self):
        f=np.ones(18);f[5]=.1;f[3]=20;f[6]=5;f[7]=.5;f[8]=.4;f[10]=.1;f[11]=.3
        self.assertEqual(e.score(f,f),(0.,None))
        scaled=f.copy();scaled[[0,2,9]]*=20
        self.assertAlmostEqual(e.score(scaled,f)[0],0.)
        missing=f.copy();missing[16]=0;self.assertIsNone(e.score(missing,f)[0])
        tonic=f.copy();tonic[5]=.8;self.assertIsNone(e.score(tonic,f)[0])
        with self.assertRaises(ValueError):e.score(np.full(18,np.nan),f)

    def test_selection_independent_seed_reserve(self):
        plan=e.read(e.ROOT/'SCREEN_PLAN.json');tasks=plan['tasks'];settings=e.read(e.ROOT/'SETTINGS.json')
        self.assertEqual(len(tasks),323);self.assertEqual(sum(x['group']=='ofat' for x in tasks),64)
        seeds=[]
        for task in tasks:seeds += [task['seed']]+task['confirmation_seeds']+sum(task['numerical_seeds'].values(),[])
        self.assertEqual(len(set(seeds)),len(seeds));self.assertTrue(set(seeds).isdisjoint(plan['excluded_seeds']))
        reference=next(x for x in tasks if x['key']=='control_reference')
        for task in tasks:
            if task['group']=='ofat':self.assertEqual(sum(not np.isclose(a,b,rtol=1e-13,atol=1e-13) for a,b in zip(task['theta'],reference['theta'])),1)
        self.assertEqual(323+9*4+3*2*3,377)
        for task in tasks:
            for value,(lo,hi,_) in zip(task['theta'],settings['config']['free'].values()):self.assertTrue(lo<=value<=hi)

    def test_cache_and_technical_errors(self):
        settings=e.read(e.ROOT/'SETTINGS.json');c=settings['config'];t=(np.arange(100000)+1)*.002+c['burn_s'];a=np.column_stack([1000*t,np.zeros(100000),np.zeros(100000)])
        task=dict(key='test',theta=e.read(e.ROOT/'SCREEN_PLAN.json')['tasks'][0]['theta'],seed=902)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            with patch('core.simulate',return_value=(a,{'seconds':.01})):
                row,hit=e.simulate_task(task,c,Path(folder),'sig');self.assertFalse(hit);self.assertEqual(row['status'],'ok')
            with patch('core.simulate',side_effect=AssertionError('No simulation')):
                _,hit=e.simulate_task(task,c,Path(folder),'sig');self.assertTrue(hit)
            trace=Path(folder)/'results/test/trace.npz';trace.write_bytes(trace.read_bytes()+b'altered')
            with self.assertRaises(ValueError):e.simulate_task(task,c,Path(folder),'sig')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            with patch('core.simulate',side_effect=RuntimeError('numerical error')):
                row,_=e.simulate_task(task,c,Path(folder),'sig');self.assertEqual(row['status'],'technical_error');self.assertNotIn('features',row)

if __name__=='__main__':unittest.main()
