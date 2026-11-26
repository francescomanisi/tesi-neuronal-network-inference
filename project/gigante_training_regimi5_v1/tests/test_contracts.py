import copy,json,sys,tarfile,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import common as c
import design,shape_summary,simulation,training,pipeline,report
from archive_run import archive

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol=c.read(c.ROOT/'PROTOCOLLO.json');cls.config=cls.protocol['config']

    def test_iid_design_split_and_budget(self):
        full=design.make_plan(self.config,self.protocol,{194,4194,8194},False)
        smoke=design.make_plan(self.config,self.protocol,{194,4194,8194},True)
        self.assertEqual(full,design.make_plan(self.config,self.protocol,{194,4194,8194},False))
        for p,n,total,splits in [(full,8192,9400,{'train':6144,'validation':1024,'test':1024}),(smoke,96,230,{'train':64,'validation':16,'test':16})]:
            self.assertEqual(p['budget']['total'],total);self.assertEqual(p['split_counts'],splits)
            u=np.array([r['unit'] for r in p['dataset']]);self.assertEqual(u.shape,(n,5));self.assertTrue(np.all((u>0)&(u<1)))
            np.testing.assert_array_equal(c.physical(self.config,u),[r['theta'] for r in p['dataset']])
            allseeds=[r['seed'] for r in p['dataset']+p['numerical']]+p['ppc_seed_pool']+p['sample_seed_pool']+p['prior_seed_pool']
            self.assertEqual(len(allseeds),len(set(allseeds)));self.assertFalse(set(allseeds)&{194,4194,8194})
            self.assertTrue(np.max(abs(u.mean(0)-.5))<(.02 if n==8192 else .09))

    def array(self,y):
        return np.column_stack([(np.arange(len(y))+1)*self.config['bin_ms']+1000*self.config['burn_s'],y,y])

    def test_profile_shape_and_amplitude(self):
        t=(np.arange(5000)+.5)*.002;y=500*np.maximum(0,1-abs(t-4)/.4)
        first,info,trace=shape_summary.extract37(self.array(y),self.config)
        second,_,_=shape_summary.extract37(self.array(y*2),self.config)
        base,_,_=shape_summary.extract(self.array(y),self.config)
        np.testing.assert_array_equal(first[:18],base);self.assertEqual(info['n_profiles'],1)
        np.testing.assert_allclose(first[18:],second[18:],atol=1e-10)
        plateau,_,_=shape_summary.extract37(self.array(500*((t>=3.6)&(t<=4.4))),self.config)
        self.assertGreater(np.linalg.norm(plateau[18:]-first[18:]),.5)
        plot,zoom=shape_summary.plotted(*trace,info);self.assertAlmostEqual(np.diff(zoom[:,0]).mean(),.002,places=6)
        self.assertAlmostEqual(np.diff(plot[:,0]).mean(),.010,places=6)

    def test_missing_and_censored_profile(self):
        for y in [np.zeros(5000),np.r_[np.full(100,500.),np.zeros(4900)]]:
            v,info,_=shape_summary.extract37(self.array(y),self.config)
            self.assertEqual(v[17],0);self.assertEqual(info['n_profiles'],0);np.testing.assert_array_equal(v[18:],0)
        _,info,_=shape_summary.extract37(self.array(np.r_[np.full(100,500.),np.zeros(4900)]),self.config)
        self.assertTrue(info['events'][0]['left_censored'])

    def test_train_only_scaler(self):
        f=np.arange(185,dtype=float).reshape(5,37);train=np.array([0,1,2]);a=training.context_scaler(f,train)
        f[3:]=1e15;b=training.context_scaler(f,train)
        for first,second in zip(a,b):np.testing.assert_array_equal(first,second)

    def test_legacy_physical_mapping(self):
        old=c.read(c.ROOT/'engine/configs/ringing4.json');u=np.array([[.2,.3,.4,.5],[.8,.9,.6,.7]])
        theta=pipeline.posterior_theta(self.config,(None,{'arm':'legacy4','config':old}),u)
        np.testing.assert_array_equal(theta[:,:4],c.physical(old,u));np.testing.assert_array_equal(theta[:,4],self.protocol['reference_tau_E'])
        self.assertFalse(np.allclose(theta[:,:4],c.physical(self.config,np.column_stack([u,[.5,.5]]))[:,:4]))

    def test_test_selection_not_distance(self):
        f=np.zeros((20,37));f[[2,5,8,13],16:18]=1
        selected=c.selected_test_ids(f,np.arange(20),3,2)
        self.assertEqual(selected,[{'id':0,'group':'iid'},{'id':1,'group':'iid'},{'id':2,'group':'iid'},{'id':5,'group':'burst_cv_subset'},{'id':8,'group':'burst_cv_subset'}])

    def test_balanced_mixture_and_dimensions(self):
        import torch
        class Conditional:
            def __init__(self,n,ctx):self.n=n;self.ctx=ctx
            def __call__(self,x):
                if x.shape!=(self.ctx,):raise ValueError('Wrong context')
                return self
            def sample(self,size):return torch.full((size[0],5),float(self.n))
        for arm,dim in [('base18',18),('forma37',37)]:
            mm=[(Conditional(i,dim),dict(arm=arm,mean=np.zeros(dim),std=np.ones(dim))) for i in range(3)]
            u,component=training.draw(mm,np.zeros(37),4,123)
            self.assertEqual(u.shape,(12,5));np.testing.assert_array_equal(component,np.tile([0,1,2],4))
            self.assertTrue(np.all(u[0]<u[1]));self.assertTrue(np.all(u[1]<u[2]))
            net=training.flow(self.config,dim)
            self.assertEqual(net(torch.zeros(dim)).sample((2,)).shape,(2,5))

    def test_simulation_failure_is_not_silence_and_cache(self):
        task=dict(key='test',theta=self.protocol['numerical_points'][0],seed=999,phase='ppc')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            with patch.object(c,'simulate',side_effect=RuntimeError('C failed')):
                with self.assertRaises(RuntimeError):simulation.task_result(task,self.config,folder,'sig')
            self.assertFalse((Path(folder)/'rows/test/row.json').exists())
            y=np.zeros(5000);meta=dict(seed=999,params=dict(zip(self.config['free'],task['theta'])),seconds=.1)
            with patch.object(c,'simulate',return_value=(self.array(y),meta)):
                row,hit=simulation.task_result(task,self.config,folder,'sig');self.assertFalse(hit)
            with patch.object(c,'simulate',side_effect=AssertionError('Must reuse')):
                again,hit=simulation.task_result(task,self.config,folder,'sig');self.assertTrue(hit);self.assertEqual(row,again)
                with self.assertRaises(ValueError):simulation.task_result(dict(task,seed=1000),self.config,folder,'sig')
            with (Path(folder)/'rows/test/trace.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):simulation.task_result(task,self.config,folder,'sig')

    def test_archive_outside_run_and_fallback(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            out=Path(directory)/'run';(out/'inputs').mkdir(parents=True);(out/'STATUS.txt').write_text('failed\n');(out/'inputs/INPUT_MANIFEST.json').write_text('{}')
            report.fallback(out,'technical failure',{'error':'C'})
            target=archive(out)
            with tarfile.open(target) as tar:
                names=tar.getnames();self.assertTrue(any(x.endswith('APRI_QUI.html') for x in names));self.assertFalse(any(x.endswith('.tar.gz') for x in names))
            second=archive(out);self.assertTrue(second.is_file())

    def test_root_modules_precede_unchanged_engine(self):
        self.assertEqual(Path(report.__file__).parent,c.ROOT);self.assertEqual(Path(pipeline.__file__).parent,c.ROOT)
        import core
        self.assertEqual(Path(core.__file__).parent,c.ROOT/'engine')

if __name__=='__main__':unittest.main()
