import copy
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import common as co
import design as ds
import experiment as e
from posterior import flow_for
from fit import fit_one


def fixture(folder):
    folder=Path(folder);c=co.read(ROOT/'engine/configs/ringing4.json');n=1024
    u=co.prior_unit(c,n,np.random.default_rng(c['dataset_seed']))
    split=np.random.default_rng(c['dataset_seed']+1).choice(['train','validation','test'],n,p=[.7,.15,.15])
    seed=np.random.default_rng(c['dataset_seed']+2).integers(1,2**31,size=n)
    d=dict(unit=u,theta=co.physical(c,u),split=split,seed=seed,features=np.zeros((n,18)))
    co.save_npz(folder/'dataset.npz',**d)
    ck=dict(config=c,identity=co.identity(c),feature_names=co.NAMES,mean=[0.]*18,std=[1.]*18,state=flow_for(c).state_dict())
    for part,key in [('train','training_ids'),('validation','validation_ids'),('test','test_ids')]:ck[key]=np.flatnonzero(split==part).tolist()
    torch.save(ck,folder/'posterior.pt')
    co.write_json(folder/'data_manifest.json',dict(n=n,status='complete',identity=co.identity(c),config=c,feature_names=co.NAMES))
    co.write_json(folder/'training.json',dict(n_train=713,n_validation=163,n_test=148))
    return c,d,ck


def feature(count=0,duration=0,rate=1):
    v=np.zeros(18);v[0]=rate;v[3]=count;v[8]=duration;v[15:]=[count>=2,count>=3,count>=1];return v.tolist()


class ScalingContracts(unittest.TestCase):
    def test_frozen_budgets_and_nested_train(self):
        c=co.read(ROOT/'engine/configs/ringing4.json');d=dict(seed=np.arange(1024),unit=np.full((1024,4),.5),theta=np.ones((1024,4)))
        # Old duplicate units are invalid, but a design must reject them rather than hide the error.
        with self.assertRaises(ValueError):ds.make_design(c,d)
        d['unit']=co.prior_unit(c,1024,np.random.default_rng(33))
        plan=ds.make_design(c,d)
        self.assertEqual(plan['budget'],dict(numerics=96,new_train=3072,new_test=256,ppc=4096,total=7520))
        self.assertEqual(plan['target_ids'],list(range(32)))
        self.assertEqual(plan['sizes'],[1024,2048,4096]);self.assertEqual(plan['train_seeds'],[194,4194,8194])
        allseeds=[r['seed'] for k in ['numerical','extra_train','new_test'] for r in plan[k]]
        self.assertEqual(len(set(allseeds)),len(allseeds));self.assertFalse(set(allseeds)&set(d['seed']))
        units={tuple(r['unit']) for r in plan['extra_train']}
        self.assertFalse(units & {tuple(r['unit']) for r in plan['new_test']})

    def test_source_identity_split_and_scaler(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            c,d,ck=fixture(folder);co.load_source(folder)
            ck['training_ids'].append(ck['test_ids'][0]);torch.save(ck,Path(folder)/'posterior.pt')
            with self.assertRaises(AssertionError):co.load_source(folder)

    def test_source_rejects_wrong_physical_labels(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            c,d,ck=fixture(folder);d['theta'][5,0]+=.01;co.save_npz(Path(folder)/'dataset.npz',**d)
            with self.assertRaises(AssertionError):co.load_source(folder)

    def test_source_rejects_changed_scaler(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            c,d,ck=fixture(folder);ck['std'][0]=2;torch.save(ck,Path(folder)/'posterior.pt')
            with self.assertRaises(AssertionError):co.load_source(folder)

    def test_original_baseline_is_reused_without_optimizer_and_fit_cache_is_checked(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            c,d,ck=fixture(folder);out=Path(folder)/'fit';ids=np.array(ck['training_ids']);iv=np.array(ck['validation_ids'])
            with patch('torch.optim.Adam',side_effect=AssertionError('Baseline must not refit')):
                result=fit_one(c,d,ids,iv,1024,194,out,'sig',folder)
                self.assertTrue(result['reused_original'])
                self.assertEqual(co.digest(out/'posterior.pt'),co.digest(Path(folder)/'posterior.pt'))
                self.assertEqual(fit_one(c,d,ids,iv,1024,194,out,'sig',folder),result)
            (out/'posterior.pt').write_bytes(b'tampered')
            with self.assertRaises(ValueError):fit_one(c,d,ids,iv,1024,194,out,'sig',folder)

    def test_freeze_is_independent_of_later_source_changes_and_input_hashes_are_enforced(self):
        import shutil
        (ROOT/'runs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as folder:
            base=Path(folder);flat=base/'flat';flat.mkdir();fixture(flat)
            source=base/'source';(source/'data').mkdir(parents=True);(source/'model').mkdir()
            for dest,src in [('data/dataset.npz','dataset.npz'),('data/manifest.json','data_manifest.json'),('model/posterior.pt','posterior.pt'),('model/training.json','training.json')]:shutil.copy2(flat/src,source/dest)
            (source/'STATUS.txt').write_text('complete\n')
            frozen=ds.freeze(source,base/'frozen',smoke=True);before=co.digest(frozen/'inputs/dataset.npz')
            (source/'data/dataset.npz').write_bytes(b'source changed after freeze')
            self.assertEqual(co.digest(frozen/'inputs/dataset.npz'),before);co.input_bundle(frozen/'inputs')
            (frozen/'inputs/dataset.npz').write_bytes(b'tampered snapshot')
            with self.assertRaises(ValueError):co.input_bundle(frozen/'inputs')

    def test_missing_and_true_zero_cv_are_distinct(self):
        co.check_features(np.array([feature(0),feature(3,1)]))
        self.assertFalse(co.valid(feature(0),7));self.assertTrue(co.valid(feature(3,1),7))
        v=feature(3,1);v[16]=0
        with self.assertRaises(ValueError):co.check_features(np.array([v]))

    def test_nonfinite_counts_rejected(self):
        for bad in [float('nan'),float('inf'),-1,.5]:
            v=feature();v[3]=bad
            with self.assertRaises(ValueError):co.check_features(np.array([v]))

    def test_os_lock_releases_and_duplicate_preserves_status(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p=Path(folder);(p/'STATUS.txt').write_text('running first job')
            with co.lock(p/'execution.lock'):
                with self.assertRaises(co.AlreadyRunningError):e.execute(p/'missing',p,1)
            self.assertEqual((p/'STATUS.txt').read_text(),'running first job')
            with co.lock(p/'execution.lock'):pass

    def test_cache_reuses_and_rejects_changed_tasks_or_artifacts(self):
        c=co.read(ROOT/'engine/configs/ringing4.json');theta=ds.reference_theta(c)
        task=dict(key='unit_test',phase='test',theta=theta,seed=71,save_trace=True)
        a=np.column_stack([20000+np.arange(1,101)*2,np.ones(100),np.ones(100)])
        meta=dict(seed=71,seconds=.01,params=dict(zip(c['free'],theta)))
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            with patch.object(e,'simulate',return_value=(a,meta)) as simulator:
                result=e.task_result(c,task,folder,'sig');self.assertEqual(simulator.call_count,1)
            with patch.object(e,'simulate',side_effect=AssertionError('Must not simulate cached result')):
                self.assertEqual(e.task_result(c,task,folder,'sig')['features'],result['features'])
                with self.assertRaises(ValueError):e.task_result(c,dict(task,seed=72),folder,'sig')
                path=Path(folder)/result['trace_file'];path.write_bytes(path.read_bytes()+b'tamper')
                with self.assertRaises(ValueError):e.task_result(c,task,folder,'sig')

    def test_zoom_includes_end_beyond_old_fixed_window(self):
        t=np.arange(0,10,.002);x=np.ones(len(t));info=dict(events=[dict(left_censored=False,right_censored=False,peak_s=1.,end_s=7.,duration_s=6.)])
        tt,xx=e.representative(t,x,info)
        self.assertGreater(tt[-1],6.7);self.assertEqual(len(tt),len(xx))

    def test_distribution_reports_missing_mass(self):
        oracle=[dict(features=feature(0)),dict(features=feature(0))]
        post=[dict(features=feature(0)),dict(features=feature(3,1))]
        result=e.distribution_metrics(post,oracle,np.array(feature(0)),np.ones(18))
        self.assertEqual(result['p_no_event'],.5);self.assertEqual(result['p_cv_available'],.5)
        self.assertEqual(result['features']['ibi_cv']['n_available'],1)
        self.assertIsNone(result['features']['duration_s']['wasserstein_to_true_params'])

    def test_numerical_gate_requires_signal_beyond_repeat_variance(self):
        rows=[]
        for mode,values in [('current',[10,30,10,30]),('half_step',[15,35,15,35]),('exact',[10,30,10,30])]:
            for value in values:rows.append(dict(task=dict(point=0,mode=mode),features=feature(rate=value)))
        rules=dict(relative_mean_rate=.05,relative_duration=.10,absolute_p_no_event=.5,standard_errors=3)
        self.assertFalse(e.numerical_summary(rows,rules)['review_required'])
        for r in rows:
            r['features'][0]=20 if r['task']['mode']=='half_step' else 10
        self.assertTrue(e.numerical_summary(rows,rules)['review_required'])

    def test_numerical_review_page_exists_without_any_fit(self):
        from render import numerical_page
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            numerical_page(folder,dict(comparisons=[]))
            self.assertIn('training non sono stati avviati',(Path(folder)/'APRI_QUI.html').read_text())

    def test_seed_stream_excludes_dataset(self):
        blocked={150000000,150000002};stream=list(itertools.islice(ds.seeds(blocked),1000))
        self.assertEqual(len(set(stream)),1000);self.assertFalse(set(stream)&blocked)

    def test_plot_representative_excludes_censored_events(self):
        info=dict(events=[dict(left_censored=True,right_censored=False,peak_s=0,end_s=2,duration_s=2)])
        t,x=e.representative(np.arange(10),np.ones(10),info);self.assertEqual(len(t),0)


if __name__=='__main__':unittest.main()
