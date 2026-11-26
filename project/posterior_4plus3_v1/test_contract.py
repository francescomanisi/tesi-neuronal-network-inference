import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from common import *
import dataset
import predict
import pipeline
import shape_features as sf
import quality_core

class ContractTests(unittest.TestCase):
    def task(self,index=1,split='train',stratum='with_subpeaks',prob=.5):
        return {'task':str(index),'theta':[float(index)]*28,'group':'training',
                'split':split,'stratum':stratum,'selection_probability':prob}

    def test_sampling_correction_recovers_population(self):
        # Original population: 90 zeros and 10 ones. Selected: 9 zeros, 5 ones.
        y=np.array([0]*9+[1]*5);p=np.array([.1]*9+[.5]*5);w=1/p
        self.assertAlmostEqual(np.average(y,weights=w),.1)
        self.assertNotAlmostEqual(y.mean(),.1)

    def test_ess_not_duplicate_count(self):
        self.assertAlmostEqual(ess([1]*10),10)
        self.assertLess(ess([100]+[1]*9),2)

    def test_negative_probability_rejected(self):
        with self.assertRaises(ValueError):dataset.validate_sampling([self.task(prob=-1)])

    def test_both_strata_required(self):
        with self.assertRaises(ValueError):dataset.validate_sampling([self.task()])

    def test_duplicate_theta_split_leakage(self):
        a=self.task();b=self.task(2,'test','without_subpeaks');b['theta']=a['theta']
        with self.assertRaises(ValueError):dataset.validate_sampling([a,b])

    def test_perturbations_do_not_define_sampling_strata(self):
        a=self.task();b=self.task(2,stratum='without_subpeaks');c=self.task(3);c['group']='perturbazione';c['selection_probability']=None
        self.assertEqual(len(dataset.validate_sampling([a,b,c])),2)

    def test_weighted_scaler_training_only_interface(self):
        train=np.array([[1.,2.],[3.,4.]])
        mean,std=weighted_scaler(train,[3,1]);self.assertTrue(np.allclose(mean,[1.5,2.5]))
        self.assertTrue(np.allclose(std,np.sqrt(.75)))

    def test_feature_transform_matches_original_four(self):
        x=np.array([[25.,.2,1.5,1.4,.05,.7,.4]])
        y=transform(x)
        np.testing.assert_allclose(y[:,:4],fc.transform(x[:,:4],fc.FEATURES_4))
        self.assertEqual(y[0,6],.4)

    def test_zero_cv_and_missing_crossing_not_imputed(self):
        for row in ([25.,0.,1.5,1.4,.05,.7,.4],[25.,.2,1.5,1.4,None,.7,.4]):
            with self.assertRaises(ValueError):transform([row])

    def test_shape_range_rejected(self):
        with self.assertRaises(ValueError):transform([[25.,.2,1.5,1.4,.05,.7,1.2]])

    def test_same_shape_function_reference_and_simulation(self):
        t=np.arange(0,200.1,.001);rate=np.ones(len(t));peaks=np.array([20.,60.,100.,140.,180.])
        for p in peaks:
            dt=t-p;rate+=30*np.exp(-np.maximum(dt,0)/.6)*np.exp(-np.minimum(dt,0)**2/.002)
        args=(t,rate,peaks,np.full(5,31.))
        shape,prof,qc=sf.shape_from_quality(*args,'simulation')
        other,_,_=sf.shape_from_quality(*args,'reference')
        self.assertEqual(shape,other);self.assertEqual(qc['qc_accepted_epochs'],5)
        self.assertTrue(all(shape[k] is not None for k in EXTRA))

    def test_ppc_plan_keeps_all_circuits_and_common_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for seed in TRAIN_SEEDS:
                for dim in (4,7):write(out/'models'/f'x{dim}_s{seed}'/'samples.json',{'theta':np.full((8,28),.5)})
            tasks=predict.ppc_plan(out)
            self.assertEqual(len(tasks),96)
            for a,b in zip(tasks[::2],tasks[1::2]):
                self.assertEqual(a['random_seed'],b['random_seed']);self.assertEqual(a['batch_seed'],b['batch_seed'])
                self.assertNotEqual(a['dim'],b['dim'])
            self.assertEqual(len({t['random_seed'] for t in tasks}),48)

    def test_archive_includes_failure_status_not_pickles(self):
        import tarfile
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);write(out/'run_status.json',{'state':'blocked'});(out/'raw.pickle').write_bytes(b'not trusted')
            pipeline.archive(out)
            with tarfile.open(out/'report_posterior_4plus3_da_condividere.tar.gz') as ar:
                names=ar.getnames()
            self.assertTrue(any(n.endswith('run_status.json') for n in names));self.assertFalse(any(n.endswith('.pickle') for n in names))

    def test_source_hash_complete(self):
        self.assertEqual(len(pipeline.SOURCE_PLAN_SHA),64)

    def test_model_inclusion_objective_no_clipping(self):
        # Full-batch and uniform minibatch expectation agree for global weights.
        logp=np.array([-1.,-2.,-8.]);w=np.array([1.,2.,50.])
        expected=-(logp*w).sum()/w.sum()
        self.assertAlmostEqual(float(np.mean(-logp*w/w.mean())),expected)

if __name__=='__main__':unittest.main()
