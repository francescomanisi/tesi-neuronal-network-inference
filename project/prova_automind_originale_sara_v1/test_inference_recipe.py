from types import ModuleType
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from test_originale import core, ci, oc, fc, testfakes

class Net:
    def __init__(self):self.weights=testfakes.FakeTensor([1.,2.,3.])
    def named_parameters(self):return [("weights",self.weights)]
    def named_buffers(self):return []

class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.spec=core.read(core.HERE/"PROTOCOLLO.json")
        self.posterior=testfakes.StubPosterior(fc.THETA_NAMES,testfakes.official_transforms(),
            mean=np.array([1.,2.,3.,4.]),std=np.array([2.,2.,2.,2.]),unit_samples=np.zeros((20,28)))
        # Interfaccia realmente osservata nel checkpoint ufficiale: nessun .net.
        self.posterior.posterior_estimator=Net()
        self.features=dict(zip(fc.FEATURES_4,[5.,.2,.4,.3]))
        self.calls=[];self.corrupt=False;self.outside=False
        self.modules={name:ModuleType(name) for name in ('automind','automind.inference',
            'automind.inference.inferer','automind.utils','automind.utils.data_utils','automind.utils.dist_utils')}
        torch=testfakes.FakeTorch();torch.Tensor=lambda x:testfakes.FakeTensor(x)
        self.modules['torch']=torch
        self.modules['automind.utils.dist_utils'].preproc_dataframe=self.preprocess
        self.modules['automind.utils.data_utils'].set_all_seeds=lambda n:self.calls.append(('seed',n))
        self.modules['automind.inference.inferer'].sample_from_posterior=self.sample
        self.patcher=patch.dict(sys.modules,self.modules);self.patcher.start()

    def tearDown(self):self.patcher.stop()

    def preprocess(self,frame,bounds,**kwargs):
        self.calls.append(('preprocess',kwargs))
        return pd.DataFrame(np.log10(frame.to_numpy()),columns=frame.columns),None,None

    def sample(self,**kwargs):
        self.calls.append(('sample',kwargs))
        n=kwargs['num_samples']
        frame=pd.DataFrame(np.tile(np.linspace(.1,.9,28),(n,1)),columns=fc.THETA_NAMES)
        frame.insert(0,'infer.log_prob',np.arange(n,0,-1,dtype=float))
        frame.insert(0,'inference.type','demo_NPE_samples_prune_200')
        if self.corrupt:self.posterior.posterior_estimator.weights=testfakes.FakeTensor([1.,2.,99.])
        if self.outside:frame.loc[0,fc.THETA_NAMES[0]]=2.
        return frame,{}

    def test_exact_demo2_helper_and_saved_standardizer_no_factor1_fallback(self):
        with patch.object(oc,'sample_official',side_effect=AssertionError('factor1 forbidden')):
            samples,report=ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)
        call=next(c[1] for c in self.calls if c[0]=='sample')
        self.assertIs(call['posterior'],self.posterior);self.assertIs(call['prior'],self.posterior)
        self.assertEqual(call['num_samples'],20)
        self.assertEqual(call['cfg_algorithm'],{'name':'demo_NPE','oversample_factor':200,
            'do_sample_map':False,'do_sample_pmean':False})
        np.testing.assert_allclose(np.asarray(call['x_o']),
            ((np.log10(list(self.features.values()))-np.array([1.,2.,3.,4.]))/2)[None,:],rtol=1e-6)
        self.assertEqual(len(samples),20);self.assertEqual(report['weights_before'],report['weights_after'])
        self.assertEqual(report['weights_before']['checkpoint_attribute'],'posterior_estimator')
        self.assertFalse(hasattr(self.posterior,'net'))
        self.assertFalse(report['measurement_shift_validated']);self.assertFalse(report['retraining'])

    def test_outside_feature_domain_stops_before_sampling(self):
        self.features[fc.FEATURES_4[0]]=.0001
        with self.assertRaises(oc.OfficialControlError):
            ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)
        self.assertFalse(any(x[0]=='sample' for x in self.calls))

    def test_changed_neural_weights_and_outside_prior_are_errors(self):
        self.corrupt=True
        with self.assertRaises(oc.OfficialControlError):
            ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)
        self.corrupt=False;self.outside=True
        with self.assertRaises(oc.OfficialControlError):
            ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)

    def test_wrong_transform_and_feature_order_are_errors(self):
        self.modules['automind.utils.dist_utils'].preproc_dataframe=lambda f,*a,**k:(f,None,None)
        with self.assertRaises(oc.OfficialControlError):
            ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)
        self.posterior.x_bounds_and_transforms=dict(reversed(list(self.posterior.x_bounds_and_transforms.items())))
        with self.assertRaises(oc.OfficialControlError):
            ci.classic_sample(self.posterior,self.features,self.posterior,self.spec)
