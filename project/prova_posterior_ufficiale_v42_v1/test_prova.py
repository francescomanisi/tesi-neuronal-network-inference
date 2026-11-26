from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import signal
import sys
import tarfile
import time
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import classic_inference as ci
import feature_contract as fc
import json_safe
import official_control as oc
import prova_ufficiale as core
import report_ufficiale
import testsupport
import testfakes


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


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.root=testsupport.temporary_directory();self.spec=core.read(core.HERE/'PROTOCOLLO.json')
    def tearDown(self):testsupport.cleanup(self.root)

    def test_plan_uses_first_four_in_returned_order_and_all_eight_seeds(self):
        frame=pd.DataFrame(np.arange(20*28).reshape(20,28),columns=fc.THETA_NAMES)
        plan=core.plan_tasks(self.spec,frame)
        self.assertEqual(len(plan),8)
        self.assertEqual([p['sample_row'] for p in plan],[0,0,1,1,2,2,3,3])
        self.assertEqual(len({(x['random_seed'],x['batch_seed']) for x in plan}),8)
        for item in plan:self.assertEqual(item['identity']['theta'],frame.iloc[item['sample_row']].to_numpy().tolist())

    def test_inference_failure_starts_no_simulations(self):
        with patch.object(core,'preflight'),patch.object(core,'prepare_target'), \
             patch.object(core,'run_sampling',side_effect=core.TrialError('samplefixture')), \
             patch.object(core.task_pool,'run_pool') as pool:
            with self.assertRaises(core.TrialError):core.execute(self.root,self.spec,time.time()+300,lambda:False)
            pool.assert_not_called()

    def test_coordinator_completes_all_eight_without_outcome_selection(self):
        def preflight(*args):json_safe.write_json(self.root/'input_checks.json',{})
        def sampling(*args):
            (self.root/'sampling').mkdir()
            pd.DataFrame(np.full((20,28),.5),columns=fc.THETA_NAMES).to_csv(
                self.root/'sampling/samples_physical.csv',index=False)
        def pool(tasks,command,*args,**kwargs):
            results=[]
            for task,item in tasks:
                folder=self.root/'tasks'/task
                state='no_bursts_legitimate' if item['replicate']==0 else 'analyzed'
                json_safe.write_json(folder/'status.json',{'state':state})
                result={'state':'ok','returncode':0,'task':task}
                kwargs['on_event'](task,result);results.append(result)
            return results
        with patch.object(core,'preflight',side_effect=preflight),patch.object(core,'prepare_target'), \
             patch.object(core,'run_sampling',side_effect=sampling),patch.object(core.task_pool,'run_pool',side_effect=pool):
            self.assertEqual(core.execute(self.root,self.spec,time.time()+300,lambda:False),0)
        rows=report_ufficiale.collect(self.root,self.spec)
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(x['state']=='no_bursts_legitimate' for x in rows),4)
        self.assertTrue(core.read(self.root/'inputs_unchanged.json')['ok'])

    def test_timeout_and_cooperative_stop_are_explicit(self):
        command=lambda *args:[sys.executable,'-c','import time; time.sleep(10)']
        result=core.task_pool.run_pool([('one',{})],command,self.root/'timeout',
            per_task_timeout=.15,poll_s=.02,grace_s=.05)
        self.assertEqual(result[0]['state'],'timeout')
        start=time.monotonic()
        result=core.task_pool.run_pool([('two',{})],command,self.root/'stop',
            stop=lambda:time.monotonic()-start>.15,poll_s=.02,grace_s=.05)
        self.assertEqual(result[0]['state'],'interrupted')

    def test_target_reproduction_is_required(self):
        import mk1_backend
        empty=[np.array([])]*60
        record={'state':'measured','features':self.spec['target']['reference_features'],
            'burst':{'anchored':39}}
        trace={'t':np.arange(10.)*.001,'rate':np.ones(10),'burst_times':np.array([.003]),'burst_heights':np.array([1.])}
        backend=SimpleNamespace(extract=lambda *args:(record,trace))
        with patch.object(core.observation,'load_recording',return_value=(empty,25000.,1800.,{},{})), \
             patch.object(mk1_backend,'Backend',return_value=backend):
            with self.assertRaises(core.TrialError):core.prepare_target(self.root,self.spec)
        self.assertFalse(core.read(self.root/'target/reproduction.json')['ok'])

    def test_archive_has_all_eight_even_on_plot_error(self):
        json_safe.write_json(self.root/'plan.json',core.plan_tasks(self.spec))
        json_safe.write_json(self.root/'run_status.json',{'state':'failed_or_partial'})
        with patch.object(report_ufficiale,'figures',side_effect=RuntimeError('plotfixture')):
            rows=report_ufficiale.generate(self.root,self.spec)
        self.assertEqual(len(rows),8);self.assertTrue(all(x['state']=='not_started' for x in rows))
        with tarfile.open(report_ufficiale.archive(self.root)) as archive:
            self.assertTrue(any(n.endswith('RISULTATI.csv') for n in archive.getnames()))

    def test_missing_figures_prevent_complete_success_even_when_science_finishes(self):
        json_safe.write_json(self.root/'plan.json',core.plan_tasks(self.spec))
        json_safe.write_json(self.root/'run_status.json',{'state':'complete','exit_code':0})
        with patch.object(report_ufficiale,'figures',return_value=[]):
            report_ufficiale.generate(self.root,self.spec)
        status=core.read(self.root/'run_status.json')
        self.assertEqual(status['state'],'science_complete_report_incomplete')
        self.assertEqual(status['science_exit_code'],0)
        self.assertEqual(status['exit_code'],2)

    def test_main_preflight_error_finalizes_nonzero_and_unlocks(self):
        signals={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM,getattr(signal,'SIGUSR1',signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()),patch.object(core,'execute',side_effect=RuntimeError('preflightfixture')), \
                 patch.object(report_ufficiale,'figures',return_value=[]):
                self.assertEqual(core.main(['--output',str(self.root)]),2)
        finally:
            for s,h in signals.items():signal.signal(s,h)
        self.assertTrue((self.root/'report_posterior_ufficiale_v42.tar.gz').is_file())
        self.assertFalse((self.root/'execution.lock').exists())
        self.assertEqual(core.read(self.root/'run_status.json')['exit_code'],2)

    def test_frozen_source_hashes_match(self):
        for name,digest in self.spec['frozen_copied_sha256'].items():
            self.assertEqual(core.sha(core.HERE/name),digest,name)

    def test_no_training_or_reconstructed_weights_in_execution_modules(self):
        import ast
        for name in ('classic_inference.py','prova_ufficiale.py'):
            source=(core.HERE/name).read_text();tree=ast.parse(source)
            calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
            self.assertFalse(set(calls)&{'fit','train','append_simulations','backward'})
            self.assertNotIn('nsf_ricostruzione',source)

    def test_normalized_profile_never_warps_time(self):
        t=np.arange(0,5,.001);y=np.exp(-((t-2)/.1)**2)
        x,profile,anchor=report_ufficiale.first_normalized({'t':t,'rate':y,'burst_times':np.array([2.])})
        self.assertEqual(anchor,2.);self.assertEqual(x[0],-1.);self.assertEqual(x[-1],1.5)
        self.assertAlmostEqual(profile[1000],1.)


if __name__=='__main__':unittest.main(verbosity=2)
