"""Regression checks for defects found during the integration review."""
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import feature_contract as fc
import observation
import real_analysis
import sample_export
import run_identity
import run_lock
import lifecycle
import run_pipeline_pilota as pipeline
import testsupport

class Corrections(unittest.TestCase):
    def setUp(self): self.root=testsupport.temporary_directory()
    def tearDown(self): testsupport.cleanup(self.root)

    def test_box_cap_including_residual_with_zero_acceptance(self):
        calls=[]
        class Tensor:
            def __init__(self,n): self.n=n
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return np.full((1,self.n,28),2.)
        class Flow:
            def sample(self,num_samples,context):
                calls.append(num_samples); return Tensor(num_samples)
        torch=SimpleNamespace(manual_seed=lambda seed:None,no_grad=nullcontext)
        with self.assertRaises(sample_export.ExportError):
            sample_export.draw_box_rejected(Flow(),None,2,42,torch,max_proposals=17,batch=8)
        self.assertEqual(calls,[8,8,1])

    def test_real_measured_state_reaches_primary_target(self):
        features=dict(zip(fc.FEATURES_4,[5.,.2,.4,.25]))
        class Backend:
            provenance={}
            options_sha256="fixture"
            def extract(self,trains,fs,duration):
                record={'state':'measured','features':features,'burst':{'anchored':6},
                        'detection':{'v42_total':6},'rate':{'negative_samples':0,'min':0.}}
                trace={'t':np.arange(20.),'rate':np.ones(20),
                       'burst_times':np.arange(6.),'burst_heights':np.ones(6)}
                return record,trace
        meta={'fs':25000.,'nchans':60,'tick_us':40.}
        loaded=([np.array([]) for _ in range(60)],25000.,1800.,meta,{})
        entry={'id':'Base','path':str(self.root/'source')}
        with patch.object(observation,'load_recording',return_value=loaded):
            result=real_analysis.analyse_recording(Backend(),entry,5,self.root/'real')
        self.assertEqual(result['primary_target']['state'],'measured')
        self.assertTrue(result['primary_target']['eligible'])
        block={'block_index':4,'state':'measured','features':features,'anchored_bursts':4}
        target=real_analysis.primary_target([block],5,'UTSA05','Base')
        self.assertFalse(target['eligible'])

    def test_dimensioned_scalars_preserve_si_and_dimension(self):
        class Quantity(np.ndarray):
            def __new__(cls,v,dim):
                obj=np.asarray(v).view(cls);obj.dim=dim;return obj
        a=observation.canonical_scalar(Quantity(.001,'s'))
        b=observation.canonical_scalar(Quantity(.001,'V'))
        self.assertEqual(a['value'],.001)
        self.assertNotEqual(a['dim'],b['dim'])
        self.assertEqual(observation.canonical_scalar(np.array(3.))['value'],3.)

    def test_atomic_lock_refuses_active_owner_and_releases_by_token(self):
        lock=run_lock.acquire(self.root,'test')
        before=(self.root/'execution.lock').read_bytes()
        with self.assertRaises(run_lock.LockBusyError): run_lock.acquire(self.root,'duplicate')
        self.assertEqual(before,(self.root/'execution.lock').read_bytes())
        with self.assertRaises(run_lock.LockError): run_lock.release(self.root,'wrong')
        self.assertTrue(run_lock.release(self.root,lock['token']))

    def test_fingerprint_detects_reused_raw_change(self):
        first={'inputs':{},'config':{},'versions':{},'reused_raw':{'files':{'r/raw':{'sha256':'a'}}}}
        second={**first,'reused_raw':{'files':{'r/raw':{'sha256':'b'}}}}
        self.assertTrue(run_identity.compare_fingerprints(first,second))

    def test_pipeline_calls_explicit_training_and_mk1_artifact(self):
        text=(Path(__file__).parent/'lancio_pilota_v42.slurm').read_text()
        self.assertIn('--mk1-options "$params"',text)
        self.assertIn('--nsf-options "$options"',text)
        self.assertNotIn('--epoch-chunk',text)
        source=(Path(__file__).parent/'run_pipeline_pilota.py').read_text()
        self.assertIn('direct_training.train_fit(',source)
        self.assertNotIn('nsf_pilot_train.train_fit(',source)

    def test_deadline_always_exists_without_slurm(self):
        with patch.dict('os.environ',{},clear=True):
            self.assertEqual(lifecycle.effective_deadline(now=100.,started=100.),100.+11.5*3600)

    def test_training_identity_refuses_data_change(self):
        import direct_training
        data={k:{'theta':np.ones((2,28)),'features':np.ones((2,4)),
                 'row_id':np.arange(2)} for k in ['train','validation','test']}
        standard={'mean':np.zeros(4),'std':np.ones(4)}
        first=direct_training.training_identity(data,standard,'sha',direct_training.DEFAULTS)
        data['train']['features'][0,0]=2
        second=direct_training.training_identity(data,standard,'sha',direct_training.DEFAULTS)
        self.assertNotEqual(first['digest'],second['digest'])

    def test_cohort_worker_receives_original_mk1_for_both_options_and_simulator(self):
        import cohort_pipeline
        args=SimpleNamespace(mk1_options='ORIGINAL_MK1',prior='prior',prior_sha256='sha')
        command=cohort_pipeline.command_for(self.root,{'task':'row','mode':'new'},
                                            self.root,args,self.root/'cache')
        self.assertEqual(command[command.index('--options')+1],'ORIGINAL_MK1')
        self.assertEqual(command[command.index('--params')+1],'ORIGINAL_MK1')

    def test_ppc_controller_connects_sampling_plan_workers_and_census(self):
        import ppc_run
        import pandas as pd
        run=self.root/'run';(run/'real').mkdir(parents=True)
        target={'label':'UTSA05','features':dict(zip(fc.FEATURES_4,[5.,.2,.4,.25]))}
        (run/'real'/'inputs_summary.json').write_text('{}')
        (run/'real'/'support_gate.json').write_text(json.dumps({'eligible':[target],'skipped':[]}))
        for fit in ['fit1','fit2']:
            directory=run/'samples'/fit/'UTSA05';directory.mkdir(parents=True)
            frame=pd.DataFrame(np.ones((4,28)),columns=fc.THETA_NAMES)
            frame.insert(0,'sample_index',np.arange(4))
            frame.to_csv(directory/'samples_physical.csv',index=False)
        def execute_tasks(tasks,command_for,logs,**kwargs):
            out=[]
            for task,item in tasks:
                command=command_for(task,item)
                self.assertIn('--options',command)
                folder=run/'ppc'/'candidates'/task
                (folder/'status.json').write_text(json.dumps({'state':'analyzed'}))
                (folder/'analysis.json').write_text(json.dumps({'features':target['features']}))
                result={'task':task,'state':'ok','returncode':0,'elapsed_s':0.}
                kwargs['on_event'](task,result)
                out.append(result)
            return out
        args=SimpleNamespace(run=run,options='MK1',params='MK1',prior='p',prior_sha256='sha',
                             samples_root=run/'samples',fits=['fit1','fit2'],
                             seed_pairs=ppc_run.SIM_SEED_PAIRS,workers=1,
                             per_sim_walltime=10,report_reserve=10,
                             deadline_callback=lambda:time.time()+3000,
                             stop_callback=lambda:False)
        with patch.object(ppc_run.task_pool,'run_pool',side_effect=execute_tasks), \
             patch.object(ppc_run.plot_figures,'generate_all',return_value={
                 'rendered':16,'placeholders':0,'errors':{},'complete':True}):
            self.assertEqual(ppc_run.execute(args),0)
        result=json.loads((run/'ppc'/'ppc_report.json').read_text())
        self.assertEqual(result['tasks'],16)

if __name__=='__main__': unittest.main()
