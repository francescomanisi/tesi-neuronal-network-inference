"""Integration tests on artificial fixtures, not scientific simulations."""
from contextlib import nullcontext
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd
import corpus
import corpus_report
import contratto5 as c5
import driver_compare as driver
import extended_cohort as cohort
import feature_contract as fc
import json_safe
import native_core as core
import trainer5
import v43_extractors as extract


class ExtendedContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='v43_extended_',dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root=Path(self.tmp.name)

    def tearDown(self): self.tmp.cleanup()

    def table(self,n=25,changes=None):
        theta=np.tile(np.linspace(.1,.9,28),(n,1))+np.arange(n)[:,None]*1e-5
        frame=pd.DataFrame(theta,columns=fc.THETA_NAMES)
        frame['params_settings.random_seed']=np.arange(n,dtype=float)+11
        frame['params_settings.batch_seed']=np.arange(n)+111
        frame['params_settings.sim_time']=200.1
        frame['params_analysis.early_stopped']=False
        for name,value in zip(fc.FEATURES_4,[10.,.3,.4,.2]): frame[name]=value
        for i in range(n): frame.loc[i,'burst_interval_cv']=[.02,.1,.3,.8][i%4]
        if changes: changes(frame)
        path=self.root/'training.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('training/MK1_summary_training_all.csv',frame.to_csv(index=False))
        table={'zip':str(path),'sha256':core.sha(path),'member':'training/MK1_summary_training_all.csv'}
        return table

    def config(self,table,budget=5):
        return {'base':str(self.root),'training_table':table,'raw_search_roots':[str(self.root/'saved')],
                'max_new_simulations':budget,'selection_seed':123,'audit_trace_count':2}

    def save_raw_identity(self,row):
        folder=self.root/'saved'/('riga_%07d'%row['row_id']); folder.mkdir(parents=True)
        identity={k:row[k] for k in ('row_id','theta','random_seed','batch_seed','split')}
        identity['mode']='new'; json_safe.write_json(folder/'identity.json',identity)
        for n in ['simulation_raw.pickle','params_input.pickle']: (folder/n).write_bytes(b'ARTIFICIAL FIXTURE, NEVER UNPICKLED')
        return folder

    def test_streaming_all_rows_beyond1024_and_invalid_metadata_preserves_ids(self):
        def change(f):
            f.loc[0,'params_analysis.early_stopped']=True
            f.loc[1,'params_settings.random_seed']=2.5
            f.loc[2,'params_settings.sim_time']=100
            f.loc[3,'burst_interval_cv']=np.nan
        table=self.table(1507,change)
        db,info=corpus.index_table(self.root/'out',table)
        self.assertEqual(info['counts']['rows_read'],1507)
        self.assertEqual(info['counts']['eligible_metadata'],1504)
        conn=corpus.connect(db)
        self.assertEqual(conn.execute('SELECT MIN(id),MAX(id) FROM rows').fetchone()[:],(4,1507))
        self.assertIn('missing',conn.execute('SELECT stratum FROM rows WHERE id=4').fetchone()[0]); conn.close()
        self.assertEqual(corpus.index_table(self.root/'out',table)[1],info)

    def test_quotas_cover_rare_strata_and_cap_budget(self):
        self.assertEqual(corpus.quotas({'a':1,'b':2,'c':100},6),{'a':1,'b':2,'c':3})
        self.assertEqual(sum(corpus.quotas({'a':10000,'b':10000},8192).values()),8192)
        self.assertEqual(sum(corpus.quotas({'a':1,'b':2},8192).values()),3)

    def test_selection_is_deterministic_and_weights_recover_stratum_totals(self):
        table=self.table(83); db,_=corpus.index_table(self.root/'out',table); conn=corpus.connect(db)
        a,meta=corpus.select_missing(conn,{1,2},13,456)
        b,_=corpus.select_missing(conn,{1,2},13,456)
        self.assertEqual(a,b); self.assertEqual(len(a),13)
        self.assertFalse({1,2}&{x['row_id'] for x in a})
        for s,n in meta['missing_counts'].items():
            subset=[x for x in a if x['stratum']==s]
            if subset: self.assertAlmostEqual(sum(x['sample_weight'] for x in subset),n)
        self.assertEqual(corpus.select_missing(conn,{},0,1)[0],[]); conn.close()

    def test_all_matching_reuses_beyond1024_plus_new_budget_and_frozen_resume(self):
        table=self.table(1110); out=self.root/'out'; db,_=corpus.index_table(out,table)
        conn=corpus.connect(db)
        for record in conn.execute('SELECT * FROM rows WHERE id<=1100'):
            self.save_raw_identity(corpus.decoded(record))
        conn.close(); cfg=self.config(table,3)
        plan=corpus.prepare(out,cfg)
        self.assertEqual(len(plan),1103)
        self.assertEqual(sum(i['identity']['mode']=='reuse' for i in plan),1100)
        self.assertEqual(sum(i['identity']['mode']=='new' for i in plan),3)
        self.assertEqual(corpus.prepare(out,cfg),plan)
        (Path(plan[0]['raw']['path'])).write_bytes(b'tampered')
        with self.assertRaises(core.TrialError): corpus.prepare(out,cfg)

    def test_discovery_rejects_wrong_seeds_and_ignores_model_directories(self):
        table=self.table(); out=self.root/'out'; db,_=corpus.index_table(out,table)
        conn=corpus.connect(db); row=corpus.decoded(conn.execute('SELECT * FROM rows WHERE id=1').fetchone())
        folder=self.save_raw_identity(row)
        identity=core.read(folder/'identity.json'); identity['random_seed']+=1
        json_safe.write_json(folder/'identity.json',identity)
        found,report=corpus.discover(conn,[str(self.root/'saved')],out,self.root)
        self.assertEqual(found,{})
        self.assertEqual(report['counts']['metadata_mismatch'],1)
        with self.assertRaises(core.TrialError): corpus.discover(conn,[str(self.root.parent)],out,self.root)
        conn.close()

    def test_frozen_v43_backend_calls_only_its_full_detector(self):
        b=extract.V43Backend.__new__(extract.V43Backend)
        with patch.object(extract.detector_v43,'detect',return_value='fixture') as call:
            self.assertEqual(b.events(['fixture'],200.1),'fixture')
        call.assert_called_once_with(['fixture'],200.1)
        self.assertEqual(c5.MEASUREMENT_METHODS,('originale','v43'))
        spec,cfg=driver.configuration()
        self.assertEqual(len(cfg['arms'])*len(spec['targets'])*cfg['sampling']['keep'],80)
        self.assertEqual(cfg['max_new_simulations'],8192)

    def test_height_diagnostic_does_not_veto_valid_four_inputs(self):
        rec={'state':'measured','features':dict(zip(c5.FEATURES_4,[10.,.3,.4,.2]))}
        trace={'burst_times':np.array([1.,5.,9.]),'burst_heights':np.array([np.nan]*3)}
        result=extract.with_valid4(rec,trace)
        self.assertTrue(result['valid4']); self.assertFalse(result['valid5'])

    def test_two_extractors_share_rate_and_refuse_mismatch(self):
        rec={'state':'measured','features':dict(zip(c5.FEATURES_4,[10.,.3,.4,.2])),
             'detection':{'v42_total':3}}
        trace={'t':np.array([0.,1.,2.]),'rate':np.array([0.,1.,0.]),
               'burst_times':np.array([0.,1.,2.]),'burst_heights':np.ones(3)}
        class Backend:
            def __init__(self,*_): pass
            def extract(self,*_): return deepcopy(rec),deepcopy(trace)
        with patch.object(extract.author_measure,'real_spikes',return_value={}), \
             patch.object(extract.author_measure,'measure',return_value=(deepcopy(rec),deepcopy(trace))), \
             patch.object(extract,'V43Backend',Backend):
            results=extract.measure_all([],25000.,200.1,{},self.root/'good','fixture')
        self.assertEqual(set(results),{'originale','v43'})
        self.assertTrue(results['v43']['valid4'])
        changed=deepcopy(trace);changed['rate'][1]=2.
        with patch.object(extract.author_measure,'real_spikes',return_value={}), \
             patch.object(extract.author_measure,'measure',return_value=(deepcopy(rec),changed)), \
             patch.object(extract,'V43Backend',Backend),self.assertRaises(ValueError):
            extract.measure_all([],25000.,200.1,{},self.root/'bad','fixture')

    def test_weighted_nll_uses_weights_not_plain_mean(self):
        class Net:
            def eval(self): pass
            def log_prob(self,theta,context): return np.asarray(theta[:,0])
        fake=SimpleNamespace(no_grad=nullcontext,isfinite=np.isfinite)
        theta=np.array([[1.],[3.],[8.]]); weights=np.array([1.,2.,7.])
        actual=trainer5.mean_nll(Net(),theta,theta,fake,2,weights)
        self.assertAlmostEqual(actual,-6.3)
        self.assertNotEqual(actual,trainer5.mean_nll(Net(),theta,theta,fake,2))

    def test_sampling_weights_change_resume_identity(self):
        data={'train':{'theta':np.ones((3,28)),'features':np.ones((3,4)),
                       'row_id':np.arange(3),'weights':np.ones(3)}}
        before=trainer5.data_fingerprints(data)
        data['train']['weights'][0]=2
        self.assertNotEqual(before,trainer5.data_fingerprints(data))

    def test_completion_detects_result_tampering(self):
        folder=self.root/'remeasured/riga_0000001';folder.mkdir(parents=True)
        item={'task':'riga_0000001','identity':{'row_id':1}}
        json_safe.write_json(folder/'task_spec.json',item)
        cohort.write_complete(folder,item,{'state':'outside_prior'},[])
        self.assertTrue(cohort.complete(self.root,item))
        json_safe.write_json(folder/'result.json',{'state':'measured'})
        with self.assertRaises(core.TrialError): cohort.complete(self.root,item)

    def test_stage_allows_original_failure_but_blocks_missing_results(self):
        plan=[]
        for i in range(9):
            theta=(np.arange(28)+i*.1).tolist(); split=fc.split_of(theta)
            item={'task':'riga_%07d'%(i+1),'identity':{'row_id':i+1,'theta':theta,'split':split,'mode':'new',
                     'random_seed':i+1,'batch_seed':i+101},'sample_weight':i+1.,'stratum':'fixture',
                  'original_features':[10.,.3,.4,.2]}
            folder=self.root/'remeasured'/item['task']; folder.mkdir(parents=True)
            json_safe.write_json(folder/'task_spec.json',item)
            values=dict(zip(c5.FEATURES_5,[10.,.3,.4,.2,None]))
            measured={'v43':{'state':'measured','valid4':True,'valid5':False,'detected':4,'features':values},
                      'originale':{'state':'insufficient_bursts','valid4':False,'detected':1,'features':{}}}
            cohort.write_complete(folder,item,{'state':'measured','identity_ok':True,'measurements':measured},[])
            plan.append(item)
        with patch.object(corpus_report,'generate'):
            cohort.stage(self.root,plan,{'train':0,'validation':0,'test':0})
        self.assertEqual(core.read(self.root/'staged/stage_report.json')['accepted_v43'],9)
        with np.load(self.root/'staged/v43/train.npz') as z:
            self.assertTrue(np.isnan(z['features'][:,-1]).all()); self.assertIn('weights',z.files)
        (self.root/'remeasured'/plan[0]['task']/'complete.json').unlink()
        with patch.object(corpus_report,'generate'),self.assertRaises(core.TrialError):
            cohort.stage(self.root,plan,{'train':0,'validation':0,'test':0})

    def test_real_subprocess_pool_completes_and_propagates_failure(self):
        driver.checked_pool([('a',0)],lambda *_:[sys.executable,'-c','print("technical fixture")'],
                            self.root/'pool',1,time.time()+20,lambda:False,10)
        with self.assertRaises(core.TrialError):
            driver.checked_pool([('b',0)],lambda *_:[sys.executable,'-c','raise SystemExit(3)'],
                                self.root/'failed',1,time.time()+20,lambda:False,10)

    def test_pool_aborts_pending_work_after_technical_failure(self):
        marker=self.root/'must_not_start'
        def command(key,_):
            code='raise SystemExit(3)' if key=='bad' else 'from pathlib import Path;Path('+repr(str(marker))+').touch()'
            return [sys.executable,'-c',code]
        with self.assertRaises(core.TrialError):
            driver.checked_pool([('bad',0),('pending',0)],command,self.root/'abort',1,time.time()+20,lambda:False,10)
        self.assertFalse(marker.exists())

    def test_reuse_failure_prevents_new_simulations(self):
        spec,cfg=driver.configuration()
        plan=[{'task':'riga_0000001','identity':{'mode':'reuse'}},
              {'task':'riga_0000002','identity':{'mode':'new'}}]
        calls=[]
        def pool(tasks,*args):
            calls.append([key for key,_ in tasks]); raise core.TrialError('fixture raw mismatch')
        with patch.object(cohort,'prepare',return_value=plan),patch.object(cohort,'complete',return_value=False), \
             patch.object(cohort,'stage',return_value=self.root/'staged'),patch.object(driver,'checked_pool',side_effect=pool), \
             self.assertRaises(core.TrialError):
            driver.phase_cohort(self.root,cfg,time.time()+20,lambda:False)
        self.assertEqual(calls,[['riga_0000001']])


if __name__=='__main__': unittest.main()
