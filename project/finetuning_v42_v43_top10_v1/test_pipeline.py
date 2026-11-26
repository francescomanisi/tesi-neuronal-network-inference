"""Integration regressions for the four-arm job; fixtures are not scientific results."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import tarfile
import time
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import compare_extractors as extract
import compare_cohort
import contratto5 as c5
import driver_compare as driver
import feature_contract as fc
import json_safe
import lancia_confronto
import native_core as core
import regression_gate
import report5
import transient_diagnostics as transient

HERE=Path(__file__).resolve().parent


class PipelineContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='v42_v43_test_',dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root=Path(self.tmp.name)

    def tearDown(self): self.tmp.cleanup()

    def test_real_pool_success_and_failure_return_list(self):
        tasks=[('a',0),('b',0)]
        driver.checked_pool(tasks,lambda key,_:[sys.executable,'-c','print("fixture '+key+'")'],
            self.root/'pool',2,time.time()+30,lambda:False,20)
        records=core.read(self.root/'pool/pool_results.json')
        self.assertIsInstance(records,list)
        self.assertEqual([x['task'] for x in records],['a','b'])
        with self.assertRaises(core.TrialError):
            driver.checked_pool([('bad',0)],lambda *_:[sys.executable,'-c','raise SystemExit(3)'],
                self.root/'failure',1,time.time()+30,lambda:False,20)

    def test_four_arm_plan_has_160_slots_and_paired_new_seeds(self):
        spec,cfg=driver.configuration()
        self.assertEqual(cfg['arms'],list(c5.ARMS))
        self.assertEqual(cfg['sampling']['keep']*len(cfg['arms'])*len(spec['targets']),160)
        self.assertEqual([c5.is_control(a) for a in cfg['arms']],[True,True,False,False])
        for target in spec['targets']:
            pair=target['seed_pairs'][cfg['simulation']['primary_seed_index']]
            self.assertNotIn(pair,target['seed_pairs'][:2])
            sets=[]
            for arm in cfg['arms']:
                frame=pd.DataFrame(np.full((20,28),.5),columns=fc.THETA_NAMES)
                value=dict(sampling={'simulated_rows':20},simulation_seed_pairs=[pair],n_simulations=20,conditioning_arm=arm)
                plan=core.plan_tasks(value,frame)
                sets.append([(x['random_seed'],x['batch_seed']) for x in plan])
            self.assertTrue(all(s==sets[0] for s in sets))
            self.assertEqual(len(set(sets[0])),20)

    def test_common_cohort_requires_both_detectors_and_keeps_legacy_invalid_as_diagnostic(self):
        plan=[]
        for i in range(6):
            task='riga_%07d'%i
            ident=dict(row_id=i,theta=(np.arange(28)+i*.01).tolist(),split=('train','validation','test')[i%3])
            plan.append(dict(task=task,identity=ident))
            measurements={m:dict(state='measured',valid5=True,detected=4,
                features=dict(zip(c5.FEATURES_5,[10.,.3,.4,.2,4.]))) for m in c5.MEASUREMENT_METHODS}
            measurements['originale']=dict(state='insufficient_bursts',valid5=False,detected=1)
            if i==3: measurements['v43']['valid5']=False
            json_safe.write_json(self.root/'remeasured'/task/'result.json',
                dict(state='measured',identity_ok=True,measurements=measurements))
        compare_cohort.stage(self.root,plan,dict(train=1,validation=1,test=1))
        self.assertEqual(core.read(self.root/'staged/stage_report.json')['accepted_common'],5)
        for split in ('train','validation','test'):
            with np.load(self.root/'staged/v42'/(split+'.npz')) as a,np.load(self.root/'staged/v43'/(split+'.npz')) as b:
                self.assertTrue(np.array_equal(a['theta'],b['theta']))
                self.assertTrue(np.array_equal(a['row_id'],b['row_id']))

    def fixture_extract(self,changed_rate=False):
        features=dict(zip(c5.FEATURES_4,[10.,.3,.4,.2]))
        trace=dict(t=np.arange(3.),rate=np.array([0.,1.,0.]),burst_times=np.array([0.,1.,2.]),burst_heights=np.ones(3))
        rec=dict(state='measured',features=features,detection={'v42_total':3},provenance={})
        parent_records={'originale':deepcopy(rec),'v42':deepcopy(rec)}
        def parent(trains,fs,duration,params,folder,options):
            p=Path(folder)/'v42';p.mkdir(parents=True)
            np.savez_compressed(p/'rate_trace.npz',**trace)
            return deepcopy(parent_records)
        third_trace=deepcopy(trace)
        if changed_rate:third_trace['rate'][1]+=1e-12
        class Backend:
            def __init__(self,*_):pass
            def extract(self,*_):return deepcopy(rec),deepcopy(third_trace)
        return parent,Backend,parent_records

    def test_third_extractor_preserves_old_results_and_rejects_rate_mismatch(self):
        parent,Backend,old=self.fixture_extract()
        with patch.object(extract.frozen,'measure_both',side_effect=parent),patch.object(extract,'V43Backend',Backend):
            result=extract.measure_all([np.array([])],25000.,200.1,{},self.root/'ok','fixture')
        self.assertEqual(result['v42'],old['v42'])
        self.assertIn('v43_total',result['v43']['detection'])
        self.assertNotIn('v42_total',result['v43']['detection'])
        self.assertTrue(core.read(self.root/'ok/measurement_context.json')['same_rate_verified'])
        parent,Backend,_=self.fixture_extract(True)
        with patch.object(extract.frozen,'measure_both',side_effect=parent),patch.object(extract,'V43Backend',Backend):
            with self.assertRaises(ValueError):
                extract.measure_all([],25000.,200.1,{},self.root/'bad','fixture')

    def test_frozen_v43_events_are_called_without_filter_intersection(self):
        backend=extract.V43Backend.__new__(extract.V43Backend)
        marker={'events':[{'peak_s':1.}]}
        with patch.object(extract.detector_v43,'detect',return_value=marker) as detect:
            self.assertIs(backend.events(['fixture'],200.1),marker)
        detect.assert_called_once_with(['fixture'],200.1)

    def test_regression_gate_detects_count_anchor_threshold_and_feature_changes(self):
        expected=core.read(HERE/'REGRESSION.json')[0]['measurements']['v43']
        regression_gate.compare(deepcopy(expected),expected)
        for field in ['count','anchor','threshold','feature']:
            changed=deepcopy(expected)
            if field=='count':changed['detected']+=1
            if field=='anchor':changed['burst']['times_s'][0]+=.01
            if field=='threshold':changed['detection']['P_threshold_short']*=1.01
            if field=='feature':changed['features']['burst_interval_cv']*=1.01
            with self.assertRaises(core.TrialError):regression_gate.compare(changed,expected)

    def test_post20_excludes_crossing_interval_and_is_not_ranking_input(self):
        p=self.root/'trace.npz'
        np.savez_compressed(p,burst_times=np.array([1.,19.,21.,31.,41.]))
        result=transient.summarize(p)
        self.assertEqual(result['n_after20'],3)
        self.assertEqual(result['IBI_after20'],10.)
        self.assertEqual(result['CV_after20'],0.)
        self.assertFalse(result['used_for_training_or_ranking'])

    def test_no_candidate_is_fabricated_in_paired_page(self):
        spec,cfg=driver.configuration()
        text=report5.paired_pages(self.root,spec,cfg)
        self.assertIn('AFFIANCATO_sara_glut_fine_tuning.html',text)
        page=(self.root/'AFFIANCATO_sara_glut_fine_tuning.html').read_text()
        self.assertIn('non necessariamente lo stesso circuito',page)
        self.assertIn('Nessun candidato valido',page)
        self.assertNotIn('<img',page)

    def test_resume_does_not_count_or_export_stale_rank_images(self):
        spec,cfg=driver.configuration()
        json_safe.write_json(self.root/'code/JOB_ALTEZZA.json',cfg)
        json_safe.write_json(self.root/'run_status.json',dict(state='failed_or_partial',exit_code=2))
        stale=self.root/'targets/sara_glut/arms/official_v42/GALLERIA_TOP10/rango_vecchio.png'
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b'TECHNICAL OLD FIXTURE'*100)
        with patch.object(report5,'comparison_figure',return_value=None):
            report5.generate(self.root,spec,cfg)
        figures=core.read(self.root/'figure_status.json')
        self.assertEqual(figures['errors'],[])
        self.assertEqual(figures['expected_gallery_png'],0)
        self.assertEqual(figures['unreferenced_old_gallery_png'],1)
        report5.archive(self.root,cfg)
        with tarfile.open(self.root/cfg['archive_name']) as archive:
            self.assertFalse(any(n.endswith('rango_vecchio.png') for n in archive.getnames()))
        self.assertTrue(stale.is_file())

    def test_silent_missing_figures_cannot_report_success(self):
        spec,cfg=driver.configuration()
        json_safe.write_json(self.root/'run_status.json',dict(state='complete',exit_code=0))
        real=dict(zip(c5.FEATURES_5,[10.,.3,.4,.2,4.]))
        row=dict(candidate=1,fit_rank=1,fit_rank_D5=1,state='analyzed',identity_ok=True,
            task='circuito01_seme1',D4=0.,D5=0.,height_ratio_sim_over_real=1.,
            sim_CV_after20=.3,real_CV_after20=.3,sim_n_after20=10,real_n_after20=10)
        row.update({'sim_'+n:v for n,v in real.items()})
        with patch.object(report5,'collect',return_value=([row],[row],real)), \
             patch.object(report5,'comparison_figure',return_value=None), \
             patch.object(report5,'render',return_value='<p>artificial missing-render fixture</p>'), \
             patch.object(report5,'cross_reference'):
            report5.generate(self.root,spec,cfg)
        self.assertEqual(core.read(self.root/'run_status.json')['exit_code'],2)
        self.assertEqual(core.read(self.root/'run_status.json')['state'],'failed_or_partial')
        self.assertIn('REPORT INCOMPLETO',(self.root/'APRI_QUI.html').read_text())
        self.assertNotIn('Stato job: complete',(self.root/'APRI_QUI.html').read_text())

    def test_launcher_submits_exactly_one_job_and_refuses_duplicate_name(self):
        spec,cfg=driver.configuration()
        spec,cfg=deepcopy(spec),deepcopy(cfg)
        cfg['base']=str(self.root/'base')
        cfg['source_run']=str(self.root/'source')
        for relative in cfg['source_pins']:
            path=Path(cfg['source_run'])/relative
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b'fixture source - not executed')
            cfg['source_pins'][relative]=core.sha(path)
        for name,item in spec['inputs'].items():
            path=self.root/(name+'.fixture')
            path.write_bytes(b'fixture input - not deserialized')
            item.update(path=str(path),sha256=core.sha(path))
        raw=cfg['raw_cohort']
        raw.update(run=str(self.root/'pilot'),staged=str(self.root/'pool'))
        for relative in raw['pins']:
            path=Path(raw['run'])/relative
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture source')
            raw['pins'][relative]=core.sha(path)
        for name in raw['staged_pins']:
            path=Path(raw['staged'])/name
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture staged source')
        calls=[]
        def launch(command,**kwargs):
            calls.append(command)
            if command[0]=='squeue':return subprocess.CompletedProcess(command,0,'','')
            self.assertEqual(command[0],'sbatch')
            return subprocess.CompletedProcess(command,0,'900001\n','')
        with patch.object(driver,'configuration',return_value=(spec,cfg)), \
             patch.object(lancia_confronto.subprocess,'run',side_effect=launch):
            self.assertEqual(lancia_confronto.main([]),0)
        commands=[c for c in calls if c[0]=='sbatch']
        self.assertEqual(len(commands),1)
        self.assertIn('--cpus-per-task=16',commands[0])
        self.assertEqual(len(list((Path(cfg['base'])/cfg['run_parent']).glob('*/LAUNCH_JOB_ID.txt'))),1)
        with patch.object(driver,'configuration',return_value=(spec,cfg)), \
             patch.object(lancia_confronto.subprocess,'run',return_value=
                subprocess.CompletedProcess(['squeue'],0,cfg['job_name']+'\n','')) as run:
            self.assertEqual(lancia_confronto.main([]),2)
        self.assertEqual(run.call_count,1)


if __name__=='__main__':unittest.main()
