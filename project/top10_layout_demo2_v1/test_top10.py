import csv
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys
from types import ModuleType
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import feature_contract as fc
import json_safe
import native_core as core
import top10_driver as driver
import top10_figures as figures
import top10_report as report
import testsupport


class Top10(unittest.TestCase):
    def setUp(self):
        self.root=testsupport.temporary_directory()
        self.spec,self.cfg=driver.configuration()
    def tearDown(self):
        testsupport.cleanup(self.root)
    def fixture(self):
        source=self.root/'source';source.mkdir()
        cfg=deepcopy(self.cfg);cfg.update(source_run=str(source),source_pins={})
        def save(relative,payload):
            path=source/relative;json_safe.write_json(path,payload)
            cfg['source_pins'][relative]=core.sha(path)
        frame=pd.DataFrame([{**dict.fromkeys(fc.THETA_NAMES,float(i+1)),'infer.log_prob':float(20-i)} for i in range(20)])
        for target in self.spec['targets']:
            for arm in ('originale','v42'):
                prefix='targets/'+target['id']+'/arms/'+arm+'/'
                sf=source/prefix/'sampling/samples_physical.csv';sf.parent.mkdir(parents=True,exist_ok=True)
                frame.to_csv(sf,index=False);cfg['source_pins'][sf.relative_to(source).as_posix()]=core.sha(sf)
                plan=core.plan_tasks(driver.plan_value(self.spec,cfg,target,arm),frame)
                for item in plan[:4]:save(prefix+'tasks/'+item['task']+'/identity.json',item['identity'])
        return cfg
    def test_primary_seed20_not_best_replicate_and_reuse16(self):
        cfg=self.fixture();out=self.root/'out';out.mkdir()
        plan=driver.prepare(out,self.spec,cfg)
        self.assertEqual(len(plan),80);self.assertEqual(sum(r['reuse'] for r in plan),16)
        self.assertEqual(len({r['key'] for r in plan}),80)
        self.assertTrue(all(r['replicate']==0 for r in plan))
        self.assertEqual(plan[19]['random_seed'],202610181+1900)
        self.assertTrue(all('seme1' in r['task'] for r in plan))
    def test_source_tampering_and_path_escape_rejected(self):
        cfg=self.fixture();relative=next(iter(cfg['source_pins']))
        driver.source_file(cfg,relative)
        (Path(cfg['source_run'])/relative).write_text('tampered',encoding='utf-8')
        with self.assertRaises(core.TrialError):driver.source_file(cfg,relative)
        with self.assertRaises(core.TrialError):driver.source_file(cfg,'../outside')
    def test_prepare_refuses_seed_replacement(self):
        cfg=self.fixture();relative=next(x for x in cfg['source_pins'] if x.endswith('identity.json'))
        path=Path(cfg['source_run'])/relative
        identity=core.read(path);identity['random_seed']+=1
        json_safe.write_json(path,identity);cfg['source_pins'][relative]=core.sha(path)
        out=self.root/'out';out.mkdir()
        with self.assertRaises(core.TrialError):driver.prepare(out,self.spec,cfg)
    def test_log_score_ranks_after_simulation_not_density_and_excludes_invalid(self):
        target=dict(zip(fc.FEATURES_4,[10.,.2,.5,.3]))
        different=target.copy();different[fc.FEATURES_4[0]]=100.
        self.assertAlmostEqual(report.score(different,target),1.)
        self.assertIsNone(report.score(dict.fromkeys(fc.FEATURES_4,0),target))
        rows=[{'candidate':1,'state':'analyzed','identity_ok':True,'score_own':1.,'fit_rank':None},
              {'candidate':20,'state':'analyzed','identity_ok':True,'score_own':.1,'fit_rank':None},
              {'candidate':2,'state':'early_stopped','identity_ok':True,'score_own':0.,'fit_rank':None}]
        self.assertEqual([r['candidate'] for r in report.rank(rows)],[20,1])
        with self.assertRaises(ValueError):report.rank([rows[0],rows[0]])
    def test_minmax_preserves_narrow_peak_and_negative_extreme(self):
        t=np.arange(100000)*.001;y=np.zeros(len(t));y[12345]=700;y[87654]=-3
        a,b=figures.minmax(t,y)
        self.assertEqual(max(b),700);self.assertEqual(min(b),-3)
        self.assertTrue(np.all(np.diff(a)>0));self.assertLessEqual(len(a),2402)
    def test_panels_share_scale_keep_time_and_include_empty_raster_rows(self):
        t=np.arange(0,200.1,.01)
        trace={'t':t,'rate':np.exp(-((t-65)/.3)**2),'burst_times':np.array([65.])}
        sim=dict(trace,rate=100*trace['rate'])
        panels=figures.build_panels(trace,sim,[np.array([]),np.array([65.])],
            [np.array([]),np.array([65.])],'burst')
        self.assertEqual(panels[2]['ylim'],panels[3]['ylim'])
        self.assertEqual(panels[0]['total_rows'],2)
        self.assertEqual(panels[0]['lines'][0][0],1)
        self.assertAlmostEqual(max(panels[2]['y']),100.)
        self.assertAlmostEqual(panels[0]['lines'][0][1][0],0.)
        self.assertEqual(len(figures.selected_rows(1000)),200)
    def test_preflight_failure_still_writes80_slot_report_and_archive(self):
        out=self.root/'out';out.mkdir()
        json_safe.write_json(out/'run_status.json',{'state':'failed_or_partial','exit_code':2,'reason':'raw missing'})
        report.generate(out,self.spec,self.cfg,png=False)
        rows=list(csv.DictReader(io.StringIO((out/'TUTTI_80_ESITI.csv').read_text(encoding='utf-8'))))
        self.assertEqual(len(rows),80);self.assertTrue(all(r['state']=='not_run' for r in rows))
        self.assertTrue((out/'APRI_QUI.html').is_file())
        report.archive(out,self.cfg)
        self.assertTrue((out/self.cfg['archive_name']).is_file())
    def test_render_failure_leaves_census_and_nonzero_readable_report(self):
        cfg=self.fixture();out=self.root/'out';out.mkdir();plan=driver.prepare(out,self.spec,cfg)
        first=plan[0];folder=driver.original.arm_folder(out,first['target_id'],first['arm'])
        features=dict(zip(fc.FEATURES_4,[10.,.2,.5,.3]))
        json_safe.write_json(folder/'target/target.json',{'features':features})
        tf=folder/'tasks'/first['task']
        json_safe.write_json(tf/'status.json',{'state':'analyzed'})
        json_safe.write_json(tf/'native_analysis.json',{'features':features,'detected':10})
        json_safe.write_json(tf/'identity_report.json',{'ok':True})
        json_safe.write_json(out/'run_status.json',{'state':'complete','exit_code':0})
        with patch.object(report,'render_candidate',side_effect=RuntimeError('render broke')):
            report.generate(out,self.spec,cfg,png=False)
        self.assertEqual(core.read(out/'run_status.json')['exit_code'],2)
        self.assertEqual(len(core.read(out/'figure_status.json')['errors']),1)
        self.assertIn('FIGURE NON DISPONIBILI',(folder/'GALLERIA_TOP10/APRI_QUI.html').read_text(encoding='utf-8'))
        self.assertEqual(len(list(csv.DictReader(io.StringIO((out/'TUTTI_80_ESITI.csv').read_text(encoding='utf-8'))))),80)
    def test_reuse_early_stop_is_preserved_without_resimulation(self):
        cfg=self.fixture();out=self.root/'out';out.mkdir();item=driver.prepare(out,self.spec,cfg)[0]
        source=Path(cfg['source_run'])
        prefix='targets/'+item['target_id']+'/arms/'+item['arm']+'/tasks/'+item['task']+'/'
        for name,data in [('simulation_raw.pickle',pickle.dumps({})),('params_input.pickle',pickle.dumps({})),
                          ('status.json',b'{"state":"early_stopped"}\n')]:
            path=source/(prefix+name);path.write_bytes(data);cfg['source_pins'][prefix+name]=core.sha(path)
        mods={n:ModuleType(n) for n in ('automind','automind.utils','automind.utils.data_utils')}
        opts=self.root/'opts.pickle';opts.write_bytes(pickle.dumps({}))
        spec=deepcopy(self.spec);spec['inputs']['mk1_options']={'path':str(opts),'sha256':core.sha(opts)}
        with patch.dict(sys.modules,mods),patch('prior_guard.load_prior',return_value=(None,None,None)),\
             patch.object(driver.cohort_task,'build_params',return_value={}),\
             patch.object(driver.observation,'parse_simulation_raw',return_value=(None,2.,{},'early_stopped')),\
             patch.object(driver.cohort_task,'identity_report',return_value={'ok':True}),\
             patch.object(core,'worker') as simulator,patch.object(driver,'export_spikes') as exporter:
            driver.reuse_task(out,spec,cfg,item)
            simulator.assert_not_called();exporter.assert_not_called()
        folder=driver.original.arm_folder(out,item['target_id'],item['arm'])/'tasks'/item['task']
        self.assertEqual(core.read(folder/'status.json')['state'],'early_stopped')
        self.assertFalse(core.read(folder/'reuse.json')['simulator_called'])
    def test_reuse_identity_failure_cannot_fall_through_to_simulator(self):
        cfg=self.fixture();out=self.root/'out';out.mkdir();item=driver.prepare(out,self.spec,cfg)[0]
        mods={n:ModuleType(n) for n in ('automind','automind.utils','automind.utils.data_utils')}
        pi=self.root/'prior.pickle';pi.write_bytes(b'prior')
        opts=self.root/'opts.pickle';opts.write_bytes(pickle.dumps({}))
        spec=deepcopy(self.spec);spec['inputs']['mk1_options']={'path':str(opts),'sha256':core.sha(opts)}
        raw=self.root/'raw.pickle';raw.write_bytes(pickle.dumps({}))
        original_source=driver.source_file
        def source(c,relative):
            if relative.endswith('simulation_raw.pickle') or relative.endswith('params_input.pickle'):return raw
            return original_source(c,relative)
        with patch.dict(sys.modules,mods),patch.object(driver,'source_file',side_effect=source),\
             patch('prior_guard.load_prior',return_value=(None,None,None)),\
             patch.object(driver.cohort_task,'build_params',return_value={}),\
             patch.object(driver.observation,'parse_simulation_raw',return_value=({},200.1,{},None)),\
             patch.object(driver.cohort_task,'identity_report',return_value={'ok':False}),\
             patch.object(core,'worker') as simulator:
            with self.assertRaises(core.TrialError):driver.reuse_task(out,spec,cfg,item)
            simulator.assert_not_called()
    def test_export_never_groups_units_or_loses_silent_series(self):
        spikes={'exc_spikes':{'a':np.array([1.]),'b':np.array([])},'inh_spikes':{'x':np.array([2.])},'t_end':200.1}
        driver.export_spikes(self.root,spikes,200.1)
        with np.load(self.root/'spikes_native.npz',allow_pickle=False) as data:
            self.assertEqual(len(data.files),2);self.assertEqual(len(data['unit_00001']),0)
            self.assertEqual(data['unit_00000'].tolist(),[1.])


if __name__=='__main__':unittest.main()
