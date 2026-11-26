from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import pickle
import signal
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import author_measure
import confronto_semplici as driver
import feature_contract as fc
import json_safe
import mk1_backend
import native_core as core
import report_semplici as report
import testsupport


class FixtureBase(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.spec = core.read(core.HERE / 'PROTOCOLLO.json')
    def tearDown(self):
        testsupport.cleanup(self.root)


class ContractTest(FixtureBase):
    def test_fixed_targets_pins_and_paired_seeds_plan32(self):
        self.assertEqual([(t['start_s'], t['duration_s'], t['n_channels']) for t in self.spec['targets']],
                         [(1020., 200.1, 60), (370., 200.1, 120)])
        self.assertEqual([len(t['raw_input_files']) for t in self.spec['targets']], [61, 121])
        plan = driver.make_plan(self.spec)
        self.assertEqual(len(plan), 32)
        self.assertEqual(len({p['key'] for p in plan}), 32)
        driver.setup_arms(self.root, self.spec)
        for target in self.spec['targets']:
            a = driver.checked_arm(self.root, self.spec, target['id'], 'originale')[1]
            b = driver.checked_arm(self.root, self.spec, target['id'], 'v42')[1]
            self.assertEqual(a['sampling'], b['sampling'])
            self.assertEqual(a['simulation_seed_pairs'], b['simulation_seed_pairs'])
            self.assertEqual(a['inputs'], b['inputs'])
            self.assertEqual(a['target_measurement'], 'original_authors_Demo2')
            self.assertEqual(b['target_measurement'], 'v42_MK1_frozen')
    def test_arm_protocol_change_is_rejected(self):
        driver.setup_arms(self.root, self.spec)
        target = self.spec['targets'][0]
        folder = driver.arm_folder(self.root, target['id'], 'originale')
        (folder / 'code/PROTOCOLLO.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(core.TrialError):
            driver.checked_arm(self.root, self.spec, target['id'], 'originale')
    def test_all_frozen_code_hashes_match(self):
        for name, digest in self.spec['frozen_copied_sha256'].items():
            self.assertEqual(core.sha(core.HERE / name), digest, name)
    def test_author_converter_keeps120_channels_including_empty(self):
        mods = {n: ModuleType(n) for n in ('automind', 'automind.utils', 'automind.utils.data_utils')}
        calls = []
        def converter(arrays, fs, label):
            calls.append((len(arrays), fs, label))
            return {label: {i: np.asarray(x)/fs for i, x in enumerate(arrays)}}
        mods['automind.utils.data_utils'].convert_spike_array_to_dict = converter
        with patch.dict(sys.modules, mods):
            data = author_measure.real_spikes([np.array([1.])] * 119 + [np.array([])], 25000., 200.1)
        self.assertEqual(calls, [(120, 25000., 'exc_spikes')])
        self.assertEqual(len(data['exc_spikes']), 120)
        self.assertEqual(len(data['exc_spikes'][119]), 0)
        self.assertEqual(data['t_end'], 200.1)


class MeasurementTest(FixtureBase):
    def fixture(self, index):
        target = self.spec['targets'][index]
        channels = [np.array([1., 4.])] * target['n_channels']
        options = self.root / 'options.pickle'
        options.write_bytes(pickle.dumps({'untouched': 42}))
        self.spec['inputs']['mk1_options']['path'] = str(options)
        driver.setup_arms(self.root, self.spec)
        t = np.arange(6000)*.001
        trace = {'t': t, 'rate': np.sin(t)+1, 'burst_times': np.array([2., 4.]), 'burst_heights': np.ones(2)}
        return target, channels, trace
    def test_two_inputs_receive_same_channels_but_keep_distinct_author_vectors(self):
        for index in (0, 1):
            target, channels, trace = self.fixture(index)
            original = dict(zip(fc.FEATURES_4, [9., .3, .5, .2]))
            v42 = dict(zip(fc.FEATURES_4, [4., .1, .2, .1]))
            def authors(spikes, params, folder):
                self.assertEqual(params, {'untouched': 42})
                np.savez_compressed(folder/'rate_trace.npz', **trace)
                return {'state': 'measured', 'features': original, 'detected': 2}, trace
            extract = lambda received, fs, duration: ({'state':'measured','features':v42,'burst':{'anchored':2}}, trace)
            with patch.object(driver.observation, 'load_recording', return_value=(channels, 25000., target['recording_duration_s'], {}, {})), \
                 patch.object(driver.observation, 'segment_channels', return_value=channels), \
                 patch.object(driver.author_measure, 'real_spikes', return_value={'t_end':200.1}), \
                 patch.object(driver.author_measure, 'measure', side_effect=authors), \
                 patch.object(mk1_backend, 'Backend', return_value=SimpleNamespace(extract=extract)):
                driver.prepare_real(self.root, self.spec, target)
            for arm, values in [('originale', original), ('v42', v42)]:
                folder = driver.arm_folder(self.root, target['id'], arm)
                self.assertEqual(core.read(folder/'target/target.json')['features'], values)
                self.assertEqual(core.read(folder/'arm_status.json')['state'], 'measured')
            self.assertTrue(core.read(self.root/'targets'/target['id']/'real/same_rate_check.json')['same_rate'])
            with np.load(self.root/'targets'/target['id']/'real/spikes_window.npz', allow_pickle=False) as z:
                self.assertEqual(len(z.files), target['n_channels'])
    def test_missing_official_features_only_blocks_that_arm(self):
        target, channels, trace = self.fixture(0)
        def authors(spikes, params, folder):
            np.savez_compressed(folder/'rate_trace.npz', **trace)
            return {'state':'insufficient_bursts','features':None,'detected':0}, trace
        with patch.object(driver.observation,'load_recording',return_value=(channels,25000.,1800.,{},{})), \
             patch.object(driver.observation,'segment_channels',return_value=channels), \
             patch.object(driver.author_measure,'real_spikes',return_value={'t_end':200.1}), \
             patch.object(driver.author_measure,'measure',side_effect=authors), \
             patch.object(mk1_backend,'Backend',return_value=SimpleNamespace(extract=lambda *a: (
                 {'state':'measured','features':dict(zip(fc.FEATURES_4,[4.,.1,.2,.1]))},trace))):
            driver.prepare_real(self.root,self.spec,target)
        self.assertEqual(core.read(driver.arm_folder(self.root,target['id'],'originale')/'arm_status.json')['state'],'target_not_conditionable')
        self.assertEqual(core.read(driver.arm_folder(self.root,target['id'],'v42')/'arm_status.json')['state'],'measured')
    def test_rate_difference_blocks_inference_for_both_arms(self):
        target, channels, trace = self.fixture(0)
        changed = dict(trace, rate=trace['rate']+1)
        record={'state':'measured','features':dict(zip(fc.FEATURES_4,[4.,.1,.2,.1]))}
        with patch.object(driver.observation,'load_recording',return_value=(channels,25000.,1800.,{},{})), \
             patch.object(driver.observation,'segment_channels',return_value=channels), \
             patch.object(driver.author_measure,'real_spikes',return_value={'t_end':200.1}), \
             patch.object(driver.author_measure,'measure',return_value=(record,trace)), \
             patch.object(mk1_backend,'Backend',return_value=SimpleNamespace(extract=lambda *a:(record,changed))):
            driver.prepare_real(self.root,self.spec,target)
        for arm in driver.ARMS:
            self.assertEqual(core.read(driver.arm_folder(self.root,target['id'],arm)/'arm_status.json')['state'],'technical_failure')


class CoordinatorTest(FixtureBase):
    def prepare(self, output, spec, target):
        for arm in driver.ARMS:
            state = 'target_not_conditionable' if target['id']=='sara_glut' and arm=='originale' else 'measured'
            driver.save_arm_status(driver.arm_folder(output,target['id'],arm),state=state)
    def sampling(self, output, spec, target, arm, *args):
        folder,value=driver.checked_arm(output,spec,target['id'],arm)
        frame=pd.DataFrame(np.ones((20,28)),columns=fc.THETA_NAMES)
        plan=core.plan_tasks(value,frame)
        json_safe.write_json(folder/'plan.json',plan)
        for item in plan: json_safe.write_json(folder/'tasks'/item['task']/'identity.json',item['identity'])
        driver.save_arm_status(folder,state='sampled')
    def pool(self, tasks, command, logdir, **kwargs):
        self.assertEqual(len(tasks),24)
        results=[]
        for key,item in tasks:
            folder=driver.arm_folder(self.root,item['target_id'],item['arm'])/'tasks'/item['task']
            state='early_stopped' if item['replicate']==0 else 'analyzed'
            json_safe.write_json(folder/'status.json',{'state':state})
            result={'task':key,'state':'failed' if getattr(self,'corrupt',False) else 'ok'}
            kwargs['on_event'](key,result);results.append(result)
        return results
    def test_one_blocked_arm_other_three_still_run_all24_cases(self):
        with patch.object(driver,'preflight'),patch.object(driver,'prepare_real',side_effect=self.prepare), \
             patch.object(driver,'run_sampling',side_effect=self.sampling),patch.object(driver.task_pool,'run_pool',side_effect=self.pool):
            self.assertEqual(driver.execute(self.root,self.spec,time.time()+60,lambda:False),'complete')
        rows=report.collect(self.root,self.spec)
        self.assertEqual(len(rows),32)
        self.assertEqual(sum(r['state']=='target_not_conditionable' for r in rows),8)
        self.assertEqual(sum(r['state']=='early_stopped' for r in rows),12)
    def test_failed_pool_cannot_be_accepted_even_with_stale_analyzed_status(self):
        self.corrupt=True
        with patch.object(driver,'preflight'),patch.object(driver,'prepare_real',side_effect=self.prepare), \
             patch.object(driver,'run_sampling',side_effect=self.sampling),patch.object(driver.task_pool,'run_pool',side_effect=self.pool):
            with self.assertRaises(core.TrialError):
                driver.execute(self.root,self.spec,time.time()+60,lambda:False)
    def test_sampling_timeout_is_technical_but_domain_rejection_is_not(self):
        driver.setup_arms(self.root,self.spec)
        target=self.spec['targets'][0]
        folder=driver.arm_folder(self.root,target['id'],'originale')
        with patch.object(driver.task_pool,'run_pool',return_value=[{'task':'sampling','state':'timeout'}]):
            driver.run_sampling(self.root,self.spec,target,'originale',time.time()+60,lambda:False)
        self.assertEqual(core.read(folder/'arm_status.json')['state'],'technical_failure')
        json_safe.write_json(folder/'sampling/sampling_outcome.json',{'state':'target_not_conditionable','reason':'savedtransform'})
        with patch.object(driver.task_pool,'run_pool',return_value=[{'task':'sampling','state':'ok'}]):
            driver.run_sampling(self.root,self.spec,target,'originale',time.time()+60,lambda:False)
        self.assertEqual(core.read(folder/'arm_status.json')['state'],'target_not_conditionable')
    def test_main_error_keeps32slots_archives_and_unlocks(self):
        signals={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM,getattr(signal,'SIGUSR1',signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()),patch.object(driver,'execute',side_effect=RuntimeError('fixture')), \
                 patch.object(report,'figures',return_value=[]):
                self.assertEqual(driver.main(['--output',str(self.root)]),2)
        finally:
            for s,h in signals.items():signal.signal(s,h)
        self.assertEqual(len(core.read(self.root/'summary.json')['rows']),32)
        self.assertTrue((self.root/self.spec['archive_name']).is_file())
        self.assertFalse((self.root/'execution.lock').exists())
    def test_nonstarted_second_target_keeps_its_own_declared_seeds(self):
        rows=report.collect(self.root,self.spec)
        row=next(r for r in rows if r['target_id']=='ipsc_div20' and r['task']=='circuito01_seme1')
        self.assertEqual(row['random_seed'],self.spec['targets'][1]['seed_pairs'][0][0])


class ReportTest(FixtureBase):
    def test_late_anchor_never_falls_back_to_initial_transient(self):
        trace={'t':np.arange(200100)*.001,'rate':np.ones(200100),'burst_times':np.array([1.,22.,59.])}
        self.assertIsNone(report.first_late(trace))
        trace['burst_times']=np.array([1.,22.,61.,90.])
        self.assertEqual(report.first_late(trace),61.)
    def test_53_figures_expected_if_all_arms_sampled_and_missing_one_invalidates_complete(self):
        driver.setup_arms(self.root,self.spec)
        for target in self.spec['targets']:
            for arm in driver.ARMS:
                folder=driver.arm_folder(self.root,target['id'],arm)
                driver.save_arm_status(folder,state='sampled')
                (folder/'target').mkdir()
                np.savez_compressed(folder/'target/rate_trace.npz',t=np.arange(10.)*.001,rate=np.ones(10),burst_times=np.array([]),burst_heights=np.array([]))
        expected=report.figure_plan(self.root,self.spec)
        self.assertEqual(len(expected),53)
        for name in expected[:-1]:
            p=self.root/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b'plotfixture')
        json_safe.write_json(self.root/'run_status.json',{'state':'complete','exit_code':0})
        with patch.object(report,'figures',return_value=expected[:-1]): report.generate(self.root,self.spec)
        self.assertEqual(core.read(self.root/'run_status.json')['state'],'science_complete_report_incomplete')
    def test_post20_diagnostic_does_not_mutate_saved_anchors_or_count_initial_transient_as_recurrence(self):
        anchors=np.array([1.,31.,39.,47.,55.])
        trace={'burst_times':anchors}
        result=report.intervals_diagnostic(trace)
        self.assertEqual(result['events'],5);self.assertEqual(result['events_after20'],4)
        self.assertEqual(result['mean_IBI_after20'],8.);self.assertEqual(result['CV_after20'],0.)
        np.testing.assert_array_equal(trace['burst_times'],anchors)


if __name__=='__main__': unittest.main(verbosity=2)
