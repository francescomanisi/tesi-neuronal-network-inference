"""Contratti e regressioni; i test non simulano risultati scientifici."""
from contextlib import ExitStack
import importlib.util
import json
import os
import pickle
import hashlib
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd
import campiona5
import compare_extract
import contratto5 as c5
import driver_compare as driver
import feature_contract as fc
import json_safe
import native_core as core
import report5
import trainer5
import transient_diagnostics
import stage5
import table_io
import recovery_import
import task_pool

HERE = Path(__file__).resolve().parent


class ComparisonContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='compare_altezza_', dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_two_arms_and_actual_feature_dimensions(self):
        self.assertEqual(list(c5.ARMS), ['csv4_v42', 'csv5_v42'])
        self.assertEqual([len(v) for v in c5.ARMS.values()], [4, 5])
        self.assertEqual(c5.METHOD['csv4_v42'], 'v43')
        self.assertEqual(c5.METHOD['csv5_v42'], 'v43')
        self.assertEqual(c5.MEASUREMENT_CONTRACT['conditioning_extractor'], 'v43')
        self.assertEqual(c5.MEASUREMENT_CONTRACT['ppc_extractor'], 'v43')
        # Identita dei fit importati: deve restare quella scritta nel job 147742.
        self.assertEqual(c5.ANALYSIS_CONTRACT['conditioning_extractor'], 'v42')
        self.assertEqual(c5.ANALYSIS_CONTRACT['training_extractor'],'original_authors_csv')
        self.assertTrue(c5.ANALYSIS_CONTRACT['mixed_extractor_exploratory'])
        for arm in c5.ARMS:
            p = __import__('nsf_builder').architecture_plan(len(c5.ARMS[arm]))
            self.assertIn('embedding', str(p).lower())

    def test_height_uses_all_anchored_peaks(self):
        rec = {'state': 'measured', 'features': dict(zip(c5.FEATURES_4, [10., .3, .4, .2]))}
        trace = {'burst_heights': np.array([2., 4., 12.]), 'burst_times': np.array([0., 10., 20.])}
        measured = compare_extract.add_height(rec, trace)
        self.assertEqual(measured['features'][c5.HEIGHT], 6.)
        self.assertTrue(measured['valid5'])
        self.assertNotIn(c5.HEIGHT, rec['features'])
        trace['burst_heights'] = np.array([2., np.nan, 12.])
        self.assertFalse(compare_extract.add_height(rec, trace)['valid5'])

    def test_two_anchors_excluded_from_common_training(self):
        rec = {'state': 'measured', 'features': dict(zip(c5.FEATURES_4, [10., .3, .4, .2]))}
        trace = {'burst_heights': np.array([2., 4.]), 'burst_times': np.array([1., 10.])}
        self.assertFalse(compare_extract.add_height(rec, trace)['valid5'])

    def test_density_guard(self):
        campiona5.validate_densities(np.array([-4., -1.]), 2)
        for values in ([np.nan, -1.], [np.inf, 0.], [[1., 2.]], [1.]):
            with self.assertRaises(ValueError):
                campiona5.validate_densities(values, 2)

    def test_support_and_identity_failures_never_green(self):
        self.assertEqual(report5.support_notice('supported')[0], 'ok')
        for state in ('invalid', 'not_supported', None):
            self.assertEqual(report5.support_notice(state)[0], 'bad')
        row = {'state': 'analyzed', 'identity_ok': True, 'sim_'+c5.HEIGHT: 2.}
        self.assertTrue(report5.eligible_value(row, c5.HEIGHT))
        row['identity_ok'] = False
        self.assertFalse(report5.eligible_value(row, c5.HEIGHT))
        row['identity_ok'] = True
        for value in (None, 0., -1., np.inf, np.nan):
            row['sim_'+c5.HEIGHT] = value
            self.assertFalse(report5.eligible_value(row, c5.HEIGHT))


    def test_scaler_fit_only_train_and_stable_data_identity(self):
        splits = {name: {'theta':np.ones((n,28)), 'row_id':np.arange(n),
                         'features':np.array([[10.+i,.2+i*.001,.3+i*.01,.1+i*.01,2.+i] for i in range(n)])}
                  for name,n in (('train',6),('validation',3),('test',3))}
        _, scaler = trainer5.prepare(splits,c5.FEATURES_5)
        four = {n: dict(b, features=b['features'][:,:4]) for n,b in splits.items()}
        _, scaler4 = trainer5.prepare(four,c5.FEATURES_4)
        self.assertEqual(scaler['mean'][:4], scaler4['mean'])
        self.assertEqual(scaler['std'][:4], scaler4['std'])
        before = trainer5.data_fingerprints(splits)
        splits['validation']['features'] *= 2
        _, other = trainer5.prepare(splits,c5.FEATURES_5)
        self.assertEqual(scaler,other)
        self.assertEqual(before['train'],trainer5.data_fingerprints(splits)['train'])
        self.assertNotEqual(before['validation'],trainer5.data_fingerprints(splits)['validation'])

    def test_incomplete_fit_is_not_a_completed_model(self):
        self.assertFalse(driver.complete_fit(self.root))
        json_safe.write_json(self.root/'fit_complete.json',{'training_complete':True,'stopped_by':'deadline','files':{}})
        with self.assertRaises(core.TrialError):
            driver.complete_fit(self.root)

    def test_collect_excludes_bad_identity_and_keeps_d5_rank(self):
        target={'id':'fixture'}
        folder=self.root/'targets/fixture/arms/csv5_v42'
        vals=dict(zip(c5.FEATURES_5,[10.,.3,.4,.2,4.]))
        pd.DataFrame([vals]).to_csv(_mkdir(folder/'target/author_all_features.csv'),index=False)
        plan=[]
        for i in range(3):
            task='circuito%02d_seme1'%(i+1);tf=folder/'tasks'/task
            plan.append({'task':task,'sample_row':i,'random_seed':i,'batch_seed':i})
            json_safe.write_json(tf/'status.json',{'state':'analyzed'})
            json_safe.write_json(tf/'identity_report.json',{'ok':i!=0})
            sim=dict(vals);sim[c5.HEIGHT]=40. if i==1 else 4.
            if i==2:
                sim[c5.FEATURES_4[0]] *= 10**.2
            pd.DataFrame([sim]).to_csv(tf/'author_all_features.csv',index=False)
            for name in driver.task_artifacts('analyzed'):
                path=tf/name
                if not path.is_file():
                    _mkdir(path).write_bytes(b'fixture, not executed')
            driver.write_dual_complete(tf,'analyzed')
        json_safe.write_json(folder/'plan.json',plan)
        rows,valid,_=report5.collect(self.root,target,'csv5_v42')
        self.assertIsNone(rows[0]['D4'])
        self.assertEqual(len(valid),2)
        self.assertEqual(rows[1]['D4'],0.)
        self.assertAlmostEqual(rows[1]['D5'],1.)
        self.assertEqual(rows[2]['fit_rank_D5'],1)
        self.assertEqual(valid[0]['candidate'],3)
        self.assertEqual(rows[1]['fit_rank_D4'],1)
        self.assertEqual(rows[1]['fit_rank'],2)

    def test_failure_report_censuses_all_80_without_inventing_results(self):
        cfg=core.read(HERE/'JOB_ALTEZZA.json');spec=core.read(HERE/'PROTOCOLLO.json')
        json_safe.write_json(self.root/'code/JOB_ALTEZZA.json',cfg)
        json_safe.write_json(self.root/'run_status.json',{'state':'failed_or_partial','exit_code':2})
        with patch.object(report5,'comparison_figure',return_value=None):
            report5.generate(self.root,spec,cfg)
        frame=pd.read_csv(self.root/'TUTTI_ESITI.csv')
        self.assertEqual(len(frame),80)
        self.assertTrue(frame['D4'].isna().all())
        self.assertEqual(frame['state'].unique().tolist(),['not_run'])
        text=(self.root/'APRI_QUI.html').read_text(encoding='utf-8')
        self.assertIn('failed_or_partial',text)
        self.assertIn('Supporto: None',text)
        self.assertIn('training sulle statistiche originali del CSV',text)
        self.assertIn('senza limite1024',text)
        self.assertEqual(len(list(self.root.glob('targets/*/arms/*/GALLERIA_TOP10/APRI_QUI.html'))),4)
        for path in self.root.glob('targets/*/arms/*/GALLERIA_TOP10/APRI_QUI.html'):
            self.assertIn('training sulle statistiche originali del CSV',path.read_text(encoding='utf-8'))

    def test_frozen_extractors_and_simulator_unchanged(self):
        spec=core.read(HERE/'PROTOCOLLO.json')
        for name,digest in spec['frozen_copied_sha256'].items():
            self.assertEqual(core.sha(HERE/name),digest,name)

    def test_plot_labels_support_both_v42_arms(self):
        import top10_figures
        for arm in c5.ARMS:
            meta={'label':'fixture','arm':arm,'rank':1,'candidate':1,'random_seed':1,'score':.1}
            lines=top10_figures.title_lines(meta,'intera',True)
            self.assertIn('4 + ALTEZZA' if len(c5.ARMS[arm])==5 else '4 STATISTICHE',lines[0])

    def test_transient_diagnostics_distinguish_missing_from_zero_cv(self):
        path=self.root/'trace.npz'
        missing=transient_diagnostics.summarize(path)
        self.assertEqual(missing['state'],'not_measured')
        self.assertIsNone(missing['CV'])
        np.savez(path,burst_times=[1.,30.,40.,50.],burst_heights=[100.,2.,4.,6.])
        full=transient_diagnostics.summarize(path,cutoff=0.)
        after=transient_diagnostics.summarize(path,cutoff=20.)
        self.assertGreater(full['CV'],0.)
        self.assertEqual(after['CV'],0.)
        self.assertEqual(after['height_mean'],4.)
        self.assertEqual(full['height_mean'],28.)
        self.assertFalse(after['used_for_training_or_ranking'])
        few=transient_diagnostics.summarize(path,cutoff=40.)
        self.assertEqual(few['intervals'],1)
        self.assertIsNone(few['CV'])
        self.assertEqual(few['state'],'insufficient_intervals')

    def test_transient_diagnostics_reject_misaligned_or_duplicate_events(self):
        path=self.root/'trace.npz'
        for times,heights in (([1.,1.,4.],[1.,2.,3.]),([1.,2.],[1.]),([1.,2.],[1.,np.nan])):
            np.savez(path,burst_times=times,burst_heights=heights)
            with self.assertRaises(ValueError):
                transient_diagnostics.summarize(path)


    def test_complete_task_detects_deleted_and_modified_files(self):
        folder=self.root/'task'
        for name in driver.task_artifacts('analyzed'):
            _mkdir(folder/name).write_bytes(b'fixture, not executed')
        json_safe.write_json(folder/'status.json',{'state':'analyzed'})
        json_safe.write_json(folder/'identity_report.json',{'ok':True})
        driver.write_dual_complete(folder,'analyzed')
        self.assertTrue(driver.complete_task(folder))
        path=folder/'author_all_features.csv'
        path.write_bytes(b'changed')
        with self.assertRaises(core.TrialError):
            driver.complete_task(folder)
        path.unlink()
        with self.assertRaises(OSError):
            driver.complete_task(folder)

    def test_completed_fit_refuses_same_ids_with_new_features(self):
        staged=self.root/'staged';staged.mkdir()
        for split,n in (('train',300),('validation',50),('test',50)):
            np.savez_compressed(staged/(split+'.npz'),theta=np.ones((n,28)),
                                features=np.tile([10.,.3,.4,.2,4.],(n,1)),row_id=np.arange(n))
        current=trainer5.data_fingerprints(trainer5.load_splits(staged,c5.FEATURES_5))
        folder=self.root/'model';folder.mkdir()
        names=('training_report.json','transform.json','density_estimator.pickle',
               'density_estimator_state.pt','posterior.pickle','model.json','fit_identity.json')
        for name in names:
            (folder/name).write_text('{}\n')
        json_safe.write_json(folder/'fit_identity.json',{'arm':'csv5_v42','staged_data_sha256':current})
        json_safe.write_json(folder/'fit_complete.json',{'training_complete':True,'stopped_by':'patience',
                             'files':{n:core.sha(folder/n) for n in names}})
        self.assertTrue(driver.complete_fit(folder,staged,'csv5_v42'))
        with np.load(staged/'train.npz') as z:
            block={n:z[n].copy() for n in z.files}
        block['features'][0,4]=40.
        np.savez_compressed(staged/'train.npz',**block)
        with self.assertRaises(core.TrialError):
            driver.complete_fit(folder,staged,'csv5_v42')

    def test_archive_failure_marks_status_partial_and_releases_lock(self):
        spec,cfg=driver.configuration()
        code=self.root/'code';code.mkdir();(code/'SHA256SUMS').write_text('fixture\n')
        def report(output,*_):
            (output/'APRI_QUI.html').write_text('<h1>fixture</h1>')
        with patch.object(driver,'HERE',code), patch.object(driver,'configuration',return_value=(spec,cfg)), \
             patch.object(driver,'execute'), patch.object(report5,'generate',side_effect=report), \
             patch.object(report5,'archive',side_effect=OSError('fixture disk full')), \
             patch.object(driver.traceback,'print_exc'):
            rc=driver.main(['--output',str(self.root)])
        self.assertEqual(rc,2)
        status=core.read(self.root/'run_status.json')
        self.assertEqual(status['state'],'failed_or_partial')
        self.assertIn('disk full',status['archive_error'])
        self.assertFalse((self.root/'execution.lock').exists())
        self.assertIn('ARCHIVIO NON CREATO',(self.root/'APRI_QUI.html').read_text())


def _mkdir(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def csv_fixture(n=1309):
    """Artificial table for I/O/QC tests, not scientific training examples."""
    rng=np.random.default_rng(71)
    data={name:rng.uniform(.1,1.,n) for name in fc.THETA_NAMES}
    data.update({
        'burst_interval_mean':rng.uniform(1.,20.,n),
        'burst_interval_cv':rng.uniform(.05,.9,n),
        'burst_width_mean':rng.uniform(.1,1.,n),
        'burst_offset_time_mean':rng.uniform(.05,.5,n),
        'burst_mean_fr_mean':rng.uniform(.1,.9,n),
        'burst_numsubpeaks_mean':rng.uniform(0.,3.,n),
        c5.HEIGHT:rng.uniform(5.,300.,n),
        'params_settings.batch_seed':np.arange(n),
        'params_settings.random_seed':np.arange(n),
        'params_settings.sim_time':np.full(n,200.1),
        'params_analysis.early_stopped':['False']*n,
        'burst_num':np.full(n,5),
    })
    return pd.DataFrame(data)


class FullCsvContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='full_csv_',dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def table(self,frame):
        path=self.root/'training.zip'
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('training/MK1_summary_training_all.csv',frame.to_csv(index=False))
        return {'zip':str(path),'sha256':core.sha(path),'member':'training/MK1_summary_training_all.csv'}

    def test_streams_past1024_filters_explicitly_and_groups_across_chunks(self):
        frame=csv_fixture()
        frame.loc[0,c5.HEIGHT]=np.nan
        frame.loc[1,'params_analysis.early_stopped']='True'
        frame.loc[2,'burst_num']=2
        frame.loc[3,'params_analysis.early_stopped']='unknown'
        frame.loc[4,'burst_interval_cv']=0.
        frame.loc[5,'burst_mean_fr_mean']=2.
        frame.loc[6,'params_settings.sim_time']=100.
        frame.loc[7,fc.THETA_NAMES[0]]=np.nan
        frame.loc[8,c5.HEIGHT]=0.
        frame.loc[len(frame)-1,fc.THETA_NAMES]=frame.loc[10,fc.THETA_NAMES].to_numpy()
        table=self.table(frame)
        with patch.object(table_io,'CHUNK',137), patch.object(compare_extract,'measure_both') as remeasure:
            staged=stage5.ensure_stage(self.root/'run',table,{'train':1,'validation':1,'test':1})
            remeasure.assert_not_called()
        report=core.read(staged/'stage_report.json')
        self.assertEqual(report['counts']['rows_total'],1309)
        self.assertEqual(report['counts']['rows_accepted'],1301)
        self.assertEqual(report['counts']['height_invalid_only'],2)
        self.assertEqual(report['counts']['early_stop_unknown'],1)
        self.assertEqual(report['counts']['feature_out_of_domain'],1)
        self.assertIsNone(report['row_limit'])
        groups={};ids=[];repeat_splits=[]
        for split in ('train','validation','test'):
            with np.load(staged/(split+'.npz')) as block:
                self.assertEqual(block['features'].shape[1],5)
                ids.extend(block['row_id'].tolist())
                groups[split]={fc.group_key(t) for t in block['theta']}
                for row_id,features in zip(block['row_id'],block['features']):
                    np.testing.assert_allclose(features,frame.loc[int(row_id)-1,c5.FEATURES_5].to_numpy(float))
                    if row_id in (11,1309):
                        repeat_splits.append(split)
        self.assertEqual(max(ids),1309)
        self.assertEqual(len(ids),1301)
        self.assertIn(6,ids)  # An unused morphology column cannot discard this row.
        self.assertEqual(len(set(repeat_splits)),1)
        for a,b in (('train','validation'),('train','test'),('validation','test')):
            self.assertFalse(groups[a]&groups[b])

    def test_stage_resume_checks_split_hash_and_policy(self):
        table=self.table(csv_fixture(100))
        minimum={'train':1,'validation':1,'test':1}
        staged=stage5.ensure_stage(self.root/'run',table,minimum)
        with patch.object(stage5,'stage',side_effect=AssertionError('must not rescan completed stage')):
            self.assertEqual(stage5.ensure_stage(self.root/'run',table,minimum),staged)
        with self.assertRaises(stage5.StageError):
            stage5.ensure_stage(self.root/'run',table,{'train':2,'validation':1,'test':1})
        with (staged/'train.npz').open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaises(core.TrialError):
            stage5.ensure_stage(self.root/'run',table,minimum)

    def test_stage_refuses_changed_source_and_partial_commit(self):
        table=self.table(csv_fixture(100))
        minimum={'train':1,'validation':1,'test':1}
        stage5.ensure_stage(self.root/'run',table,minimum)
        with zipfile.ZipFile(table['zip'],'a') as z:
            z.writestr('extra.txt','changed archive')
        with self.assertRaises(core.TrialError):
            stage5.ensure_stage(self.root/'run',table,minimum)
        table['sha256']=core.sha(table['zip'])
        staged=self.root/'partial/staged';staged.mkdir(parents=True)
        (staged/'train.npz').write_bytes(b'incomplete')
        with self.assertRaises(stage5.StageError):
            stage5.ensure_stage(self.root/'partial',table,minimum)

    def test_small_or_invalid_schema_never_commits_a_training_set(self):
        table=self.table(csv_fixture(30))
        with self.assertRaises(stage5.StageError):
            stage5.ensure_stage(self.root/'run',table,{'train':300,'validation':50,'test':50})
        self.assertFalse((self.root/'run/staged').exists())
        self.assertTrue(list((self.root/'run/staging_attempts').glob('*/stage_report.json')))
        with self.assertRaises(stage5.StageError):
            stage5.validate_header([n for n in csv_fixture(3).columns if n!=c5.HEIGHT])
        stage5.validate_header([n for n in csv_fixture(3).columns if n not in fc.FEATURES_MORPH])

    def test_real_conditioning_uses_v43_features_not_original_csv_values(self):
        target={'id':'fixture','fs_hz':25000.,'duration_s':200.1}
        original=dict(zip(c5.FEATURES_5,[10.,.2,.4,.1,100.]))
        v43=dict(zip(c5.FEATURES_5,[5.,.4,.6,.3,60.]))
        params=self.root/'params.pickle';params.write_bytes(pickle.dumps({}))
        spikes=self.root/'spikes_window.npz';np.savez(spikes,unit_0000=np.array([1.,2.,3.]))
        old=self.root/'original.csv';pd.DataFrame([original]).to_csv(old,index=False)
        sources={'targets/fixture/real/spikes_window.npz':spikes,
                 'targets/fixture/arms/originale/target/author_all_features.csv':old}
        cfg={'arms':list(c5.ARMS),'source_pins':{k:'' for k in sources}}
        spec={'targets':[target],'inputs':{'mk1_options':{'path':str(params)}}}
        def measure(trains,fs,duration,params,folder,options):
            records={}
            for method,features in (('originale',original),('v43',v43)):
                dest=folder/method;dest.mkdir(parents=True)
                pd.DataFrame([features]).to_csv(dest/'features5.csv',index=False)
                np.savez(dest/'rate_trace.npz',t=[0.,1.],rate=[0.,1.],burst_times=[1.],burst_heights=[1.])
                records[method]={'valid5':True,'features':features}
                json_safe.write_json(dest/'measurement.json',records[method])
            return records
        output=self.root/'run'
        with patch.object(driver,'source_file',side_effect=lambda cfg,name:sources[name]), \
             patch.object(compare_extract,'measure_both',side_effect=measure):
            driver.phase_targets(output,spec,cfg)
        for arm in c5.ARMS:
            row=pd.read_csv(output/'targets/fixture/arms'/arm/'target/author_all_features.csv').iloc[0]
            np.testing.assert_allclose(row[c5.FEATURES_5].to_numpy(float),list(v43.values()))


class V43Measurement(unittest.TestCase):
    """Il rilevatore del run e v4.3; rate, ancoraggio e formule restano quelli congelati."""

    def test_backend_events_come_from_v43(self):
        import mk1_backend_v43
        import detector_v43
        backend = object.__new__(mk1_backend_v43.Backend)
        sentinel = {'events': [], 'summary': {}}
        with patch.object(detector_v43, 'detect', return_value=sentinel) as det:
            self.assertIs(backend.events([np.array([1.])], 200.1), sentinel)
        det.assert_called_once()

    def test_v43_detector_is_frozen_copy(self):
        spec = core.read(HERE / 'PROTOCOLLO.json')
        for name in ('detector_v41b.py', 'detector_v43.py'):
            self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest(),
                             spec['frozen_copied_sha256'][name])
        self.assertEqual(spec['measurement_contract']['conditioning_extractor'], 'v43')

    def test_task_artifacts_use_v43_folder(self):
        files = driver.task_artifacts('analyzed')
        self.assertIn('measurements/v43/features5.csv', files)
        self.assertFalse(any('/v42/' in f for f in files))


class ThesisFigures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='tesi45_', dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_figures_from_samples_without_simulations(self):
        """Con soli campioni del posterior: figure dei parametri, nessun valore simulato inventato."""
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest('matplotlib assente')
        import confronto45
        rng = np.random.default_rng(0)
        names = np.asarray(fc.THETA_NAMES)
        target = {'id': 'fixture', 'label': 'Fixture dato', 'start_s': 0., 'duration_s': 200.1}
        for k, arm in enumerate(c5.ARMS):
            folder = self.root / 'targets/fixture/arms' / arm
            (folder / 'sampling').mkdir(parents=True)
            np.savez(folder / 'sampling/posterior_samples.npz', unit=rng.beta(2 + k, 2, (400, len(names))),
                     physical=np.zeros((400, len(names))), log_prob=np.zeros(400), names=names)
            (folder / 'target').mkdir()
            pd.DataFrame([dict(zip(c5.FEATURES_5, [5., .3, .5, .2, 40.]))]).to_csv(
                folder / 'target/author_all_features.csv', index=False)
            t = np.arange(0, 200.1, .01)
            np.savez(folder / 'target/rate_trace.npz', t=t, rate=np.abs(np.sin(t)), burst_times=[1.], burst_heights=[1.])
        json_safe.write_json(self.root / 'code/JOB_ALTEZZA.json', {'sampling': {'keep': 20}})
        made = confronto45.generate(self.root, {'targets': [target]}, {'arms': list(c5.ARMS)})
        self.assertIn('fixture_A_marginali.png', made)
        self.assertIn('fixture_B_spostamento_parametri.png', made)
        self.assertNotIn('fixture_C_statistiche.png', made)  # nessuna simulazione: nessun punto inventato
        for name in made:
            self.assertGreater((self.root / 'FIGURE_TESI' / name).stat().st_size, 1000)
        self.assertTrue((self.root / 'FIGURE_TESI/INDICE.html').is_file())


class RecoveryRegression(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='recovery_',dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_checked_pool_real_list_return_and_empty_run(self):
        tasks=[('one',0),('two',0)]
        result=driver.checked_pool(tasks,lambda *_:[sys.executable,'-B','-c','pass'],
                     self.root/'pool',2,None,None,10.)
        self.assertIsInstance(result,list)
        self.assertEqual([r['task'] for r in result],['one','two'])
        self.assertTrue(all(r['state']=='ok' for r in result))
        self.assertEqual(driver.checked_pool([],lambda *_:[],self.root/'empty',1,None,None,10.),[])

    def test_checked_pool_failure_missing_and_duplicate_tasks(self):
        tasks=[('one',0),('two',0)]
        for rows in ([{'task':'one','state':'ok'}],
                     [{'task':'one','state':'ok'},{'task':'one','state':'ok'}],
                     [{'task':'one','state':'failed'},{'task':'two','state':'ok'}],
                     {'one':{'state':'ok'},'two':{'state':'ok'}}):
            with patch.object(task_pool,'run_pool',return_value=rows), self.assertRaises(core.TrialError):
                driver.checked_pool(tasks,lambda *_:[],self.root/'bad',2,None,None,10.)

    def test_empty_plot_plan_does_not_invent_positive_values(self):
        data={a:([],[],{}) for a in c5.ARMS}
        for name in c5.FEATURES_5:
            series=report5.comparison_series(data,list(c5.ARMS),name)
            self.assertFalse(series['use_log'])
            self.assertIsNone(series['real'])
        data['csv4_v42']=([],[],{c5.HEIGHT:10.})
        series=report5.comparison_series(data,list(c5.ARMS),c5.HEIGHT)
        self.assertTrue(series['use_log'])
        self.assertEqual(series['real'],10.)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'),'Rendering autentico nel job HPC')
    def test_empty_comparison_renders_in_actual_matplotlib(self):
        target={'id':'empty','label':'CONTROLLO TECNICO, non risultati'}
        data={a:([],[],{}) for a in c5.ARMS}
        name=report5.comparison_figure(self.root,target,data)
        self.assertGreater((self.root/name).stat().st_size,1000)

    def recovery_fixture(self):
        spec,cfg=driver.configuration()
        source=self.root/'old_run';source.mkdir()
        frame=csv_fixture(900)
        table=self.root/'training.zip'
        with zipfile.ZipFile(table,'w') as z:
            z.writestr('training/table.csv',frame.to_csv(index=False))
        cfg['training_table']={'zip':str(table),'sha256':core.sha(table),'member':'training/table.csv'}
        staged=stage5.ensure_stage(source,cfg['training_table'],cfg['training']['minimum_splits'])
        (source/'LAUNCH_JOB_ID.txt').write_text('147742\n')
        json_safe.write_json(source/'run_status.json',{'state':'failed_or_partial'})
        _mkdir(source/'code/SHA256SUMS').write_text('fixture code manifest\n')
        manifest_sha=core.sha(source/'code/SHA256SUMS')
        json_safe.write_json(source/'run_identity.json',{'manifest_sha256':manifest_sha})
        required=('training_report.json','transform.json','density_estimator.pickle',
                  'density_estimator_state.pt','posterior.pickle','model.json','fit_identity.json')
        for arm,names in c5.ARMS.items():
            folder=source/'models'/arm;folder.mkdir(parents=True)
            splits=trainer5.load_splits(staged,names)
            ids={n:hashlib.sha256(np.ascontiguousarray(b['row_id']).tobytes()).hexdigest() for n,b in splits.items()}
            for name in required:
                (folder/name).write_bytes(b'fixture, never deserialized or trained')
            json_safe.write_json(folder/'transform.json',{'row_id_sha256':ids})
            json_safe.write_json(folder/'fit_identity.json',{
                'arm':arm,'staged_data_sha256':trainer5.data_fingerprints(splits),
                'prior':spec['inputs']['prior']['sha256'],
                'config':dict(trainer5.DEFAULTS,threads=cfg['training']['threads_per_arm'],
                              max_epochs=cfg['training']['max_epochs'])})
            json_safe.write_json(folder/'fit_complete.json',{'training_complete':True,
                'stopped_by':'patience','files':{n:core.sha(folder/n) for n in required}})
        pins=['code/SHA256SUMS','run_identity.json','staged/stage_complete.json']+[
            'models/'+a+'/fit_complete.json' for a in c5.ARMS]
        cfg['recovery'].update(source_run=str(source),source_manifest_sha256=manifest_sha,
                              source_pins={n:core.sha(source/n) for n in pins})
        return source,cfg,spec

    def test_recovery_copies_verified_fits_without_touching_source_or_training(self):
        source,cfg,spec=self.recovery_fixture()
        before={p.relative_to(source).as_posix():core.sha(p) for p in source.rglob('*') if p.is_file()}
        dest=self.root/'new_run';dest.mkdir()
        record=recovery_import.import_completed(source,dest,cfg,spec,set())
        self.assertFalse(record['training_repeated'])
        after={p.relative_to(source).as_posix():core.sha(p) for p in source.rglob('*') if p.is_file()}
        self.assertEqual(before,after)
        with patch.object(driver,'checked_pool',side_effect=AssertionError('must not train')):
            driver.phase_training(dest,spec,cfg,dest/'staged',9999999999.,lambda:False)
        for name,digest in record['files'].items():
            self.assertEqual(core.sha(dest/name),digest)

    def test_recovery_rejects_active_locked_or_corrupt_source(self):
        source,cfg,spec=self.recovery_fixture()
        dest=self.root/'new_run';dest.mkdir()
        with self.assertRaises(core.TrialError):
            recovery_import.import_completed(source,dest,cfg,spec,{'147742'})
        self.assertFalse((dest/'models').exists())
        lock=source/'execution.lock';lock.write_text('active')
        with self.assertRaises(core.TrialError):
            recovery_import.import_completed(source,dest,cfg,spec,set())
        lock.unlink()
        (source/'models/csv5_v42/density_estimator.pickle').write_bytes(b'changed')
        with self.assertRaises(core.TrialError):
            recovery_import.import_completed(source,dest,cfg,spec,set())
        self.assertFalse((dest/'models').exists())

    def test_recovery_missing_fit_never_falls_back_to_training(self):
        spec,cfg=driver.configuration()
        with patch.object(driver,'checked_pool',side_effect=AssertionError('must not train')), \
             self.assertRaises(core.TrialError):
            driver.phase_training(self.root,spec,cfg,self.root/'staged',9999999999.,lambda:False)


HPC_PRIOR = '/scratch1/fmanisi/automind_sara_test/demo2_data/5065886_prior.pickle'
HPC_AVAILABLE = bool(importlib.util.find_spec('torch') and importlib.util.find_spec('sbi') and Path(HPC_PRIOR).is_file())


@unittest.skipUnless(HPC_AVAILABLE,'Integrazione torch/sbi solo nel vero ambiente HPC')
class RealSbiIntegration(unittest.TestCase):
    def test_two_fresh_models_and_sampling(self):
        """Solo verifica API e dimensioni: theta/x artificiali NON legati da un simulatore."""
        import prior_guard
        spec=core.read(HERE/'PROTOCOLLO.json');pi=spec['inputs']['prior']
        prior,_,_=prior_guard.load_prior(pi['path'],pi['sha256'])
        bounds=prior_guard.validate_prior(prior)['minmax']
        rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory(prefix='four_arm_smoke_') as temp:
            root=Path(temp);staged=root/'staged';staged.mkdir()
            for name,n in (('train',300),('validation',60),('test',60)):
                theta=rng.uniform(bounds[:,0],bounds[:,1],(n,fc.THETA_DIM))
                features=np.column_stack([rng.uniform(1.,10.,n),rng.uniform(.1,.9,n),
                                          rng.uniform(.2,1.,n),rng.uniform(.1,.5,n),rng.uniform(5.,20.,n)])
                np.savez_compressed(staged/(name+'.npz'),theta=theta,features=features,row_id=np.arange(n))
            pd.DataFrame([dict(zip(c5.FEATURES_5,[5.,.5,.5,.25,10.]))]).to_csv(root/'target.csv',index=False)
            for arm,names in c5.ARMS.items():
                model=root/arm
                result=trainer5.train(staged,model,arm,pi['path'],pi['sha256'],{'threads':1,'max_epochs':2})
                self.assertEqual(result['n_features'],len(names))
                self.assertTrue(driver.complete_fit(model))
                # Due epoche non garantiscono accettazione in 28D nel cubo:
                # testare l'API di densita e il conditioning senza richiedere un fit riuscito.
                import nsf_training
                import torch
                net=nsf_training.load_estimator(model)
                raw=campiona5.target_vector(root/'target.csv',names)
                scaler=result['standardizer']
                ctx=torch.as_tensor(fc.standardize(fc.transform(raw[None,:],names),
                                    scaler['mean'],scaler['std']),dtype=torch.float32)
                with torch.no_grad():
                    draws=net.sample(4,context=ctx).reshape(-1,fc.THETA_DIM)
                    self.assertEqual(tuple(draws.shape),(4,fc.THETA_DIM))
                    self.assertTrue(bool(torch.isfinite(draws).all()))
                    lp=net.log_prob(draws,context=ctx.expand(len(draws),-1)).cpu().numpy()
                campiona5.validate_densities(lp,4)


if __name__=='__main__':
    unittest.main()
