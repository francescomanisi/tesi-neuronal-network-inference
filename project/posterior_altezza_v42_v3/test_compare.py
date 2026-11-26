"""Contratti e regressioni; i test non simulano risultati scientifici."""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import campiona5
import compare_cohort
import compare_extract
import contratto5 as c5
import driver_compare as driver
import feature_contract as fc
import json_safe
import native_core as core
import report5
import trainer5
import transient_diagnostics

HERE = Path(__file__).resolve().parent


class ComparisonContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='compare_altezza_', dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_two_arms_and_actual_feature_dimensions(self):
        self.assertEqual(list(c5.ARMS), ['v42_4', 'v42_5'])
        self.assertEqual([len(v) for v in c5.ARMS.values()], [4, 5])
        self.assertEqual(c5.METHOD['v42_4'], 'v42')
        self.assertEqual(c5.METHOD['v42_5'], 'v42')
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

    def test_staging_v42_only_same_cohort_for_both_dimensions(self):
        plan = []
        for index in range(7):
            theta = np.arange(fc.THETA_DIM, dtype=float) + index*.01
            split = ('train', 'validation', 'test')[index % 3]
            task = 'riga_%07d' % index
            identity = {'row_id': 100+index, 'theta': theta.tolist(), 'split': split}
            plan.append({'task': task, 'identity': identity})
            features = dict(zip(c5.FEATURES_5, [10., .3, .4, .2, 4.]))
            measurements = {m: {'state':'measured', 'valid5':True, 'features':features, 'detected':4}
                            for m in ('originale', 'v42')}
            # A failed original detection must not discard a valid v4.2 row.
            measurements['originale'] = {'state':'no_bursts_legitimate', 'valid5':False, 'detected':0}
            if index == 6:
                measurements['v42'] = {'state':'no_bursts_legitimate', 'valid5':False, 'detected':0}
            json_safe.write_json(self.root/'remeasured'/task/'result.json',
                                 {'state':'measured','identity_ok':True,'measurements':measurements})
        compare_cohort.stage(self.root, plan, {'train':1, 'validation':1, 'test':1})
        for split in ('train','validation','test'):
            with np.load(self.root/'staged/v42'/(split+'.npz')) as a:
                self.assertEqual(len(a['row_id']),2)
                self.assertEqual(a['features'].shape[1],5)
        self.assertFalse((self.root/'staged/originale').exists())
        stage = core.read(self.root/'staged/stage_report.json')
        self.assertEqual(stage['source_rows'], 7)
        self.assertEqual(stage['accepted_common'], 6)
        self.assertEqual(set(stage['height_quantiles']), {'train','validation','test'})
        self.assertEqual(len(pd.read_csv(self.root/'CENSIMENTO_TRAINING.csv')),7)
        (self.root/'remeasured'/plan[0]['task']/'result.json').unlink()
        with self.assertRaises(core.TrialError):
            compare_cohort.stage(self.root, plan, {'train':1, 'validation':1, 'test':1})
        self.assertEqual(core.read(self.root/'staged/stage_report.json')['technical_failures'],1)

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
        folder=self.root/'targets/fixture/arms/v42_5'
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
        rows,valid,_=report5.collect(self.root,target,'v42_5')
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
        self.assertEqual(len(list(self.root.glob('targets/*/arms/*/GALLERIA_TOP10/APRI_QUI.html'))),4)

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

    def test_raw_plan_resolves_nonpositional_ids_and_refuses_changed_source(self):
        base=self.root/'base';source=base/'pilot';pool=base/'pool';reuse=base/'B/B_simulazioni'
        pool.mkdir(parents=True)
        chosen=[];rows=[]
        for index,rid in enumerate((212,999)):
            theta=np.arange(28,dtype=float)+index*.01
            split=fc.split_of(theta)
            mode='reuse' if index==0 else 'new'
            identity={'theta':theta.tolist(),'row_id':rid,'split':split,'random_seed':123+index,
                      'batch_seed':456+index,'mode':mode}
            task='riga_%07d'%rid;folder=source/'cohort'/task
            actual=(reuse/task) if mode=='reuse' else folder
            actual.mkdir(parents=True,exist_ok=True)
            for name in ('simulation_raw.pickle','params_input.pickle'):
                (actual/name).write_bytes(b'fixture not executed')
            if mode=='reuse':
                identity.update(raw_path=str(actual/'simulation_raw.pickle'),params_path=str(actual/'params_input.pickle'))
            json_safe.write_json(folder/'identity.json',identity)
            chosen.append({k:identity[k] for k in ('row_id','split','random_seed','batch_seed')})
            chosen[-1]['task']=task
            rows.append(identity)
        pins={}
        for split in ('train','validation','test'):
            subset=[r for r in rows if r['split']==split]
            path=pool/(split+'.npz')
            np.savez_compressed(path,theta=np.array([r['theta'] for r in subset]).reshape(-1,28),
                                row_id=np.array([r['row_id'] for r in subset],dtype=int),
                                random_seed=np.array([r['random_seed'] for r in subset]),
                                batch_seed=np.array([r['batch_seed'] for r in subset]))
            pins[path.name]=core.sha(path)
        json_safe.write_json(source/'cohort/selection.json',{'chosen':chosen,'band_runs':{'b_run':{'simulations_dir':str(reuse)}}})
        cfg={'base':str(base),'raw_cohort':{'run':str(source),'pins':{},'staged':str(pool),'staged_pins':pins,'expected_rows':2}}
        plan=compare_cohort.prepare(self.root/'output',cfg)
        self.assertEqual([r['identity']['row_id'] for r in plan],[212,999])
        self.assertEqual(plan[0]['raw']['path'],str((reuse/'riga_0000212/simulation_raw.pickle').resolve()))
        self.assertEqual(compare_cohort.prepare(self.root/'output',cfg),plan)
        (reuse/'riga_0000212/simulation_raw.pickle').write_bytes(b'changed')
        with self.assertRaises(core.TrialError):
            compare_cohort.prepare(self.root/'output',cfg)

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
        json_safe.write_json(folder/'fit_identity.json',{'arm':'v42_5','staged_data_sha256':current})
        json_safe.write_json(folder/'fit_complete.json',{'training_complete':True,'stopped_by':'patience',
                             'files':{n:core.sha(folder/n) for n in names}})
        self.assertTrue(driver.complete_fit(folder,staged,'v42_5'))
        with np.load(staged/'train.npz') as z:
            block={n:z[n].copy() for n in z.files}
        block['features'][0,4]=40.
        np.savez_compressed(staged/'train.npz',**block)
        with self.assertRaises(core.TrialError):
            driver.complete_fit(folder,staged,'v42_5')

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
