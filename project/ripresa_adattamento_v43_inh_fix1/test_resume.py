"""Behavioral tests: promotion, rollback, scheduling, retry gating and source pins."""
import hashlib,json,os,subprocess,sys,tarfile,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import resume as r

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=os.environ.get("AUTOMIND_TEST_TMP"));self.root=Path(self.temp.name).resolve()
        self.run=self.root/'run';self.work=self.root/'work';self.diag=self.root/'diagnostic';self.work.mkdir()
        self.task='riga_0833971';self.item={'task':self.task,'identity':{'mode':'new','theta':[1,2],'random_seed':5}}
        self.final=self.run/'remeasured'/self.task;self.source=self.diag/'case/remeasured'/self.task
        self.final.mkdir(parents=True);self.source.mkdir(parents=True)
        for d in [self.final,self.source]:
            r.write(d/'task_spec.json',self.item);r.write(d/'identity.json',self.item['identity'])
        (self.final/'simulation_raw.pickle').write_bytes(b'old-empty-return')
        (self.final/'params_input.pickle').write_bytes(b'same-physical-input')
        r.write(self.final/'result.json',{'state':'technical_failure'})
        r.write(self.final/'identity_report.json',{'ok':True})
        (self.source/'simulation_raw.pickle').write_bytes(b'good-result-with-spikes')
        (self.source/'params_input.pickle').write_bytes(b'same-physical-input')
        r.write(self.source/'result.json',{'state':'measured','identity_ok':True})
        r.write(self.source/'identity_report.json',{'ok':True})
        for method in ['originale','v43']:r.write(self.source/'measurements'/method/'measurement.json',{'detected':3})
        files={str(p):r.sha(p) for p in self.source.rglob('*') if p.is_file() and p.name!='identity.json'}
        r.write(self.source/'complete.json',{'task_spec':self.item,'files':files})
        r.write(self.diag/'RESULT.json',{'state':'single_worker_completed','exit_code':0,'original_case_unchanged':True})
        # The archive renames these files to case_metadata; that directory
        # does not exist on HPC. Verify the actual case/remeasured paths.
        self.cfg={'run':str(self.run),'diagnostic_run':str(self.diag),'task':self.task,'max_simulation_workers':8,'max_empty_attempts':2,
          'diagnostic_pins':{n:r.sha(self.diag/n) for n in ['RESULT.json','case/remeasured/'+self.task+'/complete.json','case/remeasured/'+self.task+'/identity.json']},
          'old_case_pins':{n:r.sha(self.final/n) if (self.final/n).is_file() else None for n in ['simulation_raw.pickle','params_input.pickle','result.json','identity_report.json','complete.json']}}
    def tearDown(self):self.temp.cleanup()
    def test_promote_rebases_hashes_and_preserves_failed_raw(self):
        source_hashes={str(p.relative_to(self.source)):r.sha(p) for p in self.source.rglob('*') if p.is_file()}
        evidence=r.promote(self.run,self.work,self.cfg)
        self.assertEqual(evidence['state'],'promoted')
        self.assertEqual((self.work/'quarantine'/self.task/'simulation_raw.pickle').read_bytes(),b'old-empty-return')
        done=r.verified_completion(self.final,self.item)
        self.assertTrue(all(Path(p).is_relative_to(self.final) for p in done['files']))
        self.assertEqual(source_hashes,{str(p.relative_to(self.source)):r.sha(p) for p in self.source.rglob('*') if p.is_file()})
        self.assertEqual((self.final/'params_input.pickle').read_bytes(),b'same-physical-input')
    def test_already_promoted_is_idempotent(self):
        r.promote(self.run,self.work,self.cfg);before=r.sha(self.final/'complete.json')
        self.assertEqual(r.promote(self.run,self.work,self.cfg)['state'],'already_promoted')
        self.assertEqual(r.sha(self.final/'complete.json'),before)
    def test_changed_original_is_not_overwritten(self):
        (self.final/'simulation_raw.pickle').write_bytes(b'new-independent-output')
        with self.assertRaisesRegex(RuntimeError,'failed case changed'):r.promote(self.run,self.work,self.cfg)
        self.assertEqual((self.final/'simulation_raw.pickle').read_bytes(),b'new-independent-output')
    def test_changed_diagnostic_is_rejected(self):
        (self.source/'simulation_raw.pickle').write_bytes(b'corrupt')
        with self.assertRaisesRegex(RuntimeError,'artifact changed'):r.promote(self.run,self.work,self.cfg)
        self.assertFalse((self.work/'quarantine').exists())
    def test_swap_failure_rolls_back(self):
        replace=os.replace
        def fail_stage(src,dst):
            if Path(src).name.startswith('.promotion_') and Path(dst)==self.final:raise OSError('injected rename failure')
            return replace(src,dst)
        with patch.object(r.os,'replace',side_effect=fail_stage):
            with self.assertRaisesRegex(OSError,'injected'):r.promote(self.run,self.work,self.cfg)
        self.assertEqual((self.final/'simulation_raw.pickle').read_bytes(),b'old-empty-return')
        self.assertEqual(r.read(self.work/'PROMOTION.json')['state'],'rolled_back')
    def test_path_traversal_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'Unsafe'):r.inside(self.run,'../elsewhere')
    def test_unknown_completed_case_not_replaced(self):
        r.promote(self.run,self.work,self.cfg)
        (self.final/'simulation_raw.pickle').write_bytes(b'changed-completed')
        with self.assertRaisesRegex(RuntimeError,'artifact changed'):r.promote(self.run,self.work,self.cfg)
    def test_scheduler_changes_only_exact_raw_commands_and_concurrency(self):
        observed=[];deadline=123456;stop=lambda:False
        def original(tasks,command,log,workers,**kwargs):
            observed.append((tasks,command(self.task,{}),log,workers,kwargs));return 'original-result'
        pool=r.adapt_pool(original,self.run,self.work,self.cfg)
        command=[sys.executable,'-B','-u',str(self.run/'code/driver_compare.py'),'--output',str(self.run),'--raw-worker',self.task]
        self.assertEqual(pool([(self.task,{})],lambda *_:command,self.work,workers=16,deadline=deadline,stop=stop,per_task_timeout=3600),'original-result')
        actual=observed[-1]
        self.assertIn('worker',actual[1]);self.assertEqual(actual[3],8)
        self.assertEqual(actual[4],dict(deadline=deadline,stop=stop,per_task_timeout=3600))
        for cmd in [[sys.executable,'training.py','--arm','v43'],command[:-2]+['--worker',self.task],command+['--extra']]:
            pool([],lambda *_:cmd,self.work,workers=2)
            self.assertEqual(observed[-1][1],cmd);self.assertEqual(observed[-1][3],2)
    def test_empty_retry_gate_preserves_legitimate_early_stop_and_unknown_failures(self):
        obs=types.SimpleNamespace(parse_simulation_raw=lambda p:(None,200.1,{'params_analysis':{'early_stopped':False}},'simulator_empty_return'))
        r.write(self.final/'result.json',{'state':'technical_failure','reason':'Invalid raw: simulator_empty_return'})
        self.assertTrue(r.retryable_empty(self.final,obs))
        obs.parse_simulation_raw=lambda p:(None,200.1,{'params_analysis':{'early_stopped':True}},'simulator_empty_return')
        self.assertFalse(r.retryable_empty(self.final,obs))
        r.write(self.final/'result.json',{'state':'technical_failure','reason':'MemoryError'})
        self.assertFalse(r.retryable_empty(self.final,obs))
        r.write(self.final/'identity_report.json',{'ok':False})
        self.assertFalse(r.retryable_empty(self.final,obs))
    def test_quarantine_preserves_identity_and_empty_raw(self):
        target=self.work/'attempt';target.mkdir()
        before=r.sha(self.final/'task_spec.json')
        r.quarantine_empty(self.final,target)
        self.assertFalse((self.final/'simulation_raw.pickle').exists())
        self.assertEqual((target/'quarantine/simulation_raw.pickle').read_bytes(),b'old-empty-return')
        self.assertEqual(r.sha(self.final/'task_spec.json'),before)
        self.assertEqual(r.read(target/'RETRY.json')['parameters_and_seeds_unchanged'],True)
    def test_cache_is_moved_not_deleted(self):
        cache=self.run/'cython_cache'/self.task;cache.mkdir(parents=True);(cache/'compiled.so').write_bytes(b'cache')
        attempt=self.work/'attempt';attempt.mkdir();r.fresh_cache(self.run,self.task,attempt)
        self.assertFalse(cache.exists());self.assertEqual((attempt/'quarantine/cython_cache/compiled.so').read_bytes(),b'cache')
    def test_archive_keeps_traces_excludes_raw_caches_and_nested_archives(self):
        r.write(self.work/'RECOVERY_RESULT.json',{'state':'failed'})
        attempt=self.work/'attempts'/self.task/'attempt1';attempt.mkdir(parents=True)
        (attempt/'SWALLOWED_EXCEPTION.txt').write_text('inner error')
        (attempt/'quarantine').mkdir();(attempt/'quarantine/hidden.json').write_text('{}')
        (attempt/'simulation_raw.pickle').write_bytes(b'not for archive')
        (self.work/'before').mkdir();(self.work/'before/old.tar.gz').write_bytes(b'excluded')
        with tarfile.open(self.run/'report_adattamento_v43_esteso.tar.gz','w:gz') as t:t.add(self.diag/'RESULT.json',arcname='original/result.json')
        r.archive_recovery(self.run,self.work)
        with tarfile.open(self.run/'report_adattamento_v43_esteso.tar.gz') as t:
            names=t.getnames();self.assertIn('original/result.json',names)
            self.assertTrue(any(n.endswith('SWALLOWED_EXCEPTION.txt') for n in names))
            self.assertFalse(any('quarantine' in n or n.endswith(('.pickle','.tar.gz')) for n in names))
    def test_exception_recorder_observes_chain_without_changing_function(self):
        def original():
            try:raise ValueError('inner')
            except ValueError as e:
                try:raise RuntimeError('outer') from e
                except RuntimeError:return {'normal':'fallback'}
        folder=self.work/'trace';folder.mkdir();rec=r.ExceptionRecorder(original,folder)
        previous=sys.gettrace();sys.settrace(rec)
        try:self.assertEqual(original(),{'normal':'fallback'})
        finally:sys.settrace(previous)
        self.assertIn('inner',(folder/'SWALLOWED_EXCEPTION.txt').read_text());self.assertIn('outer',(folder/'SWALLOWED_EXCEPTION.txt').read_text())
    def test_worker_retries_empty_at_most_twice(self):
        # Fake the expensive scientific modules and subprocess, preserving the
        # real worker control flow, result state and raw quarantine behavior.
        (self.final/'simulation_raw.pickle').unlink()
        attempts=[]
        ext=types.SimpleNamespace(complete=lambda *a:False)
        obs=types.SimpleNamespace(parse_simulation_raw=lambda p:(None,200.1,{'params_analysis':{}},'simulator_empty_return'))
        final=self.final
        class Process:
            def __init__(self,cmd,**kwargs):
                attempts.append(cmd)
                (final/'simulation_raw.pickle').write_bytes(b'empty')
                r.write(final/'identity_report.json',{'ok':True})
                r.write(final/'result.json',{'state':'technical_failure','reason':'Invalid raw: simulator_empty_return'})
            def wait(self):return 3
        with patch.object(r.base,'settings',return_value=self.cfg),patch.dict(sys.modules,{'extended_cohort':ext,'observation':obs}),patch.object(r.subprocess,'Popen',Process):
            self.assertEqual(r.worker(self.work,self.task),3)
        self.assertEqual(len(attempts),2)
        self.assertEqual(len(list((self.work/'attempts'/self.task).glob('attempt*/RETRY.json'))),1)
        self.assertTrue((self.final/'simulation_raw.pickle').is_file())
    def test_worker_unknown_failure_never_retries(self):
        (self.final/'simulation_raw.pickle').unlink();attempts=[];final=self.final
        ext=types.SimpleNamespace(complete=lambda *a:False)
        class Process:
            def __init__(self,cmd,**kwargs):
                attempts.append(cmd);r.write(final/'result.json',{'state':'technical_failure','reason':'MemoryError'})
            def wait(self):return 3
        with patch.object(r.base,'settings',return_value=self.cfg),patch.dict(sys.modules,{'extended_cohort':ext,'observation':types.SimpleNamespace()}),patch.object(r.subprocess,'Popen',Process):
            self.assertEqual(r.worker(self.work,self.task),3)
        self.assertEqual(len(attempts),1)

    def test_worker_completed_case_is_left_untouched(self):
        before=r.sha(self.final/'simulation_raw.pickle')
        ext=types.SimpleNamespace(complete=lambda *a:True)
        with patch.object(r.base,'settings',return_value=self.cfg),patch.dict(sys.modules,{'extended_cohort':ext,'observation':types.SimpleNamespace()}),patch.object(r.subprocess,'Popen') as popen:
            self.assertEqual(r.worker(self.work,self.task),0);popen.assert_not_called()
        self.assertEqual(r.sha(self.final/'simulation_raw.pickle'),before)
    def test_original_source_and_plan_hashes_are_enforced(self):
        code=self.run/'code';code.mkdir();(code/'scientific.py').write_text('MODEL=1')
        (code/'SHA256SUMS').write_text(r.sha(code/'scientific.py')+'  scientific.py\n')
        r.write(self.run/'run_identity.json',{'manifest_sha256':r.sha(code/'SHA256SUMS')})
        r.write(self.run/'raw_plan.json',[self.item]);cfg={**self.cfg,'manifest_sha256':r.sha(code/'SHA256SUMS'),'raw_plan_sha256':r.sha(self.run/'raw_plan.json')}
        self.assertEqual(r.base.verify_source(self.run,cfg)['n_source_files'],1)
        (code/'scientific.py').write_text('MODEL=2')
        with self.assertRaisesRegex(RuntimeError,'scientific source changed'):r.base.verify_source(self.run,cfg)
        (code/'scientific.py').write_text('MODEL=1');r.write(self.run/'raw_plan.json',[])
        with self.assertRaisesRegex(RuntimeError,'cohort plan changed'):r.base.verify_source(self.run,cfg)
    def test_driver_retains_original_main_and_restores_scheduler(self):
        seen=[]
        def pool(tasks,command,logs,workers,**kw):
            seen.append((command(self.task,{}),workers));return 0
        task_pool=types.SimpleNamespace(run_pool=pool)
        def main(argv):
            self.assertEqual(argv,['--output',str(self.run)])
            cmd=[sys.executable,'-B','-u',str(self.run/'code/driver_compare.py'),'--output',str(self.run),'--raw-worker',self.task]
            task_pool.run_pool([],lambda *_:cmd,self.work,workers=16)
            return 25
        with patch.object(r.base,'settings',return_value=self.cfg),patch.object(r.base,'verify_source'),patch.dict(sys.modules,{'driver_compare':types.SimpleNamespace(main=main),'task_pool':task_pool}):
            self.assertEqual(r.drive(self.work),25)
        self.assertIs(task_pool.run_pool,pool);self.assertEqual(seen[0][1],8);self.assertIn('worker',seen[0][0])
    def test_launcher_duplicate_job_never_submits_or_releases_foreign_lock(self):
        cfg={**self.cfg,'job_name':'ft43_esteso'};r.write(self.run/'run_status.json',{'state':'failed_or_partial'})
        released=[];locks=types.SimpleNamespace(acquire=lambda *a:{'token':'mine'},release=lambda *a:released.append(a))
        def command(cmd,**kwargs):
            self.assertEqual(cmd[0],'squeue')
            return types.SimpleNamespace(stdout='ft43_esteso\n')
        with patch.object(r.base,'settings',return_value=cfg),patch.object(r.base,'verify_package'),patch.object(r.base,'verify_source'),patch.object(r,'original_locks',return_value=locks),patch.object(r.subprocess,'run',side_effect=command):
            with self.assertRaisesRegex(RuntimeError,'queued/running'):r.launch()
        self.assertEqual(released,[(self.run.parent,'mine')])

    def test_execute_runs_checks_before_promoting_and_releases_lock(self):
        cfg={**self.cfg,'python':sys.executable};r.write(self.run/'run_status.json',{'state':'failed_or_partial'})
        released=[];calls=[];run=self.run
        locks=types.SimpleNamespace(acquire=lambda *a:{'token':'mine'},release=lambda *a:released.append(a))
        class Process:
            def __init__(self,cmd,**kwargs):
                calls.append(cmd)
                if 'drive' in cmd:r.write(run/'run_status.json',{'state':'complete'})
            def wait(self):return 0
        with patch.object(r,'ROOT',self.work/'code'),patch.object(r.base,'settings',return_value=cfg),patch.object(r.base,'verify_package'),patch.object(r.base,'verify_source',return_value={'verified':True}),patch.object(r.base,'probe_gate'),patch.object(r,'original_locks',return_value=locks),patch.dict(os.environ,{'AUTOMIND_ARVIZ_CACHE_ACTIVE':str(os.getpid())}),patch.object(r.subprocess,'Popen',Process):
            self.assertEqual(r.execute(self.work),0)
        self.assertEqual(len(calls),3);self.assertIn('verifica_pacchetto.py',calls[0][2]);self.assertIn('unittest',calls[1]);self.assertIn('drive',calls[2])
        self.assertEqual(r.read(self.work/'PROMOTION.json')['state'],'promoted');self.assertEqual(released,[(self.run.parent,'mine')])
        self.assertEqual(r.read(self.work/'RECOVERY_RESULT.json')['state'],'complete')
    def test_execute_snapshot_failure_releases_lock_and_never_promotes(self):
        r.write(self.run/'run_status.json',{'state':'failed_or_partial'});released=[]
        locks=types.SimpleNamespace(acquire=lambda *a:{'token':'mine'},release=lambda *a:released.append(a))
        with patch.object(r,'ROOT',self.work/'code'),patch.object(r.base,'settings',return_value=self.cfg),patch.object(r.base,'verify_package'),patch.object(r.base,'verify_source',return_value={}),patch.object(r.base,'snapshot_before',side_effect=OSError('backup failed')),patch.object(r,'original_locks',return_value=locks),patch.dict(os.environ,{'AUTOMIND_ARVIZ_CACHE_ACTIVE':str(os.getpid())}),patch.object(r,'promote') as promote,patch.object(r.traceback,'print_exc'):
            self.assertEqual(r.execute(self.work),2);promote.assert_not_called()
        self.assertEqual(released,[(self.run.parent,'mine')]);self.assertEqual(r.read(self.work/'RECOVERY_RESULT.json')['state'],'failed')

if __name__=='__main__':unittest.main(verbosity=2)
