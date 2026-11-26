"""Concurrency and conservative recovery tests; no Slurm or real simulation calls."""
import hashlib,json,os,subprocess,sys,tarfile,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import recover as r

WRITER=r"""
import os,sys,time,json
from pathlib import Path
base=Path(os.environ['XDG_CACHE_HOME'])/'arviz';base.mkdir(parents=True,exist_ok=True)
stamp=base/'daily_warning';tmp=stamp.with_suffix('.tmp')
tmp.write_text('2026-10-24')
barrier=Path(sys.argv[1]);(barrier/('ready_'+sys.argv[2])).touch()
end=time.monotonic()+30
while len(list(barrier.glob('ready_*')))<16:
    if time.monotonic()>end:raise TimeoutError('barrier')
    time.sleep(.005)
try:tmp.replace(stamp);state='ok'
except FileNotFoundError:state='same_bug_reproduced'
print(json.dumps(dict(state=state,cache=str(base),pid=os.getpid(),home=os.environ.get('HOME'),active=os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE'))))
"""

class Recovery(unittest.TestCase):
    def temp(self):return tempfile.TemporaryDirectory(dir=Path.cwd())
    def fixture(self,folder):
        run=Path(folder)/'original';code=run/'code';code.mkdir(parents=True)
        (code/'model.py').write_text('unchanged physical model\n')
        (code/'SHA256SUMS').write_text(r.sha(code/'model.py')+'  model.py\n')
        digest=r.sha(code/'SHA256SUMS');r.write(run/'run_identity.json',dict(manifest_sha256=digest))
        r.write(run/'raw_plan.json',[dict(task='saved'),dict(task='pending')]);r.write(run/'run_status.json',dict(state='failed_or_partial'))
        return run,dict(run=str(run),manifest_sha256=digest,raw_plan_sha256=r.sha(run/'raw_plan.json'))

    def test_deterministic_race_and_process_private_fix(self):
        with self.temp() as folder:
            base=Path(folder)
            results={}
            for guarded in [False,True]:
                barrier=base/('private' if guarded else 'shared');barrier.mkdir()
                env=r.guard_env(barrier) if guarded else os.environ.copy()
                if not guarded:
                    env.pop('AUTOMIND_ARVIZ_CACHE_ROOT',None);env['XDG_CACHE_HOME']=str(barrier/'same_cache')
                processes=[subprocess.Popen([sys.executable,'-B','-c',WRITER,str(barrier),str(i)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in range(16)]
                rows=[]
                for process in processes:
                    stdout,stderr=process.communicate(timeout=60);self.assertEqual(process.returncode,0,stderr);rows.append(json.loads(stdout))
                results[guarded]=rows
            self.assertGreater(sum(x['state']=='same_bug_reproduced' for x in results[False]),0)
            self.assertTrue(all(x['state']=='ok' for x in results[True]))
            self.assertEqual(len({x['cache'] for x in results[True]}),16)
            self.assertTrue(all(x['active']==str(x['pid']) for x in results[True]))
            self.assertTrue(all(x['home']==os.environ.get('HOME') for x in results[True]))
            print('Race reproduction:',sum(x['state']=='same_bug_reproduced' for x in results[False]),'failures shared; private16/16passed')

    def test_hook_opt_in_and_children_have_own_cache(self):
        with self.temp() as folder:
            env=os.environ.copy();env.pop('AUTOMIND_ARVIZ_CACHE_ROOT',None);env['XDG_CACHE_HOME']='preserve_this';env['PYTHONPATH']=str(r.ROOT/'hook')
            result=subprocess.run([sys.executable,'-B','-c',"import os;print(os.environ['XDG_CACHE_HOME'])"],env=env,check=True,capture_output=True,text=True)
            self.assertEqual(result.stdout.strip(),'preserve_this')
            code="import os,subprocess,sys,json; child=subprocess.check_output([sys.executable,'-B','-c',\"import os;print(os.environ['XDG_CACHE_HOME'])\"],text=True); print(json.dumps([os.environ['XDG_CACHE_HOME'],child.strip()]))"
            result=subprocess.run([sys.executable,'-B','-c',code],env=r.guard_env(folder),capture_output=True,text=True,check=True)
            parent,child=json.loads(result.stdout);self.assertNotEqual(parent,child)

    def test_source_identity_and_plan_cannot_change(self):
        with self.temp() as folder:
            run,cfg=self.fixture(folder);r.verify_source(run,cfg)
            (run/'raw_plan.json').write_text('[]')
            with self.assertRaises(RuntimeError):r.verify_source(run,cfg)
        with self.temp() as folder:
            run,cfg=self.fixture(folder);(run/'code/model.py').write_text('changed')
            with self.assertRaises(RuntimeError):r.verify_source(run,cfg)

    def test_recovery_json_is_valid_and_wrong_cause_is_blocked(self):
        with self.temp() as folder:
            run=Path(folder);r.write(run/'raw_logs/new/pool_results.json',[dict(task='x',state='failed',tail='arviz FileNotFoundError daily_warning.tmp')])
            self.assertEqual(r.cause(run)['arviz_failure_tasks'],['x'])
            r.write(run/'raw_logs/new/pool_results.json',[dict(task='x',state='timeout',tail='C timed out')])
            with self.assertRaises(RuntimeError):r.cause(run)

    def test_failed_import_gate_never_starts_scientific_job(self):
        with self.temp() as folder:
            run,cfg=self.fixture(folder);work=Path(folder)/'work';(work/'code').mkdir(parents=True)
            cfg['python']=sys.executable
            with patch.object(r,'ROOT',work/'code'),patch.object(r,'settings',return_value=cfg),patch.object(r,'verify_package'),patch.object(r,'probe_gate',side_effect=RuntimeError('blocked import')),patch.object(r.subprocess,'Popen',side_effect=AssertionError('Must not start driver')),patch.dict(os.environ,{'AUTOMIND_ARVIZ_CACHE_ACTIVE':str(os.getpid())}):
                self.assertEqual(r.execute(work),2)
            self.assertEqual(r.read(work/'RECOVERY_RESULT.json')['state'],'failed')
            self.assertEqual(r.read(run/'run_status.json')['state'],'failed_or_partial')

    def test_archive_preserves_data_adds_logs_never_nests_backup(self):
        with self.temp() as folder:
            run,cfg=self.fixture(folder);work=Path(folder)/'recovery';work.mkdir()
            (run/'original.txt').write_text('existing results')
            with tarfile.open(run/'report_adattamento_v43_esteso.tar.gz','w:gz') as tar:tar.add(run/'original.txt',arcname='adattamento_v43_esteso_v1/original.txt')
            r.snapshot_before(run,work);r.write(work/'RECOVERY_RESULT.json',dict(state='failed'))
            r.enrich_archive(run,work)
            with tarfile.open(run/'report_adattamento_v43_esteso.tar.gz') as tar:
                self.assertEqual(tar.extractfile('adattamento_v43_esteso_v1/original.txt').read(),b'existing results')
                names=tar.getnames();self.assertTrue(any(x.endswith('RECOVERY_RESULT.json') for x in names));self.assertFalse(any(x.endswith('.tar.gz') for x in names))
            self.assertTrue((work/'before/report_adattamento_v43_esteso.tar.gz').is_file())


    def test_launcher_submits_same_run_and_exports_private_cache(self):
        import shutil
        from types import SimpleNamespace
        with self.temp() as folder:
            run,cfg=self.fixture(folder);pkg=Path(folder)/'recovery_package';pkg.mkdir()
            original_lock=Path('project/adattamento_v43_esteso_v1/run_lock.py').resolve()
            shutil.copy2(original_lock,run/'code/run_lock.py')
            manifest=''.join(r.sha(x)+'  '+x.name+'\n' for x in sorted((run/'code').glob('*.py')))
            (run/'code/SHA256SUMS').write_text(manifest)
            cfg.update(manifest_sha256=r.sha(run/'code/SHA256SUMS'),job_name='ft43_esteso',python=sys.executable)
            r.write(run/'run_identity.json',dict(manifest_sha256=cfg['manifest_sha256']))
            r.write(run/'raw_logs/new/pool_results.json',[dict(task='pending',state='failed',tail='arviz FileNotFoundError daily_warning.tmp')])
            for rel in ['recover.py','job.sh','avvia_ripresa.sh','hook/sitecustomize.py']:
                dest=pkg/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r.ROOT/rel,dest)
            r.write(pkg/'RECOVERY.json',cfg)
            r.write(pkg/'MANIFEST.json',dict(files={x.relative_to(pkg).as_posix():r.sha(x) for x in pkg.rglob('*') if x.is_file()}))
            calls=[]
            def scheduler(command,**kwargs):
                calls.append((command,kwargs))
                return SimpleNamespace(stdout='123456\n' if command[0]=='sbatch' else '')
            before={p.name:r.sha(p) for p in (run/'code').iterdir() if p.is_file()}
            with patch.object(r,'ROOT',pkg),patch.object(r.subprocess,'run',side_effect=scheduler):r.launch()
            command,options=next(x for x in calls if x[0][0]=='sbatch')
            self.assertIn('--export=ALL',command);self.assertIn('--job-name=ft43_esteso',command)
            self.assertEqual(options['env']['PYTHONPATH'].split(os.pathsep)[0],str(Path(command[-2])/'hook'))
            self.assertTrue(options['env']['AUTOMIND_ARVIZ_CACHE_ROOT'].endswith('cache'))
            self.assertEqual(before,{p.name:r.sha(p) for p in (run/'code').iterdir() if p.is_file()})
            self.assertEqual(r.read(run/'run_status.json')['state'],'failed_or_partial')
            self.assertFalse((run.parent/'execution.lock').exists())
            evidence=next((pkg/'recoveries').glob('*/SUBMISSION.json'))
            self.assertEqual(r.read(evidence)['run'],str(run.resolve()))
            self.assertEqual(r.read(evidence)['job_id'],'123456')

if __name__=='__main__':unittest.main(verbosity=2)

