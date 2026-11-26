"""Local contracts only: no AutoMIND simulation, Slurm call or weight loading."""
import json,os,shutil,subprocess,sys,tarfile,tempfile,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import diagnostic as d

class Diagnostic(unittest.TestCase):
    def temp(self):
        t=tempfile.TemporaryDirectory(dir=Path.cwd());assert Path(t.name).resolve().is_relative_to(Path.cwd().resolve());return t
    def fixture(self,base):
        run=Path(base)/'original';code=run/'code';code.mkdir(parents=True)
        (code/'model.py').write_text('physical model unchanged\n');shutil.copyfile('project/adattamento_v43_esteso_v1/run_lock.py',code/'run_lock.py')
        (code/'SHA256SUMS').write_text(''.join(d.sha(p)+'  '+p.name+'\n' for p in sorted(code.glob('*.py'))))
        item=dict(task='riga_0833971',identity=dict(mode='new',row_id=833971,theta=[1.2],random_seed=888377,batch_seed=3096032))
        d.write(run/'raw_plan.json',[item]);d.write(run/'run_identity.json',dict(manifest_sha256=d.sha(code/'SHA256SUMS')));d.write(run/'run_status.json',dict(state='failed_or_partial'))
        folder=run/'remeasured'/item['task'];d.write(folder/'task_spec.json',item);d.write(folder/'identity.json',item['identity']);d.write(folder/'result.json',dict(state='technical_failure'));(folder/'simulation_raw.pickle').write_bytes(b'old failed raw, preserve')
        cfg=dict(run=str(run.resolve()),manifest_sha256=d.sha(code/'SHA256SUMS'),raw_plan_sha256=d.sha(run/'raw_plan.json'),task=item['task'],task_sha256=hashlib.sha256(d.canonical(item).encode()).hexdigest(),job_name='diag_v43_inh',python=sys.executable,worker_timeout_s=3)
        return run,item,cfg
    def package(self,pkg,cfg):
        pkg.mkdir(parents=True,exist_ok=True)
        for rel in ['diagnostic.py','avvia_diagnosi.sh','hook/sitecustomize.py']:
            dest=pkg/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(d.ROOT/rel,dest)
        d.write(pkg/'SPEC.json',cfg);d.write(pkg/'MANIFEST.json',dict(files={p.relative_to(pkg).as_posix():d.sha(p) for p in pkg.rglob('*') if p.is_file()}))
    def test_trace_captures_swallowed_chain_without_mutation(self):
        def original(params_dict):
            try:
                try:raise KeyError('root cause for inh_spikes')
                except KeyError as e:raise ValueError('Brian object wrapper') from e
            except Exception:return params_dict,{},{}
        params={'params_net':{'N_pop':1000,'exc_prop':.95},'params_settings':{'record_defs':{'inh':{'spikes':40}}}}
        with self.temp() as folder:
            rec=d.ExceptionRecorder(original,folder);before=d.canonical(params);previous=sys.gettrace();sys.settrace(rec)
            try:result=original(params)
            finally:sys.settrace(previous)
            self.assertEqual(result,(params,{},{}));self.assertEqual(d.canonical(params),before)
            text=(Path(folder)/'SWALLOWED_EXCEPTION.txt').read_text();self.assertIn('KeyError',text);self.assertIn('root cause for inh_spikes',text);self.assertIn('ValueError',text)
            self.assertEqual(d.read(Path(folder)/'CAPTURED.json')['count'],2);self.assertEqual(d.read(Path(folder)/'MONITOR_CONTEXT.json')['N_inh'],50)
    def test_source_and_plan_guards(self):
        with self.temp() as folder:
            run,item,cfg=self.fixture(folder);self.assertEqual(d.verify_source(cfg)[1],item)
            (run/'code/model.py').write_text('changed')
            with self.assertRaises(RuntimeError):d.verify_source(cfg)
        with self.temp() as folder:
            run,item,cfg=self.fixture(folder);d.write(run/'raw_plan.json',[])
            with self.assertRaises(RuntimeError):d.verify_source(cfg)
    def test_isolated_case_never_overwrites_original(self):
        with self.temp() as folder:
            run,item,cfg=self.fixture(folder);before=d.case_snapshot(run,item['task']);work=Path(folder)/'work';case=d.prepare_case(work,item)
            self.assertNotEqual(case,run);self.assertFalse((case/'remeasured'/item['task']/'simulation_raw.pickle').exists());self.assertEqual(before,d.case_snapshot(run,item['task']))
            d.write(case/'remeasured'/item['task']/'result.json',{'state':'anything'})
            with self.assertRaises(RuntimeError):d.prepare_case(work,item)
    def test_real_child_exit_and_timeout(self):
        with self.temp() as folder:
            result=d.execute_child([sys.executable,'-B','-c',"print('original message');raise SystemExit(7)"],folder,10)
            self.assertEqual(result['returncode'],7);self.assertEqual(result['reason'],'finished');self.assertIn('original message',(Path(folder)/'worker.log').read_text())
            result=d.execute_child([sys.executable,'-B','-c','import time;time.sleep(30)'],folder,.3)
            self.assertEqual(result['reason'],'timeout');self.assertNotEqual(result['returncode'],0)
    def test_archive_never_exports_raw_cache_or_nested_tar(self):
        with self.temp() as folder:
            work=Path(folder);d.write(work/'RESULT.json',dict(state='failed'));(work/'SWALLOWED_EXCEPTION_01.txt').write_text('complete cause chain')
            for rel in ['case/remeasured/riga_0833971/simulation_raw.pickle','cache/private/log.txt','code/diagnostic.py','old.tar.gz']:
                p=work/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'not to export')
            d.write(work/'case/remeasured/riga_0833971/result.json',dict(state='technical_failure'))
            archive=d.archive_report(work)
            with tarfile.open(archive) as tar:
                names=tar.getnames();self.assertTrue(any(n.endswith('SWALLOWED_EXCEPTION_01.txt') for n in names));self.assertTrue(any('case_metadata/result.json' in n for n in names));self.assertFalse(any(n.endswith(('.pickle','.tar.gz','.py')) or '/cache/' in n for n in names))
    def test_launcher_freezes_code_exports_hook_and_submits_one_case(self):
        with self.temp() as folder:
            run,item,cfg=self.fixture(folder);pkg=Path(folder)/'package';self.package(pkg,cfg);calls=[]
            def scheduler(command,**kwargs):
                calls.append((command,kwargs));return SimpleNamespace(stdout='24680\n' if command[0]=='sbatch' else '')
            before=d.case_snapshot(run,item['task'])
            with patch.object(d,'ROOT',pkg),patch.object(d.subprocess,'run',side_effect=scheduler):d.launch()
            command,opts=next(x for x in calls if x[0][0]=='sbatch');self.assertIn('--cpus-per-task=1',command);self.assertIn('--mem=16G',command);self.assertIn('--export=ALL',command)
            work=next((pkg/'runs').iterdir());self.assertEqual(opts['env']['PYTHONPATH'].split(os.pathsep)[0],str(work/'code/hook'));self.assertEqual(d.read(work/'SUBMISSION.json')['new_cases'],1);self.assertEqual(before,d.case_snapshot(run,item['task']));self.assertFalse((pkg/'execution.lock').exists())
    def test_private_cache_fresh_interpreter(self):
        with self.temp() as folder:
            result=subprocess.run([sys.executable,'-B','-c',"import os;assert os.environ['AUTOMIND_ARVIZ_CACHE_ACTIVE']==str(os.getpid());print(os.environ['XDG_CACHE_HOME'])"],env=d.guard_env(folder),capture_output=True,text=True,check=True)
            self.assertTrue(Path(result.stdout.strip()).resolve().is_relative_to((Path(folder)/'cache').resolve()))
    def test_cli_startup_failure_also_has_report(self):
        with self.temp() as folder:
            work=Path(folder)/'work';pkg=work/'code';cfg=dict(run=str(Path(folder)/'missing_run'),manifest_sha256='bad');self.package(pkg,cfg)
            result=subprocess.run([sys.executable,'-B',str(pkg/'diagnostic.py'),'run','--work',str(work)],env=d.guard_env(work,pkg),capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertTrue((work/'report_diagnosi_inh_spikes_v43.tar.gz').is_file());self.assertEqual(d.read(work/'RESULT.json')['state'],'startup_failed')

if __name__=='__main__':unittest.main(verbosity=2)
