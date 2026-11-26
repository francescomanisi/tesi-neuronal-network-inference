"""Resume the original immutable scientific run with process-private ArviZ caches."""
import argparse,collections,datetime,getpass,hashlib,importlib.util,json,os,shutil,signal,subprocess,sys,tarfile,tempfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(path)
def settings():return read(ROOT/'RECOVERY.json')

def verify_package():
    mf=read(ROOT/'MANIFEST.json')
    for rel,digest in mf['files'].items():
        path=(ROOT/rel).resolve()
        if not path.is_relative_to(ROOT) or path.is_symlink() or sha(path)!=digest:raise RuntimeError('Recovery package changed: '+rel)
    return sha(ROOT/'MANIFEST.json')

def verify_source(run,cfg):
    run=Path(run).resolve();code=run/'code'
    if run!=Path(cfg['run']).resolve():raise RuntimeError('Recovery belongs to a different run')
    if sha(code/'SHA256SUMS')!=cfg['manifest_sha256'] or read(run/'run_identity.json')!={'manifest_sha256':cfg['manifest_sha256']}:raise RuntimeError('Original run identity changed')
    entries={}
    for line in (code/'SHA256SUMS').read_text().splitlines():
        if not line.strip():continue
        digest,rel=line.split('  ',1);path=(code/rel).resolve()
        if path.parent!=code or path.is_symlink() or sha(path)!=digest:raise RuntimeError('Original scientific source changed: '+rel)
        entries[rel]=digest
    if sha(run/'raw_plan.json')!=cfg['raw_plan_sha256']:raise RuntimeError('Original cohort plan changed')
    return dict(manifest_sha256=cfg['manifest_sha256'],n_source_files=len(entries),raw_plan_sha256=cfg['raw_plan_sha256'])

def guard_env(work,root=ROOT):
    env=os.environ.copy();env['AUTOMIND_ARVIZ_CACHE_ROOT']=str(Path(work).resolve()/'cache')
    env['PYTHONPATH']=str(Path(root).resolve()/'hook')+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['PYTHONUNBUFFERED']='1';env['SLURM_EXPORT_ENV']='ALL'
    return env

def cause(run):
    rows=read(Path(run)/'raw_logs/new/pool_results.json')
    hard=[r for r in rows if r.get('state') in ('failed','timeout') or r.get('orphan_cleaned')]
    if not hard:raise RuntimeError('No original failure found: do not resume blindly')
    for row in hard:
        text=row.get('tail','')
        if row.get('state')!='failed' or not all(s in text for s in ['FileNotFoundError','daily_warning.tmp','arviz']):
            raise RuntimeError('Additional/different failure requires review: '+row.get('task','?'))
    return dict(states=dict(collections.Counter(r.get('state') for r in rows)),arviz_failure_tasks=[r['task'] for r in hard])

def launch():
    cfg=settings();verify_package();run=Path(cfg['run']).resolve();evidence=verify_source(run,cfg)
    if read(run/'run_status.json').get('state')=='complete':raise RuntimeError('Run already complete')
    evidence['original_failure']=cause(run)
    if (run/'execution.lock').exists():raise RuntimeError('Original run locked: no lock will be removed')
    # Reuse the original stdlib-only submission lock, shared with its launcher.
    spec=importlib.util.spec_from_file_location('original_run_lock',run/'code/run_lock.py');locks=importlib.util.module_from_spec(spec);spec.loader.exec_module(locks)
    lock=locks.acquire(run.parent,cfg['job_name']+'_submission')
    try:
        active=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%j'],check=True,capture_output=True,text=True).stdout.split()
        if cfg['job_name'] in active:raise RuntimeError('A job for this experiment is already queued/running')
        parent=ROOT/'recoveries';parent.mkdir(exist_ok=True)
        work=Path(tempfile.mkdtemp(prefix=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=parent)).resolve()
        frozen=work/'code';frozen.mkdir()
        for rel in list(read(ROOT/'MANIFEST.json')['files'])+['MANIFEST.json']:
            dest=frozen/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        write(work/'LAUNCH_EVIDENCE.json',evidence)
        command=['sbatch','--parsable','--partition=ulow','--job-name='+cfg['job_name'],'--cpus-per-task=16','--mem=64G','--time=72:00:00','--signal=B:USR1@1800','--export=ALL','--output='+str(work/'slurm_%j.out'),'--error='+str(work/'slurm_%j.err'),str(frozen/'job.sh'),str(frozen),str(work)]
        result=subprocess.run(command,env=guard_env(work,frozen),check=True,capture_output=True,text=True)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Unexpected sbatch result: '+result.stdout)
        write(work/'SUBMISSION.json',dict(job_id=job,run=str(run),command=command,recovery_directory=str(work)))
        print('Job di ripresa: '+job+'\nSTESSO run scientifico: '+str(run)+'\nLog della ripresa: '+str(work)+'\nReport finale: '+str(run/'report_adattamento_v43_esteso.tar.gz'),flush=True)
    finally:locks.release(run.parent,lock['token'])

PROBE=r"""
import os,json,sys
from pathlib import Path
assert os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')==str(os.getpid()), 'Private cache hook not active'
cache=Path(os.environ['XDG_CACHE_HOME']).resolve()
assert cache.is_relative_to(Path(os.environ['AUTOMIND_ARVIZ_CACHE_ROOT']).resolve())
import arviz
from sbi.inference import SNPE
from platformdirs import user_cache_dir
warning_cache=Path(user_cache_dir('arviz','arviz')).resolve()
assert warning_cache.is_relative_to(cache), 'ArviZ cache did not honor process-local XDG'
payload=dict(pid=os.getpid(),cache=str(cache),arviz_cache=str(warning_cache),arviz_version=arviz.__version__,arviz_file=arviz.__file__,sbi_inference_import_ok=True,home=os.environ.get('HOME'))
Path(sys.argv[1]).write_text(json.dumps(payload,indent=2)+'\n')
"""

def probe_gate(work,cfg,n=16):
    work=Path(work);folder=work/'probes';folder.mkdir(parents=True,exist_ok=True);processes=[];handles=[];started=time.monotonic()
    try:
        for i in range(n):
            log=(folder/('%02d.log'%i)).open('wb');handles.append(log)
            processes.append(subprocess.Popen([cfg['python'],'-B','-c',PROBE,str(folder/('%02d.json'%i))],env=guard_env(work),stdout=log,stderr=subprocess.STDOUT))
        for process in processes:
            if process.wait(timeout=max(1,300-(time.monotonic()-started)))!=0:raise RuntimeError('Parallel real ArviZ/sbi import failed; inspect '+str(folder))
        rows=[read(folder/('%02d.json'%i)) for i in range(n)]
        if len({r['cache'] for r in rows})!=n or len({r['pid'] for r in rows})!=n:raise RuntimeError('Import probes shared a private cache')
        if any(r['home']!=os.environ.get('HOME') for r in rows):raise RuntimeError('HOME changed')
        write(work/'IMPORT_GATE.json',dict(state='passed',real_parallel_imports=n,cache_unique=True,rows=rows));print('PASS:16 import reali paralleli; cache indipendenti',flush=True)
    finally:
        for process in processes:
            if process.poll() is None:process.kill();process.wait()
        for handle in handles:handle.close()

def snapshot_before(run,work):
    before=Path(work)/'before';before.mkdir(exist_ok=True)
    for rel in ['run_status.json','figure_status.json','staged/stage_report.json','CENSIMENTO_TRAINING.csv','raw_logs/new/pool_results.json']:
        source=Path(run)/rel
        if source.is_file():dest=before/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    archive=Path(run)/'report_adattamento_v43_esteso.tar.gz'
    if archive.is_file():shutil.copy2(archive,before/archive.name)

def enrich_archive(run,work):
    run=Path(run);work=Path(work);target=run/'report_adattamento_v43_esteso.tar.gz';prefix='adattamento_v43_esteso_v1/DIAGNOSTICA_RIPRESA'
    extras=[p for p in work.rglob('*') if p.is_file() and not set(p.relative_to(work).parts)&{'cache','code','before'} and p.suffix in ('.json','.log','.out','.err')]
    fd,name=tempfile.mkstemp(prefix='report_recovery_',suffix='.tar.gz',dir=work);os.close(fd);tmp=Path(name)
    try:
        with tarfile.open(tmp,'w:gz') as dst:
            if target.exists():
                with tarfile.open(target,'r:gz') as src:
                    for member in src:
                        if member.issym() or member.islnk():raise RuntimeError('Unexpected link in original report')
                        if not member.name.startswith(prefix+'/'):dst.addfile(member,src.extractfile(member) if member.isfile() else None)
            for path in extras:dst.add(path,arcname=prefix+'/'+path.relative_to(work).as_posix(),recursive=False)
            for rel in ['raw_logs/new/pool_results.json','raw_logs/reuse/pool_results.json','run_status.json','staged/stage_report.json']:
                path=run/rel
                if path.is_file():dst.add(path,arcname=prefix+'/original_run/'+rel,recursive=False)
            for path in (work/'before').rglob('*.json'):dst.add(path,arcname=prefix+'/before/'+path.relative_to(work/'before').as_posix(),recursive=False)
        tmp.replace(target)
    finally:tmp.unlink(missing_ok=True)

def execute(work):
    work=Path(work).resolve();cfg=settings();run=Path(cfg['run']).resolve();verify_package()
    if ROOT!=work/'code':raise RuntimeError('Use the frozen recovery snapshot')
    if os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')!=str(os.getpid()):raise RuntimeError('Cache isolation not active before Python imports')
    if (run/'execution.lock').exists():raise RuntimeError('Original run already locked; no changes made')
    evidence=verify_source(run,cfg);snapshot_before(run,work);holder={'process':None,'signal':False};rc=2;started=time.monotonic()
    def forward(sig,frame):
        holder['signal']=True;p=holder['process']
        if p is not None and p.poll() is None:p.send_signal(getattr(signal,'SIGUSR1',signal.SIGTERM))
    previous={sig:signal.signal(sig,forward) for sig in {getattr(signal,'SIGUSR1',signal.SIGTERM),signal.SIGTERM,signal.SIGINT}}
    try:
        probe_gate(work,cfg)
        if holder['signal']:raise RuntimeError('Stopped before scientific pipeline')
        holder['process']=subprocess.Popen(['bash',str(run/'code/lancio_confronto.slurm'),str(run)],env=guard_env(work))
        rc=holder['process'].wait()
        verify_source(run,cfg)
        if rc==0 and read(run/'run_status.json').get('state')!='complete':rc=2
    except Exception:
        write(work/'RECOVERY_ERROR.json',dict(error=traceback.format_exc()));traceback.print_exc();rc=2
    finally:
        if holder['process'] is not None and holder['process'].poll() is None:
            holder['process'].send_signal(getattr(signal,'SIGUSR1',signal.SIGTERM));holder['process'].wait()
        write(work/'RECOVERY_RESULT.json',dict(state='complete' if rc==0 else 'failed',exit_code=rc,run=str(run),elapsed_s=time.monotonic()-started,original_source=evidence,original_status=read(run/'run_status.json'),note='Same scientific code/plan; only per-process XDG cache isolation.'))
        for sig,handler in previous.items():signal.signal(sig,handler)
        enrich_archive(run,work)
    return rc

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','execute']);ap.add_argument('--work');a=ap.parse_args()
    try:raise SystemExit(execute(a.work) if a.mode=='execute' else launch())
    except Exception as error:print('Ripresa non avviata/completata: '+str(error),file=sys.stderr);raise
