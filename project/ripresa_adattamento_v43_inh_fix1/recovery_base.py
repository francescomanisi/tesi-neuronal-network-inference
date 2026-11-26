"""Verified recovery utilities reused from the previous cache repair."""

import datetime,hashlib,json,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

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
    env['PYTHONUNBUFFERED']='1';env['SLURM_EXPORT_ENV']='ALL';env['MPLCONFIGDIR']=str(Path(work).resolve()/'matplotlib_cache')
    return env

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
