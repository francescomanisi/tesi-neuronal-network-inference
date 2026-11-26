"""Resume one immutable AutoMIND run: verified promotion and execution-only isolation."""
import argparse,datetime,getpass,importlib.util,json,os,re,shutil,signal,subprocess,sys,tarfile,tempfile,time,traceback
from pathlib import Path
import recovery_base as base
from trace_capture import ExceptionRecorder
ROOT=Path(__file__).resolve().parent
read,write,sha=base.read,base.write,base.sha


def inside(root,relative):
    root=Path(root).resolve();relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:raise RuntimeError('Unsafe relative path')
    path=root/relative
    for part in [path,*path.parents]:
        if part==root:break
        if part.is_symlink():raise RuntimeError('Symlink not allowed: '+str(part))
    if not path.resolve().is_relative_to(root):raise RuntimeError('Path escaped its root')
    return path


def item_for(run,task):
    if not re.fullmatch(r'riga_\d{7}',task):raise RuntimeError('Unexpected task name')
    folder=inside(Path(run)/'remeasured',task);item=read(folder/'task_spec.json')
    if item['task']!=task or read(folder/'identity.json')!=item['identity']:raise RuntimeError('Task identity mismatch')
    return item


def verified_completion(folder,item):
    folder=Path(folder);done=read(folder/'complete.json')
    if done.get('task_spec')!=item or not done.get('files'):raise RuntimeError('Completion item mismatch')
    for name,h in done['files'].items():
        p=Path(name)
        try:rel=p.relative_to(folder)
        except ValueError:raise RuntimeError('Completion path outside task')
        if sha(inside(folder,rel))!=h:raise RuntimeError('Completed artifact changed: '+name)
    result=read(folder/'result.json')
    if result.get('state')!='measured' or result.get('identity_ok') is not True:raise RuntimeError('Diagnostic case is not measured and verified')
    return done


def diagnostic_evidence(cfg):
    diag=Path(cfg['diagnostic_run']).resolve()
    for rel,h in cfg['diagnostic_pins'].items():
        if sha(inside(diag,rel))!=h:raise RuntimeError('Successful diagnostic metadata changed: '+rel)
    result=read(diag/'RESULT.json')
    if result.get('state')!='single_worker_completed' or result.get('exit_code')!=0 or result.get('original_case_unchanged') is not True:raise RuntimeError('Diagnostic did not pass')
    run=Path(cfg['run']).resolve();item=item_for(run,cfg['task']);folder=inside(diag/'case/remeasured',cfg['task'])
    if read(folder/'identity.json')!=item['identity']:raise RuntimeError('Diagnostic identity differs')
    done=verified_completion(folder,item)
    return folder,item,done


def promote(run,work,cfg):
    run=Path(run).resolve();work=Path(work).resolve();source,item,done=diagnostic_evidence(cfg)
    final=inside(run/'remeasured',cfg['task'])
    good_raw=done['files'][str(source/'simulation_raw.pickle')]
    if (final/'complete.json').exists():
        verified_completion(final,item)
        if sha(final/'simulation_raw.pickle')!=good_raw:raise RuntimeError('Original case completed independently: review first')
        result=dict(state='already_promoted',task=cfg['task'],raw_sha256=good_raw)
        write(work/'PROMOTION.json',result);return result
    for name,h in cfg['old_case_pins'].items():
        path=inside(final,name)
        if (sha(path) if path.is_file() else None)!=h:raise RuntimeError('Original failed case changed: '+name)
    quarantine=work/'quarantine';quarantine.mkdir(parents=True,exist_ok=True)
    backup=quarantine/cfg['task']
    if backup.exists():raise RuntimeError('Promotion backup already exists; inspect transaction')
    stage=Path(tempfile.mkdtemp(prefix='.promotion_'+cfg['task']+'_',dir=run/'remeasured'))
    rebased={}
    # Stage only explicitly verified files; the complete marker is written last.
    for name,h in done['files'].items():
        rel=Path(name).relative_to(source);target=inside(stage,rel);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(inside(source,rel),target)
        if sha(target)!=h:raise RuntimeError('Copy verification failed')
        rebased[str(final/rel)]=h
    shutil.copy2(source/'identity.json',stage/'identity.json')
    write(stage/'complete.json',dict(task_spec=item,files=rebased))
    evidence=dict(state='prepared',task=cfg['task'],source=str(source),backup=str(backup),stage=str(stage),destination=str(final),raw_sha256=good_raw)
    write(work/'PROMOTION.json',evidence)
    os.replace(final,backup)
    try:
        os.replace(stage,final)
        verified_completion(final,item)
    except BaseException:
        if final.exists():os.replace(final,quarantine/(cfg['task']+'_rejected_copy'))
        os.replace(backup,final)
        evidence['state']='rolled_back';write(work/'PROMOTION.json',evidence);raise
    evidence['state']='promoted';write(work/'PROMOTION.json',evidence)
    return evidence


def original_locks(run):
    spec=importlib.util.spec_from_file_location('original_locks',Path(run)/'code/run_lock.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def launch():
    cfg=base.settings();base.verify_package();run=Path(cfg['run']).resolve();evidence=base.verify_source(run,cfg)
    if (run/'execution.lock').exists() or read(run/'run_status.json').get('state')=='complete':raise RuntimeError('Original run active/already complete')
    diagnostic_evidence(cfg)
    locks=original_locks(run);lock=locks.acquire(run.parent,'ft43_esteso_submission')
    try:
        active=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%j'],check=True,capture_output=True,text=True).stdout.split()
        if any(x in active for x in [cfg['job_name'],'diag_v43_inh']):raise RuntimeError('Related job queued/running')
        parent=ROOT/'recoveries';parent.mkdir(exist_ok=True)
        work=Path(tempfile.mkdtemp(prefix=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=parent)).resolve();frozen=work/'code';frozen.mkdir()
        for rel in [*read(ROOT/'MANIFEST.json')['files'],'MANIFEST.json']:
            target=inside(frozen,rel);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
        write(work/'LAUNCH_EVIDENCE.json',evidence)
        cmd=['sbatch','--parsable','--partition=ulow','--job-name='+cfg['job_name'],'--cpus-per-task=16','--mem=64G','--time=72:00:00','--signal=B:USR1@1800','--export=ALL','--output='+str(work/'slurm_%j.out'),'--error='+str(work/'slurm_%j.err'),str(frozen/'job.sh'),str(frozen),str(work)]
        job=subprocess.run(cmd,env=base.guard_env(work,frozen),check=True,capture_output=True,text=True).stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Unexpected sbatch response')
        write(work/'SUBMISSION.json',dict(job_id=job,command=cmd,work=str(work),original_run=str(run)))
        print('Job: '+job+'\nRipresa dello STESSO run: '+str(run)+'\nLog recupero: '+str(work)+'\nReport finale: '+str(run/'report_adattamento_v43_esteso.tar.gz'),flush=True)
    finally:locks.release(run.parent,lock['token'])


def adapt_pool(original,run,work,cfg):
    """Change process scheduling only; do not replace a simulator or extractor."""
    run=Path(run).resolve();work=Path(work).resolve()
    def pool(tasks,command_for,log_dir,workers=1,*args,**kwargs):
        def command(key,payload):
            cmd=command_for(key,payload)
            expected=[sys.executable,'-B','-u',str(run/'code/driver_compare.py'),'--output',str(run),'--raw-worker',key]
            if cmd==expected:
                return [sys.executable,'-B','-u',str(ROOT/'resume.py'),'worker','--work',str(work),'--task',key]
            return cmd
        return original(tasks,command,log_dir,min(workers,cfg['max_simulation_workers']),*args,**kwargs)
    return pool


def drive(work):
    cfg=base.settings();run=Path(cfg['run']).resolve();base.verify_source(run,cfg)
    sys.path.insert(0,str(run/'code'))
    import driver_compare,task_pool
    previous=task_pool.run_pool
    task_pool.run_pool=adapt_pool(previous,run,work,cfg)
    try:return driver_compare.main(['--output',str(run)])
    finally:task_pool.run_pool=previous


def fresh_cache(run,task,attempt_dir):
    cache=inside(Path(run)/'cython_cache',task)
    if cache.exists():
        target=Path(attempt_dir)/'quarantine';target.mkdir(parents=True,exist_ok=True)
        os.replace(cache,target/'cython_cache')


def retryable_empty(folder,observation):
    folder=Path(folder)
    if (folder/'complete.json').exists() or not (folder/'simulation_raw.pickle').is_file():return False
    result=read(folder/'result.json');ident=read(folder/'identity_report.json')
    if result.get('state')!='technical_failure' or 'Invalid raw: simulator_empty_return' not in result.get('reason','') or ident.get('ok') is not True:return False
    _,_,returned,reason=observation.parse_simulation_raw(folder/'simulation_raw.pickle')
    return reason=='simulator_empty_return' and not bool(returned.get('params_analysis',{}).get('early_stopped',False))


def quarantine_empty(folder,attempt_dir):
    folder=Path(folder);target=Path(attempt_dir)/'quarantine';target.mkdir(parents=True,exist_ok=True)
    for name in ['params_input.pickle','result.json','identity_report.json']:
        if (folder/name).is_file():shutil.copy2(folder/name,target/name)
    raw=folder/'simulation_raw.pickle';digest=sha(raw);os.replace(raw,target/raw.name)
    write(Path(attempt_dir)/'RETRY.json',dict(reason='verified_empty_technical_return',raw_sha256=digest,parameters_and_seeds_unchanged=True))


def worker(work,task):
    cfg=base.settings();run=Path(cfg['run']).resolve();work=Path(work).resolve();item=item_for(run,task)
    sys.path.insert(0,str(run/'code'))
    import extended_cohort,observation
    if extended_cohort.complete(run,item):return 0
    if item['identity']['mode']!='new':raise RuntimeError('Execution adapter only supports new raw tasks')
    folder=inside(run/'remeasured',task);root=inside(work/'attempts',task);root.mkdir(parents=True,exist_ok=True)
    # A pre-existing unknown raw is never discarded. Only the original parser and
    # physical identity report can authorize a technical-empty retry.
    if (folder/'simulation_raw.pickle').exists():
        if not retryable_empty(folder,observation):
            return extended_cohort.worker(run,task,read(run/'code/PROTOCOLLO.json'))
        old=root/'cached_empty';old.mkdir(exist_ok=False);quarantine_empty(folder,old)
    for number in range(cfg['max_empty_attempts']):
        attempt=Path(tempfile.mkdtemp(prefix='attempt%d_'%(number+1),dir=root))
        fresh_cache(run,task,attempt)
        with (attempt/'worker.log').open('wb') as log:
            cmd=[sys.executable,'-B','-u',str(ROOT/'resume.py'),'attempt','--work',str(work),'--task',task,'--attempt-dir',str(attempt)]
            process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=base.guard_env(work))
            rc=process.wait()
        write(attempt/'EXIT.json',dict(exit_code=rc))
        if rc==0:
            if not extended_cohort.complete(run,item):raise RuntimeError('Worker returned success without verified completion')
            return 0
        if number+1>=cfg['max_empty_attempts'] or not retryable_empty(folder,observation):return 3
        quarantine_empty(folder,attempt)
    return 3


def attempt(work,task,folder):
    cfg=base.settings();run=Path(cfg['run']).resolve();folder=Path(folder).resolve()
    if not folder.is_relative_to(Path(work).resolve()/'attempts'/task):raise RuntimeError('Unexpected attempt folder')
    if os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')!=str(os.getpid()):raise RuntimeError('Private cache hook absent')
    item_for(run,task);sys.path.insert(0,str(run/'code'))
    import extended_cohort,simulator_contract
    from automind.sim import runners
    simulator_contract.check_installed()
    recorder=ExceptionRecorder(runners.run_simulator,folder);previous=sys.gettrace();sys.settrace(recorder)
    try:return extended_cohort.worker(run,task,read(run/'code/PROTOCOLLO.json'))
    finally:sys.settrace(previous)


def archive_recovery(run,work):
    """No raw data, caches, weights, nested archives or quarantined directories."""
    run=Path(run);work=Path(work);target=run/'report_adattamento_v43_esteso.tar.gz'
    prefix='adattamento_v43_esteso_v1/DIAGNOSTICA_RIPRESA_INH'
    extras=[]
    for directory,dirs,files in os.walk(work):
        dirs[:]=[d for d in dirs if d not in {'cache','code','before','quarantine','matplotlib_cache'}]
        for name in files:
            p=Path(directory)/name
            if p.suffix in {'.json','.txt','.log','.out','.err'} and not p.is_symlink():extras.append(p)
    fd,name=tempfile.mkstemp(prefix='recovery_report_',suffix='.tar.gz',dir=run);os.close(fd);tmp=Path(name)
    try:
        with tarfile.open(tmp,'w:gz') as dst:
            if target.is_file():
                with tarfile.open(target,'r:gz') as src:
                    for m in src:
                        if m.issym() or m.islnk():raise RuntimeError('Unexpected archive link')
                        if not m.name.startswith(prefix+'/'):dst.addfile(m,src.extractfile(m) if m.isfile() else None)
            for p in extras:dst.add(p,arcname=prefix+'/'+p.relative_to(work).as_posix(),recursive=False)
            for p in (work/'before').rglob('*.json'):dst.add(p,arcname=prefix+'/before/'+p.relative_to(work/'before').as_posix(),recursive=False)
        os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)


def execute(work):
    work=Path(work).resolve();cfg=base.settings();run=Path(cfg['run']).resolve();base.verify_package();evidence=base.verify_source(run,cfg)
    if ROOT!=work/'code' or (run/'execution.lock').exists():raise RuntimeError('Use frozen recovery code; original run must be idle')
    if os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')!=str(os.getpid()):raise RuntimeError('Private startup cache absent')
    locks=original_locks(run);lock=locks.acquire(run.parent,'ft43_esteso_submission')
    holder={'process':None,'stop':False};rc=2;started=time.monotonic()
    def forward(sig,frame):
        holder['stop']=True;p=holder['process']
        if p is not None and p.poll() is None:p.send_signal(signal.SIGTERM)
    old={sig:signal.signal(sig,forward) for sig in {signal.SIGINT,signal.SIGTERM,getattr(signal,'SIGUSR1',signal.SIGTERM)}}
    def checked(cmd,stdout=None):
        if holder['stop']:raise RuntimeError('Stop requested')
        holder['process']=subprocess.Popen(cmd,stdout=stdout,stderr=subprocess.STDOUT if stdout else None,env=base.guard_env(work),cwd=run)
        code=holder['process'].wait()
        if code:raise RuntimeError('Command failed (%d): %s'%(code,cmd))
    try:
        base.snapshot_before(run,work)
        base.probe_gate(work,cfg)
        with (work/'original_selftests.log').open('wb') as log:
            checked([cfg['python'],'-B',str(run/'code/verifica_pacchetto.py'),str(run/'code')],log)
            checked([cfg['python'],'-B','-m','unittest','discover','-s',str(run/'code'),'-p','test_*.py','-v'],log)
        if holder['stop']:raise RuntimeError('Stopped before promotion')
        promote(run,work,cfg)
        checked([cfg['python'],'-B','-u',str(ROOT/'resume.py'),'drive','--work',str(work)])
        base.verify_source(run,cfg)
        rc=0 if read(run/'run_status.json').get('state')=='complete' else 2
    except Exception:
        write(work/'RECOVERY_ERROR.json',dict(error=traceback.format_exc()));traceback.print_exc();rc=2
    finally:
        try:
            try:base.verify_source(run,cfg)
            except Exception:
                rc=2;write(work/'SOURCE_VERIFICATION_ERROR.json',dict(error=traceback.format_exc()))
            status=read(run/'run_status.json')
            record=dict(state='complete' if rc==0 else 'failed',exit_code=rc,elapsed_s=time.monotonic()-started,original_source=evidence,original_status=status,simulation_workers=cfg['max_simulation_workers'],model_and_plan_unchanged=True,max_technical_empty_attempts=cfg['max_empty_attempts'])
            write(work/'RECOVERY_RESULT.json',record)
            try:archive_recovery(run,work)
            except Exception:
                rc=2;record.update(state='failed',exit_code=2,archive_error=traceback.format_exc());write(work/'RECOVERY_RESULT.json',record);traceback.print_exc()
        finally:
            for sig,handler in old.items():signal.signal(sig,handler)
            locks.release(run.parent,lock['token'])
    return rc


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['launch','execute','drive','worker','attempt']);p.add_argument('--work');p.add_argument('--task');p.add_argument('--attempt-dir');a=p.parse_args()
    try:
        if a.mode=='launch':rc=launch()
        elif a.mode=='execute':rc=execute(a.work)
        elif a.mode=='drive':rc=drive(a.work)
        elif a.mode=='worker':rc=worker(a.work,a.task)
        else:rc=attempt(a.work,a.task,a.attempt_dir)
        raise SystemExit(rc)
    except Exception:
        traceback.print_exc();raise SystemExit(2)
