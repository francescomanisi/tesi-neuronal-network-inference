"""One isolated original worker, with exceptions observed before AutoMIND catches them."""
import argparse,datetime,getpass,hashlib,importlib.util,inspect,json,os,re,shlex,shutil,signal,subprocess,sys,tarfile,tempfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n');tmp.replace(p)
def settings():return read(ROOT/'SPEC.json')
def verify_package():
    for rel,h in read(ROOT/'MANIFEST.json')['files'].items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or sha(p)!=h:raise RuntimeError('Diagnostic package changed: '+rel)
def verify_source(cfg):
    run=Path(cfg['run']).resolve();code=run/'code'
    if sha(code/'SHA256SUMS')!=cfg['manifest_sha256']:raise RuntimeError('Original manifest changed')
    if read(run/'run_identity.json')!={'manifest_sha256':cfg['manifest_sha256']}:raise RuntimeError('Original identity changed')
    count=0
    for line in (code/'SHA256SUMS').read_text().splitlines():
        if not line.strip():continue
        h,rel=line.split('  ',1);p=(code/rel).resolve()
        if p.parent!=code or sha(p)!=h:raise RuntimeError('Original code changed: '+rel)
        count+=1
    if sha(run/'raw_plan.json')!=cfg['raw_plan_sha256']:raise RuntimeError('Original plan changed')
    candidates=[x for x in read(run/'raw_plan.json') if x['task']==cfg['task']]
    if len(candidates)!=1:raise RuntimeError('Missing/duplicate diagnostic case')
    item=candidates[0]
    if not re.fullmatch(r'riga_\d{7}',cfg['task']) or item['identity']['mode']!='new':raise RuntimeError('Wrong diagnostic case')
    if hashlib.sha256(canonical(item).encode()).hexdigest()!=cfg['task_sha256']:raise RuntimeError('Case labels changed')
    folder=run/'remeasured'/cfg['task']
    for name,wanted in [('task_spec.json',item),('identity.json',item['identity'])]:
        if read(folder/name)!=wanted:raise RuntimeError('Original case metadata changed: '+name)
    return run,item,dict(source_files=count,original_manifest=cfg['manifest_sha256'],task=cfg['task'])
def case_snapshot(run,task):
    folder=Path(run)/'remeasured'/task
    return {n:sha(folder/n) if (folder/n).is_file() else None for n in ['simulation_raw.pickle','params_input.pickle','result.json','identity_report.json','complete.json']}
def guard_env(work,code=ROOT):
    env=os.environ.copy();env.update(AUTOMIND_ARVIZ_CACHE_ROOT=str(Path(work).resolve()/'cache'),PYTHONUNBUFFERED='1',SLURM_EXPORT_ENV='ALL',MPLCONFIGDIR=str(Path(work).resolve()/'matplotlib_cache'))
    env['PYTHONPATH']=str(Path(code).resolve()/'hook')+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    return env

def launch():
    verify_package();cfg=settings();run,_,evidence=verify_source(cfg)
    if (run/'execution.lock').exists() or read(run/'run_status.json').get('state')=='complete':raise RuntimeError('Original run active or already complete')
    spec=importlib.util.spec_from_file_location('original_diagnostic_lock',run/'code/run_lock.py');locks=importlib.util.module_from_spec(spec);spec.loader.exec_module(locks)
    lock=locks.acquire(ROOT,'diag_inh_submission')
    try:
        active=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%j'],check=True,capture_output=True,text=True).stdout.split()
        if any(name in active for name in ['ft43_esteso',cfg['job_name']]):raise RuntimeError('Original or diagnostic job already queued/running')
        parent=ROOT/'runs';parent.mkdir(exist_ok=True);work=Path(tempfile.mkdtemp(prefix=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=parent)).resolve();frozen=work/'code';frozen.mkdir()
        for rel in list(read(ROOT/'MANIFEST.json')['files'])+['MANIFEST.json']:
            dest=frozen/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
        write(work/'LAUNCH_EVIDENCE.json',evidence)
        wrap=shlex.join([cfg['python'],'-B','-u',str(frozen/'diagnostic.py'),'run','--work',str(work)])
        command=['sbatch','--parsable','--partition=ulow','--job-name='+cfg['job_name'],'--cpus-per-task=1','--mem=16G','--time=01:00:00','--signal=B:USR1@120','--export=ALL','--output='+str(work/'slurm_%j.out'),'--error='+str(work/'slurm_%j.err'),'--wrap=exec '+wrap]
        answer=subprocess.run(command,env=guard_env(work,frozen),check=True,capture_output=True,text=True).stdout.strip().split(';')[0]
        if not answer.isdigit():raise RuntimeError('Unexpected sbatch response')
        write(work/'SUBMISSION.json',dict(job_id=answer,command=command,work=str(work),original_run=str(run),new_cases=1))
        print('Job diagnostico: '+answer+'\nUna simulazione; nessun training o ripresa generale.\nScaricare a fine job: '+str(work/'report_diagnosi_inh_spikes_v43.tar.gz'),flush=True)
    finally:locks.release(ROOT,lock['token'])

class ExceptionRecorder:
    """Trace only the original runner frame; no function replacement or RNG calls."""
    def __init__(self,runner,folder):self.code=runner.__code__;self.folder=Path(folder);self.count=0
    def __call__(self,frame,event,arg):
        if frame.f_code is not self.code:return None
        try:
            if event=='call':
                params=frame.f_locals.get('params_dict',{});net=params.get('params_net',{});sett=params.get('params_settings',{})
                context={k:repr(net.get(k)) for k in ['N_pop','exc_prop','n_clusters','clusters_per_neuron']}
                context.update(record_defs=repr(sett.get('record_defs')),random_seed=repr(sett.get('random_seed')),batch_seed=repr(sett.get('batch_seed')))
                if 'N_pop' in net and 'exc_prop' in net:context.update(N_exc=int(net['N_pop']*net['exc_prop']),N_inh=int(net['N_pop']*(1-net['exc_prop'])))
                write(self.folder/'MONITOR_CONTEXT.json',context)
            if event=='exception':
                self.count+=1;name='SWALLOWED_EXCEPTION_%02d.txt'%self.count
                text=''.join(traceback.format_exception(*arg,chain=True))
                (self.folder/name).write_text(text,encoding='utf-8',newline='\n')
                (self.folder/'SWALLOWED_EXCEPTION.txt').write_text(text,encoding='utf-8',newline='\n')
                write(self.folder/'CAPTURED.json',dict(count=self.count,last_traceback='SWALLOWED_EXCEPTION.txt',event_file=name,type=arg[0].__name__,message=str(arg[1])))
        except Exception:
            (self.folder/'TRACER_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        return self

def prepare_case(work,item):
    case=Path(work)/'case';folder=case/'remeasured'/item['task'];folder.mkdir(parents=True,exist_ok=True)
    if any((folder/name).exists() for name in ['simulation_raw.pickle','params_input.pickle','result.json']):raise RuntimeError('Diagnostic case already attempted; do not overwrite')
    write(folder/'task_spec.json',item);write(folder/'identity.json',item['identity']);return case

def probe(work):
    work=Path(work).resolve();cfg=settings();verify_package();run,item,_=verify_source(cfg)
    if os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')!=str(os.getpid()):raise RuntimeError('Private cache hook not active')
    case=work/'case';folder=case/'remeasured'/cfg['task']
    if read(folder/'task_spec.json')!=item or read(folder/'identity.json')!=item['identity']:raise RuntimeError('Diagnostic labels changed')
    if (folder/'simulation_raw.pickle').exists():raise RuntimeError('Diagnostic raw already exists; not a fresh attempt')
    sys.path.insert(0,str(run/'code'))
    import extended_cohort
    from automind.sim import runners,b2_models
    import brian2,numpy
    import simulator_contract
    simulator_contract.check_installed()
    write(work/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,brian2=brian2.__version__,numpy=numpy.__version__,runner_file=inspect.getsourcefile(runners.run_simulator),worker_file=extended_cohort.__file__,cache=os.environ['XDG_CACHE_HOME']))
    for name,fn in [('RUNNER_SOURCE.txt',runners.run_simulator),('CLUSTERED_SOURCE.txt',b2_models.adaptive_exp_net_clustered)]:
        (work/name).write_text(inspect.getsource(fn),encoding='utf-8',newline='\n')
    recorder=ExceptionRecorder(runners.run_simulator,work);previous=sys.gettrace();sys.settrace(recorder)
    try:return extended_cohort.worker(case,cfg['task'],read(run/'code/PROTOCOLLO.json'))
    finally:sys.settrace(previous)

def terminate_child(p):
    if os.name=='posix':
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            p.poll()
            try:os.killpg(p.pid,0)
            except ProcessLookupError:break
            time.sleep(.05)
        else:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    elif p.poll() is None:p.terminate()
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:p.kill();p.wait()

def execute_child(command,work,timeout):
    work=Path(work);stopped={'value':False};previous={};p=None;start=time.monotonic()
    def request(sig,frame):stopped['value']=True
    for sig in {signal.SIGTERM,signal.SIGINT,getattr(signal,'SIGUSR1',signal.SIGTERM)}:previous[sig]=signal.signal(sig,request)
    try:
        with (work/'worker.log').open('wb') as log:
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=guard_env(work),cwd=work,start_new_session=os.name=='posix')
            while p.poll() is None and not stopped['value'] and time.monotonic()-start<timeout:time.sleep(.1)
            reason='signal' if stopped['value'] else ('timeout' if p.poll() is None else 'finished')
            if p.poll() is None:terminate_child(p)
            return dict(returncode=p.returncode,reason=reason,elapsed_s=time.monotonic()-start)
    finally:
        if p is not None:terminate_child(p)
        for sig,handler in previous.items():signal.signal(sig,handler)

def archive_report(work):
    work=Path(work);target=work/'report_diagnosi_inh_spikes_v43.tar.gz';fd,name=tempfile.mkstemp(prefix='diag_archive_',suffix='.tar.gz',dir=work);os.close(fd);tmp=Path(name)
    try:
        paths=[p for p in work.rglob('*') if p.is_file() and not set(p.relative_to(work).parts)&{'cache','code','case','matplotlib_cache'} and p.suffix in ('.json','.log','.txt','.err','.out','.html')]
        with tarfile.open(tmp,'w:gz') as t:
            for p in paths:t.add(p,arcname='diagnosi_inh_spikes_v43/'+p.relative_to(work).as_posix(),recursive=False)
            for p in (work/'case/remeasured').glob('*/*.json'):t.add(p,arcname='diagnosi_inh_spikes_v43/case_metadata/'+p.name,recursive=False)
        tmp.replace(target)
    finally:tmp.unlink(missing_ok=True)
    return target

def run(work):
    work=Path(work).resolve();cfg=settings();verify_package();run,item,evidence=verify_source(cfg)
    if ROOT!=work/'code' or (run/'execution.lock').exists():raise RuntimeError('Use frozen diagnostic snapshot; original run must be idle')
    if os.environ.get('AUTOMIND_ARVIZ_CACHE_ACTIVE')!=str(os.getpid()):raise RuntimeError('Private startup cache missing')
    before=case_snapshot(run,cfg['task']);write(work/'ORIGINAL_CASE_BEFORE.json',before);rc=2;result={}
    try:
        prepare_case(work,item)
        result=execute_child([cfg['python'],'-B','-u',str(ROOT/'diagnostic.py'),'probe','--work',str(work)],work,cfg['worker_timeout_s'])
        verify_source(cfg)
        if case_snapshot(run,cfg['task'])!=before:raise RuntimeError('Original case changed during diagnosis')
        rc=0 if result['returncode']==0 and result['reason']=='finished' else 2
    except Exception:
        (work/'CONTROLLER_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8');traceback.print_exc();rc=2
    finally:
        after=case_snapshot(run,cfg['task']);write(work/'ORIGINAL_CASE_AFTER.json',after)
        write(work/'RESULT.json',dict(state='single_worker_completed' if rc==0 else 'diagnostic_failed',exit_code=rc,worker=result,original_case_unchanged=before==after,source=evidence,captured_exception=(work/'CAPTURED.json').exists(),posterior_trained=False,bulk_resume_started=False))
        (work/'APRI_QUI.html').write_text('<!doctype html><meta charset="utf-8"><h1>Diagnosi isolata inh_spikes</h1><p>Nessun posterior addestrato e nessuna ripresa generale.</p><p>Leggere RESULT.json, worker.log e SWALLOWED_EXCEPTION.txt (se presente).</p>',encoding='utf-8')
        print('Report: '+str(archive_report(work)),flush=True)
    return rc

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','run','probe']);ap.add_argument('--work');args=ap.parse_args()
    try:raise SystemExit(launch() if args.mode=='launch' else (run(args.work) if args.mode=='run' else probe(args.work)))
    except Exception:
        if args.work:
            path=Path(args.work);path.mkdir(parents=True,exist_ok=True);(path/'PROBE_OR_START_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
            if args.mode=='run':
                write(path/'RESULT.json',dict(state='startup_failed',posterior_trained=False,bulk_resume_started=False))
                archive_report(path)
        raise
