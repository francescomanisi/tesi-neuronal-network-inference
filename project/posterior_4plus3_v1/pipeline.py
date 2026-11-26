"""HPC entry point; always leave status and a shareable diagnostic archive."""
import argparse
import signal
import tarfile
import traceback
import importlib.metadata
from common import *
import common
import dataset

SOURCE_PLAN_SHA='3a1aa05051b4f8ea028de8a6a874a17374f76e917246903feebf7ecb1c57ccad'

def verify_package():
    manifest=read(HERE/'MANIFEST.json')
    for name,digest in manifest.items():
        path=HERE/name
        if not path.is_file() or sha(path)!=digest:raise ValueError('package integrity: '+name)
    actual={str(p.relative_to(HERE)).replace('\\','/') for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    if actual!=set(manifest):raise ValueError('package contains unlisted files')

def archive(out):
    dest=out/'report_posterior_4plus3_da_condividere.tar.gz'
    tmp=out/'report.tmp.tar.gz'
    with tarfile.open(tmp,'w:gz') as tar:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or 'code' in p.relative_to(out).parts or 'matplotlib_cache' in p.parts:continue
            if p.suffix not in ('.json','.md','.csv','.png','.out','.err','.log'):continue
            tar.add(p,arcname=out.name+'/'+str(p.relative_to(out)))
    os.replace(tmp,dest)

def run(args):
    out=Path(args.out).resolve();source=Path(args.source).resolve();ref=Path(args.reference).resolve()
    for inp in (source,ref):
        if out==inp or out in inp.parents or inp in out.parents:raise ValueError('output must be disjoint from inputs')
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'RUNNING.lock'
    # Only the launcher owning the Slurm job may explicitly remove a stale lock after inspection.
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    deadline=time.time()+args.hours*3600;exitcode=2;status={'state':'starting','stage':'preflight','started':time.time()}
    def stop(signum,frame):common.STOP=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    if hasattr(signal,'SIGUSR1'):signal.signal(signal.SIGUSR1,stop)
    try:
        verify_package()
        from train import check_environment,train_fit
        import predict
        _,versions=check_environment()
        # Pin actual files for every resume; no secrets or API requests.
        inputs={'plan':sha(source/'plan.json'),'reference':{n:sha(ref/'target'/n) for n in
                ('target.json','reference_trace.npz','analysis_options.pickle','quality_summary.json','quality_profiles.npz')},
                'prior':sha(args.prior),'params':sha(args.params),'package':sha(HERE/'MANIFEST.json'),
                'source':str(source),'reference_path':str(ref),'protocol':PROTOCOL,'versions':versions}
        contract=read(HERE/'PRIOR_CONTRACT.json')
        if inputs['plan']!=SOURCE_PLAN_SHA:raise ValueError('source plan differs from the audited round; review sampling before training')
        if inputs['prior']!=contract['sha256'] or inputs['params']!=predict.PARAMS_SHA:raise ValueError('prior/params identity mismatch')
        import brian2
        from automind.sim import b2_interface,runners
        from automind.utils import analysis_utils
        from pathlib import Path as P
        inputs['automind_sources']={str(P(m.__file__).name):sha(m.__file__) for m in (b2_interface,runners,analysis_utils)}
        identity=out/'inputs.json'
        if identity.exists() and read(identity)!=inputs:raise ValueError('input/environment/code changed; resume refused')
        write(identity,inputs);write(out/'protocol.json',PROTOCOL)
        status.update(stage='dataset');write(out/'run_status.json',status)
        data=dataset.prepare(source,ref,out,deadline)
        for seed in TRAIN_SEEDS:
            for dim in (4,7):
                status.update(stage=f'training_x{dim}_seed{seed}');write(out/'run_status.json',status)
                train_fit(data,out/'models'/f'x{dim}_s{seed}',dim,seed,deadline)
        status.update(stage='PPC');write(out/'run_status.json',status)
        tasks,results=predict.execute(out,ref,args.params,args.prior,deadline,args.workers)
        status.update(stage='figures');write(out/'run_status.json',status)
        summary=predict.summarize(out,ref)
        technical=[r for r in results if r['state'] not in ('analyzed','insufficient_bursts','early_stopped','features_out_of_domain')]
        exitcode=3 if technical else 0
        status.update(state='partial' if technical else 'finished',ppc_tasks=len(tasks),technical=technical,summary=summary)
    except TimeoutError as e:
        exitcode=3;status.update(state='paused_deadline',reason=str(e))
    except Exception as e:
        status.update(state='blocked_or_failed',reason=str(e),traceback=traceback.format_exc())
    finally:
        status.update(exit_code=exitcode,finished=time.time());write(out/'run_status.json',status)
        text=['# Posterior 4 contro 4+3 — rapporto del job','',f"Stato: {status['state']}; fase: {status['stage']}; codice: {exitcode}.",
              '',PROTOCOL['estimand'],
              'Esperimento esplorativo su dati selezionati e ricostruiti; non e il posterior ufficiale.',
              'Il test del dataset e diagnostico; e gia stato esaminato in passato. Le simulazioni PPC usano nuovi semi.',
              'Leggere dataset_audit.json per righe escluse, ESS e supporto del riferimento; ppc_summary.json per risultati.',
              'Tutte le figure per circuito sono in figure/. Il numero di simulazioni non equivale al numero di circuiti indipendenti.',
              'Tre semi di training; 8 circuiti per fit e 2 semi per circuito: 48 simulazioni per braccio.',
              'Se il training non supera i gate non vengono inventati posterior o figure PPC.',
              '',status.get('reason','')]
        if (out/'dataset_audit.json').exists():
            audit=read(out/'dataset_audit.json')
            text+=['','## Dati','',f"Righe accettate: {audit['accepted']}; escluse: {len(audit['rejected'])}.",
                   '| Split | Righe | ESS |','|---|---:|---:|']
            for name,counts in audit['gates'].items():text.append(f"| {name} | {counts['n']} | {counts['ess']:.1f} |")
            text+=['','Target fuori dal range marginale del train: '+str(audit.get('target_outside_train_range',[])),
                   'Il supporto marginale non garantisce supporto congiunto. Eventuali soglie ESS superate non garantiscono accuratezza.']
        if (out/'ppc_summary.json').exists():
            summary=read(out/'ppc_summary.json')
            text+=['','## Nuove simulazioni','', '| Braccio | Pianificate | Analizzate | QC forma | Tempi compatibili |',
                   '|---|---:|---:|---:|---:|']
            for name,s in summary.items():text.append(f"| {name} | {s['planned']} | {s['analyzed']} | {s['qc_comparable']} | {s['temporal_compatible']} |")
            text+=['','| Metrica (minore = piu vicino) | x4 mediana [n] | x7 mediana [n] |','|---|---:|---:|']
            for key in summary['x4']['metrics']:
                cells=[]
                for name in ('x4','x7'):
                    s=summary[name]['metrics'][key];cells.append(f"{s['median']:.4g} [{s['n']}]" if s['median'] is not None else 'non disponibile')
                text.append('| '+key+' | '+' | '.join(cells)+' |')
            text+=['','Le mediane aggregate non sostituiscono i risultati per training seed e circuito in ppc_summary.json.',
                   'Un vantaggio morfologico con peggioramento temporale non dimostra il raggiungimento dell\'obiettivo congiunto.',
                   'Valutare anche distribuzioni, fallimenti e feature non condizionate (plateau e sottopicchi), senza scegliere solo il circuito migliore.']
        (out/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
        archive(out);lock.unlink(missing_ok=True)
    print(json.dumps({'out':str(out),'exit_code':exitcode,'state':status['state']}),flush=True)
    return exitcode

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--reference',required=True);p.add_argument('--prior',required=True);p.add_argument('--params',required=True)
    p.add_argument('--hours',type=float,default=5.5);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.workers<1 or not 0<args.hours<=5.5:p.error('workers >=1; hours in (0,5.5]')
    raise SystemExit(run(args))
