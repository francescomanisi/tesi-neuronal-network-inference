"""One Slurm submission, immutable new output, no scientific work on login node."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import json_safe
import native_core as core
import run_lock
import top10_driver as driver


def main():
    package=Path(__file__).resolve().parent
    spec,cfg=driver.configuration()
    parent=Path(cfg['base'])/cfg['run_parent'];parent.mkdir(parents=True,exist_ok=True)
    # Serializes two concurrent launcher invocations, not just squeue lookup.
    try:
        lock=run_lock.acquire(parent,cfg['job_name']+'_submission')
    except run_lock.LockBusyError as exc:
        print(str(exc),file=sys.stderr);return 75
    run=None
    try:
        active=subprocess.run(['squeue','-h','-u',os.environ.get('USER','fmanisi'),'-o','%j'],
                              check=True,capture_output=True,text=True).stdout.splitlines()
        if cfg['job_name'] in [x.strip() for x in active]:
            raise RuntimeError('Un job top10_burst e gia attivo o in coda')
        # Hashes only: pickle deserialization and simulation happen on compute node.
        for relative in cfg['source_pins']:
            driver.source_file(cfg,relative)
        for item in spec['inputs'].values():core.check(item['path'],item['sha256'])
        run=Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=parent))
        (run/'code').mkdir()
        for source in package.iterdir():
            if source.is_file():shutil.copyfile(source,run/'code'/source.name)
        command=['sbatch','--parsable','--partition=ulow','--job-name='+cfg['job_name'],
                 '--cpus-per-task=4','--mem=32G','--time=08:00:00','--signal=B:USR1@1200',
                 '--output='+str(run/'slurm_%j.out'),'--error='+str(run/'slurm_%j.err'),
                 str(run/'code/lancio_top10.slurm'),str(run)]
        result=subprocess.run(command,check=True,capture_output=True,text=True)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Risposta sbatch inattesa: '+result.stdout)
        (run/'LAUNCH_JOB_ID.txt').write_text(job+'\n',encoding='utf-8')
        json_safe.write_json(run/'LAUNCH_COMMAND.json',command)
        print('Job: '+job+'\nRun: '+str(run))
        print('80 slot:16 riusi verificati,64 nuove simulazioni massime; primo seme fissato.')
        print('Stima orientativa2-4ore piu coda; limite Slurm8ore, nessuna garanzia di durata.')
        print('A fine job scarica: '+str(run/cfg['archive_name']))
        print('Per interrompere solo questo job: scancel '+job)
        return 0
    except Exception as exc:
        if run is not None:
            json_safe.write_json(run/'run_status.json',{'state':'submission_failed','exit_code':2,'reason':str(exc)})
        print('Avvio non riuscito: '+str(exc),file=sys.stderr)
        print('Nessuna ricostruzione automatica dei raw mancanti. Il vecchio run resta intatto.',file=sys.stderr)
        return 2
    finally:
        run_lock.release(parent,lock['token'])


if __name__=='__main__':
    raise SystemExit(main())
