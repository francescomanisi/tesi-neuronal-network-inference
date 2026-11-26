"""Nuovo snapshot e un jobSlurm; nessuna inferenza sul login node."""
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import json_safe
import prova_ufficiale as core
import report_ufficiale


def main():
    package=Path(__file__).resolve().parent;spec=core.read(package/"PROTOCOLLO.json")
    parent=Path(spec["base"])/"prova_posterior_ufficiale_v42";parent.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'),dir=parent))
    (run/"code").mkdir()
    for path in package.iterdir():
        if path.is_file():shutil.copyfile(path,run/"code"/path.name)
    json_safe.write_json(run/"plan.json",core.plan_tasks(spec))
    try:
        active=subprocess.run(['squeue','-h','-u',os.environ.get('USER','fmanisi'),'-o','%j'],
            check=True,capture_output=True,text=True).stdout.splitlines()
        if 'uff_v42' in active:raise RuntimeError('Una prova uff_v42 e gia in coda o attiva')
        # Gate leggero di integrita prima di sottomettere; unpickle soltanto sul nodo.
        for value in spec['inputs'].values():core.check(value['path'],value['sha256'])
        command=['sbatch','--parsable','--partition=ulow','--job-name=uff_v42','--cpus-per-task=3',
            '--mem=24G','--time=04:00:00','--signal=B:USR1@600',
            '--output='+str(run/'slurm_%j.out'),'--error='+str(run/'slurm_%j.err'),
            str(run/'code/lancio_prova.slurm'),str(run)]
        result=subprocess.run(command,check=True,capture_output=True,text=True)
        job_id=result.stdout.strip().split(';')[0]
        if not job_id.isdigit():raise RuntimeError('Risposta sbatch inattesa: '+result.stdout)
        (run/'LAUNCH_JOB_ID.txt').write_text(job_id+'\n',encoding='utf-8')
        json_safe.write_json(run/'LAUNCH_COMMAND.json',command)
        print('Job: '+job_id+'\nRun: '+str(run))
        print('A fine job scarica: '+str(run/'report_posterior_ufficiale_v42.tar.gz'))
        return 0
    except Exception as exc:
        json_safe.write_json(run/'run_status.json',{'state':'submission_failed','exit_code':2,
            'reason':type(exc).__name__+': '+str(exc)})
        try:report_ufficiale.generate(run,spec)
        finally:report_ufficiale.archive(run)
        print('Avvio fallito: '+str(exc)+'; report: '+str(run),file=sys.stderr)
        return 2


if __name__=='__main__':raise SystemExit(main())
