"""Una sola sottomissione Slurm in una cartella nuova; nessun lavoro scientifico sul nodo di login."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import driver5 as driver
import json_safe
import native_core as core
import run_lock


def main():
    package = Path(__file__).resolve().parent
    spec, cfg = driver.configuration()
    parent = Path(cfg['base']) / cfg['run_parent']; parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(parent, cfg['job_name'] + '_submission')
    except run_lock.LockBusyError as exc:
        print(str(exc), file=sys.stderr); return 75
    run = None
    try:
        active = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', 'fmanisi'), '-o', '%j'],
                                check=True, capture_output=True, text=True).stdout.split()
        if cfg['job_name'] in active:
            raise RuntimeError('Un job ' + cfg['job_name'] + ' e gia attivo o in coda')
        for relative in cfg['source_pins']:
            driver.source_file(cfg, relative)
        for name in ('prior', 'mk1_options'):
            core.check(spec['inputs'][name]['path'], spec['inputs'][name]['sha256'])
        if not Path(cfg['training_table']['zip']).is_file():
            raise RuntimeError('Tabella di training assente: ' + cfg['training_table']['zip'])
        run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'), dir=parent))
        (run / 'code').mkdir()
        for source in package.iterdir():
            if source.is_file():
                shutil.copyfile(source, run / 'code' / source.name)
        command = ['sbatch', '--parsable', '--partition=ulow', '--job-name=' + cfg['job_name'],
                   '--cpus-per-task=16', '--mem=64G', '--time=12:00:00', '--signal=B:USR1@1500',
                   '--output=' + str(run / 'slurm_%j.out'), '--error=' + str(run / 'slurm_%j.err'),
                   str(run / 'code/lancio5.slurm'), str(run)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError('Risposta sbatch inattesa: ' + result.stdout)
        (run / 'LAUNCH_JOB_ID.txt').write_text(job + '\n', encoding='utf-8')
        json_safe.write_json(run / 'LAUNCH_COMMAND.json', command)
        print('Job: ' + job + '\nRun: ' + str(run))
        print('Fasi: staging tabella autori, 2 training in parallelo, campionamento Demo 2, 80 simulazioni, galleria.')
        print('Stima orientativa 5-9 ore piu coda; limite Slurm 12 ore.')
        print('A fine job scarica: ' + str(run / cfg['archive_name']))
        print('Per interrompere solo questo job: scancel ' + job)
        return 0
    except Exception as exc:
        if run is not None:
            json_safe.write_json(run / 'run_status.json', {'state': 'submission_failed', 'exit_code': 2, 'reason': str(exc)})
        print('Avvio non riuscito: ' + str(exc), file=sys.stderr)
        return 2
    finally:
        run_lock.release(parent, lock['token'])


if __name__ == '__main__':
    raise SystemExit(main())
