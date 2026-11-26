"""Sottomette una sola prova, o riprende il suo stesso codice/checkpoint immutabile."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import driver_compare as driver
import json_safe
import native_core as core
import run_lock


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--resume', type=Path, help='cartella run gia creata, senza job ancora attivo')
    args = p.parse_args(argv)
    package = Path(__file__).resolve().parent
    spec, cfg = driver.configuration()
    parent = Path(cfg['base']) / cfg['run_parent']
    parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = run_lock.acquire(parent, cfg['job_name'] + '_submission')
    except run_lock.LockBusyError as exc:
        print(str(exc), file=sys.stderr)
        return 75
    run = None
    try:
        active = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', 'fmanisi'), '-o', '%j'],
                                check=True, capture_output=True, text=True).stdout.split()
        if cfg['job_name'] in active:
            raise RuntimeError('Un job ft_v42 e gia attivo/in coda: nessun duplicato creato')
        for relative in cfg['source_pins']:
            driver.source_file(cfg, relative)
        for name in ('prior', 'mk1_options', 'posterior'):
            core.check(spec['inputs'][name]['path'], spec['inputs'][name]['sha256'])
        raw = cfg['raw_cohort']
        for name, digest in raw['pins'].items():
            core.check(Path(raw['run']) / name, digest)
        for name in raw['staged_pins']:
            if not (Path(raw['staged']) / name).is_file():
                raise RuntimeError('Pool originale mancante: ' + name)
        if args.resume:
            run = args.resume.resolve(strict=True)
            if run.parent != parent.resolve() or not (run / 'code/SHA256SUMS').is_file():
                raise RuntimeError('Percorso di ripresa non valido')
            if core.sha(run / 'code/SHA256SUMS') != core.sha(package / 'SHA256SUMS'):
                raise RuntimeError('Per riprendere usa avvia_confronto.sh dal code/ del run stesso')
            if (run / 'execution.lock').exists():
                raise RuntimeError('Run ancora bloccato: verificare il job; nessuna cancellazione automatica del lock')
        else:
            run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'), dir=parent))
            (run / 'code').mkdir()
            for source in package.iterdir():
                if source.is_file():
                    shutil.copyfile(source, run / 'code' / source.name)
        command = ['sbatch', '--parsable', '--partition=ulow', '--job-name=' + cfg['job_name'],
                   '--cpus-per-task=16', '--mem=64G', '--time=12:00:00', '--signal=B:USR1@1800',
                   '--output=' + str(run / 'slurm_%j.out'), '--error=' + str(run / 'slurm_%j.err'),
                   str(run / 'code/lancio_confronto.slurm'), str(run)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError('Risposta sbatch inattesa: ' + result.stdout)
        (run / 'LAUNCH_JOB_ID.txt').write_text(job + '\n', encoding='utf-8')
        json_safe.write_json(run / 'LAUNCH_COMMAND.json', command)
        print('Job: ' + job + '\nRun: ' + str(run))
        print('1024 raw riusati, 2 training + controllo ufficiale, 120 nuove simulazioni; Top10 separati per ogni braccio e dato.')
        print('Limite Slurm 12 ore, senza garanzia di fine entro il limite; checkpoint per riprendere il training.')
        print('A fine job scarica: ' + str(run / cfg['archive_name']))
        print('Per interrompere solo questo job: scancel ' + job)
        return 0
    except Exception as exc:
        print('Avvio non riuscito: ' + str(exc), file=sys.stderr)
        return 2
    finally:
        run_lock.release(parent, lock['token'])


if __name__ == '__main__':
    raise SystemExit(main())
