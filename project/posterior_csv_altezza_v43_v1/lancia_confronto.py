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
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--resume', type=Path, help='cartella run corretta gia creata, senza job attivo')
    modes.add_argument('--reuse-trained',type=Path,help='recupera i due fit del run147742 in un nuovo run')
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
        if cfg.get('recovery',{}).get('required') and not (args.resume or args.reuse_trained):
            raise RuntimeError('Usare avvia_recupero.sh: il training non viene ripetuto')
        lines = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', 'fmanisi'), '-o', '%A|%j'],
                               check=True, capture_output=True, text=True).stdout.splitlines()
        active=[[part.strip() for part in line.strip().split('|',1)] for line in lines if line.strip()]
        if any(len(row)!=2 for row in active):
            raise RuntimeError('Risposta squeue non interpretabile')
        active_ids={row[0] for row in active}
        if any(row[1]==cfg['job_name'] for row in active):
            raise RuntimeError('Un job con lo stesso nome e gia attivo/in coda: nessun duplicato creato')
        if args.reuse_trained and cfg['recovery']['source_job'] in active_ids:
            raise RuntimeError('Job147742 ancora attivo: nessun recupero concorrente')
        for relative in cfg['source_pins']:
            driver.source_file(cfg, relative)
        for name in ('prior', 'mk1_options'):
            core.check(spec['inputs'][name]['path'], spec['inputs'][name]['sha256'])
        table = cfg['training_table']
        core.check(table['zip'], table['sha256'])
        import table_io
        header, _ = table_io.read_header(table['zip'], table['member'])
        import stage5
        stage5.validate_header(header)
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
            if args.reuse_trained:
                import recovery_import
                recovery_import.import_completed(args.reuse_trained,run,cfg,spec,active_ids)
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
        print('Posterior del job 147742 recuperati e verificati; nessun nuovo fit. Ingresso/PPC v4.3, 80 simulazioni.')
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
