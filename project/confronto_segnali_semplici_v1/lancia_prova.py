"""One new Slurm job; only read-only hashes on the login node."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import confronto_semplici as driver
import json_safe
import native_core as core
import report_semplici


def main():
    package = Path(__file__).resolve().parent
    spec = core.read(package / 'PROTOCOLLO.json')
    parent = Path(spec['base']) / spec['run_parent']
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'), dir=parent))
    (run / 'code').mkdir()
    for path in package.iterdir():
        if path.is_file():
            shutil.copyfile(path, run / 'code' / path.name)
    json_safe.write_json(run / 'plan.json', driver.make_plan(spec))
    try:
        active = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', 'fmanisi'), '-o', '%j'],
                                check=True, capture_output=True, text=True).stdout.splitlines()
        if spec['job_name'] in (s.strip() for s in active):
            raise RuntimeError('Un job ' + spec['job_name'] + ' e gia attivo o in coda')
        for info in spec['inputs'].values():
            core.check(info['path'], info['sha256'])
        for target in spec['targets']:
            for info in target['raw_input_files'].values():
                core.check(info['path'], info['sha256'])
        command = ['sbatch', '--parsable', '--partition=ulow', '--job-name=' + spec['job_name'],
                   '--cpus-per-task=3', '--mem=24G', '--time=04:00:00', '--signal=B:USR1@600',
                   '--output=' + str(run / 'slurm_%j.out'), '--error=' + str(run / 'slurm_%j.err'),
                   str(run / 'code/lancio_prova.slurm'), str(run)]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError('Risposta sbatch inattesa: ' + result.stdout)
        (run / 'LAUNCH_JOB_ID.txt').write_text(job + '\n', encoding='utf-8')
        json_safe.write_json(run / 'LAUNCH_COMMAND.json', command)
        print('Job: ' + job + '\nRun: ' + str(run))
        print('Massimo32simulazioni; nessun training. Stima1-3ore piu coda, variabile.')
        print('A fine job scarica: ' + str(run / spec['archive_name']))
        return 0
    except Exception as exc:
        json_safe.write_json(run / 'run_status.json', {'state': 'submission_failed', 'exit_code': 2,
                                                     'reason': type(exc).__name__ + ': ' + str(exc)})
        try:
            report_semplici.generate(run, spec)
        finally:
            report_semplici.archive(run, spec)
        print('Avvio fallito: ' + str(exc) + '; report: ' + str(run), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
