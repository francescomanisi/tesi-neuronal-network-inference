"""Prepare a unique run and submit exactly one Slurm job. No science on login."""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import sys
import run_confronto as rc
import verifica_pacchetto


def command(spec, run):
    r = spec['resources']
    return ['sbatch', '--parsable', '--partition='+r['partition'], '--job-name='+spec['job_name'],
            '--cpus-per-task='+str(r['cpus']), '--mem='+r['mem'], '--time='+r['time'], '--signal='+r['signal'],
            '--output='+str(run/'slurm_%j.out'), '--error='+str(run/'slurm_%j.err'),
            str(run/'code/lancio.slurm'), str(run)]


def main():
    package = Path(__file__).resolve().parent
    verifica_pacchetto.verify(package)
    spec = rc.read(package/'PROTOCOLLO.json')
    rc.code_checks(spec, science=False)
    options = spec['inputs']['mk1_options']
    rc.checked(options['path'], options['sha256'])
    absent = [t['raw']['path'] for t in spec['tasks']
              if t['type'] == 'native' and t['kind'] != 'real' and not Path(t['raw']['path']).is_file()]
    if absent: raise ValueError('Raw assenti: '+', '.join(absent[:5]))
    parent = Path(spec['base'])/spec['run_parent'];parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_'), dir=parent))
    (run/'code').mkdir()
    for p in package.iterdir():
        if p.is_file(): shutil.copyfile(p, run/'code'/p.name)
    rc.write(run/'plan.json', spec['calibration_tasks']+spec['tasks']);rc.write(run/'protocol_resolved.json', spec)
    try:
        cmd = command(spec, run)
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit(): raise ValueError('Risposta sbatch inattesa: '+result.stdout)
        (run/'LAUNCH_JOB_ID.txt').write_text(job+'\n', encoding='utf8')
        rc.write(run/'LAUNCH_COMMAND.json', cmd)
        print('Job avviato: '+job)
        print('Run: '+str(run))
        print('A fine job scarica: '+str(run/spec['archive_name']))
        print('Controllo coda: squeue -j '+job)
        return 0
    except Exception as exc:
        rc.write(run/'run_status.json', dict(state='submission_failed', exit_code=2, reason=str(exc)))
        import report_filtro
        try: report_filtro.generate(run, spec)
        finally: report_filtro.archive(run, spec)
        raise


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as exc:
        print('Avvio interrotto: '+str(exc), file=sys.stderr);raise SystemExit(2)
