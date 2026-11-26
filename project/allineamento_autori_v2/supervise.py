"""Bound each isolated audit phase; persist reports before and after every phase."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time


def save(out, report):
    temp = out / 'audit.tmp'
    temp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temp.replace(out / 'audit.json')
    tmp_archive = out / 'report.tmp.tar.gz'
    with tarfile.open(tmp_archive, 'w:gz') as t:
        for name in ['audit.json', 'phases', 'code', 'exit_code.txt', 'LEGGIMI.txt']:
            if (out/name).exists():
                t.add(out/name, arcname=name)
    tmp_archive.replace(out/'report_allineamento_autori.tar.gz')


def stop_child(child):
    if child.poll() is None:
        if os.name == 'posix':
            os.killpg(child.pid, signal.SIGKILL)
        else:
            child.kill()
        child.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--phase-timeout', type=float, default=150)
    p.add_argument('--worker', type=Path, default=Path(__file__).with_name('audit.py'))
    a = p.parse_args()
    if not 0 < a.phase_timeout <= 150:
        p.error('phase-timeout must be between 0 and 150 seconds')
    a.out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'complete': False, 'training_authorized_to_start': False, 'phases': []}
    (a.out/'LEGGIMI.txt').write_text('Audit only; no training or simulations. A completed audit does not prove recipe provenance. Inspect phases and their errors.\n')
    (a.out/'exit_code.txt').write_text('99\n')
    interrupted = []
    def handle(sig, frame):
        interrupted.append(sig)
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, handle)
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, handle)
    save(a.out, report)
    child = None
    try:
        for phase in ['scan', 'posterior', 'prior', 'params', 'runtime']:
            if interrupted:
                break
            folder = a.out/'phases'/phase
            folder.mkdir(parents=True, exist_ok=True)
            row = {'phase': phase, 'status': 'running'}
            report['phases'].append(row)
            save(a.out, report)
            print('START ' + phase, flush=True)
            started = time.monotonic()
            with (folder/'stdout.txt').open('w') as stdout, (folder/'stderr.txt').open('w') as stderr:
                child = subprocess.Popen([sys.executable, '-u', str(a.worker), '--base', a.base, '--repo', a.repo, '--out', str(folder), '--phase', phase], stdout=stdout, stderr=stderr, start_new_session=(os.name == 'posix'))
                while child.poll() is None and not interrupted and time.monotonic()-started < a.phase_timeout:
                    time.sleep(.1)
                if child.poll() is None:
                    stop_child(child)
                    row['status'] = 'interrupted' if interrupted else 'timeout'
                    row['exit_code'] = 124
                else:
                    row['exit_code'] = child.returncode
                    row['status'] = 'ok' if child.returncode == 0 else 'failed'
            row['seconds'] = round(time.monotonic()-started, 2)
            if (folder/'audit.json').exists():
                row['result'] = json.loads((folder/'audit.json').read_text(encoding='utf-8'))
            if row['status'] == 'ok' and not row.get('result', {}).get('complete'):
                row['status'] = 'incomplete'
            save(a.out, report)
            print('END ' + phase + ': ' + row['status'], flush=True)
        report['complete'] = len(report['phases']) == 5 and all(r['status'] == 'ok' for r in report['phases'])
        report['status'] = 'complete' if report['complete'] else ('interrupted' if interrupted else 'partial')
        rc = 0 if report['complete'] else 1
        if interrupted or any(r['status'] == 'timeout' for r in report['phases']):
            rc = 124
    except Exception as e:
        report['status'] = 'failed'
        report['error'] = type(e).__name__ + ': ' + str(e)
        rc = 1
    finally:
        if child is not None:
            stop_child(child)
    (a.out/'exit_code.txt').write_text(str(rc)+'\n')
    save(a.out, report)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
