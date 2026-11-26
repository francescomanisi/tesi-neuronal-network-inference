#!/usr/bin/env bash
set -euo pipefail
out="$1"; source_run="$2"; options="$3"; python="$4"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$out/matplotlib_cache"
export NUMBA_NUM_THREADS=1
cd "$out/code"
finalize() {
  rc=$?
  trap - EXIT
  "$python" -B - "$out" "$rc" <<'PY'
import json,sys,tarfile
from pathlib import Path
p=Path(sys.argv[1]);rc=int(sys.argv[2])
(p/'job_exit.json').write_text(json.dumps({'exit_code':rc})+'\n')
status=json.loads((p/'run_status.json').read_text()) if (p/'run_status.json').exists() else {}
if rc:status.update(state='partial_or_failed',exit_code=rc)
if not status:status={'state':'unknown','exit_code':rc}
(p/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
if not (p/'REPORT.md').exists():
    (p/'REPORT.md').write_text('# Controllo non completato\n\nConsultare job_exit.json, log Slurm e MISSING_INPUTS.json se presente. I dati per-task gia scritti restano in tasks/.\n')
archive=p/'report_controllo_v42_raw.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    for f in sorted(p.rglob('*')):
        if f.is_file() and f!=archive and f.suffix not in ('.pickle','.npz') and not {'matplotlib_cache','__pycache__'}.intersection(f.parts):
            tar.add(f,arcname=str(f.relative_to(p)))
print('Archivio:',archive)
PY
  exit "$rc"
}
trap finalize EXIT
"$python" -B verifica.py
"$python" -B -c 'import scipy,brian2,pandas,matplotlib,numba,sklearn; print("Runtime numerico presente")'
"$python" -B -m unittest -v test_audit test_v42
"$python" -B audit.py --source "$source_run" --options "$options" --out "$out" --workers 8 --deadline-minutes 330
