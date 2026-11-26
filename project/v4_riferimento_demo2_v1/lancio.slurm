#!/usr/bin/env bash
set -euo pipefail
run="$1"; spikes="$2"; options="$3"; duration="$4"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$run/matplotlib_cache"
cd "$run/code"
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import sys,json,tarfile
from pathlib import Path
p=Path(sys.argv[1]);rc=int(sys.argv[2])
(p/'job_exit.json').write_text(json.dumps({'exit_code':rc})+'\n')
if not (p/'run_status.json').exists():
    (p/'run_status.json').write_text(json.dumps({'state':'preflight_failed','exit_code':rc})+'\n')
archive=p/'report_v4_riferimento_demo2.tar.gz'
with tarfile.open(archive,'w:gz') as t:
    for f in sorted(p.rglob('*')):
        if f.is_file() and f!=archive and 'matplotlib_cache' not in f.parts:t.add(f,arcname=str(f.relative_to(p)))
print('Archivio:',archive)
PY
}
trap finalize EXIT
"$python" -B verifica.py
"$python" -B -c 'import numpy,scipy,brian2,pandas,matplotlib,numba,sklearn'
"$python" -B -m unittest -v test_audit test_reference
"$python" -B reference.py --spikes "$spikes" --options "$options" --duration "$duration" --out "$run"
