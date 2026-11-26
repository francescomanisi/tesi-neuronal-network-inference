#!/usr/bin/env bash
set -euo pipefail
run="$1"; base="$2"; options="$3"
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
run=Path(sys.argv[1]);rc=int(sys.argv[2])
(run/'job_exit.json').write_text(json.dumps({'exit_code':rc})+'\n')
if not (run/'run_status.json').exists():
    (run/'run_status.json').write_text(json.dumps({'state':'preflight_failed','exit_code':rc})+'\n')
archive=run/'report_coerenza_v41_automind.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    for file in sorted(run.rglob('*')):
        if file.is_file() and file!=archive and 'matplotlib_cache' not in file.parts:
            tar.add(file,arcname=str(file.relative_to(run)))
print('Archivio:',archive)
PY
}
trap finalize EXIT
"$python" -B verifica.py
"$python" -B -c 'import scipy,brian2,pandas,matplotlib; print("Runtime ufficiale presente")'
"$python" -B -m unittest -v test_coerenza.PureTests test_coerenza.OfficialTests
"$python" -B -m unittest -v test_coerenza.SyntheticV41 > "$run/diagnostica_sintetica_v41.txt" 2>&1 \
  || echo "Diagnostica sintetica v4.1 non superata (non bloccante): vedi diagnostica_sintetica_v41.txt"
"$python" -B run.py --out "$run" --base "$base" --options "$options" --limit 256
