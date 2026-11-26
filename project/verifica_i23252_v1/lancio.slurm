#!/usr/bin/env bash
set -euo pipefail
run="$1"; source="$2"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$run/matplotlib_cache"
cd "$run/code"
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import sys,json
from pathlib import Path
from paired import archive,ARCHIVE
from core import write
p=Path(sys.argv[1]);rc=int(sys.argv[2]);write(p/'job_exit.json',{'exit_code':rc})
s=p/'run_status.json'
if not s.exists() or json.loads(s.read_text()).get('state')=='running':write(s,{'state':'interrupted_or_preflight_failed','exit_code':rc})
archive(p)
print('Archivio: '+str(p/ARCHIVE))
PY
}
trap finalize EXIT
"$python" -B -m unittest -v test_v41 test_inventario test_paired test_plots
"$python" -B paired.py --source "$source" --out "$run"
