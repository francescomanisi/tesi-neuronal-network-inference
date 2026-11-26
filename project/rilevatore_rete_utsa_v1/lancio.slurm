#!/usr/bin/env bash
set -euo pipefail
run="$1"; source_run="$2"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}" || { echo 'Usare avvia.sh/sbatch' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$run/matplotlib_cache"
cd "$run/code"
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import sys,json
from pathlib import Path
from run import js,archive
p=Path(sys.argv[1]);rc=int(sys.argv[2])
js(p/'job_exit.json',{'exit_code':rc})
s=p/'run_status.json'
if not s.exists() or json.loads(s.read_text()).get('state')=='running':js(s,{'state':'interrupted_or_preflight_failed','exit_code':rc})
archive(p)
PY
}
trap finalize EXIT
"$python" -B -m unittest discover -s . -p 'test_*.py' -v
"$python" -B -c 'import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot; import numpy; print("Rendering preflight OK")'
"$python" -B run.py --source "$source_run" --out "$run"
