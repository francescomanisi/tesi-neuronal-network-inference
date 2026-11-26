#!/usr/bin/env bash
set -euo pipefail
run="$1"; data_root="$2"; models="$3"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}" || { echo 'Usare sbatch' >&2; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$run/code"
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import json,sys
from pathlib import Path
import diagnosi as d
run,rc=Path(sys.argv[1]),int(sys.argv[2])
d.write_json(run/'job_exit.json',{'exit_code':rc})
if not (run/'run_status.json').exists():
    d.write_json(run/'run_status.json',{'state':'failed_before_analysis','exit_code':rc})
elif json.loads((run/'run_status.json').read_text()).get('state')=='running':
    d.write_json(run/'run_status.json',{'state':'interrupted','exit_code':rc})
d.archive(run)
PY
}
trap finalize EXIT
"$python" -B -m unittest discover -s . -p 'test_*.py' -v
"$python" -B diagnosi.py --data-root "$data_root" --modelli "$models" --run "$run"
