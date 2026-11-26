#!/usr/bin/env bash
set -euo pipefail
run_dir="$1"
reference="$2"
models="$3"
python_bin=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}"
test -d "$run_dir/code"
source /scratch1/fmanisi/tesi_automind/env_automind/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$run_dir/matplotlib_cache"
export PYTHONUNBUFFERED=1
mkdir -p -- "$MPLCONFIGDIR"
cd -- "$run_dir"
finalize() {
    job_rc=$?
    trap - EXIT
    "$python_bin" - "$run_dir" "$job_rc" <<'PY'
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
run, code = Path(sys.argv[1]), int(sys.argv[2])
(run / 'job_exit.json').write_text(json.dumps({'exit_code': code, 'utc': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n', encoding='utf-8')
PY
    "$python_bin" "$run_dir/code/collect_report.py" "$run_dir" || true
    exit "$job_rc"
}
trap finalize EXIT
"$python_bin" "$run_dir/code/verifica_pacchetto.py" "$run_dir/code"
"$python_bin" -u "$run_dir/code/benchmark_demo2.py" \
    --input "$reference" --models "$models" --output "$run_dir"
