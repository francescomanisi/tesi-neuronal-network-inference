#!/usr/bin/env bash
set -euo pipefail
run="$1"
base="$2"
project="$3"
params="$4"
test -n "${SLURM_JOB_ID:-}"
source "$project/env_automind/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-20}"
export MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR"
finalize() {
    rc=$?
    trap - EXIT
    python - "$run" "$rc" <<'PY'
from pathlib import Path
import sys, json
(Path(sys.argv[1]) / 'ppc' / 'job_exit_ppc.json').write_text(
    json.dumps({'exit_code': int(sys.argv[2])}) + '\n')
PY
    set +e
    python "$run/code/report_posterior.py" "$run"
    report_rc=$?
    if (( report_rc != 0 && rc == 0 )); then rc=6; fi
    exit "$rc"
}
trap finalize EXIT
python "$run/code/verifica_pacchetto.py" "$run/code"
rc_total=0
for model_dir in "$run"/models/posterior_*/; do
  name="$(basename "$model_dir")"
  mkdir -p -- "$run/ppc/$name"
  set +e
  python -u "$run/code/simulate_ppc.py" \
    --samples "$run/samples/$name/${name}_samples_physical.csv" \
    --model-dir "$model_dir" \
    --target-dir "$run/target" \
    --params "$params" \
    --out "$run/ppc/$name" \
    --n-candidates 20 --seed 2026092503
  model_rc=$?
  set -e
  if (( model_rc != 0 )); then rc_total=$model_rc; fi
done
exit "$rc_total"
