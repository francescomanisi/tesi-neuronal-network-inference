#!/usr/bin/env bash
set -euo pipefail
run="$1"
base="$2"
project="$3"
prior="$4"
prior_sha="$5"
test -n "${SLURM_JOB_ID:-}"
source "$project/env_automind/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p -- "$MPLCONFIGDIR"
finalize() {
    rc=$?
    trap - EXIT
    python - "$run" "$rc" <<'PY'
from pathlib import Path
import sys, json
(Path(sys.argv[1]) / 'job_exit.json').write_text(json.dumps({'exit_code': int(sys.argv[2])}) + '\n')
PY
    set +e
    python "$run/code/report_posterior.py" "$run"
    report_rc=$?
    if (( report_rc != 0 && rc == 0 )); then rc=6; fi
    exit "$rc"
}
trap finalize EXIT
python "$run/code/verifica_pacchetto.py" "$run/code"
python -m unittest discover -s "$run/code" -p 'test_*.py' -v
python -u "$run/code/run_pipeline.py" --base "$base" --output "$run" \
  --prior "$prior" --prior-sha256 "$prior_sha" \
  --chunk-epochs 20 --max-rounds 10 --early-stopping-patience 3 \
  --validation-fraction 0.15 --batch-size 256 --sample-count 2000 \
  --score-chunk 4096 --proper-subset 128 --threads 2 --device cpu \
  --density-estimator maf
