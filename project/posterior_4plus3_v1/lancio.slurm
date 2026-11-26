#!/usr/bin/env bash
set -euo pipefail
run="$1"; source_run="$2"; reference="$3"; prior="$4"; params="$5"
python=/scratch1/fmanisi/tesi_automind/env_automind/bin/python
test -n "${SLURM_JOB_ID:-}" || { echo 'Usare sbatch'; exit 2; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR="$run/matplotlib_cache"
mkdir -p "$MPLCONFIGDIR"
cd "$run/code"
child=''
forward() { if [ -n "$child" ]; then kill -USR1 "$child" 2>/dev/null || true; fi; }
trap forward USR1 TERM INT
finalize() {
  rc=$?
  "$python" -B - "$run" "$rc" <<'PY'
import sys,json
from pathlib import Path
from pipeline import archive
p=Path(sys.argv[1]);(p/'job_exit.json').write_text(json.dumps({'exit_code':int(sys.argv[2])})+'\n')
if not (p/'run_status.json').exists():
    (p/'run_status.json').write_text(json.dumps({'state':'preflight_failed','exit_code':int(sys.argv[2]),'note':'Leggere selftest.json e slurm*.err; training non iniziato'})+'\n')
    (p/'REPORT.md').write_text('# Preflight non superato\n\nTraining non iniziato. Consultare selftest.json e i log Slurm inclusi.\n')
archive(p)
PY
}
trap finalize EXIT
"$python" -B -m unittest discover -s . -p 'test_*.py' -v
"$python" -B selftest.py > "$run/selftest.json"
"$python" -B pipeline.py --out "$run" --source "$source_run" --reference "$reference" \
  --prior "$prior" --params "$params" --hours 5.5 --workers 4 &
child=$!
set +e
wait "$child"
rc=$?
if kill -0 "$child" 2>/dev/null; then wait "$child"; rc=$?; fi
exit "$rc"
