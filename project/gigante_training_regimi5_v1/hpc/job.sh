#!/usr/bin/env bash
set -euo pipefail
OUT=$(cd -- "$1" && pwd)
PY=$2
exec 9>"$OUT/job.lock"
flock -n 9 || { echo 'Run gia attivo: nessuna modifica.' >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$OUT/matplotlib_cache" PYTHONUNBUFFERED=1
finish() {
  local code=$?
  trap - EXIT
  set +e
  if [[ $code -ne 0 ]]; then
    printf 'failed\n' > "$OUT/STATUS.txt"
    "$PY" "$OUT/code/report.py" --out "$OUT" --failure
  fi
  "$PY" "$OUT/code/archive_run.py" --out "$OUT"
  local packed=$?
  if [[ $packed -ne 0 ]]; then echo 'Archivio non creato: conservare il run e leggere i log.' >&2; [[ $code -ne 0 ]] || code=$packed; fi
  exit "$code"
}
trap finish EXIT
cd -- "$OUT/code"
for script in ./*.sh hpc/*.sh; do bash -n "$script"; done
"$PY" verify_package.py
"$PY" -c 'import json,platform,sys,numpy,scipy,torch,zuko,matplotlib; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),numpy=numpy.__version__,scipy=scipy.__version__,torch=torch.__version__,zuko=zuko.__version__,matplotlib=matplotlib.__version__),indent=2)+"\n")' "$OUT/environment.json"
"$PY" -m unittest discover -s tests -v
"$PY" pipeline.py --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}"
