#!/usr/bin/env bash
set -euo pipefail
OUT="${1:?Run mancante}"
PY="${2:?Python mancante}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$OUT/mpl_cache"
exec 9>"$OUT/job.lock"
flock -n 9 || { echo 'Run già in esecuzione; nessun risultato modificato'; exit 73; }
finish() {
  rc=$?
  if [[ $rc -eq 73 ]]; then exit "$rc"; fi
  if [[ $rc -ne 0 ]]; then printf 'failed exit %s; leggere failure.json e log\n' "$rc" > "$OUT/STATUS.txt"; fi
  tar -czf "$OUT/report_gigante_ppc_multiseed.tar.gz" --exclude='report_gigante_ppc_multiseed.tar.gz' -C "$OUT" . || true
  exit "$rc"
}
trap finish EXIT
cd "$OUT/code"
for SCRIPT in ./*.sh ./hpc/*.sh; do bash -n "$SCRIPT"; done
"$PY" verify_package.py
"$PY" -m pip freeze > "$OUT/environment.txt"
"$PY" -m unittest discover -s tests -v
"$PY" experiment.py --inputs "$OUT/inputs" --out "$OUT" --workers 8
